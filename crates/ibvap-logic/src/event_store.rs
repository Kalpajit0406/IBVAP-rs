//! SQLite incident store compatible with the Python backend's
//! `ibvap/event_store.py` (schema v2, `data/events.db`). The Rust server opens
//! the same file the Python server writes: same table, same columns, same
//! ULID `event_id` cursor semantics for `/api/events`.

use rusqlite::{params, Connection, OptionalExtension};
use serde_json::{json, Value};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

pub const SCHEMA_VERSION: i64 = 2;
const B32: &[u8; 32] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";

const DDL: &str = "CREATE TABLE IF NOT EXISTS events (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        REAL    NOT NULL,
    cam_id    INTEGER NOT NULL,
    level     TEXT    NOT NULL,
    score     REAL    NOT NULL,
    persons   INTEGER NOT NULL DEFAULT 0,
    vehicles  INTEGER NOT NULL DEFAULT 0,
    details   TEXT    NOT NULL DEFAULT '{}',
    ev_hash   TEXT,
    synced    INTEGER NOT NULL DEFAULT 0,
    event_id TEXT, ts_utc TEXT, severity TEXT, category TEXT,
    site_id TEXT, post_name TEXT, cam_name TEXT, lat REAL, lon REAL,
    acked_at REAL, acked_by TEXT, ack_note TEXT, ack_hash TEXT,
    schema_version INTEGER, producer TEXT
)";

fn now_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn random_u80() -> u128 {
    // 10 random bytes without pulling a rand dependency into this crate:
    // OS-seeded SipHash of a counter is not cryptographic, so read the OS
    // entropy source on Windows (`BCryptGenRandom` is linked by std already)
    // through uuid-free getrandom is avoided; instead mix time + pid + addr
    // with sha2, which is already a dependency.
    use sha2::{Digest, Sha256};
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut h = Sha256::new();
    h.update(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
            .to_le_bytes(),
    );
    h.update(std::process::id().to_le_bytes());
    h.update(n.to_le_bytes());
    h.update((&n as *const u64 as usize).to_le_bytes());
    let d = h.finalize();
    u128::from_be_bytes(d[..16].try_into().unwrap()) & ((1u128 << 80) - 1)
}

static MONO: Mutex<(u128, u128)> = Mutex::new((0, 0));

/// ULID (48-bit ms timestamp + 80-bit random, Crockford base32, 26 chars),
/// strictly monotonic within a process like `event_store.new_event_id`.
pub fn new_event_id() -> String {
    let mut mono = MONO.lock().unwrap_or_else(|e| e.into_inner());
    let now_ms = (now_s() * 1000.0) as u128;
    let (ms, rand) = if now_ms > mono.0 {
        *mono = (now_ms, random_u80());
        *mono
    } else {
        let mut r = mono.1 + 1;
        let mut m = mono.0;
        if r >= (1u128 << 80) {
            m += 1;
            r = random_u80();
        }
        *mono = (m, r);
        *mono
    };
    let n = (ms << 80) | rand;
    let mut s = String::with_capacity(26);
    for i in (0..26).rev() {
        s.push(B32[((n >> (5 * i)) & 31) as usize] as char);
    }
    s
}

/// ISO-8601 UTC with milliseconds (Python `iso_utc`, `...T..:..:....+00:00`).
/// CPython rounds the float to microseconds first (`fromtimestamp`), then
/// `timespec="milliseconds"` truncates the microseconds — reproduce both.
pub fn iso_utc(ts: f64) -> String {
    // Split at the second: multiplying a 10-digit epoch by 1e6 as f64 loses
    // the sub-millisecond digits entirely and rounds the ms the wrong way.
    let mut secs = ts.floor() as i64;
    let mut micros = ((ts - ts.floor()) * 1_000_000.0).round() as i64;
    if micros >= 1_000_000 {
        secs += 1;
        micros -= 1_000_000;
    }
    let ms = (micros / 1000).rem_euclid(1000);
    let (y, mo, d, h, mi, s) = civil_from_unix(secs);
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}.{ms:03}+00:00")
}

/// Days-from-civil inverse (Howard Hinnant), UTC.
fn civil_from_unix(secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = if m <= 2 { y + 1 } else { y };
    (
        y,
        m,
        d,
        (rem / 3600) as u32,
        ((rem % 3600) / 60) as u32,
        (rem % 60) as u32,
    )
}

fn cell_to_json(v: rusqlite::types::Value) -> Value {
    use rusqlite::types::Value as V;
    match v {
        V::Null => Value::Null,
        V::Integer(i) => json!(i),
        V::Real(f) => json!(f),
        V::Text(t) => Value::String(t),
        V::Blob(b) => Value::String(String::from_utf8_lossy(&b).into_owned()),
    }
}

fn row_to_json(row: &rusqlite::Row<'_>, cols: &[String]) -> Value {
    let mut m = serde_json::Map::new();
    for (i, name) in cols.iter().enumerate() {
        let v = row
            .get::<_, rusqlite::types::Value>(i)
            .map(cell_to_json)
            .unwrap_or(Value::Null);
        m.insert(name.clone(), v);
    }
    let mut obj = Value::Object(m);
    // details is a JSON string column in SQLite; the API returns it decoded.
    let decoded = obj
        .get("details")
        .and_then(|d| d.as_str())
        .and_then(|s| serde_json::from_str::<Value>(s).ok());
    obj["details"] = decoded.unwrap_or_else(|| json!({}));
    obj
}

pub struct EventStore {
    conn: Mutex<Connection>,
    site_id: Option<String>,
    post_name: Option<String>,
    producer: String,
}

/// Filters for `query`, mirroring the Python signature.
#[derive(Debug, Clone, Default)]
pub struct Query {
    pub limit: i64,
    pub cam_id: Option<i64>,
    pub level: Option<String>,
    pub since: Option<f64>,
    pub severity: Option<String>,
    pub category: Option<String>,
    pub since_id: Option<String>,
    pub until: Option<f64>,
    pub ascending: bool,
}

impl EventStore {
    pub fn open(path: &str, site: Option<&Value>) -> rusqlite::Result<Self> {
        if let Some(parent) = std::path::Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let conn = Connection::open(path)?;
        let _ = conn.pragma_update(None, "journal_mode", "WAL");
        let _ = conn.pragma_update(None, "synchronous", "NORMAL");
        conn.execute_batch(DDL)?;
        let have: Vec<String> = {
            let mut st = conn.prepare("PRAGMA table_info(events)")?;
            let rows = st.query_map([], |r| r.get::<_, String>(1))?;
            rows.filter_map(|r| r.ok()).collect()
        };
        for (col, typ) in [
            ("event_id", "TEXT"),
            ("ts_utc", "TEXT"),
            ("severity", "TEXT"),
            ("category", "TEXT"),
            ("site_id", "TEXT"),
            ("post_name", "TEXT"),
            ("cam_name", "TEXT"),
            ("lat", "REAL"),
            ("lon", "REAL"),
            ("acked_at", "REAL"),
            ("acked_by", "TEXT"),
            ("ack_note", "TEXT"),
            ("ack_hash", "TEXT"),
            ("schema_version", "INTEGER"),
            ("producer", "TEXT"),
        ] {
            if !have.iter().any(|c| c == col) {
                conn.execute_batch(&format!("ALTER TABLE events ADD COLUMN {col} {typ}"))?;
            }
        }
        conn.execute_batch(
            "CREATE INDEX IF NOT EXISTS ix_events_ts ON events(ts);
             CREATE INDEX IF NOT EXISTS ix_events_unsynced ON events(synced) WHERE synced = 0;
             CREATE INDEX IF NOT EXISTS ix_events_event_id ON events(event_id);",
        )?;
        let name = |k: &str| {
            site.and_then(|s| s.get(k))
                .and_then(|v| v.as_str())
                .map(str::to_string)
        };
        let producer = format!(
            "ibvap@{}",
            std::env::var("COMPUTERNAME").unwrap_or_else(|_| "unknown".into())
        );
        Ok(Self {
            conn: Mutex::new(conn),
            site_id: name("site_id"),
            post_name: name("post_name"),
            producer,
        })
    }

    /// Record one event. Returns its ULID `event_id` (Python `EventStore.log`).
    #[allow(clippy::too_many_arguments)]
    pub fn log(
        &self,
        cam_id: i64,
        severity: &str,
        score: f64,
        persons: i64,
        vehicles: i64,
        details: &Value,
        ev_hash: Option<&str>,
        category: &str,
    ) -> rusqlite::Result<String> {
        let eid = new_event_id();
        let ts = now_s();
        let legacy = match category {
            "intrusion" => "Breach",
            "posture" => "Posture",
            "plate" => "Plate",
            _ => severity,
        };
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "INSERT INTO events (event_id, ts, ts_utc, cam_id, cam_name, lat, lon, site_id, post_name,
                 level, severity, category, score, persons, vehicles, details, ev_hash, schema_version, producer)
             VALUES (?1,?2,?3,?4,NULL,NULL,NULL,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16)",
            params![eid, ts, iso_utc(ts), cam_id, self.site_id, self.post_name, legacy, severity,
                    category, score, persons, vehicles, serde_json::to_string(details).unwrap_or_else(|_| "{}".into()),
                    ev_hash, SCHEMA_VERSION, self.producer],
        )?;
        Ok(eid)
    }

    fn select(&self, sql: &str, args: &[&dyn rusqlite::ToSql]) -> rusqlite::Result<Vec<Value>> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut st = conn.prepare(sql)?;
        let cols: Vec<String> = st.column_names().iter().map(|s| s.to_string()).collect();
        let rows = st.query_map(args, |r| Ok(row_to_json(r, &cols)))?;
        rows.collect()
    }

    pub fn query(&self, q: &Query) -> rusqlite::Result<Vec<Value>> {
        let limit = q.limit.clamp(1, 1000);
        let mut sql = String::from("SELECT * FROM events");
        let mut where_: Vec<String> = Vec::new();
        let mut args: Vec<Box<dyn rusqlite::ToSql>> = Vec::new();
        if let Some(c) = q.cam_id {
            where_.push("cam_id = ?".into());
            args.push(Box::new(c));
        }
        if let Some(v) = q.level.as_ref().filter(|s| !s.is_empty()) {
            where_.push("level = ?".into());
            args.push(Box::new(v.clone()));
        }
        if let Some(v) = q.severity.as_ref().filter(|s| !s.is_empty()) {
            where_.push("severity = ?".into());
            args.push(Box::new(v.clone()));
        }
        if let Some(v) = q.category.as_ref().filter(|s| !s.is_empty()) {
            where_.push("category = ?".into());
            args.push(Box::new(v.clone()));
        }
        if let Some(v) = q.since {
            where_.push("ts >= ?".into());
            args.push(Box::new(v));
        }
        if let Some(v) = q.until {
            where_.push("ts <= ?".into());
            args.push(Box::new(v));
        }
        let mut asc = q.ascending;
        if let Some(v) = q.since_id.as_ref().filter(|s| !s.is_empty()) {
            where_.push("event_id > ?".into());
            args.push(Box::new(v.clone()));
            asc = true;
        }
        if !where_.is_empty() {
            sql.push_str(" WHERE ");
            sql.push_str(&where_.join(" AND "));
        }
        sql.push_str(if asc {
            " ORDER BY event_id ASC LIMIT ?"
        } else {
            " ORDER BY event_id DESC LIMIT ?"
        });
        args.push(Box::new(limit));
        let refs: Vec<&dyn rusqlite::ToSql> = args
            .iter()
            .map(|b| b.as_ref() as &dyn rusqlite::ToSql)
            .collect();
        self.select(&sql, &refs)
    }

    pub fn counts_by_level(
        &self,
        since: Option<f64>,
    ) -> rusqlite::Result<serde_json::Map<String, Value>> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = serde_json::Map::new();
        let mut push = |sql: &str, args: &[&dyn rusqlite::ToSql]| -> rusqlite::Result<()> {
            let mut st = conn.prepare(sql)?;
            let rows = st.query_map(args, |r| {
                Ok((r.get::<_, Option<String>>(0)?, r.get::<_, i64>(1)?))
            })?;
            for r in rows {
                let (k, n) = r?;
                out.insert(k.unwrap_or_else(|| "?".into()), json!(n));
            }
            Ok(())
        };
        if let Some(s) = since {
            push(
                "SELECT level, COUNT(*) FROM events WHERE ts >= ? GROUP BY level",
                &[&s],
            )?;
        } else {
            push("SELECT level, COUNT(*) FROM events GROUP BY level", &[])?;
        }
        Ok(out)
    }

    pub fn counts(&self, since: Option<f64>) -> rusqlite::Result<Value> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = serde_json::Map::new();
        for field in ["severity", "category"] {
            let mut m = serde_json::Map::new();
            let sql = if since.is_some() {
                format!("SELECT {field}, COUNT(*) FROM events WHERE ts >= ? GROUP BY {field}")
            } else {
                format!("SELECT {field}, COUNT(*) FROM events GROUP BY {field}")
            };
            let mut st = conn.prepare(&sql)?;
            let map_row =
                |r: &rusqlite::Row<'_>| Ok((r.get::<_, Option<String>>(0)?, r.get::<_, i64>(1)?));
            let rows: Vec<_> = if let Some(s) = since {
                st.query_map([s], map_row)?.filter_map(|r| r.ok()).collect()
            } else {
                st.query_map([], map_row)?.filter_map(|r| r.ok()).collect()
            };
            for (k, n) in rows {
                m.insert(k.unwrap_or_else(|| "?".into()), json!(n));
            }
            out.insert(field.to_string(), Value::Object(m));
        }
        Ok(Value::Object(out))
    }

    /// Persist an acknowledgement. The first ack stands; returns the updated
    /// row, or None if the event id is unknown (Python `EventStore.ack`).
    pub fn ack(
        &self,
        event_id: &str,
        operator: &str,
        note: &str,
    ) -> rusqlite::Result<Option<Value>> {
        let now = now_s();
        let op: String = operator.chars().take(120).collect();
        let note: String = note.chars().take(500).collect();
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "UPDATE events SET acked_at=?, acked_by=?, ack_note=? WHERE event_id=? AND acked_at IS NULL",
            params![now, op, note, event_id],
        )?;
        let mut st = conn.prepare("SELECT * FROM events WHERE event_id=?")?;
        let cols: Vec<String> = st.column_names().iter().map(|s| s.to_string()).collect();
        st.query_row([event_id], |r| Ok(row_to_json(r, &cols)))
            .optional()
    }

    pub fn set_ack_hash(&self, event_id: &str, ack_hash: &str) -> rusqlite::Result<()> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "UPDATE events SET ack_hash=? WHERE event_id=?",
            params![ack_hash, event_id],
        )?;
        Ok(())
    }

    pub fn unsynced(&self, limit: i64) -> rusqlite::Result<Vec<Value>> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut st = conn.prepare(
            "SELECT * FROM events WHERE COALESCE(synced, 0) = 0 ORDER BY id ASC LIMIT ?",
        )?;
        let cols: Vec<String> = st.column_names().iter().map(|s| s.to_string()).collect();
        let rows = st.query_map([limit.max(1)], |r| Ok(row_to_json(r, &cols)))?;
        rows.collect()
    }

    pub fn mark_synced(&self, event_id: &str) -> rusqlite::Result<()> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "UPDATE events SET synced=1 WHERE event_id=?",
            params![event_id],
        )?;
        Ok(())
    }

    pub fn unsynced_count(&self) -> rusqlite::Result<i64> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.query_row(
            "SELECT COUNT(*) FROM events WHERE COALESCE(synced, 0) = 0",
            [],
            |r| r.get(0),
        )
    }

    pub fn prune(&self, retention_days: f64, max_rows: i64) -> rusqlite::Result<usize> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut deleted = 0usize;
        if retention_days > 0.0 {
            let cutoff = now_s() - retention_days * 86_400.0;
            deleted += conn.execute("DELETE FROM events WHERE ts < ?", params![cutoff])?;
        }
        if max_rows > 0 {
            deleted += conn.execute(
                "DELETE FROM events WHERE id NOT IN (SELECT id FROM events ORDER BY id DESC LIMIT ?)",
                params![max_rows],
            )?;
        }
        Ok(deleted)
    }
}

/// Wire format for SSE / exports (`ibvap/sinks.py` `event_payload`).
pub fn event_payload(row: &Value) -> Value {
    let g = |k: &str| row.get(k).cloned().unwrap_or(Value::Null);
    json!({
        "schema": "ibvap.event/2",
        "event_id": g("event_id"),
        "ts_utc": g("ts_utc"),
        "severity": g("severity"),
        "category": g("category"),
        "score": g("score"),
        "site": {"site_id": g("site_id"), "post_name": g("post_name")},
        "camera": {"cam_id": g("cam_id"), "name": g("cam_name"), "lat": g("lat"), "lon": g("lon")},
        "counts": {"persons": g("persons"), "vehicles": g("vehicles")},
        "evidence": {"sha256": g("ev_hash")},
        "details": row.get("details").cloned().unwrap_or_else(|| json!({})),
        "producer": g("producer"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_db(tag: &str) -> String {
        let dir = std::env::temp_dir().join(format!("ibvap_es_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir.join("events.db").to_string_lossy().into_owned()
    }

    #[test]
    fn ulid_shape_and_monotonic() {
        let a = new_event_id();
        let b = new_event_id();
        assert_eq!(a.len(), 26);
        assert!(a.bytes().all(|c| B32.contains(&c)));
        assert!(b > a, "live ids must be strictly monotonic: {a} then {b}");
    }

    #[test]
    fn iso_utc_matches_python_format() {
        // Python: datetime.fromtimestamp(1788281941.2287726, tz=utc).isoformat(timespec="milliseconds")
        assert_eq!(iso_utc(1788281941.2287726), "2026-09-01T16:59:01.228+00:00");
        // 0.9996 ms rounds to the next second at microsecond precision, then
        // milliseconds truncate: ...01.999 not ...02.000.
        assert_eq!(iso_utc(1.9996), "1970-01-01T00:00:01.999+00:00");
        assert_eq!(iso_utc(0.0), "1970-01-01T00:00:00.000+00:00");
    }

    #[test]
    fn log_query_cursor_ack_and_counts() {
        let path = tmp_db("main");
        let store =
            EventStore::open(&path, Some(&json!({"site_id": "S1", "post_name": "Gate"}))).unwrap();
        let e1 = store
            .log(
                0,
                "High",
                64.0,
                1,
                0,
                &json!({"level": "High"}),
                Some("h1"),
                "risk",
            )
            .unwrap();
        let e2 = store
            .log(
                1,
                "Critical",
                94.0,
                0,
                0,
                &json!({"type": "breach"}),
                Some("h2"),
                "intrusion",
            )
            .unwrap();
        assert!(e2 > e1);
        let all = store
            .query(&Query {
                limit: 100,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(all.len(), 2);
        // Default order is newest-first by ULID.
        assert_eq!(all[0]["event_id"], e2.as_str());
        assert_eq!(all[0]["level"], "Breach"); // legacy level for intrusion
        assert_eq!(all[0]["details"]["type"], "breach");
        assert_eq!(all[0]["site_id"], "S1");
        // Cursor: everything after e1, oldest-first.
        let after = store
            .query(&Query {
                limit: 100,
                since_id: Some(e1.clone()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(after.len(), 1);
        assert_eq!(after[0]["event_id"], e2.as_str());
        // Filters.
        let cam1 = store
            .query(&Query {
                limit: 100,
                cam_id: Some(1),
                severity: Some("Critical".into()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(cam1.len(), 1);
        assert_eq!(store.counts_by_level(None).unwrap()["High"], 1);
        assert_eq!(store.counts_by_level(None).unwrap()["Breach"], 1);
        let counts = store.counts(None).unwrap();
        assert_eq!(counts["severity"]["Critical"], 1);
        assert_eq!(counts["category"]["intrusion"], 1);
        // Ack is write-once and persisted.
        let row = store.ack(&e2, "operator-1", "checked").unwrap().unwrap();
        assert_eq!(row["acked_by"], "operator-1");
        assert!(row["acked_at"].as_f64().unwrap() > 0.0);
        let again = store.ack(&e2, "operator-2", "second").unwrap().unwrap();
        assert_eq!(again["acked_by"], "operator-1");
        assert!(store.ack("NOPE", "x", "").unwrap().is_none());
        store.set_ack_hash(&e2, "ackhash").unwrap();
        let row = store
            .query(&Query {
                limit: 1,
                ..Default::default()
            })
            .unwrap()
            .remove(0);
        assert_eq!(row["ack_hash"], "ackhash");
        let p = event_payload(&row);
        assert_eq!(p["schema"], "ibvap.event/2");
        assert_eq!(p["camera"]["cam_id"], 1);
        assert_eq!(p["evidence"]["sha256"], "h2");
        drop(store);
        let _ = std::fs::remove_dir_all(std::path::Path::new(&path).parent().unwrap());
    }

    #[test]
    fn reopens_existing_python_style_db() {
        // Simulate a v1 database (no v2 columns) written elsewhere; open must
        // migrate it in place and keep the rows.
        let path = tmp_db("migrate");
        std::fs::create_dir_all(std::path::Path::new(&path).parent().unwrap()).unwrap();
        {
            let c = Connection::open(&path).unwrap();
            c.execute_batch("CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,
                cam_id INTEGER NOT NULL, level TEXT NOT NULL, score REAL NOT NULL,
                persons INTEGER NOT NULL DEFAULT 0, vehicles INTEGER NOT NULL DEFAULT 0,
                details TEXT NOT NULL DEFAULT '{}', ev_hash TEXT, synced INTEGER NOT NULL DEFAULT 0);
                INSERT INTO events (ts, cam_id, level, score, details) VALUES (100.0, 0, 'High', 50.0, '{\"a\":1}');").unwrap();
        }
        let store = EventStore::open(&path, None).unwrap();
        let rows = store
            .query(&Query {
                limit: 10,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["details"]["a"], 1);
        assert!(rows[0].get("severity").is_some());
        let _ = std::fs::remove_dir_all(std::path::Path::new(&path).parent().unwrap());
    }

    #[test]
    fn unsynced_mark_and_prune() {
        let path = tmp_db("sync_prune");
        let store = EventStore::open(&path, None).unwrap();
        let e1 = store
            .log(0, "Medium", 35.0, 1, 0, &json!({}), None, "risk")
            .unwrap();
        let e2 = store
            .log(0, "High", 65.0, 2, 0, &json!({}), None, "risk")
            .unwrap();
        let e3 = store
            .log(1, "Critical", 92.0, 1, 1, &json!({}), None, "weapon")
            .unwrap();
        assert_eq!(store.unsynced_count().unwrap(), 3);
        let pending = store.unsynced(10).unwrap();
        assert_eq!(pending.len(), 3);
        store.mark_synced(&e1).unwrap();
        assert_eq!(store.unsynced_count().unwrap(), 2);
        let pending2 = store.unsynced(10).unwrap();
        assert_eq!(pending2[0]["event_id"], e2.as_str());
        assert_eq!(pending2[1]["event_id"], e3.as_str());
        let removed = store.prune(0.0, 2).unwrap();
        assert_eq!(removed, 1);
        assert_eq!(
            store
                .query(&Query {
                    limit: 10,
                    ..Default::default()
                })
                .unwrap()
                .len(),
            2
        );
        drop(store);
        let _ = std::fs::remove_dir_all(std::path::Path::new(&path).parent().unwrap());
    }
}
