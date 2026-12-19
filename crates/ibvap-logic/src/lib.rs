//! Geofence, tripwire, risk scoring, evidence hash chain.
use ibvap_core::{Detection, Fence};
use sha2::{Digest, Sha256};

/// Ray-casting point-in-polygon; points normalised 0..1.
pub fn point_in_polygon(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    if poly.len() < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let (xi, yi) = (poly[i][0], poly[i][1]);
        let (xj, yj) = (poly[j][0], poly[j][1]);
        if (yi > p[1]) != (yj > p[1]) {
            let x = xi + (p[1] - yi) * (xj - xi) / (yj - yi);
            if p[0] < x {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

fn seg_intersect(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    let cross = |o: [f64; 2], p: [f64; 2], q: [f64; 2]| {
        (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])
    };
    let (d1, d2) = (cross(c, d, a), cross(c, d, b));
    let (d3, d4) = (cross(a, b, c), cross(a, b, d));
    ((d1 > 0.0) != (d2 > 0.0)) && ((d3 > 0.0) != (d4 > 0.0))
}

/// Did segment prev->cur cross any tripwire segment of the fence?
pub fn crossed_tripwire(prev: [f64; 2], cur: [f64; 2], fence: &Fence) -> bool {
    fence
        .points
        .windows(2)
        .any(|s| seg_intersect(prev, cur, s[0], s[1]))
}

pub fn target_matches(fence: &Fence, det: &Detection) -> bool {
    fence.targets.iter().any(|t| {
        t == "any"
            || (t == "person" && det.class_id == 0)
            || (t == "vehicle" && matches!(det.class_id, 2 | 3 | 5 | 7))
            || t == &det.label
    })
}

/// Detections (normalised centres) inside enabled polygon fences.
pub fn zone_breaches<'a>(
    fences: &'a [Fence],
    dets: &[Detection],
    frame_w: f32,
    frame_h: f32,
) -> Vec<(&'a Fence, usize)> {
    let mut out = vec![];
    for f in fences.iter().filter(|f| f.enabled && f.kind == "polygon") {
        for (i, d) in dets.iter().enumerate() {
            if !target_matches(f, d) {
                continue;
            }
            let (cx, cy) = d.center();
            let foot = [(cx / frame_w) as f64, (d.bbox[3] / frame_h) as f64];
            let _ = cy;
            if point_in_polygon(foot, &f.points) {
                out.push((f, i));
            }
        }
    }
    out
}

/// Simple risk score 0..1: conf weighted, person > vehicle, breach boost.
pub fn risk_score(det: &Detection, breached: bool) -> f32 {
    let base = match det.class_id {
        0 => 0.6,
        2 | 3 | 5 | 7 => 0.4,
        _ => 0.3,
    };
    (base * det.conf + if breached { 0.35 } else { 0.0 }).clamp(0.0, 1.0)
}

/// Evidence hash chain: entry hash = sha256(prev_hash || payload).
pub fn chain_hash(prev_hex: &str, payload: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(prev_hex.as_bytes());
    h.update(payload);
    format!("{:x}", h.finalize())
}
pub fn verify_chain(entries: &[(String, Vec<u8>)]) -> bool {
    let mut prev = String::new();
    for (hash, payload) in entries {
        if chain_hash(&prev, payload) != *hash {
            return false;
        }
        prev = hash.clone();
    }
    true
}

// ── Python-compatible evidence chain (ibvap/evidence.py, hash_chain.jsonl) ──
//
// Python hashes `json.dumps(record, sort_keys=True)` — default separators
// `", "` / `": "`, floats like `64.0`, non-ASCII escaped. A Rust file that
// hashes serde_json's compact form would fail verification of any chain the
// Python backend wrote, so this module reproduces CPython's formatting and is
// pinned by a test against a real record from `F:\IBVAP\data\hash_chain.jsonl`.

pub const CHAIN_GENESIS: &str = "0000000000000000000000000000000000000000000000000000000000000000";

fn py_escape_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c => {
                let cp = c as u32;
                if cp < 0x20 {
                    out.push_str(&format!("\\u{cp:04x}"));
                } else if cp <= 0x7e {
                    out.push(c);
                } else if cp > 0xFFFF {
                    let v = cp - 0x10000;
                    out.push_str(&format!(
                        "\\u{:04x}\\u{:04x}",
                        0xD800 + (v >> 10),
                        0xDC00 + (v & 0x3FF)
                    ));
                } else {
                    out.push_str(&format!("\\u{cp:04x}"));
                }
            }
        }
    }
    out.push('"');
}

fn py_number(n: &serde_json::Number, out: &mut String) {
    if let Some(i) = n.as_i64() {
        out.push_str(&i.to_string());
    } else if let Some(u) = n.as_u64() {
        out.push_str(&u.to_string());
    } else if let Some(f) = n.as_f64() {
        // Must be the shortest round-trip digits (ryu, as serde_json/Python
        // repr use) — Rust's `Display` can differ in the last digit, which
        // would silently break verification of chains written by Python.
        if !f.is_finite() {
            out.push_str("null");
        } else if f == f.trunc() && f.abs() < 1e16 {
            out.push_str(&format!("{f:.1}"));
        } else {
            let s = n.to_string();
            // CPython exponent form: "1e+16" / "1e-05" (sign always, 2+ digits).
            if let Some((mant, exp)) = s.split_once('e') {
                let (sign, digits) = if let Some(d) = exp.strip_prefix('-') {
                    ("-", d)
                } else {
                    ("+", exp.trim_start_matches('+'))
                };
                let digits = if digits.len() < 2 {
                    format!("0{digits}")
                } else {
                    digits.to_string()
                };
                out.push_str(&format!("{mant}e{sign}{digits}"));
            } else {
                out.push_str(&s);
            }
        }
    }
}

fn py_dump(v: &serde_json::Value, out: &mut String) {
    match v {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        serde_json::Value::Number(n) => py_number(n, out),
        serde_json::Value::String(s) => py_escape_str(s, out),
        serde_json::Value::Array(a) => {
            out.push('[');
            for (i, item) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_dump(item, out);
            }
            out.push(']');
        }
        serde_json::Value::Object(m) => {
            // serde_json's default Map is a BTreeMap => keys already sorted,
            // matching json.dumps(sort_keys=True).
            out.push('{');
            for (i, (k, val)) in m.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_escape_str(k, out);
                out.push_str(": ");
                py_dump(val, out);
            }
            out.push('}');
        }
    }
}

/// Reproduces `json.dumps(value, sort_keys=True)` (CPython default separators).
pub fn py_json_dumps_sorted(value: &serde_json::Value) -> String {
    let mut out = String::new();
    py_dump(value, &mut out);
    out
}

/// sha256 of the Python-style JSON encoding of `value`.
pub fn py_json_sha256(value: &serde_json::Value) -> String {
    let mut h = Sha256::new();
    h.update(py_json_dumps_sorted(value).as_bytes());
    format!("{:x}", h.finalize())
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

static CHAIN_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Append-only SHA-256 hash chain at `path` (JSONL), compatible with
/// `ibvap/evidence.py`'s `EvidenceChain`.
#[derive(Debug, Clone)]
pub struct EvidenceChain {
    pub path: std::path::PathBuf,
}

impl EvidenceChain {
    pub fn new(path: impl Into<std::path::PathBuf>) -> Self {
        Self { path: path.into() }
    }

    fn complete_lines(&self) -> Vec<String> {
        let Ok(bytes) = std::fs::read(&self.path) else {
            return Vec::new();
        };
        let end = bytes
            .iter()
            .rposition(|b| *b == b'\n')
            .map(|i| i + 1)
            .unwrap_or(0);
        String::from_utf8_lossy(&bytes[..end])
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.to_string())
            .collect()
    }

    /// Last complete record's hash, or genesis when the chain is empty/missing.
    pub fn tip(&self) -> String {
        for raw in self.complete_lines().iter().rev() {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(raw) {
                if let Some(h) = v.get("hash").and_then(|h| h.as_str()) {
                    return h.to_string();
                }
            }
        }
        CHAIN_GENESIS.to_string()
    }

    /// Append an event (same record shape as Python) and return its hash.
    pub fn append(&self, event: serde_json::Value) -> std::io::Result<String> {
        let _g = CHAIN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        // Terminate a crash fragment rather than gluing the next record onto it.
        if let Ok(bytes) = std::fs::read(&self.path) {
            if !bytes.is_empty() && !bytes.ends_with(b"\n") {
                use std::io::Write;
                let mut f = std::fs::OpenOptions::new().append(true).open(&self.path)?;
                f.write_all(b"\n")?;
            }
        }
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let mut record = serde_json::Map::new();
        record.insert("timestamp".into(), serde_json::json!(ts));
        record.insert("prev_hash".into(), serde_json::json!(self.tip()));
        record.insert("event".into(), event);
        let value = serde_json::Value::Object(record);
        let hash = py_json_sha256(&value);
        let mut full = value;
        full["hash"] = serde_json::json!(hash);
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        writeln!(f, "{}", serde_json::to_string(&full).unwrap_or_default())?;
        Ok(hash)
    }

    /// Walk the chain from genesis. Returns (ok, first bad 1-based line, -1 if none).
    pub fn verify(&self) -> (bool, i64) {
        let mut prev = CHAIN_GENESIS.to_string();
        for (i, raw) in self.complete_lines().iter().enumerate() {
            let lineno = (i + 1) as i64;
            let Ok(mut v) = serde_json::from_str::<serde_json::Value>(raw) else {
                return (false, lineno);
            };
            let Some(obj) = v.as_object() else {
                return (false, lineno);
            };
            if obj.get("prev_hash").and_then(|x| x.as_str()) != Some(prev.as_str()) {
                return (false, lineno);
            }
            let Some(stored) = obj.get("hash").and_then(|x| x.as_str()).map(str::to_string) else {
                return (false, lineno);
            };
            let Some(map) = v.as_object_mut() else {
                return (false, lineno);
            };
            map.remove("hash");
            if py_json_sha256(&v) != stored {
                return (false, lineno);
            }
            prev = stored;
        }
        (true, -1)
    }

    /// Integrity verdict plus size and tip, like `EvidenceChain.summary()`.
    pub fn summary(&self) -> serde_json::Value {
        let lines = self.complete_lines();
        let (ok, bad) = self.verify();
        let tip = lines
            .last()
            .and_then(|l| serde_json::from_str::<serde_json::Value>(l).ok())
            .and_then(|v| v.get("hash").and_then(|h| h.as_str()).map(str::to_string))
            .unwrap_or_else(|| CHAIN_GENESIS.to_string());
        serde_json::json!({
            "ok": ok, "bad_line": bad, "records": lines.len(), "tip": tip,
            "path": self.path.to_string_lossy(),
        })
    }

    /// Newest-first complete records; unparseable lines are skipped.
    pub fn tail(&self, limit: usize) -> Vec<serde_json::Value> {
        let lines = self.complete_lines();
        let n = limit.max(1).min(lines.len());
        lines[lines.len() - n..]
            .iter()
            .rev()
            .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
            .collect()
    }
}

/// Hex SHA-256 of bytes (snapshot digests, etc.).
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex_encode(&Sha256::digest(bytes))
}

pub mod behaviour;
pub mod calibration;
pub mod clip_reader;
pub mod clips;
pub mod event_store;
pub mod geofence;
pub mod learn;
pub mod risk;
pub mod sinks;
pub mod snapshots;
pub mod watchlist;

pub use behaviour::{BehaviourEngine, BehaviourEvent};
pub use calibration::Calibrator;
pub use clip_reader::{
    decode_clip_frame_at, decode_clip_frames, read_clip_info, ClipInfo, DecodedClipFrame,
};
pub use clips::{list_clips, mux_h264_mp4, ClipRecorder, H264Packet};
pub use event_store::{event_payload, EventStore, Query as EventQuery};
pub use geofence::{Breach, GeoFenceEngine};
pub use learn::Harvester;
pub use risk::{RiskAssessment, RiskEngine};
pub use sinks::{build_sinks, drain_once, AlertSink, SinkRunnerState};
pub use snapshots::{
    AnprResultWriter, ArrivalPhase, FaceResultWriter, FaceVerdict, PersonArrivalTracker,
    SnapshotWriter, VehicleArrivalTracker,
};
pub use watchlist::{normalize_plate, WatchlistMatch, WatchlistStore};

#[cfg(test)]
mod tests {
    use super::*;
    fn fence(kind: &str) -> Fence {
        serde_json::from_value(serde_json::json!({
            "id":"f","cam_id":0,"kind":kind,
            "points":[[0.1,0.5],[0.9,0.5],[0.9,0.95],[0.1,0.95]],
            "targets":["person"],"label":"Gate","enabled":true}))
        .unwrap()
    }
    #[test]
    fn polygon_and_breach() {
        assert!(point_in_polygon([0.5, 0.7], &fence("polygon").points));
        assert!(!point_in_polygon([0.5, 0.2], &fence("polygon").points));
        let det = Detection {
            class_id: 0,
            label: "person".into(),
            conf: 0.9,
            bbox: [600., 400., 680., 650.],
            track_id: Some(1),
        };
        assert_eq!(
            zone_breaches(&[fence("polygon")], &[det], 1280., 720.).len(),
            1
        );
    }
    #[test]
    fn tripwire_crossing() {
        let f = fence("line");
        assert!(crossed_tripwire([0.5, 0.4], [0.5, 0.6], &f));
        assert!(!crossed_tripwire([0.5, 0.4], [0.6, 0.45], &f));
    }
    #[test]
    fn evidence_chain() {
        let h1 = chain_hash("", b"one");
        let h2 = chain_hash(&h1, b"two");
        assert!(verify_chain(&[
            (h1.clone(), b"one".to_vec()),
            (h2, b"two".to_vec())
        ]));
        assert!(!verify_chain(&[(h1, b"tampered".to_vec())]));
    }
    #[test]
    fn risk_bounds() {
        let d = Detection {
            class_id: 0,
            label: "person".into(),
            conf: 1.0,
            bbox: [0.; 4],
            track_id: None,
        };
        assert!(risk_score(&d, true) <= 1.0 && risk_score(&d, true) > risk_score(&d, false));
    }

    #[test]
    fn python_written_chain_record_rehashes_identically() {
        // First line of F:\IBVAP\data\hash_chain.jsonl as written by the Python backend.
        let line = r#"{"timestamp": 1788281941.2287726, "prev_hash": "0000000000000000000000000000000000000000000000000000000000000000", "event": {"cam_id": 0, "level": "High", "score": 64.0, "persons": 1, "vehicles": 0}, "hash": "ba751c2133f16f2f8bd2f490b1beb1d5600c1696277bbf4ffa2e0f592df8206f"}"#;
        let mut v: serde_json::Value = serde_json::from_str(line).unwrap();
        let stored = v["hash"].as_str().unwrap().to_string();
        let obj = v.as_object_mut().unwrap();
        obj.remove("hash");
        assert_eq!(py_json_sha256(&v), stored);
        // Formatting details CPython produces and serde_json does not.
        assert_eq!(
            py_json_dumps_sorted(&serde_json::json!({"b": 1, "a": [1, 2.0, "x"]})),
            r#"{"a": [1, 2.0, "x"], "b": 1}"#
        );
        assert_eq!(
            py_json_dumps_sorted(&serde_json::json!("caf\u{e9}")),
            r#""caf\u00e9""#
        );
        // A float Rust's Display would render with a different last digit.
        let ts = 1797510993.9619405_f64;
        assert_eq!(
            py_json_dumps_sorted(&serde_json::json!(ts)),
            "1797510993.9619405"
        );
    }

    #[test]
    fn evidence_chain_append_verify_and_tamper() {
        let dir = std::env::temp_dir().join(format!("ibvap_chain_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let c = EvidenceChain::new(dir.join("hash_chain.jsonl"));
        assert_eq!(c.summary()["records"], 0);
        assert_eq!(c.summary()["ok"], true);
        let h1 = c
            .append(serde_json::json!({"cam_id": 0, "type": "breach", "score": 94.0}))
            .unwrap();
        let h2 = c
            .append(serde_json::json!({"cam_id": 1, "type": "weapon", "ok": true}))
            .unwrap();
        assert_eq!(c.tip(), h2);
        let s = c.summary();
        assert_eq!(
            (
                s["ok"].as_bool(),
                s["records"].as_u64(),
                s["bad_line"].as_i64()
            ),
            (Some(true), Some(2), Some(-1))
        );
        let tail = c.tail(10);
        assert_eq!(tail.len(), 2);
        assert_eq!(tail[0]["hash"], h2);
        assert_eq!(tail[1]["prev_hash"], CHAIN_GENESIS);
        assert_eq!(tail[1]["hash"], h1);
        // Tamper with the first record's event payload: verification must name line 1.
        let text = std::fs::read_to_string(&c.path).unwrap();
        let tampered = text.replacen("\"cam_id\":0", "\"cam_id\":9", 1);
        assert_ne!(tampered, text);
        std::fs::write(&c.path, tampered).unwrap();
        let (ok, bad) = c.verify();
        assert_eq!((ok, bad), (false, 1));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
