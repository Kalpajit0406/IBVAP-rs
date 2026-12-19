//! Intrusion snapshot writer (`snapshots.py` parity) + ANPR/Face arrival trackers & writers.
use crate::sha256_hex;
use ibvap_core::{Config, FaceHit, PlateReading, VehicleTypeResult};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};

fn utc_stamp_ms(now_s: f64) -> String {
    let secs = now_s.floor() as i64;
    let ms = ((now_s - now_s.floor()) * 1000.0).round().clamp(0.0, 999.0) as u32;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (h, mi, s) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}{m:02}{d:02}_{h:02}{mi:02}{s:02}_{ms:03}")
}

fn slug(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(32)
        .collect()
}

pub const REASONS: &[&str] = &[
    "breach",
    "weapon",
    "posture",
    "loiter",
    "running",
    "group",
    "following",
    "watchlist",
];

type FrameShaEntry = (
    String,
    String,
    Option<String>,
    Option<String>,
    Option<String>,
);
type PendingFaceEntry = (i32, f32, Vec<u8>, Option<Vec<u8>>, f64);

pub struct SnapshotWriter {
    pub enabled: bool,
    pub dir: PathBuf,
    pub annotated: bool,
    pub raw: bool,
    pub jpeg_quality: u8,
    pub cooldown_s: f64,
    pub escalate_posture: bool,
    on: HashMap<String, bool>,
    last: HashMap<(i64, i64, String), f64>,
    last_frame_sha: HashMap<(i64, String), FrameShaEntry>,
    pub written: u64,
}

impl SnapshotWriter {
    pub fn from_config(cfg: Option<&Config>, default_dir: &Path) -> Self {
        let dir = cfg
            .map(|c| {
                PathBuf::from(c.str_path(&["snapshots", "dir"], &default_dir.to_string_lossy()))
            })
            .unwrap_or_else(|| default_dir.to_path_buf());
        let enabled = cfg
            .map(|c| c.bool_path(&["snapshots", "enabled"], true))
            .unwrap_or(true);
        let mut on = HashMap::new();
        for &r in REASONS {
            let key = format!("on_{r}");
            on.insert(
                r.to_string(),
                cfg.map(|c| c.bool_path(&["snapshots", &key], true))
                    .unwrap_or(true),
            );
        }
        if enabled {
            let _ = std::fs::create_dir_all(&dir);
        }
        Self {
            enabled,
            dir,
            annotated: cfg
                .map(|c| c.bool_path(&["snapshots", "annotated"], true))
                .unwrap_or(true),
            raw: cfg
                .map(|c| c.bool_path(&["snapshots", "raw"], true))
                .unwrap_or(true),
            jpeg_quality: cfg
                .map(|c| c.usize_path(&["snapshots", "jpeg_quality"], 90) as u8)
                .unwrap_or(90),
            cooldown_s: cfg
                .map(|c| c.f64_path(&["snapshots", "cooldown_s"], 20.0))
                .unwrap_or(20.0),
            escalate_posture: cfg
                .map(|c| c.bool_path(&["snapshots", "escalate_posture"], false))
                .unwrap_or(false),
            on,
            last: HashMap::new(),
            last_frame_sha: HashMap::new(),
            written: 0,
        }
    }

    pub fn wants(&self, reason: &str) -> bool {
        self.enabled && self.on.get(reason).copied().unwrap_or(true)
    }

    pub fn should_capture(&mut self, cam_id: i64, track_id: i64, reason: &str, now_s: f64) -> bool {
        if !self.wants(reason) {
            return false;
        }
        let key = (cam_id, track_id, reason.to_string());
        if let Some(&prev) = self.last.get(&key) {
            if now_s - prev < self.cooldown_s {
                return false;
            }
        }
        self.last.insert(key, now_s);
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub fn capture_bytes(
        &mut self,
        cam_id: i64,
        reason: &str,
        track_id: i64,
        detail: &str,
        annotated_jpg: Option<&[u8]>,
        raw_jpg: Option<&[u8]>,
        now_s: f64,
    ) -> Option<serde_json::Value> {
        if !self.enabled {
            return None;
        }
        let a_bytes = if self.annotated { annotated_jpg } else { None };
        let r_bytes = if self.raw { raw_jpg } else { None };
        if a_bytes.is_none() && r_bytes.is_none() {
            return None;
        }
        let a_sha = a_bytes.map(sha256_hex);
        let r_sha = r_bytes.map(sha256_hex);
        let key_sha = a_sha.clone().or_else(|| r_sha.clone())?;

        if let Some((prev_sha, file, sha, rfile, rsha)) =
            self.last_frame_sha.get(&(cam_id, reason.to_string()))
        {
            if prev_sha == &key_sha {
                return Some(serde_json::json!({
                    "ts": (now_s * 1000.0).round() / 1000.0,
                    "reason": reason,
                    "cam_id": cam_id,
                    "track_id": track_id,
                    "detail": detail,
                    "file": file,
                    "raw_file": rfile,
                    "sha256": sha,
                    "raw_sha256": rsha,
                    "deduped": true,
                    "ev_hash": null,
                }));
            }
        }

        let cam_dir = self.dir.join(cam_id.to_string());
        std::fs::create_dir_all(&cam_dir).ok()?;
        let det_slug = slug(detail);
        let stem = if det_slug.is_empty() {
            format!("{}_{}_track{}", utc_stamp_ms(now_s), reason, track_id)
        } else {
            format!(
                "{}_{}_track{}_{}",
                utc_stamp_ms(now_s),
                reason,
                track_id,
                det_slug
            )
        };

        let mut file_rel = None;
        let mut raw_rel = None;
        if let Some(bytes) = a_bytes {
            let name = format!("{stem}.jpg");
            std::fs::write(cam_dir.join(&name), bytes).ok()?;
            file_rel = Some(format!("{cam_id}/{name}"));
        }
        if let Some(bytes) = r_bytes {
            let name = format!("{stem}_raw.jpg");
            std::fs::write(cam_dir.join(&name), bytes).ok()?;
            raw_rel = Some(format!("{cam_id}/{name}"));
        }
        if let Some(f) = &file_rel {
            self.last_frame_sha.insert(
                (cam_id, reason.to_string()),
                (
                    key_sha,
                    f.clone(),
                    a_sha.clone(),
                    raw_rel.clone(),
                    r_sha.clone(),
                ),
            );
        }
        Some(serde_json::json!({
            "ts": (now_s * 1000.0).round() / 1000.0,
            "reason": reason,
            "cam_id": cam_id,
            "track_id": track_id,
            "detail": detail,
            "file": file_rel,
            "raw_file": raw_rel,
            "sha256": a_sha,
            "raw_sha256": r_sha,
            "deduped": false,
            "ev_hash": null,
        }))
    }

    pub fn record(&mut self, rec: &serde_json::Value) {
        let Some(cam_id) = rec.get("cam_id").and_then(|v| v.as_i64()) else {
            return;
        };
        let idx = self.dir.join(cam_id.to_string()).join("index.jsonl");
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(idx)
        {
            if writeln!(f, "{rec}").is_ok() {
                self.written += 1;
            }
        }
    }

    pub fn prune(&mut self, cam_id: i64, live_tracks: &HashSet<i64>, now_s: f64) {
        let cd = self.cooldown_s;
        self.last.retain(|&(c, t, _), ts| {
            c != cam_id || t < 0 || live_tracks.contains(&t) || (now_s - *ts <= cd)
        });
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArrivalPhase {
    Arrival,
    Followup,
    Done,
}

#[derive(Debug, Clone)]
struct VehicleTrackState {
    first_ts: f64,
    followups: usize,
    done: bool,
}

pub struct VehicleArrivalTracker {
    pub follow_up_max: usize,
    pub follow_up_s: f64,
    state: HashMap<(i64, i64), VehicleTrackState>,
}

impl VehicleArrivalTracker {
    pub fn new(follow_up_max: usize, follow_up_s: f64) -> Self {
        Self {
            follow_up_max,
            follow_up_s,
            state: HashMap::new(),
        }
    }

    pub fn classify(&mut self, cam_id: i64, tid: i64, now_s: f64, confident: bool) -> ArrivalPhase {
        let key = (cam_id, tid);
        let Some(st) = self.state.get_mut(&key) else {
            self.state.insert(
                key,
                VehicleTrackState {
                    first_ts: now_s,
                    followups: 0,
                    done: false,
                },
            );
            return ArrivalPhase::Arrival;
        };
        if st.done {
            return ArrivalPhase::Done;
        }
        if confident
            || st.followups >= self.follow_up_max
            || (now_s - st.first_ts) > self.follow_up_s
        {
            st.done = true;
            return ArrivalPhase::Done;
        }
        st.followups += 1;
        ArrivalPhase::Followup
    }

    pub fn prune(&mut self, cam_id: i64, live_tracks: &HashSet<i64>) {
        self.state
            .retain(|&(c, t), _| c != cam_id || live_tracks.contains(&t));
    }
}

pub struct AnprResultWriter {
    pub enabled: bool,
    pub dir: PathBuf,
    pub timeout_s: f64,
    pub log_to_evidence: bool,
    pending: HashMap<(i64, i64), serde_json::Value>,
    pub written: u64,
}

impl AnprResultWriter {
    pub fn from_config(cfg: Option<&Config>, default_dir: &Path) -> Self {
        let dir = cfg
            .map(|c| {
                PathBuf::from(c.str_path(&["anpr_results", "dir"], &default_dir.to_string_lossy()))
            })
            .unwrap_or_else(|| default_dir.to_path_buf());
        let enabled = cfg
            .map(|c| c.bool_path(&["anpr_results", "enabled"], true))
            .unwrap_or(true);
        if enabled {
            let _ = std::fs::create_dir_all(&dir);
        }
        Self {
            enabled,
            dir,
            timeout_s: cfg
                .map(|c| c.f64_path(&["anpr_results", "finalize_timeout_s"], 6.0))
                .unwrap_or(6.0),
            log_to_evidence: cfg
                .map(|c| c.bool_path(&["anpr_results", "log_to_evidence"], true))
                .unwrap_or(true),
            pending: HashMap::new(),
            written: 0,
        }
    }

    pub fn capture_arrival(&mut self, cam_id: i64, tid: i64, jpg: &[u8], detail: &str, now_s: f64) {
        if !self.enabled {
            return;
        }
        let cam_dir = self.dir.join(cam_id.to_string());
        if std::fs::create_dir_all(&cam_dir).is_err() {
            return;
        }
        let dslug = slug(detail);
        let stem = if dslug.is_empty() {
            format!("{}_arrival_track{}", utc_stamp_ms(now_s), tid)
        } else {
            format!("{}_arrival_track{}_{}", utc_stamp_ms(now_s), tid, dslug)
        };
        let name = format!("{stem}.jpg");
        if std::fs::write(cam_dir.join(&name), jpg).is_err() {
            return;
        }
        let sha = sha256_hex(jpg);
        self.pending.insert(
            (cam_id, tid),
            serde_json::json!({
                "ts": (now_s * 1000.0).round() / 1000.0,
                "cam_id": cam_id,
                "track_id": tid,
                "plate": null,
                "plate_conf": 0.0,
                "plate_valid": false,
                "vehicle_type": null,
                "vehicle_type_conf": 0.0,
                "vehicle_type_fallback": true,
                "file": format!("{cam_id}/{name}"),
                "sha256": sha,
                "ev_hash": null,
            }),
        );
    }

    pub fn attach_vehicle_type(&mut self, cam_id: i64, tid: i64, vt: &VehicleTypeResult) {
        if let Some(rec) = self.pending.get_mut(&(cam_id, tid)) {
            rec["vehicle_type"] = serde_json::json!(vt.label);
            rec["vehicle_type_conf"] = serde_json::json!((vt.conf * 1000.0).round() / 1000.0);
            rec["vehicle_type_fallback"] = serde_json::json!(vt.fallback);
        }
    }

    pub fn finalize(
        &mut self,
        cam_id: i64,
        tid: i64,
        pr: Option<&PlateReading>,
    ) -> Option<serde_json::Value> {
        let mut rec = self.pending.remove(&(cam_id, tid))?;
        if let Some(p) = pr {
            rec["plate"] = serde_json::json!(p.text);
            rec["plate_conf"] = serde_json::json!((p.conf * 1000.0).round() / 1000.0);
            rec["plate_valid"] = serde_json::json!(p.valid);
        }
        Some(rec)
    }

    pub fn sweep_timeouts(&mut self, now_s: f64) -> Vec<serde_json::Value> {
        let keys: Vec<(i64, i64)> = self
            .pending
            .iter()
            .filter(|(_, r)| now_s - r["ts"].as_f64().unwrap_or(now_s) > self.timeout_s)
            .map(|(&k, _)| k)
            .collect();
        keys.into_iter()
            .filter_map(|k| self.pending.remove(&k))
            .collect()
    }

    pub fn record(&mut self, rec: &serde_json::Value) {
        let Some(cam_id) = rec.get("cam_id").and_then(|v| v.as_i64()) else {
            return;
        };
        let idx = self.dir.join(cam_id.to_string()).join("index.jsonl");
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(idx)
        {
            if writeln!(f, "{rec}").is_ok() {
                self.written += 1;
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct FaceVerdict {
    pub cam_id: i64,
    pub track_id: i64,
    pub ts: f64,
    pub matched_id: Option<String>,
    pub matched_name: Option<String>,
    pub similarity: f32,
    pub votes: usize,
    pub of: usize,
    pub on_watchlist: bool,
}

#[derive(Debug, Clone)]
struct FaceTrackState {
    first_ts: f64,
    attempts: usize,
    hits: Vec<FaceHit>,
    last_watchlist_hit: Option<FaceHit>,
    last_watchlist_ts: f64,
    last_seen: f64,
    done: bool,
}

pub struct PersonArrivalTracker {
    pub burst_n: usize,
    pub max_attempts: usize,
    pub window_s: f64,
    pub vote_min: usize,
    pub hit_ttl_s: f64,
    pub prune_grace_s: f64,
    pub sweep_grace_s: f64,
    state: HashMap<(i64, i64), FaceTrackState>,
}

impl PersonArrivalTracker {
    pub fn from_config(cfg: Option<&Config>) -> Self {
        let u = |k: &str, d: usize| cfg.map(|c| c.usize_path(&["face", k], d)).unwrap_or(d);
        let f = |k: &str, d: f64| cfg.map(|c| c.f64_path(&["face", k], d)).unwrap_or(d);
        let burst_n = u("burst_n", 5).max(1);
        let max_attempts = u("max_attempts", 15).max(burst_n);
        let vote_min = u("vote_min", 3).clamp(1, burst_n);
        Self {
            burst_n,
            max_attempts,
            window_s: f("attempt_window_s", 8.0),
            vote_min,
            hit_ttl_s: f("hit_ttl_s", 4.0),
            prune_grace_s: f("prune_grace_s", 2.0),
            sweep_grace_s: f("sweep_grace_s", 1.0),
            state: HashMap::new(),
        }
    }

    pub fn wants_capture(&mut self, cam_id: i64, tid: i64, now_s: f64) -> bool {
        let key = (cam_id, tid);
        let Some(st) = self.state.get_mut(&key) else {
            self.state.insert(
                key,
                FaceTrackState {
                    first_ts: now_s,
                    attempts: 0,
                    hits: Vec::new(),
                    last_watchlist_hit: None,
                    last_watchlist_ts: 0.0,
                    last_seen: now_s,
                    done: false,
                },
            );
            return true;
        };
        st.last_seen = now_s;
        if st.done {
            return false;
        }
        st.hits.len() < self.burst_n
            && st.attempts < self.max_attempts
            && (now_s - st.first_ts) <= self.window_s
    }

    pub fn record(
        &mut self,
        cam_id: i64,
        tid: i64,
        now_s: f64,
        hit: Option<&FaceHit>,
    ) -> Option<FaceVerdict> {
        let key = (cam_id, tid);
        let st = self.state.entry(key).or_insert_with(|| FaceTrackState {
            first_ts: now_s,
            attempts: 0,
            hits: Vec::new(),
            last_watchlist_hit: None,
            last_watchlist_ts: 0.0,
            last_seen: now_s,
            done: false,
        });
        // A burst finalizes exactly once. Callers are expected to gate on
        // `wants_capture` (as the Python reference does), but a straggler
        // record after `done` must not re-finalize the same burst and write a
        // duplicate face_results row.
        if st.done {
            return None;
        }
        st.attempts += 1;
        st.last_seen = now_s;
        if let Some(h) = hit {
            if h.trusted {
                st.hits.push(h.clone());
                if h.on_watchlist {
                    st.last_watchlist_hit = Some(h.clone());
                    st.last_watchlist_ts = now_s;
                }
            }
        }
        let finished = st.hits.len() >= self.burst_n
            || st.attempts >= self.max_attempts
            || (now_s - st.first_ts) > self.window_s;
        if !finished {
            return None;
        }
        st.done = true;
        Some(Self::decide(cam_id, tid, st, now_s, self.vote_min))
    }

    fn decide(
        cam_id: i64,
        tid: i64,
        st: &FaceTrackState,
        now_s: f64,
        vote_min: usize,
    ) -> FaceVerdict {
        let of = st.hits.len();
        if of == 0 {
            return FaceVerdict {
                cam_id,
                track_id: tid,
                ts: now_s,
                matched_id: None,
                matched_name: None,
                similarity: 0.0,
                votes: 0,
                of: 0,
                on_watchlist: false,
            };
        }
        let mut tally: HashMap<Option<String>, Vec<&FaceHit>> = HashMap::new();
        for h in &st.hits {
            let gid = if h.on_watchlist {
                h.matched_id.clone()
            } else {
                None
            };
            tally.entry(gid).or_default().push(h);
        }
        let (best_id, best_hits) = tally.into_iter().max_by_key(|(_, v)| v.len()).unwrap();
        let votes = best_hits.len();
        if let Some(bid) = best_id {
            if votes >= vote_min {
                let name = best_hits[0].matched_name.clone();
                let sim = best_hits
                    .iter()
                    .map(|h| h.similarity)
                    .fold(0.0f32, f32::max);
                return FaceVerdict {
                    cam_id,
                    track_id: tid,
                    ts: now_s,
                    matched_id: Some(bid),
                    matched_name: name,
                    similarity: (sim * 1000.0).round() / 1000.0,
                    votes,
                    of,
                    on_watchlist: true,
                };
            }
        }
        FaceVerdict {
            cam_id,
            track_id: tid,
            ts: now_s,
            matched_id: None,
            matched_name: None,
            similarity: 0.0,
            votes,
            of,
            on_watchlist: false,
        }
    }

    pub fn sweep_expired(&mut self, now_s: f64) -> Vec<FaceVerdict> {
        let deadline = self.window_s + self.sweep_grace_s;
        let vote_min = self.vote_min;
        let mut out = Vec::new();
        for (&(cam_id, tid), st) in &mut self.state {
            if !st.done && (now_s - st.first_ts) > deadline {
                st.done = true;
                out.push(Self::decide(cam_id, tid, st, now_s, vote_min));
            }
        }
        out
    }

    pub fn fresh_hit(&self, cam_id: i64, tid: i64, now_s: f64) -> Option<FaceHit> {
        let st = self.state.get(&(cam_id, tid))?;
        let hit = st.last_watchlist_hit.as_ref()?;
        if now_s - st.last_watchlist_ts <= self.hit_ttl_s {
            Some(hit.clone())
        } else {
            None
        }
    }

    pub fn prune(&mut self, cam_id: i64, live_tracks: &HashSet<i64>, now_s: f64) {
        let grace = self.prune_grace_s;
        self.state.retain(|&(c, tid), st| {
            if c != cam_id {
                return true;
            }
            if live_tracks.contains(&tid) {
                // Keep the track alive while it is still being detected. The
                // Python reference does the same; without it a track whose
                // burst already finished was dropped `prune_grace_s` after its
                // last capture even though the person never left, so the same
                // track id re-opened a fresh burst and wrote duplicate rows.
                st.last_seen = now_s;
                return true;
            }
            // An unfinished burst is kept until `sweep_expired` finalizes it
            // (attempt window + sweep grace). Dropping it here after the much
            // shorter `prune_grace_s` lost the whole burst — and its pending
            // best crop — whenever a person left the frame mid-burst.
            !st.done || (now_s - st.last_seen <= grace)
        });
    }
}

#[cfg(test)]
mod face_arrival_tests {
    use super::*;

    fn hit(tid: i64, watch: bool) -> FaceHit {
        FaceHit {
            person_track: tid,
            bbox: [0.0, 0.0, 10.0, 10.0],
            det_score: 0.9,
            matched_id: watch.then(|| "alice".to_string()),
            matched_name: watch.then(|| "Alice".to_string()),
            similarity: if watch { 0.71 } else { 0.0 },
            on_watchlist: watch,
            trusted: true,
            source: "face".to_string(),
            quality: 0.8,
        }
    }

    fn tracker(burst_n: usize, vote_min: usize, max_attempts: usize) -> PersonArrivalTracker {
        let mut t = PersonArrivalTracker::from_config(None);
        t.burst_n = burst_n;
        t.vote_min = vote_min;
        t.max_attempts = max_attempts;
        t.window_s = 8.0;
        t.sweep_grace_s = 1.0;
        t.prune_grace_s = 2.0;
        t
    }

    /// Regression: after a burst finalizes, `wants_capture` is false and a
    /// straggler `record` must not re-finalize it. The engine called `record`
    /// for every inferred pass on every track, so one track produced dozens of
    /// duplicate face_results rows (59 votes for a 5-reading burst).
    #[test]
    fn done_burst_is_gated_and_record_never_finalizes_twice() {
        let mut t = tracker(2, 2, 5);
        assert!(t.wants_capture(4, 1, 100.0));
        assert!(t.record(4, 1, 100.1, Some(&hit(1, true))).is_none());
        assert!(t.wants_capture(4, 1, 100.2));
        let v = t
            .record(4, 1, 100.3, Some(&hit(1, true)))
            .expect("second face-bearing reading finalizes the burst");
        assert!(v.on_watchlist);
        assert_eq!(v.matched_id.as_deref(), Some("alice"));
        assert_eq!((v.votes, v.of), (2, 2));
        // Burst is done: no more captures, no second verdict.
        assert!(!t.wants_capture(4, 1, 100.4));
        assert!(!t.wants_capture(4, 1, 130.0));
        assert!(t.record(4, 1, 100.5, Some(&hit(1, true))).is_none());
        assert!(t.sweep_expired(200.0).is_empty());
        // A stray record after done must not bump the attempt counter either.
        assert_eq!(t.state.get(&(4, 1)).unwrap().attempts, 2);
    }

    /// Regression: a burst that lapses (window expiry, motion gate closed,
    /// person left frame) is finalized exactly once by `sweep_expired`.
    #[test]
    fn sweep_expired_finalizes_a_lapsed_burst_once() {
        let mut t = tracker(5, 3, 15);
        assert!(t.wants_capture(2, 7, 0.0));
        assert!(t.record(2, 7, 0.2, Some(&hit(7, false))).is_none());
        assert!(t.record(2, 7, 0.4, Some(&hit(7, false))).is_none());
        // Still inside the window + grace: nothing to sweep yet.
        assert!(t.sweep_expired(8.5).is_empty());
        let vs = t.sweep_expired(9.5);
        assert_eq!(vs.len(), 1);
        assert_eq!((vs[0].cam_id, vs[0].track_id), (2, 7));
        assert_eq!((vs[0].votes, vs[0].of), (2, 2));
        assert!(!vs[0].on_watchlist);
        // Once swept it is done: no repeat verdict, no capture, no record.
        assert!(t.sweep_expired(20.0).is_empty());
        assert!(!t.wants_capture(2, 7, 20.0));
        assert!(t.record(2, 7, 20.1, Some(&hit(7, false))).is_none());
    }

    /// Regression: `prune` used to drop a missing track after 2 s even when
    /// its burst was unfinished, so the burst never reached `sweep_expired`
    /// and its pictures were lost. It must also keep a *live* track's state
    /// (refreshing last_seen) so a finished burst is not re-opened for the
    /// same track id while the person is still on screen.
    #[test]
    fn prune_keeps_unfinished_bursts_and_live_done_tracks() {
        let mut t = tracker(5, 3, 15);
        assert!(t.wants_capture(0, 9, 0.0));
        assert!(t.record(0, 9, 0.2, Some(&hit(9, false))).is_none());
        // Person gone at t=1; far past prune_grace_s (2 s) but the window
        // (8 s + 1 s grace) has not elapsed: state must survive for the sweep.
        t.prune(0, &HashSet::new(), 5.0);
        assert!(t.state.contains_key(&(0, 9)));
        let vs = t.sweep_expired(9.5);
        assert_eq!(vs.len(), 1);
        assert_eq!(vs[0].of, 1);
        // Done and absent past grace: dropped on the next prune.
        t.prune(0, &HashSet::new(), 10.0);
        assert!(!t.state.contains_key(&(0, 9)), "absent past grace: dropped");

        // A track that stays live is never dropped and its finished burst is
        // never re-opened under the same track id.
        assert!(t.wants_capture(0, 11, 20.0));
        assert!(t.record(0, 11, 20.2, Some(&hit(11, false))).is_none());
        t.prune(0, &HashSet::from([11]), 22.0);
        assert_eq!(t.sweep_expired(29.0).len(), 0, "window refreshed while live");
        let vs = t.sweep_expired(32.0);
        assert_eq!(vs.len(), 1);
        assert_eq!(vs[0].track_id, 11);
        t.prune(0, &HashSet::from([11]), 40.0);
        t.prune(0, &HashSet::from([11]), 60.0);
        assert!(t.state.contains_key(&(0, 11)));
        assert!(!t.wants_capture(0, 11, 60.0), "finished burst stays finished");
        // Once the person leaves it is dropped after prune_grace_s.
        t.prune(0, &HashSet::new(), 61.0);
        assert!(t.state.contains_key(&(0, 11)), "within grace after leaving");
        t.prune(0, &HashSet::new(), 63.0);
        assert!(!t.state.contains_key(&(0, 11)), "gone past grace: dropped");

        // Other cameras are untouched by a prune for cam 0.
        assert!(t.wants_capture(1, 9, 0.0));
        t.prune(0, &HashSet::new(), 100.0);
        assert!(t.state.contains_key(&(1, 9)));
    }
}

pub struct FaceResultWriter {
    pub enabled: bool,
    pub dir: PathBuf,
    pub log_to_evidence: bool,
    pending_best: HashMap<(i64, i64), PendingFaceEntry>,
    pub written: u64,
}

impl FaceResultWriter {
    pub fn from_config(cfg: Option<&Config>, default_dir: &Path) -> Self {
        let dir = cfg
            .map(|c| {
                PathBuf::from(c.str_path(&["face_results", "dir"], &default_dir.to_string_lossy()))
            })
            .unwrap_or_else(|| default_dir.to_path_buf());
        let enabled = cfg
            .map(|c| c.bool_path(&["face_results", "enabled"], true))
            .unwrap_or(true);
        if enabled {
            let _ = std::fs::create_dir_all(&dir);
        }
        Self {
            enabled,
            dir,
            log_to_evidence: cfg
                .map(|c| c.bool_path(&["face_results", "log_to_evidence"], true))
                .unwrap_or(true),
            pending_best: HashMap::new(),
            written: 0,
        }
    }

    pub fn offer_candidate(
        &mut self,
        cam_id: i64,
        tid: i64,
        hit: &FaceHit,
        face_jpg: Vec<u8>,
        person_jpg: Option<Vec<u8>>,
        now_s: f64,
    ) {
        if !self.enabled {
            return;
        }
        let rank = if hit.source == "face" { 1 } else { 0 };
        let key = (cam_id, tid);
        let replace = match self.pending_best.get(&key) {
            None => true,
            Some((r, q, _, _, _)) => (rank, hit.quality) > (*r, *q),
        };
        if replace {
            self.pending_best
                .insert(key, (rank, hit.quality, face_jpg, person_jpg, now_s));
        }
    }

    pub fn flush_verdict(&mut self, v: &FaceVerdict) -> Option<serde_json::Value> {
        if !self.enabled {
            return None;
        }
        let (_, _, face_jpg, person_jpg, ts) = self.pending_best.remove(&(v.cam_id, v.track_id))?;
        let cam_dir = self.dir.join(v.cam_id.to_string());
        std::fs::create_dir_all(&cam_dir).ok()?;
        let stem = format!("{}_face_track{}", utc_stamp_ms(ts), v.track_id);
        let mut files = Vec::new();
        let mut shas = Vec::new();
        let f_name = format!("{stem}.jpg");
        std::fs::write(cam_dir.join(&f_name), &face_jpg).ok()?;
        files.push(format!("{}/{f_name}", v.cam_id));
        shas.push(sha256_hex(&face_jpg));
        if let Some(p_jpg) = person_jpg {
            let p_name = format!("{stem}_person.jpg");
            if std::fs::write(cam_dir.join(&p_name), &p_jpg).is_ok() {
                files.push(format!("{}/{p_name}", v.cam_id));
                shas.push(sha256_hex(&p_jpg));
            }
        }
        Some(serde_json::json!({
            "ts": (ts * 1000.0).round() / 1000.0,
            "cam_id": v.cam_id,
            "track_id": v.track_id,
            "matched_id": v.matched_id,
            "matched_name": v.matched_name,
            "similarity": v.similarity,
            "votes": v.votes,
            "of": v.of,
            "on_watchlist": v.on_watchlist,
            "files": files,
            "sha256s": shas,
            "ev_hash": null,
        }))
    }

    pub fn record(&mut self, rec: &serde_json::Value) {
        let Some(cam_id) = rec.get("cam_id").and_then(|v| v.as_i64()) else {
            return;
        };
        let idx = self.dir.join(cam_id.to_string()).join("index.jsonl");
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(idx)
        {
            if writeln!(f, "{rec}").is_ok() {
                self.written += 1;
            }
        }
    }
}
