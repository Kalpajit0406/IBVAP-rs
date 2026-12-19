//! Full stateful virtual-fence & tripwire engine (`geofence.py` parity).
//! Supports polygon zone entry (debounced by `min_track_passes` and `exit_passes`),
//! directional multi-segment tripwire crossings (`a2b`/`b2a`/`both` + `inbound`/`outbound`),
//! loitering dwell alerts (`loiter_after_s`), close-following tailgating (`follow_window_s`),
//! and local-time arming windows (`armed_from`/`armed_to`).
use crate::{crossed_tripwire, point_in_polygon, target_matches};
use ibvap_core::{Config, Detection, Fence};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, serde::Serialize)]
pub struct Breach {
    pub cam_id: i64,
    pub fence_id: String,
    pub fence_label: String,
    pub severity: String,
    pub track_id: i64,
    pub class_name: String,
    pub is_person: bool,
    pub is_vehicle: bool,
    pub ground_point: [f64; 2],
    pub direction: Option<String>,
    /// "breach" | "loiter" | "close_following"
    pub event: String,
    pub elapsed_s: f64,
    pub leader_track: i64,
}

fn ccw(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn side_of_line(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> i8 {
    let cross = ccw(a, b, p);
    if cross > 1e-9 {
        1
    } else if cross < -1e-9 {
        -1
    } else {
        0
    }
}

pub fn crossing_dir(
    prev: [f64; 2],
    curr: [f64; 2],
    a: [f64; 2],
    b: [f64; 2],
) -> Option<&'static str> {
    let s0 = side_of_line(a, b, prev);
    let s1 = side_of_line(a, b, curr);
    if s0 == 0 || s1 == 0 || s0 == s1 {
        return None;
    }
    Some(if s0 > 0 { "a2b" } else { "b2a" })
}

pub fn ground_point(bbox: [f32; 4], w: f32, h: f32) -> [f64; 2] {
    let cx = ((bbox[0] + bbox[2]) * 0.5 / w.max(1.0)).clamp(0.0, 1.0) as f64;
    let gy = (bbox[3] / h.max(1.0)).clamp(0.0, 1.0) as f64;
    [cx, gy]
}

fn label_direction(fence: &Fence, dirn: &str) -> String {
    if fence.inbound.is_empty() {
        dirn.to_string()
    } else if dirn == fence.inbound {
        "inbound".to_string()
    } else {
        "outbound".to_string()
    }
}

/// Check if fence is armed at local time (`now_s` epoch seconds).
pub fn fence_armed_at(fence: &Fence, now_s: f64) -> bool {
    if fence.armed_from.is_empty()
        || fence.armed_to.is_empty()
        || fence.armed_from == fence.armed_to
    {
        return true;
    }
    let parse_hhmm = |s: &str| -> Option<i32> {
        let (hh, mm) = s.split_once(':')?;
        let h: i32 = hh.parse().ok()?;
        let m: i32 = mm.parse().ok()?;
        Some(h * 60 + m)
    };
    let (Some(start), Some(end)) = (parse_hhmm(&fence.armed_from), parse_hhmm(&fence.armed_to))
    else {
        return true;
    };
    let now_m = local_minutes_of_day(now_s);
    window_contains(start, end, now_m)
}

/// Is minute-of-day `now_m` inside `[start, end)`? A window whose end is not
/// after its start wraps past midnight (e.g. 22:00–06:00).
fn window_contains(start: i32, end: i32, now_m: i32) -> bool {
    if start <= end {
        now_m >= start && now_m < end
    } else {
        now_m >= start || now_m < end
    }
}

/// C runtime `struct tm` (9 `int` fields on both Windows UCRT and glibc).
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct CTm {
    tm_sec: i32,
    tm_min: i32,
    tm_hour: i32,
    tm_mday: i32,
    tm_mon: i32,
    tm_year: i32,
    tm_wday: i32,
    tm_yday: i32,
    tm_isdst: i32,
}

/// Broken-down **local** time for `epoch_s`, honouring the machine's timezone
/// and daylight-saving rules. The previous implementation reduced the epoch
/// modulo 86 400 s, i.e. it evaluated arming windows in UTC — a fence armed for
/// 09:00–18:00 local time (IST, UTC+5:30) actually went live at 14:30 and
/// stayed live until 23:30 local. Python parity uses `time.localtime`.
fn local_tm(epoch_s: f64) -> Option<CTm> {
    let t = epoch_s.floor() as i64;
    let mut tm = CTm::default();
    #[cfg(windows)]
    {
        extern "C" {
            fn _localtime64_s(tm: *mut CTm, time: *const i64) -> i32;
        }
        // SAFETY: `tm` is a valid, writable `struct tm`-layout buffer and `t`
        // points to the epoch-seconds value. `_localtime64_s` returns 0 on
        // success and fills no pointers into caller memory.
        let rc = unsafe { _localtime64_s(&mut tm, &t) };
        if rc == 0 {
            Some(tm)
        } else {
            None
        }
    }
    #[cfg(not(windows))]
    {
        extern "C" {
            fn localtime_r(time: *const i64, tm: *mut CTm) -> *mut CTm;
        }
        // SAFETY: same contract as above (`localtime_r` is the thread-safe
        // POSIX variant and returns `tm` on success).
        let rc = unsafe { localtime_r(&t, &mut tm) };
        if rc.is_null() {
            None
        } else {
            Some(tm)
        }
    }
}

fn local_minutes_of_day(epoch_s: f64) -> i32 {
    match local_tm(epoch_s) {
        Some(tm) => tm.tm_hour * 60 + tm.tm_min,
        None => {
            let secs = epoch_s.floor() as i64;
            ((secs.rem_euclid(86_400)) / 60) as i32
        }
    }
}

/// Local calendar day (`YYYY-MM-DD`) used to roll the per-direction crossing
/// tallies at local midnight, like Python's `time.strftime("%Y-%m-%d")`.
fn local_day(epoch_s: f64) -> String {
    match local_tm(epoch_s) {
        Some(tm) => format!("{:04}-{:02}-{:02}", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday),
        None => {
            let days = (epoch_s.floor() as i64).div_euclid(86_400);
            format!("epoch-day-{days}")
        }
    }
}

#[derive(Debug, Default)]
struct ZonePresence {
    inside: bool,
    entered_at: f64,
    outside_streak: u32,
    loiter_fired: bool,
}

pub struct GeoFenceEngine {
    pub enabled: bool,
    pub reentry_cooldown_passes: u64,
    pub exit_passes: u32,
    pub min_track_passes: u32,
    pub min_box_height_frac: f32,
    pub follow_severity: String,

    pass: u64,
    track_seen: HashMap<(i64, i64), u32>,
    prev_gp: HashMap<(i64, i64), [f64; 2]>,
    zone_state: HashMap<(i64, String, i64), ZonePresence>,
    line_cooldown: HashMap<(i64, String, i64), u64>,
    last_crossing: HashMap<(i64, String, String, bool), (f64, i64)>,
    /// Per-direction crossing tallies for the current local day, keyed by
    /// `(cam_id, fence_id, direction label)` where the label is `inbound` /
    /// `outbound` when the fence declares `inbound`, else `a2b` / `b2a`.
    crossings_by_dir: HashMap<(i64, String, String), u64>,
    counts_day: String,
    pub total_crossings: u64,
    pub active_dwelling: usize,
}

impl Default for GeoFenceEngine {
    fn default() -> Self {
        Self::from_config(None)
    }
}

impl GeoFenceEngine {
    pub fn from_config(cfg: Option<&Config>) -> Self {
        Self {
            enabled: cfg
                .map(|c| c.bool_path(&["geofence", "enabled"], true))
                .unwrap_or(true),
            reentry_cooldown_passes: cfg
                .map(|c| c.usize_path(&["geofence", "reentry_cooldown_passes"], 8) as u64)
                .unwrap_or(8)
                .max(1),
            exit_passes: cfg
                .map(|c| c.usize_path(&["geofence", "exit_passes"], 2) as u32)
                .unwrap_or(2)
                .max(1),
            min_track_passes: cfg
                .map(|c| c.usize_path(&["geofence", "min_track_passes"], 3) as u32)
                .unwrap_or(3)
                .max(1),
            min_box_height_frac: cfg
                .map(|c| c.f64_path(&["geofence", "min_box_height_frac"], 0.0) as f32)
                .unwrap_or(0.0),
            follow_severity: cfg
                .map(|c| c.str_path(&["behaviour", "following", "severity"], "Medium"))
                .unwrap_or_else(|| "Medium".into()),
            pass: 0,
            track_seen: HashMap::new(),
            prev_gp: HashMap::new(),
            zone_state: HashMap::new(),
            line_cooldown: HashMap::new(),
            last_crossing: HashMap::new(),
            crossings_by_dir: HashMap::new(),
            counts_day: String::new(),
            total_crossings: 0,
            active_dwelling: 0,
        }
    }

    /// Per-fence hot state for one camera: `fence_id -> true` while a track is
    /// inside a polygon, or while a tripwire is still within its re-entry
    /// cooldown window after a crossing. Every enabled fence on the camera is
    /// listed (false when idle) so the overlay can draw idle fences green and
    /// hot ones red. Mirrors `geofence.py:GeoFenceEngine.active_zones`.
    pub fn active_zones(&self, cam_id: i64, fences: &[Fence]) -> std::collections::BTreeMap<String, bool> {
        let mut out: std::collections::BTreeMap<String, bool> = fences
            .iter()
            .filter(|f| f.cam_id == cam_id && f.enabled)
            .map(|f| (f.id.clone(), false))
            .collect();
        for ((c, fid, _), zp) in &self.zone_state {
            if *c == cam_id && zp.inside {
                if let Some(v) = out.get_mut(fid) {
                    *v = true;
                }
            }
        }
        for ((c, fid, _), &last) in &self.line_cooldown {
            if *c == cam_id
                && self.pass.saturating_sub(last) < self.reentry_cooldown_passes
                && out.contains_key(fid)
            {
                out.insert(fid.clone(), true);
            }
        }
        out
    }

    /// Who is inside a polygon fence right now and for how long (tracks that
    /// entered and have not yet completed their exit streak). Mirrors
    /// `geofence.py:GeoFenceEngine.dwelling`.
    pub fn dwelling(&self, now_s: f64) -> Vec<serde_json::Value> {
        let mut rows: Vec<((i64, String, i64), &ZonePresence)> = self
            .zone_state
            .iter()
            .filter(|(_, z)| z.inside)
            .map(|(k, z)| (k.clone(), z))
            .collect();
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        rows.into_iter()
            .map(|((cam, fid, tid), z)| {
                serde_json::json!({
                    "cam_id": cam,
                    "fence_id": fid,
                    "track_id": tid,
                    "elapsed_s": ((now_s - z.entered_at).max(0.0) * 10.0).round() / 10.0,
                    "alerted": z.loiter_fired,
                })
            })
            .collect()
    }

    /// Today's per-direction crossing tallies:
    /// `{"date": "YYYY-MM-DD", "by_camera": {cam: {fence_id: {dir: n}}}}`.
    /// Mirrors `geofence.py:GeoFenceEngine.crossing_counts`.
    pub fn crossing_counts(&self) -> serde_json::Value {
        let mut by_cam: std::collections::BTreeMap<String, serde_json::Map<String, serde_json::Value>> =
            std::collections::BTreeMap::new();
        let mut keys: Vec<&(i64, String, String)> = self.crossings_by_dir.keys().collect();
        keys.sort();
        for (cam, fid, dirn) in keys {
            let n = self.crossings_by_dir[&(*cam, fid.clone(), dirn.clone())];
            let cam_entry = by_cam.entry(cam.to_string()).or_default();
            let fence_entry = cam_entry
                .entry(fid.clone())
                .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));
            if let Some(obj) = fence_entry.as_object_mut() {
                obj.insert(dirn.clone(), serde_json::json!(n));
            }
        }
        let by_camera: serde_json::Map<String, serde_json::Value> = by_cam
            .into_iter()
            .map(|(k, v)| (k, serde_json::Value::Object(v)))
            .collect();
        serde_json::json!({"date": self.counts_day, "by_camera": by_camera})
    }

    fn roll_counts(&mut self, now_s: f64) {
        let day = local_day(now_s);
        if day != self.counts_day {
            self.counts_day = day;
            self.crossings_by_dir.clear();
        }
    }

    pub fn evaluate(
        &mut self,
        cam_id: i64,
        fences: &[Fence],
        dets: &[Detection],
        frame_w: f32,
        frame_h: f32,
        now_s: f64,
    ) -> Vec<Breach> {
        if !self.enabled {
            return Vec::new();
        }
        self.pass += 1;
        let mut breaches = Vec::new();
        let mut live_tids = HashSet::new();

        for d in dets {
            let Some(tid) = d.track_id else { continue };
            if self.min_box_height_frac > 0.0 {
                let bh = (d.bbox[3] - d.bbox[1]) / frame_h.max(1.0);
                if bh < self.min_box_height_frac {
                    continue;
                }
            }
            live_tids.insert(tid);
            let seen = {
                let e = self.track_seen.entry((cam_id, tid)).or_insert(0);
                *e += 1;
                *e
            };
            let gp = ground_point(d.bbox, frame_w, frame_h);
            let prev = self.prev_gp.insert((cam_id, tid), gp);
            if seen < self.min_track_passes {
                continue;
            }

            let is_person = d.class_id == 0;
            let is_vehicle = matches!(d.class_id, 2 | 3 | 5 | 7);

            for f in fences
                .iter()
                .filter(|f| f.cam_id == cam_id && f.enabled && fence_armed_at(f, now_s))
            {
                if !target_matches(f, d) {
                    continue;
                }
                if f.kind == "polygon" {
                    let inside = point_in_polygon(gp, &f.points);
                    let key = (cam_id, f.id.clone(), tid);
                    let zp = self.zone_state.entry(key).or_default();
                    if inside {
                        zp.outside_streak = 0;
                        if !zp.inside {
                            zp.inside = true;
                            zp.entered_at = now_s;
                            zp.loiter_fired = false;
                            breaches.push(Breach {
                                cam_id,
                                fence_id: f.id.clone(),
                                fence_label: f.label.clone(),
                                severity: f.severity.clone(),
                                track_id: tid,
                                class_name: d.label.clone(),
                                is_person,
                                is_vehicle,
                                ground_point: gp,
                                direction: None,
                                event: "breach".to_string(),
                                elapsed_s: 0.0,
                                leader_track: -1,
                            });
                        } else if f.loiter_after_s > 0.0
                            && !zp.loiter_fired
                            && (now_s - zp.entered_at) >= f.loiter_after_s
                        {
                            zp.loiter_fired = true;
                            breaches.push(Breach {
                                cam_id,
                                fence_id: f.id.clone(),
                                fence_label: f.label.clone(),
                                severity: f.severity.clone(),
                                track_id: tid,
                                class_name: d.label.clone(),
                                is_person,
                                is_vehicle,
                                ground_point: gp,
                                direction: None,
                                event: "loiter".to_string(),
                                elapsed_s: now_s - zp.entered_at,
                                leader_track: -1,
                            });
                        }
                    } else if zp.inside {
                        zp.outside_streak += 1;
                        if zp.outside_streak >= self.exit_passes {
                            zp.inside = false;
                            zp.loiter_fired = false;
                        }
                    }
                } else if f.kind == "line" {
                    let Some(p0) = prev else { continue };
                    if !crossed_tripwire(p0, gp, f) {
                        continue;
                    }
                    // Determine direction on the first intersecting segment.
                    let mut crossed_dirn: Option<&'static str> = None;
                    for seg in f.points.windows(2) {
                        if let Some(dirn) = crossing_dir(p0, gp, seg[0], seg[1]) {
                            crossed_dirn = Some(dirn);
                            break;
                        }
                    }
                    let Some(raw_dir) = crossed_dirn else {
                        continue;
                    };
                    if f.direction != "both" && f.direction != raw_dir {
                        continue;
                    }
                    let lkey = (cam_id, f.id.clone(), tid);
                    if let Some(&last_pass) = self.line_cooldown.get(&lkey) {
                        if self.pass - last_pass < self.reentry_cooldown_passes {
                            continue;
                        }
                    }
                    self.line_cooldown.insert(lkey, self.pass);
                    self.total_crossings += 1;
                    let dir_label = label_direction(f, raw_dir);
                    self.roll_counts(now_s);
                    *self
                        .crossings_by_dir
                        .entry((cam_id, f.id.clone(), dir_label.clone()))
                        .or_insert(0) += 1;
                    breaches.push(Breach {
                        cam_id,
                        fence_id: f.id.clone(),
                        fence_label: f.label.clone(),
                        severity: f.severity.clone(),
                        track_id: tid,
                        class_name: d.label.clone(),
                        is_person,
                        is_vehicle,
                        ground_point: gp,
                        direction: Some(dir_label.clone()),
                        event: "breach".to_string(),
                        elapsed_s: 0.0,
                        leader_track: -1,
                    });

                    if f.follow_window_s > 0.0 {
                        let fkey = (cam_id, f.id.clone(), dir_label.clone(), is_person);
                        if let Some(&(prev_t, leader_tid)) = self.last_crossing.get(&fkey) {
                            let gap = now_s - prev_t;
                            if leader_tid != tid && gap >= 0.0 && gap <= f.follow_window_s {
                                breaches.push(Breach {
                                    cam_id,
                                    fence_id: f.id.clone(),
                                    fence_label: f.label.clone(),
                                    severity: self.follow_severity.clone(),
                                    track_id: tid,
                                    class_name: d.label.clone(),
                                    is_person,
                                    is_vehicle,
                                    ground_point: gp,
                                    direction: Some(dir_label),
                                    event: "close_following".to_string(),
                                    elapsed_s: gap,
                                    leader_track: leader_tid,
                                });
                            }
                        }
                        self.last_crossing.insert(fkey, (now_s, tid));
                    }
                }
            }
        }

        self.track_seen
            .retain(|&(c, t), _| c != cam_id || live_tids.contains(&t));
        self.prev_gp
            .retain(|&(c, t), _| c != cam_id || live_tids.contains(&t));
        self.zone_state
            .retain(|(c, _, t), _| *c != cam_id || live_tids.contains(t));
        // Drop per-track fence state whose fence has been deleted or
        // disabled, so re-creating a fence with a recycled id starts clean.
        let live_fences: HashSet<&str> = fences
            .iter()
            .filter(|f| f.cam_id == cam_id && f.enabled)
            .map(|f| f.id.as_str())
            .collect();
        self.zone_state
            .retain(|(c, fid, _), _| *c != cam_id || live_fences.contains(fid.as_str()));
        self.line_cooldown.retain(|(c, fid, _), last| {
            *c != cam_id
                || (live_fences.contains(fid.as_str())
                    && self.pass.saturating_sub(*last) < self.reentry_cooldown_passes)
        });
        self.last_crossing
            .retain(|(c, fid, _, _), _| *c != cam_id || live_fences.contains(fid.as_str()));
        self.active_dwelling = self.zone_state.values().filter(|z| z.inside).count();
        breaches
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poly_fence() -> Fence {
        serde_json::from_value(serde_json::json!({
            "id": "z1", "cam_id": 0, "kind": "polygon",
            "points": [[0.2, 0.4], [0.8, 0.4], [0.8, 0.9], [0.2, 0.9]],
            "targets": ["person"], "label": "Zone", "enabled": true,
            "loiter_after_s": 5.0
        }))
        .unwrap()
    }

    #[test]
    fn polygon_debounces_min_passes_and_fires_loiter() {
        let mut eng = GeoFenceEngine::default();
        let f = poly_fence();
        let det = Detection {
            class_id: 0,
            label: "person".into(),
            conf: 0.9,
            bbox: [600.0, 300.0, 680.0, 500.0],
            track_id: Some(7),
        };
        // min_track_passes = 3
        assert!(eng
            .evaluate(
                0,
                std::slice::from_ref(&f),
                std::slice::from_ref(&det),
                1280.0,
                720.0,
                10.0
            )
            .is_empty());
        assert!(eng
            .evaluate(
                0,
                std::slice::from_ref(&f),
                std::slice::from_ref(&det),
                1280.0,
                720.0,
                10.5
            )
            .is_empty());
        let b1 = eng.evaluate(
            0,
            std::slice::from_ref(&f),
            std::slice::from_ref(&det),
            1280.0,
            720.0,
            11.0,
        );
        assert_eq!(b1.len(), 1);
        assert_eq!(b1[0].event, "breach");
        // Staying inside before 5s does not refire
        assert!(eng
            .evaluate(
                0,
                std::slice::from_ref(&f),
                std::slice::from_ref(&det),
                1280.0,
                720.0,
                14.0
            )
            .is_empty());
        // Past loiter_after_s fires loiter once
        let b2 = eng.evaluate(0, &[f], &[det], 1280.0, 720.0, 17.0);
        assert_eq!(b2.len(), 1);
        assert_eq!(b2[0].event, "loiter");
    }

    // ---- helpers for the tripwire / active-zone tests ----

    /// Person detection whose ground point (centre-x, bottom-y) is (x, y) in
    /// normalised frame coordinates.
    fn det_at(tid: i64, x: f64, y: f64) -> Detection {
        let (cx, gy) = ((x * 1280.0) as f32, (y * 720.0) as f32);
        Detection {
            class_id: 0,
            label: "person".into(),
            conf: 0.9,
            bbox: [cx - 30.0, gy - 120.0, cx + 30.0, gy],
            track_id: Some(tid),
        }
    }

    /// Vertical tripwire at x = 0.5 running from top (a) to bottom (b). For
    /// this a→b, the positive `ccw` side is the LEFT half of the frame, so
    /// left→right motion is "a2b" and right→left is "b2a".
    fn line_fence(id: &str, direction: &str, inbound: &str) -> Fence {
        serde_json::from_value(serde_json::json!({
            "id": id, "cam_id": 0, "kind": "line",
            "points": [[0.5, 0.2], [0.5, 0.8]],
            "direction": direction, "inbound": inbound,
            "targets": ["any"], "label": "GateLine", "enabled": true,
        }))
        .unwrap()
    }

    const W: f32 = 1280.0;
    const H: f32 = 720.0;

    #[test]
    fn tripwire_crosses_both_directions_and_counts_per_direction() {
        let mut eng = GeoFenceEngine::default();
        let f = line_fence("l1", "both", "");
        let now = 1_790_000_000.0;
        // Build up min_track_passes on the left side, then walk across.
        for _ in 0..3 {
            assert!(eng.evaluate(0, std::slice::from_ref(&f), &[det_at(1, 0.3, 0.5)], W, H, now).is_empty());
        }
        let a2b = eng.evaluate(0, std::slice::from_ref(&f), &[det_at(1, 0.7, 0.5)], W, H, now + 0.1);
        assert_eq!(a2b.len(), 1);
        assert_eq!(a2b[0].event, "breach");
        assert_eq!(a2b[0].fence_id, "l1");
        assert_eq!(a2b[0].direction.as_deref(), Some("a2b"));
        // Staying on the right side never re-fires; wait out the re-entry
        // cooldown (8 passes) before turning around.
        for i in 0..8 {
            assert!(eng
                .evaluate(0, std::slice::from_ref(&f), &[det_at(1, 0.75, 0.5)], W, H, now + 0.2 + i as f64)
                .is_empty());
        }
        // Walk back right→left: b2a.
        let b2a = eng.evaluate(0, std::slice::from_ref(&f), &[det_at(1, 0.2, 0.5)], W, H, now + 1.2);
        assert_eq!(b2a.len(), 1);
        assert_eq!(b2a[0].direction.as_deref(), Some("b2a"));
        assert_eq!(eng.total_crossings, 2);
        let counts = eng.crossing_counts();
        assert_eq!(counts["by_camera"]["0"]["l1"]["a2b"], 1);
        assert_eq!(counts["by_camera"]["0"]["l1"]["b2a"], 1);
        assert!(!counts["date"].as_str().unwrap_or("").is_empty());
    }

    #[test]
    fn tripwire_direction_filter_rejects_opposite_and_labels_inbound() {
        // Direction filter: only left→right ("a2b") is armed.
        let mut eng = GeoFenceEngine::default();
        let f = line_fence("l1", "a2b", "");
        for _ in 0..3 {
            eng.evaluate(0, std::slice::from_ref(&f), &[det_at(1, 0.7, 0.5)], W, H, 1.0);
        }
        // Mature on the RIGHT side first; crossing right→left must be ignored.
        let no = eng.evaluate(0, std::slice::from_ref(&f), &[det_at(1, 0.3, 0.5)], W, H, 1.1);
        assert!(no.is_empty(), "b2a crossing must be filtered out when direction=a2b");
        // Walk back left→right: this one counts.
        let yes = eng.evaluate(0, std::slice::from_ref(&f), &[det_at(1, 0.7, 0.5)], W, H, 1.2);
        assert_eq!(yes.len(), 1);
        assert_eq!(yes[0].direction.as_deref(), Some("a2b"));
        assert_eq!(eng.total_crossings, 1);

        // inbound="b2a": a2b is reported as "outbound", b2a as "inbound", and
        // the tallies are keyed by those labels.
        let mut eng = GeoFenceEngine::default();
        let f = line_fence("l2", "both", "b2a");
        for _ in 0..3 {
            eng.evaluate(0, std::slice::from_ref(&f), &[det_at(1, 0.3, 0.5)], W, H, 2.0);
        }
        let out = eng.evaluate(0, std::slice::from_ref(&f), &[det_at(1, 0.7, 0.5)], W, H, 2.1);
        assert_eq!(out[0].direction.as_deref(), Some("outbound"));
        // Keep the track alive for the cooldown window, then cross back.
        let mut t = 2.2;
        let mut inbound = Vec::new();
        for i in 0..10 {
            let d = if i == 9 { det_at(1, 0.3, 0.5) } else { det_at(1, 0.72, 0.5) };
            t += 0.1;
            let b = eng.evaluate(0, std::slice::from_ref(&f), &[d], W, H, t);
            if i == 9 {
                inbound = b;
            } else {
                assert!(b.is_empty(), "cooldown must suppress re-crossings (pass {i})");
            }
        }
        assert_eq!(inbound.len(), 1);
        assert_eq!(inbound[0].direction.as_deref(), Some("inbound"));
        let counts = eng.crossing_counts();
        assert_eq!(counts["by_camera"]["0"]["l2"]["outbound"], 1);
        assert_eq!(counts["by_camera"]["0"]["l2"]["inbound"], 1);
    }

    #[test]
    fn tripwire_cooldown_blocks_double_count_until_it_expires() {
        let mut eng = GeoFenceEngine::default();
        let f = line_fence("l1", "both", "");
        // Passes 1-3: mature on the left. Pass 4: cross a2b (counted).
        for _ in 0..3 {
            eng.evaluate(0, std::slice::from_ref(&f), &[det_at(1, 0.3, 0.5)], W, H, 5.0);
        }
        let first = eng.evaluate(0, std::slice::from_ref(&f), &[det_at(1, 0.7, 0.5)], W, H, 5.1);
        assert_eq!(first.len(), 1);
        // Pass 5: back across (b2a) inside the cooldown -> suppressed.
        let blocked = eng.evaluate(0, std::slice::from_ref(&f), &[det_at(1, 0.3, 0.5)], W, H, 5.2);
        assert!(blocked.is_empty());
        assert_eq!(eng.total_crossings, 1);
        // active_zones keeps the tripwire hot during the cooldown even though
        // the track is back on the other side.
        assert_eq!(eng.active_zones(0, std::slice::from_ref(&f)).get("l1"), Some(&true));
        // Stay alive on the right for the remaining cooldown passes, then
        // cross left again once the window has passed.
        let mut last = Vec::new();
        for i in 0..7 {
            // pass numbers 6..=12
            let d = if i == 6 { det_at(1, 0.3, 0.5) } else { det_at(1, 0.7, 0.5) };
            let b = eng.evaluate(0, std::slice::from_ref(&f), &[d], W, H, 5.3 + i as f64 * 0.1);
            if i == 6 {
                last = b;
            } else {
                assert!(b.is_empty(), "single-side passes must not fire (i={i})");
            }
        }
        // Pass 12 - crossing pass 4 = 8 >= reentry_cooldown_passes (8): counts.
        assert_eq!(last.len(), 1);
        assert_eq!(last[0].direction.as_deref(), Some("b2a"));
        assert_eq!(eng.total_crossings, 2);
        // Once the cooldown expires the fence is no longer hot.
        for _ in 0..9 {
            eng.evaluate(0, std::slice::from_ref(&f), &[det_at(1, 0.7, 0.5)], W, H, 6.0);
        }
        assert_eq!(eng.active_zones(0, std::slice::from_ref(&f)).get("l1"), Some(&false));
    }

    #[test]
    fn tripwire_arrow_side_matches_a2b_direction() {
        // Geometry the client arrow relies on: for a left→right horizontal
        // line A=(0,0.5)→B=(1,0.5) the client draws the "a2b" arrowhead on
        // the negative-ccw side (above the line, smaller y). A track moving
        // from below (y=0.7) to above (y=0.3) therefore IS an a2b crossing.
        let f: Fence = serde_json::from_value(serde_json::json!({
            "id": "h1", "cam_id": 0, "kind": "line",
            "points": [[0.0, 0.5], [1.0, 0.5]], "direction": "a2b",
            "targets": ["any"], "label": "HLine", "enabled": true,
        }))
        .unwrap();
        assert!(crossed_tripwire([0.5, 0.7], [0.5, 0.3], &f));
        // ccw(A, B, p) = p.y - 0.5: +1 below the line, -1 above it. Moving
        // below -> above (the way the a2b arrowhead points) is "a2b".
        assert_eq!(crossing_dir([0.5, 0.7], [0.5, 0.3], f.points[0], f.points[1]), Some("a2b"));
        assert_eq!(crossing_dir([0.5, 0.3], [0.5, 0.7], f.points[0], f.points[1]), Some("b2a"));
        // And the vertical fence used above: left side is ccw > 0, so
        // left -> right is "a2b", matching the arrow tests in the client.
        let v = line_fence("v", "both", "");
        assert_eq!(crossing_dir([0.3, 0.5], [0.7, 0.5], v.points[0], v.points[1]), Some("a2b"));
        assert_eq!(crossing_dir([0.7, 0.5], [0.3, 0.5], v.points[0], v.points[1]), Some("b2a"));
    }

    #[test]
    fn active_zones_track_polygon_presence_and_ignore_disabled_fences() {
        let mut eng = GeoFenceEngine::default();
        let f = poly_fence();
        let mut off = poly_fence();
        off.id = "z_off".into();
        off.enabled = false;
        let fences = vec![f.clone(), off];
        // Idle: both zones listed? No — only enabled fences are reported.
        let idle = eng.active_zones(0, &fences);
        assert_eq!(idle.get("z1"), Some(&false));
        assert!(!idle.contains_key("z_off"));
        // Detector ground point inside the polygon (x in .2-.8, y in .4-.9).
        let inside = det_at(3, 0.5, 0.6);
        for _ in 0..3 {
            eng.evaluate(0, &fences, &[inside.clone()], W, H, 20.0);
        }
        assert_eq!(eng.active_zones(0, &fences).get("z1"), Some(&true));
        let d = eng.dwelling(21.5);
        assert_eq!(d.len(), 1);
        assert_eq!(d[0]["fence_id"], "z1");
        assert_eq!(d[0]["track_id"], 3);
        assert!((d[0]["elapsed_s"].as_f64().unwrap() - 1.5).abs() < 0.11);
        // Outside for exit_passes (2) passes clears the hot state.
        let outside = det_at(3, 0.05, 0.1);
        eng.evaluate(0, &fences, &[outside.clone()], W, H, 22.0);
        assert_eq!(eng.active_zones(0, &fences).get("z1"), Some(&true), "one miss is debounced");
        eng.evaluate(0, &fences, &[outside.clone()], W, H, 22.1);
        assert_eq!(eng.active_zones(0, &fences).get("z1"), Some(&false));
        assert!(eng.dwelling(22.2).is_empty());
        // Dropping the fence from the configuration clears its state, so a
        // later fence reusing the id starts idle.
        eng.evaluate(0, &fences, &[inside.clone()], W, H, 23.0);
        eng.evaluate(0, &fences, &[inside.clone()], W, H, 23.1);
        assert_eq!(eng.active_zones(0, &fences).get("z1"), Some(&true));
        eng.evaluate(0, &[], &[inside.clone()], W, H, 23.2);
        let readded = eng.active_zones(0, &fences);
        assert_eq!(readded.get("z1"), Some(&false));
    }

    #[test]
    fn arming_window_uses_local_time_and_wraps_midnight() {
        // Pure window logic, including a window that crosses midnight.
        assert!(window_contains(540, 1080, 600)); // 09:00-18:00 at 10:00
        assert!(!window_contains(540, 1080, 480)); // 08:00 outside
        assert!(!window_contains(540, 1080, 1080)); // end is exclusive
        assert!(window_contains(1320, 360, 1380)); // 22:00-06:00 at 23:00
        assert!(window_contains(1320, 360, 60)); // 01:00 inside
        assert!(!window_contains(1320, 360, 720)); // 12:00 outside

        // Regression: arming windows were evaluated against UTC minutes, so a
        // window built around the machine's LOCAL clock time did not arm the
        // fence (on any non-UTC machine). Build a ±1h window around local now
        // (wrapping across midnight) and one 12h away; only the first arms.
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs_f64();
        let tm = local_tm(now).expect("local time available");
        assert_eq!(local_minutes_of_day(now), tm.tm_hour * 60 + tm.tm_min);
        let hhmm = |m: i32| format!("{:02}:{:02}", m.rem_euclid(1440) / 60, m.rem_euclid(1440) % 60);
        let local_m = tm.tm_hour * 60 + tm.tm_min;
        let mut around_local = poly_fence();
        around_local.armed_from = hhmm(local_m - 60);
        around_local.armed_to = hhmm(local_m + 60);
        assert!(fence_armed_at(&around_local, now), "window around local time must be armed");
        let mut opposite = poly_fence();
        opposite.armed_from = hhmm(local_m + 12 * 60);
        opposite.armed_to = hhmm(local_m + 13 * 60);
        assert!(!fence_armed_at(&opposite, now), "window 12h away must be disarmed");
        // Same clock strings with equal start/end mean "always armed".
        let mut always = poly_fence();
        always.armed_from = "08:00".into();
        always.armed_to = "08:00".into();
        assert!(fence_armed_at(&always, now));
    }
}
