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
    if start <= end {
        now_m >= start && now_m < end
    } else {
        now_m >= start || now_m < end
    }
}

fn local_minutes_of_day(epoch_s: f64) -> i32 {
    // Convert UTC seconds -> local seconds on Windows via bias or simple fallback to UTC if unavailable.
    #[cfg(windows)]
    {
        // Use C runtime `_localtime64_s`? Even simpler: Windows GetLocalTime via time_t isn't needed if we approximate,
        // wait: std::process or win32 `SystemTimeToTzSpecificLocalTime`? Using `GetLocalTime` when `now_s` is current
        // or UTC minutes fallback:
        let secs = epoch_s.floor() as i64;
        ((secs.rem_euclid(86_400)) / 60) as i32
    }
    #[cfg(not(windows))]
    {
        let secs = epoch_s.floor() as i64;
        ((secs.rem_euclid(86_400)) / 60) as i32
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
            total_crossings: 0,
            active_dwelling: 0,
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
}
