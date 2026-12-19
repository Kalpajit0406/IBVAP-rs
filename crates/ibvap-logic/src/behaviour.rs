//! Track-based behaviour heuristics (`behaviour.py` parity):
//! running speed in body-heights/sec and transitive group formation.
use ibvap_core::{Config, Detection};
use std::collections::{HashMap, HashSet, VecDeque};

#[derive(Debug, Clone, serde::Serialize)]
pub struct BehaviourEvent {
    pub kind: String,
    pub cam_id: i64,
    pub key: i64,
    pub severity: String,
    pub detail: String,
    pub details: serde_json::Value,
}

#[derive(Debug, Default)]
struct TrackHist {
    samples: VecDeque<(f64, f32, f32, f32)>,
    seen: u32,
    last_t: f64,
    hot: u32,
    armed: bool,
    alerted_at: f64,
    running_until: f64,
    speed: f32,
    peak: f32,
}

#[derive(Debug)]
struct GroupState {
    id: i64,
    members: HashSet<i64>,
    since: f64,
    last_seen: f64,
    alerted: bool,
}

pub struct BehaviourEngine {
    pub enabled: bool,
    pub min_passes: u32,
    pub min_h_frac: f32,
    pub track_grace_s: f64,

    pub run_on: bool,
    pub run_speed: f32,
    pub run_window: f64,
    pub run_sustain: u32,
    pub run_glitch: f32,
    pub run_cool: f64,
    pub run_hold: f64,
    pub run_sev: String,

    pub grp_on: bool,
    pub grp_radius: f32,
    pub grp_min: usize,
    pub grp_min_s: f64,
    pub grp_grace: f64,
    pub grp_cool: f64,
    pub grp_sev: String,

    tracks: HashMap<(i64, i64), TrackHist>,
    groups: HashMap<i64, Vec<GroupState>>,
    last_group_alert: HashMap<i64, f64>,
    group_seq: i64,
    now_by_cam: HashMap<i64, f64>,
    pub running_alerts: u64,
    pub group_alerts: u64,
}

impl Default for BehaviourEngine {
    fn default() -> Self {
        Self::from_config(None)
    }
}

impl BehaviourEngine {
    pub fn from_config(cfg: Option<&Config>) -> Self {
        let b = |p: &[&str], d: bool| cfg.map(|c| c.bool_path(p, d)).unwrap_or(d);
        let f = |p: &[&str], d: f64| cfg.map(|c| c.f64_path(p, d)).unwrap_or(d);
        let u = |p: &[&str], d: usize| cfg.map(|c| c.usize_path(p, d)).unwrap_or(d);
        let s = |p: &[&str], d: &str| cfg.map(|c| c.str_path(p, d)).unwrap_or_else(|| d.into());

        Self {
            enabled: b(&["behaviour", "enabled"], true),
            min_passes: (u(&["behaviour", "min_track_passes"], 3) as u32).max(1),
            min_h_frac: f(&["behaviour", "min_box_height_frac"], 0.06) as f32,
            track_grace_s: f(&["behaviour", "track_grace_s"], 3.0),

            run_on: b(&["behaviour", "running", "enabled"], true),
            run_speed: f(&["behaviour", "running", "speed_bh_s"], 2.0) as f32,
            run_window: f(&["behaviour", "running", "window_s"], 1.0).max(0.3),
            run_sustain: (u(&["behaviour", "running", "sustain_passes"], 3) as u32).max(1),
            run_glitch: f(&["behaviour", "running", "glitch_bh_s"], 6.0) as f32,
            run_cool: f(&["behaviour", "running", "cooldown_s"], 30.0),
            run_hold: f(&["behaviour", "running", "overlay_hold_s"], 1.5),
            run_sev: s(&["behaviour", "running", "severity"], "Medium"),

            grp_on: b(&["behaviour", "group", "enabled"], true),
            grp_radius: f(&["behaviour", "group", "radius_bh"], 1.5) as f32,
            grp_min: u(&["behaviour", "group", "min_size"], 3).max(2),
            grp_min_s: f(&["behaviour", "group", "min_duration_s"], 3.0),
            grp_grace: f(&["behaviour", "group", "grace_s"], 2.0),
            grp_cool: f(&["behaviour", "group", "cooldown_s"], 60.0),
            grp_sev: s(&["behaviour", "group", "severity"], "Medium"),

            tracks: HashMap::new(),
            groups: HashMap::new(),
            last_group_alert: HashMap::new(),
            group_seq: 0,
            now_by_cam: HashMap::new(),
            running_alerts: 0,
            group_alerts: 0,
        }
    }

    /// Evaluate on inferred detection passes only (never carried-forward extrapolated frames).
    pub fn evaluate(
        &mut self,
        cam_id: i64,
        dets: &[Detection],
        frame_h: f32,
        t: f64,
    ) -> Vec<BehaviourEvent> {
        if !self.enabled {
            return Vec::new();
        }
        self.now_by_cam.insert(cam_id, t);
        let mut people = Vec::new();
        for d in dets {
            if d.class_id != 0 {
                continue;
            }
            let Some(tid) = d.track_id else { continue };
            let h = d.bbox[3] - d.bbox[1];
            if h <= 1.0 || (frame_h > 0.0 && h < self.min_h_frac * frame_h) {
                continue;
            }
            let tr = self
                .tracks
                .entry((cam_id, tid))
                .or_insert_with(|| TrackHist {
                    armed: true,
                    alerted_at: -1e9,
                    running_until: -1e9,
                    ..Default::default()
                });
            tr.seen += 1;
            tr.last_t = t;
            people.push((tid, (d.bbox[0] + d.bbox[2]) * 0.5, d.bbox[3], h));
        }

        let mut out = Vec::new();
        if self.run_on {
            out.extend(self.eval_running(cam_id, t, &people));
        }
        if self.grp_on {
            out.extend(self.eval_grouping(cam_id, t, &people));
        }
        out
    }

    fn eval_running(
        &mut self,
        cam_id: i64,
        t: f64,
        people: &[(i64, f32, f32, f32)],
    ) -> Vec<BehaviourEvent> {
        let mut out = Vec::new();
        for &(tid, x, y, h) in people {
            let tr = self.tracks.get_mut(&(cam_id, tid)).unwrap();
            if let Some(&(pt, px, py, ph)) = tr.samples.back() {
                let dt = t - pt;
                if dt <= 1e-6 {
                    continue;
                }
                let step = (x - px).hypot(y - py) / ((ph + h) * 0.5) / dt as f32;
                if step > self.run_glitch {
                    tr.samples.clear();
                    tr.hot = 0;
                }
            }
            tr.samples.push_back((t, x, y, h));
            while tr
                .samples
                .front()
                .is_some_and(|&(t0, _, _, _)| t - t0 > self.run_window)
            {
                tr.samples.pop_front();
            }
            let span = tr.samples.front().map(|s| t - s.0).unwrap_or(0.0);
            let speed = if tr.samples.len() >= 3 && span >= 0.7 * self.run_window {
                let s0 = tr.samples.front().unwrap();
                let mean_h = tr.samples.iter().map(|s| s.3).sum::<f32>() / tr.samples.len() as f32;
                Some((x - s0.1).hypot(y - s0.2) / mean_h.max(1.0) / span as f32)
            } else {
                None
            };
            tr.speed = speed.unwrap_or(0.0);
            tr.peak = tr.peak.max(tr.speed);
            if let Some(sp) = speed {
                if sp >= self.run_speed {
                    tr.hot += 1;
                    tr.running_until = t + self.run_hold;
                } else if sp < 0.8 * self.run_speed {
                    tr.hot = 0;
                    tr.armed = true;
                }
                if tr.hot >= self.run_sustain
                    && tr.armed
                    && (t - tr.alerted_at) >= self.run_cool
                    && tr.seen >= self.min_passes
                {
                    tr.alerted_at = t;
                    tr.armed = false;
                    self.running_alerts += 1;
                    out.push(BehaviourEvent {
                        kind: "running".to_string(),
                        cam_id,
                        key: tid,
                        severity: self.run_sev.clone(),
                        detail: format!("{sp:.1}bh_s"),
                        details: serde_json::json!({
                            "track_id": tid,
                            "speed_bh_s": (sp * 100.0).round() / 100.0,
                            "window_s": (span * 100.0).round() / 100.0,
                        }),
                    });
                }
            } else {
                tr.hot = 0;
                tr.armed = true;
            }
        }
        out
    }

    fn components(&self, mature: &[(i64, f32, f32, f32)]) -> Vec<HashSet<i64>> {
        let n = mature.len();
        if n < self.grp_min {
            return Vec::new();
        }
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(p: &mut [usize], mut i: usize) -> usize {
            while p[i] != i {
                p[i] = p[p[i]];
                i = p[i];
            }
            i
        }
        for i in 0..n {
            for j in (i + 1)..n {
                let avg_h = ((mature[i].3 + mature[j].3) * 0.5).max(1.0);
                let dist = (mature[i].1 - mature[j].1).hypot(mature[i].2 - mature[j].2) / avg_h;
                if dist <= self.grp_radius {
                    let ri = find(&mut parent, i);
                    let rj = find(&mut parent, j);
                    if ri != rj {
                        parent[ri] = rj;
                    }
                }
            }
        }
        let mut comps: HashMap<usize, HashSet<i64>> = HashMap::new();
        for (i, &(tid, _, _, _)) in mature.iter().enumerate() {
            comps.entry(find(&mut parent, i)).or_default().insert(tid);
        }
        comps
            .into_values()
            .filter(|c| c.len() >= self.grp_min)
            .collect()
    }

    fn eval_grouping(
        &mut self,
        cam_id: i64,
        t: f64,
        people: &[(i64, f32, f32, f32)],
    ) -> Vec<BehaviourEvent> {
        let mature: Vec<_> = people
            .iter()
            .copied()
            .filter(|&(tid, _, _, _)| {
                self.tracks
                    .get(&(cam_id, tid))
                    .is_some_and(|tr| tr.seen >= self.min_passes)
            })
            .collect();
        let mut unmatched = self.components(&mature);
        let groups = self.groups.entry(cam_id).or_default();

        for g in groups.iter_mut() {
            let mut best_idx = None;
            let mut best_ov = 0.0f64;
            for (idx, c) in unmatched.iter().enumerate() {
                let inter = g.members.intersection(c).count() as f64;
                let denom = g.members.len().min(c.len()).max(1) as f64;
                let ov = inter / denom;
                if ov > best_ov {
                    best_ov = ov;
                    best_idx = Some(idx);
                }
            }
            if let Some(idx) = best_idx {
                if best_ov >= 0.5 {
                    g.members = unmatched.swap_remove(idx);
                    g.last_seen = t;
                }
            }
        }
        for c in unmatched {
            self.group_seq += 1;
            groups.push(GroupState {
                id: self.group_seq,
                members: c,
                since: t,
                last_seen: t,
                alerted: false,
            });
        }
        groups.retain(|g| t - g.last_seen <= self.grp_grace);

        let last_alert = self.last_group_alert.get(&cam_id).copied().unwrap_or(-1e9);
        let mut out = Vec::new();
        for g in groups.iter_mut() {
            if g.alerted || (g.last_seen - t).abs() > 1e-6 || (t - g.since) < self.grp_min_s {
                continue;
            }
            if (t - last_alert) < self.grp_cool {
                continue;
            }
            g.alerted = true;
            self.last_group_alert.insert(cam_id, t);
            self.group_alerts += 1;
            let mut members: Vec<i64> = g.members.iter().copied().collect();
            members.sort();
            out.push(BehaviourEvent {
                kind: "group".to_string(),
                cam_id,
                key: g.id,
                severity: self.grp_sev.clone(),
                detail: format!("{}p", members.len()),
                details: serde_json::json!({
                    "group_id": g.id,
                    "size": members.len(),
                    "members": members,
                    "duration_s": ((t - g.since) * 10.0).round() / 10.0,
                }),
            });
        }
        out
    }

    pub fn prune(&mut self, cam_id: i64, live_tracks: &HashSet<i64>) {
        let now = self.now_by_cam.get(&cam_id).copied();
        self.tracks.retain(|&(c, tid), tr| {
            c != cam_id
                || live_tracks.contains(&tid)
                || now.is_none_or(|t| t - tr.last_t <= self.track_grace_s)
        });
    }

    pub fn running_tracks(&self, cam_id: i64, now_s: f64) -> HashSet<i64> {
        self.tracks
            .iter()
            .filter(|(&(c, _), tr)| c == cam_id && tr.running_until >= now_s)
            .map(|(&(_, tid), _)| tid)
            .collect()
    }
}
