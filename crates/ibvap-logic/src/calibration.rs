//! Per-camera live adaptive calibration (`calibration.py` parity).
//! Adjusts person/vehicle confidence floors and maintains a 32x18 grid
//! suppression mask without touching model weights.
use ibvap_core::{Config, Detection};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;

const BINS: usize = 20;

fn bin_of(conf: f32) -> usize {
    ((conf * BINS as f32) as usize).min(BINS - 1)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CamCalibSnapshot {
    pub person_delta: f64,
    pub vehicle_delta: f64,
    pub frozen: bool,
    pub manual: bool,
    pub n_obs: u64,
    pub suppress_cells: Vec<(usize, usize)>,
    pub grid: [usize; 2],
}

#[derive(Debug, Clone)]
struct CamState {
    passes: HashMap<i64, u32>,
    gpoint: HashMap<i64, [f64; 2]>,
    maxconf: HashMap<i64, f32>,
    cls: HashMap<i64, i64>,
    grid_die: Vec<f64>,
    acc: [f64; BINS],
    rej: [f64; BINS],
    areas: HashMap<i64, VecDeque<f64>>,
    suppress: HashSet<(usize, usize)>,
    person_delta: f64,
    vehicle_delta: f64,
    n_obs: u64,
    frozen: bool,
    manual: bool,
}

impl CamState {
    fn new(gw: usize, gh: usize) -> Self {
        Self {
            passes: HashMap::new(),
            gpoint: HashMap::new(),
            maxconf: HashMap::new(),
            cls: HashMap::new(),
            grid_die: vec![0.0; gw * gh],
            acc: [0.0; BINS],
            rej: [0.0; BINS],
            areas: HashMap::new(),
            suppress: HashSet::new(),
            person_delta: 0.0,
            vehicle_delta: 0.0,
            n_obs: 0,
            frozen: false,
            manual: false,
        }
    }
}

pub struct Calibrator {
    pub enabled: bool,
    pub alpha: f64,
    pub decay_per_day: f64,
    pub headroom: f64,
    pub max_tighten: f64,
    pub gw: usize,
    pub gh: usize,
    pub promote_after: f64,
    pub min_obs: u64,
    cams: HashMap<i64, CamState>,
    last_decay: f64,
}

impl Default for Calibrator {
    fn default() -> Self {
        Self::from_config(None, 0.0)
    }
}

impl Calibrator {
    pub fn from_config(cfg: Option<&Config>, now_s: f64) -> Self {
        let f = |k: &str, d: f64| {
            cfg.map(|c| c.f64_path(&["learning", "calibration", k], d))
                .unwrap_or(d)
        };
        let u = |k: &str, d: usize| {
            cfg.map(|c| c.usize_path(&["learning", "calibration", k], d))
                .unwrap_or(d)
        };
        let b = |k: &str, d: bool| {
            cfg.map(|c| c.bool_path(&["learning", "calibration", k], d))
                .unwrap_or(d)
        };
        let grid = cfg
            .map(|c| c.i64_list_path(&["learning", "calibration", "grid"]))
            .unwrap_or_default();
        let gw = grid.first().copied().unwrap_or(32).max(4) as usize;
        let gh = grid.get(1).copied().unwrap_or(18).max(4) as usize;
        Self {
            enabled: b("enabled", true),
            alpha: f("ema_alpha", 0.02),
            decay_per_day: f("decay_per_day", 0.5),
            headroom: f("headroom", 0.05),
            max_tighten: f("max_tighten", 0.30),
            gw,
            gh,
            promote_after: f("promote_cell_after", 25.0),
            min_obs: u("min_obs_before_apply", 300) as u64,
            cams: HashMap::new(),
            last_decay: now_s,
        }
    }

    fn cell(&self, gp: [f64; 2]) -> (usize, usize) {
        let col = ((gp[0] * self.gw as f64) as usize).min(self.gw - 1);
        let row = ((gp[1] * self.gh as f64) as usize).min(self.gh - 1);
        (col, row)
    }

    pub fn observe(&mut self, cam_id: i64, dets: &[Detection], w: f32, h: f32) {
        if !self.enabled {
            return;
        }
        let gw = self.gw;
        let gh = self.gh;
        let promote = self.promote_after;
        let mut live = HashSet::new();
        {
            let st = self
                .cams
                .entry(cam_id)
                .or_insert_with(|| CamState::new(gw, gh));
            for d in dets {
                let Some(tid) = d.track_id else { continue };
                live.insert(tid);
                *st.passes.entry(tid).or_insert(0) += 1;
                let gp = [
                    (((d.bbox[0] + d.bbox[2]) * 0.5) / w.max(1.0)).clamp(0.0, 1.0) as f64,
                    (d.bbox[3] / h.max(1.0)).clamp(0.0, 1.0) as f64,
                ];
                st.gpoint.insert(tid, gp);
                let mc = st.maxconf.entry(tid).or_insert(0.0);
                *mc = (*mc).max(d.conf);
                st.cls.insert(tid, d.class_id);
                let area = ((d.bbox[2] - d.bbox[0]).max(0.0) * (d.bbox[3] - d.bbox[1]).max(0.0))
                    as f64
                    / ((w.max(1.0) * h.max(1.0)) as f64);
                let q = st.areas.entry(d.class_id).or_default();
                if q.len() >= 200 {
                    q.pop_front();
                }
                q.push_back(area);
            }

            let vanished: Vec<i64> = st
                .passes
                .keys()
                .copied()
                .filter(|t| !live.contains(t))
                .collect();
            for tid in vanished {
                let n = st.passes.remove(&tid).unwrap_or(0);
                let gp = st.gpoint.remove(&tid);
                let mc = st.maxconf.remove(&tid).unwrap_or(0.0);
                st.cls.remove(&tid);
                st.n_obs += 1;
                let b = bin_of(mc);
                if n >= 5 {
                    st.acc[b] += 1.0;
                } else {
                    st.rej[b] += 1.0;
                    if let Some(gp) = gp {
                        let col = ((gp[0] * gw as f64) as usize).min(gw - 1);
                        let row = ((gp[1] * gh as f64) as usize).min(gh - 1);
                        let idx = row * gw + col;
                        st.grid_die[idx] += 1.0;
                        if st.grid_die[idx] >= promote {
                            st.suppress.insert((col, row));
                        }
                    }
                }
            }
        }
        let alpha = self.alpha;
        let headroom = self.headroom;
        let max_tighten = self.max_tighten;
        if let Some(st) = self.cams.get_mut(&cam_id) {
            if !st.frozen && !st.manual {
                let rej_tot: f64 = st.rej.iter().sum();
                let acc_tot: f64 = st.acc.iter().sum();
                if rej_tot >= 5.0 || acc_tot >= 5.0 {
                    let base_p = 0.30;
                    let lo = (base_p - headroom).max(0.0);
                    let mut rej_above = 0.0;
                    let mut acc_low = 0.0;
                    for i in 0..BINS {
                        let edge = (i as f64 + 0.5) / BINS as f64;
                        if edge >= base_p {
                            rej_above += st.rej[i];
                        }
                        if edge >= lo && edge < base_p {
                            acc_low += st.acc[i];
                        }
                    }
                    let p_rej = rej_above / rej_tot.max(1.0);
                    let p_acc = acc_low / acc_tot.max(1.0);
                    let desired =
                        (max_tighten * p_rej - headroom * p_acc).clamp(-headroom, max_tighten);
                    st.person_delta = (1.0 - alpha) * st.person_delta + alpha * desired;
                    st.vehicle_delta = (1.0 - alpha) * st.vehicle_delta + alpha * desired;
                }
            }
        }
    }

    pub fn person_floor(&self, cam_id: i64, base: f32) -> f32 {
        let Some(st) = self.cams.get(&cam_id) else {
            return base;
        };
        if !self.enabled || (!st.manual && st.n_obs < self.min_obs) {
            return base;
        }
        ((base as f64 + st.person_delta).clamp(0.05, 0.95)) as f32
    }

    pub fn vehicle_floor(&self, cam_id: i64, base: f32) -> f32 {
        let Some(st) = self.cams.get(&cam_id) else {
            return base;
        };
        if !self.enabled || (!st.manual && st.n_obs < self.min_obs) {
            return base;
        }
        ((base as f64 + st.vehicle_delta).clamp(0.05, 0.95)) as f32
    }

    pub fn is_suppressed(&self, cam_id: i64, gp: [f64; 2]) -> bool {
        let Some(st) = self.cams.get(&cam_id) else {
            return false;
        };
        if !self.enabled || st.suppress.is_empty() || (!st.manual && st.n_obs < self.min_obs) {
            return false;
        }
        st.suppress.contains(&self.cell(gp))
    }

    pub fn decay(&mut self, now_s: f64) {
        let days = (now_s - self.last_decay) / 86_400.0;
        if days < 1e-3 {
            return;
        }
        self.last_decay = now_s;
        let f = self.decay_per_day.powf(days);
        for st in self.cams.values_mut() {
            for v in &mut st.grid_die {
                *v *= f;
            }
            for v in &mut st.acc {
                *v *= f;
            }
            for v in &mut st.rej {
                *v *= f;
            }
            let gw = self.gw;
            let thr = self.promote_after * 0.6;
            st.suppress.retain(|&(c, r)| st.grid_die[r * gw + c] >= thr);
        }
    }

    pub fn apply_action(
        &mut self,
        action: &str,
        cam_id: Option<i64>,
        person_delta: Option<f64>,
        vehicle_delta: Option<f64>,
    ) {
        let targets: Vec<i64> = match cam_id {
            Some(c) => {
                self.cams
                    .entry(c)
                    .or_insert_with(|| CamState::new(self.gw, self.gh));
                vec![c]
            }
            None => self.cams.keys().copied().collect(),
        };
        for cid in targets {
            let Some(st) = self.cams.get_mut(&cid) else {
                continue;
            };
            match action {
                "reset" => *st = CamState::new(self.gw, self.gh),
                "freeze" => st.frozen = true,
                "unfreeze" => {
                    st.frozen = false;
                    st.manual = false;
                }
                "set" => {
                    if let Some(pd) = person_delta {
                        st.person_delta = pd.clamp(-self.headroom, self.max_tighten);
                    }
                    if let Some(vd) = vehicle_delta {
                        st.vehicle_delta = vd.clamp(-self.headroom, self.max_tighten);
                    }
                    st.manual = true;
                }
                _ => {}
            }
        }
    }

    pub fn snapshot(&self, now_s: f64) -> serde_json::Value {
        let cams: serde_json::Map<String, serde_json::Value> = self
            .cams
            .iter()
            .map(|(&cid, st)| {
                let mut cells: Vec<(usize, usize)> = st.suppress.iter().copied().collect();
                cells.sort();
                (
                    cid.to_string(),
                    serde_json::json!(CamCalibSnapshot {
                        person_delta: (st.person_delta * 10000.0).round() / 10000.0,
                        vehicle_delta: (st.vehicle_delta * 10000.0).round() / 10000.0,
                        frozen: st.frozen,
                        manual: st.manual,
                        n_obs: st.n_obs,
                        suppress_cells: cells,
                        grid: [self.gw, self.gh],
                    }),
                )
            })
            .collect();
        serde_json::json!({
            "version": 1,
            "updated": (now_s * 10.0).round() / 10.0,
            "cams": cams,
        })
    }

    /// Dashboard shape: enabled, grid, and per-camera state including whether
    /// the learned calibration is active for that camera yet.
    pub fn status(&self) -> serde_json::Value {
        let cams: serde_json::Map<String, serde_json::Value> = self
            .cams
            .iter()
            .map(|(&cid, st)| {
                let mut cells: Vec<(usize, usize)> = st.suppress.iter().copied().collect();
                cells.sort();
                (
                    cid.to_string(),
                    serde_json::json!({
                        "person_delta": (st.person_delta * 1000.0).round() / 1000.0,
                        "vehicle_delta": (st.vehicle_delta * 1000.0).round() / 1000.0,
                        "suppress_cells": cells,
                        "frozen": st.frozen,
                        "manual": st.manual,
                        "n_obs": st.n_obs,
                        "applied": st.manual || st.n_obs >= self.min_obs,
                    }),
                )
            })
            .collect();
        serde_json::json!({
            "enabled": self.enabled,
            "grid": [self.gw, self.gh],
            "cams": cams,
        })
    }

    /// Restore persisted deltas/suppression from a `snapshot()` payload.
    pub fn restore(&mut self, payload: &serde_json::Value) {
        let Some(cams) = payload.get("cams").and_then(|v| v.as_object()) else {
            return;
        };
        let gw = self.gw;
        let gh = self.gh;
        for (cid_s, d) in cams {
            let Ok(cid) = cid_s.trim().parse::<i64>() else {
                continue;
            };
            let st = self
                .cams
                .entry(cid)
                .or_insert_with(|| CamState::new(gw, gh));
            st.person_delta = d
                .get("person_delta")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            st.vehicle_delta = d
                .get("vehicle_delta")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            st.frozen = d.get("frozen").and_then(|v| v.as_bool()).unwrap_or(false);
            st.manual = d.get("manual").and_then(|v| v.as_bool()).unwrap_or(false);
            st.n_obs = d.get("n_obs").and_then(|v| v.as_u64()).unwrap_or(0);
            st.suppress = d
                .get("suppress_cells")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|c| {
                            let pair = c.as_array()?;
                            let col = pair.first()?.as_u64()? as usize;
                            let row = pair.get(1)?.as_u64()? as usize;
                            (col < gw && row < gh).then_some((col, row))
                        })
                        .collect()
                })
                .unwrap_or_default();
        }
    }

    pub fn save(&self, path: &Path, now_s: f64) -> std::io::Result<()> {
        if let Some(p) = path.parent() {
            if !p.as_os_str().is_empty() {
                std::fs::create_dir_all(p)?;
            }
        }
        let mut tmp = path.as_os_str().to_os_string();
        tmp.push(".tmp");
        let tmp = std::path::PathBuf::from(tmp);
        std::fs::write(
            &tmp,
            serde_json::to_string_pretty(&self.snapshot(now_s)).unwrap_or_default(),
        )?;
        std::fs::rename(&tmp, path)
    }
}
