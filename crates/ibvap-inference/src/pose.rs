//! Pose estimation (`yolo26n-pose.onnx`, imgsz=256, output `[B, 300, 57]`)
//! and skeleton geometry anomaly classification (`posture.py` parity).
use crate::{build_ort_session_with_fallback, InferError, Provider, ResizePlan};
use ibvap_core::{Config, PostureFlags};
use ndarray::ArrayView4;
use std::collections::{HashMap, HashSet, VecDeque};

// COCO 17-keypoint indices
pub const NOSE: usize = 0;
pub const L_EYE: usize = 1;
pub const R_EYE: usize = 2;
pub const L_EAR: usize = 3;
pub const R_EAR: usize = 4;
pub const L_SHLDR: usize = 5;
pub const R_SHLDR: usize = 6;
pub const L_ELBOW: usize = 7;
pub const R_ELBOW: usize = 8;
pub const L_WRIST: usize = 9;
pub const R_WRIST: usize = 10;
pub const L_HIP: usize = 11;
pub const R_HIP: usize = 12;
pub const L_KNEE: usize = 13;
pub const R_KNEE: usize = 14;
pub const L_ANKLE: usize = 15;
pub const R_ANKLE: usize = 16;

pub const SKELETON_EDGES: &[(usize, usize)] = &[
    (NOSE, L_EYE),
    (NOSE, R_EYE),
    (L_EYE, L_EAR),
    (R_EYE, R_EAR),
    (L_SHLDR, R_SHLDR),
    (L_SHLDR, L_ELBOW),
    (R_SHLDR, R_ELBOW),
    (L_ELBOW, L_WRIST),
    (R_ELBOW, R_WRIST),
    (L_SHLDR, L_HIP),
    (R_SHLDR, R_HIP),
    (L_HIP, R_HIP),
    (L_HIP, L_KNEE),
    (R_HIP, R_KNEE),
    (L_KNEE, L_ANKLE),
    (R_KNEE, R_ANKLE),
];

pub type Keypoints17 = [[f32; 3]; 17];
pub type PoseCropMap = HashMap<(i64, i64), Keypoints17>;
type DebounceMap = HashMap<(i64, i64), HashMap<&'static str, (u32, u32, bool)>>;

pub struct PoseEstimator {
    _env: ort::environment::Environment,
    session: ort::session::Session,
    pub imgsz: u32,
    pub kp_conf: f32,
    pub max_batch: usize,
    pub provider: Provider,
    tensor_buf: Vec<f32>,
}

impl PoseEstimator {
    pub fn load(
        weights: &std::path::Path,
        cfg: Option<&Config>,
        preferred: Provider,
    ) -> Result<Self, InferError> {
        let imgsz = cfg
            .map(|c| c.usize_path(&["pose", "imgsz"], 256) as u32)
            .unwrap_or(256);
        let kp_conf = cfg
            .map(|c| c.f64_path(&["pose", "kp_conf"], 0.5) as f32)
            .unwrap_or(0.5);
        let max_batch = cfg
            .map(|c| c.usize_path(&["pose", "max_batch"], 24))
            .unwrap_or(24)
            .max(1);
        let (env, session, actual) =
            build_ort_session_with_fallback(weights, preferred, max_batch, imgsz)?;
        let plane = 3 * imgsz as usize * imgsz as usize;
        Ok(Self {
            _env: env,
            session,
            imgsz,
            kp_conf,
            max_batch,
            provider: actual,
            tensor_buf: vec![0.0; max_batch * plane],
        })
    }

    /// Run batched pose inference on `(cam_id, track_id, bbox_xyxy)` person crops.
    pub fn infer_crops(
        &mut self,
        items: &[(i64, i64, &image::RgbImage, [f32; 4])],
    ) -> Result<PoseCropMap, InferError> {
        let mut out = HashMap::new();
        if items.is_empty() {
            return Ok(out);
        }
        let s = self.imgsz;
        let sz = s as usize;
        let plane = 3 * sz * sz;

        for chunk in items.chunks(self.max_batch) {
            let n = chunk.len();
            let mut meta = Vec::with_capacity(n);
            for (idx, (cam_id, tid, frame, bbox)) in chunk.iter().enumerate() {
                let (fw, fh) = frame.dimensions();
                let cx1 = (bbox[0].floor() as i64).clamp(0, fw as i64) as u32;
                let cy1 = (bbox[1].floor() as i64).clamp(0, fh as i64) as u32;
                let cx2 = (bbox[2].ceil() as i64).clamp(0, fw as i64) as u32;
                let cy2 = (bbox[3].ceil() as i64).clamp(0, fh as i64) as u32;
                if cx2 <= cx1 + 1 || cy2 <= cy1 + 1 {
                    meta.push(None);
                    continue;
                }
                let crop =
                    image::imageops::crop_imm(*frame, cx1, cy1, cx2 - cx1, cy2 - cy1).to_image();
                let (cw, ch) = crop.dimensions();
                let plan = ResizePlan::new(cw, ch, s, s);
                plan.stretch_into_nchw(&crop, &mut self.tensor_buf[idx * plane..(idx + 1) * plane]);
                meta.push(Some((
                    *cam_id,
                    *tid,
                    cx1 as f32,
                    cy1 as f32,
                    cw as f32 / s as f32,
                    ch as f32 / s as f32,
                )));
            }

            // Always run the full fixed batch so CUDA never re-plans cuDNN
            // kernels for a different person count (see `fixed_batch_size`).
            let nb = crate::fixed_batch_size(n, self.max_batch);
            let view = ArrayView4::from_shape((nb, 3, sz, sz), &self.tensor_buf[..nb * plane])
                .map_err(|e| InferError::Ort(e.to_string()))?;
            let input = ort::value::TensorRef::from_array_view(view)
                .map_err(|e| InferError::Ort(e.to_string()))?;
            let outputs = self
                .session
                .run(ort::inputs![input])
                .map_err(|e| InferError::Ort(e.to_string()))?;
            let (shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| InferError::Ort(e.to_string()))?;
            let dims: Vec<usize> = shape.iter().map(|d| *d as usize).collect();

            match dims.as_slice() {
                [b, k, 57] => {
                    for (idx, m) in meta.iter().enumerate() {
                        let Some((cam_id, tid, ox, oy, sx, sy)) = *m else {
                            continue;
                        };
                        if idx >= *b {
                            break;
                        }
                        let slice = &data[idx * k * 57..(idx + 1) * k * 57];
                        // Pick highest-confidence person detection in this crop.
                        let mut best_row: Option<&[f32]> = None;
                        let mut best_score = 0.25f32;
                        for r in 0..*k {
                            let row = &slice[r * 57..(r + 1) * 57];
                            if row[4] > best_score {
                                best_score = row[4];
                                best_row = Some(row);
                            }
                        }
                        if let Some(row) = best_row {
                            let mut kp = [[0.0f32; 3]; 17];
                            for j in 0..17 {
                                let x = row[6 + j * 3] * sx + ox;
                                let y = row[6 + j * 3 + 1] * sy + oy;
                                let v = row[6 + j * 3 + 2];
                                if v >= self.kp_conf {
                                    kp[j] = [x, y, v];
                                }
                            }
                            out.insert((cam_id, tid), kp);
                        }
                    }
                }
                other => return Err(InferError::Shape(other.to_vec())),
            }
        }
        Ok(out)
    }
}

/// Stateful per-track skeleton geometry classifier (`posture.py` PoseClassifier port).
#[derive(Debug, Clone)]
pub struct PoseClassifier {
    pub lying_ratio: f32,
    pub lying_torso_deg: f32,
    pub crouch_knee_ratio: f32,
    pub crouch_hip_ratio: f32,
    pub crouch_knee_soft: f32,
    pub scan_window: usize,
    pub scan_std_ratio: f32,
    pub scan_min_facing: f32,
    pub arms_up_margin: f32,
    pub arms_up_both: bool,
    pub min_visible_kp: usize,
    pub min_skeleton_px: f32,
    pub hold_frames: u32,
    pub release_frames: u32,
    pub aim_band_above: f32,
    pub aim_band_below: f32,
    pub aim_wrist_sep: f32,
    pub aim_wrist_level: f32,
    pub aim_center_margin: f32,
    pub aim_wrist_above_hip: f32,
    pub aim_hold_frames: u32,

    yaw_history: HashMap<(i64, i64), VecDeque<f32>>,
    height_baseline: HashMap<(i64, i64), f32>,
    aim_streak: HashMap<(i64, i64), u32>,
    debounce: DebounceMap,
}

impl Default for PoseClassifier {
    fn default() -> Self {
        Self::from_config(None)
    }
}

impl PoseClassifier {
    pub fn from_config(cfg: Option<&Config>) -> Self {
        let f = |k: &str, d: f32| {
            cfg.map(|c| c.f64_path(&["pose", k], d as f64) as f32)
                .unwrap_or(d)
        };
        let u = |k: &str, d: usize| cfg.map(|c| c.usize_path(&["pose", k], d)).unwrap_or(d);
        let b = |k: &str, d: bool| cfg.map(|c| c.bool_path(&["pose", k], d)).unwrap_or(d);
        Self {
            lying_ratio: f("lying_ratio", 0.45),
            lying_torso_deg: f("lying_torso_deg", 55.0),
            crouch_knee_ratio: f("crouch_knee_ratio", 0.35),
            crouch_hip_ratio: f("crouch_ratio", 0.60),
            crouch_knee_soft: f("crouch_knee_soft", 0.60),
            scan_window: u("scan_window", 12).max(4),
            scan_std_ratio: f("scan_std_ratio", 0.22),
            scan_min_facing: f("scan_min_facing", 0.30),
            arms_up_margin: f("arms_up_margin_ratio", 0.12),
            arms_up_both: b("arms_up_both", true),
            min_visible_kp: u("min_visible_kp", 9),
            min_skeleton_px: f("min_skeleton_px", 70.0),
            hold_frames: (u("hold_frames", 3) as u32).max(1),
            release_frames: u("release_frames", 2) as u32,
            aim_band_above: f("aim_band_above", 0.60),
            aim_band_below: f("aim_band_below", 0.55),
            aim_wrist_sep: f("aim_wrist_sep", 0.85),
            aim_wrist_level: f("aim_wrist_level", 0.60),
            aim_center_margin: f("aim_center_margin", 0.55),
            aim_wrist_above_hip: f("aim_wrist_above_hip", 0.10),
            aim_hold_frames: (u("aim_hold_frames", 3) as u32).max(1),
            yaw_history: HashMap::new(),
            height_baseline: HashMap::new(),
            aim_streak: HashMap::new(),
            debounce: HashMap::new(),
        }
    }

    fn settle(&mut self, key: (i64, i64), name: &'static str, raw: bool) -> bool {
        let states = self.debounce.entry(key).or_default();
        let (on, off, active) = states.get(name).copied().unwrap_or((0, 0, false));
        let (on2, off2, active2) = if raw {
            let n = on + 1;
            (n, 0, active || n >= self.hold_frames)
        } else {
            let n = off + 1;
            (
                0,
                n,
                if n > self.release_frames {
                    false
                } else {
                    active
                },
            )
        };
        states.insert(name, (on2, off2, active2));
        active2
    }

    pub fn classify(&mut self, cam_id: i64, track_id: i64, kp: &[[f32; 3]; 17]) -> PostureFlags {
        let key = (cam_id, track_id);
        let mut flags = PostureFlags {
            track_id,
            keypoints: Some(*kp),
            ..Default::default()
        };
        let pt = |i: usize| -> Option<(f32, f32)> {
            if kp[i][2] > 0.0 {
                Some((kp[i][0], kp[i][1]))
            } else {
                None
            }
        };
        let mid = |a: usize, b: usize| -> Option<(f32, f32)> {
            match (pt(a), pt(b)) {
                (Some(pa), Some(pb)) => Some(((pa.0 + pb.0) * 0.5, (pa.1 + pb.1) * 0.5)),
                (Some(p), None) | (None, Some(p)) => Some(p),
                (None, None) => None,
            }
        };

        let visible: Vec<[f32; 3]> = kp.iter().copied().filter(|j| j[2] > 0.0).collect();
        let (min_x, max_x, min_y, max_y) = if visible.is_empty() {
            (0.0, 0.0, 0.0, 0.0)
        } else {
            visible.iter().fold(
                (f32::MAX, f32::MIN, f32::MAX, f32::MIN),
                |(x0, x1, y0, y1), j| (x0.min(j[0]), x1.max(j[0]), y0.min(j[1]), y1.max(j[1])),
            )
        };
        let kp_w = (max_x - min_x).max(0.0);
        let kp_h = (max_y - min_y).max(0.0);
        let reliable =
            visible.len() >= self.min_visible_kp && kp_w.max(kp_h) >= self.min_skeleton_px;

        let shoulders = mid(L_SHLDR, R_SHLDR);
        let hips = mid(L_HIP, R_HIP);
        let knees = mid(L_KNEE, R_KNEE);
        let nose = pt(NOSE);
        let l_wrist = pt(L_WRIST);
        let r_wrist = pt(R_WRIST);
        let l_shldr = pt(L_SHLDR);
        let r_shldr = pt(R_SHLDR);

        let torso = match (shoulders, hips) {
            (Some(s), Some(h)) => Some(((h.0 - s.0).hypot(h.1 - s.1)).max(1.0)),
            _ => None,
        };
        let sh_w = match (l_shldr, r_shldr) {
            (Some(l), Some(r)) => Some((l.0 - r.0).abs()),
            _ => None,
        };

        // Rule 1: Lying
        let mut raw_lying = false;
        if reliable {
            if let (Some(s), Some(h)) = (shoulders, hips) {
                let dx = (h.0 - s.0).abs();
                let dy = (h.1 - s.1).abs();
                let tilt = dx.atan2(dy.max(1e-3)).to_degrees();
                let flat = kp_w > 1.0 && (kp_h / kp_w) < self.lying_ratio;
                raw_lying = tilt > self.lying_torso_deg && flat;
            }
        }
        flags.lying = self.settle(key, "lying", raw_lying);

        // Rule 2: Crouching
        let mut raw_crouch = false;
        let ankles: Vec<(f32, f32)> = [pt(L_ANKLE), pt(R_ANKLE)].into_iter().flatten().collect();
        let both_legs = [L_HIP, R_HIP, L_KNEE, R_KNEE]
            .iter()
            .all(|&j| pt(j).is_some());
        if reliable && !flags.lying {
            if let (Some(t), Some(k), Some(s), Some(h)) = (torso, knees, shoulders, hips) {
                let knee_drop = k.1 - h.1;
                let upright = knee_drop > 0.7 * t && (h.0 - s.0).abs() < 0.5 * t;
                if upright {
                    let prev = self.height_baseline.get(&key).copied();
                    let next = prev.map_or(t, |p| 0.8 * p + 0.2 * t);
                    self.height_baseline.insert(key, next);
                }
                let baseline = self.height_baseline.get(&key).copied();
                let folded = both_legs
                    && !ankles.is_empty()
                    && ankles.iter().all(|a| a.1 > k.1 + 0.25 * t)
                    && knee_drop < self.crouch_knee_ratio * t;
                let compressed = baseline
                    .map(|bl| {
                        t < bl * self.crouch_hip_ratio && knee_drop < self.crouch_knee_soft * bl
                    })
                    .unwrap_or(false);
                raw_crouch = folded || compressed;
            }
        }
        flags.crouching = self.settle(key, "crouching", raw_crouch);

        // Rule 3: Vigorous head scan
        let mut raw_scan = false;
        if reliable {
            if let (Some(n), Some(s), Some(sw), Some(t)) = (nose, shoulders, sh_w, torso) {
                if sw >= self.scan_min_facing * t && sw > 1e-3 {
                    let hist = self.yaw_history.entry(key).or_default();
                    if hist.len() >= self.scan_window {
                        hist.pop_front();
                    }
                    hist.push_back((n.0 - s.0) / sw);
                    if hist.len() >= (self.scan_window / 2).max(4) {
                        let mean = hist.iter().sum::<f32>() / hist.len() as f32;
                        let var = hist.iter().map(|v| (v - mean).powi(2)).sum::<f32>()
                            / hist.len() as f32;
                        raw_scan = var.sqrt() > self.scan_std_ratio;
                    }
                }
            }
        }
        flags.vigorous = self.settle(key, "vigorous", raw_scan);

        // Rule 4: Arms raised
        let mut raw_arms = false;
        if reliable && (l_shldr.is_some() || r_shldr.is_some()) {
            let scale = torso.or_else(|| sh_w.map(|sw| sw * 1.6)).unwrap_or(40.0);
            let margin = self.arms_up_margin * scale;
            let up_l = matches!((l_wrist, l_shldr), (Some(w), Some(s)) if w.1 < s.1 - margin);
            let up_r = matches!((r_wrist, r_shldr), (Some(w), Some(s)) if w.1 < s.1 - margin);
            raw_arms = if self.arms_up_both {
                up_l && up_r
            } else {
                up_l || up_r
            };
        }
        flags.arms_up = self.settle(key, "arms_up", raw_arms);

        // Rule 5: Weapon-ready AIM posture
        let mut raw_aim = false;
        if !flags.lying {
            if let (Some(lw), Some(rw), Some(ls), Some(rs)) = (l_wrist, r_wrist, l_shldr, r_shldr) {
                let sh_y = (ls.1 + rs.1) * 0.5;
                let sh_xmin = ls.0.min(rs.0);
                let sh_xmax = ls.0.max(rs.0);
                let sh_width = (sh_xmax - sh_xmin).max(20.0);
                let hip_y = hips.map(|h| h.1).unwrap_or(sh_y + sh_width * 2.0);
                let body_h = (hip_y - sh_y).abs().max(30.0);

                let band_top = sh_y - body_h * self.aim_band_above;
                let band_bot = sh_y + body_h * self.aim_band_below;
                let wrist_avg_y = (lw.1 + rw.1) * 0.5;
                let m = sh_width * self.aim_center_margin;

                let in_band = wrist_avg_y >= band_top && wrist_avg_y <= band_bot;
                let wrists_level = (lw.1 - rw.1).abs() < sh_width * self.aim_wrist_level;
                let wrists_close = (lw.0 - rw.0).abs() < sh_width * self.aim_wrist_sep;
                let wrists_centred = lw.0 >= sh_xmin - m
                    && lw.0 <= sh_xmax + m
                    && rw.0 >= sh_xmin - m
                    && rw.0 <= sh_xmax + m;
                let off_thighs = lw.1 < hip_y - body_h * self.aim_wrist_above_hip
                    && rw.1 < hip_y - body_h * self.aim_wrist_above_hip;
                let elbows: Vec<(f32, f32)> =
                    [pt(L_ELBOW), pt(R_ELBOW)].into_iter().flatten().collect();
                let arms_engaged = if elbows.is_empty() {
                    true
                } else {
                    elbows.iter().any(|e| e.1 <= sh_y + body_h * 0.55)
                };
                raw_aim = in_band
                    && wrists_level
                    && wrists_close
                    && wrists_centred
                    && off_thighs
                    && arms_engaged;
            }
        }
        let streak = if raw_aim {
            self.aim_streak.get(&key).copied().unwrap_or(0) + 1
        } else {
            0
        };
        self.aim_streak.insert(key, streak);
        flags.chest_aim = streak >= self.aim_hold_frames;
        flags
    }

    pub fn flush_missing(&mut self, cam_id: i64, live_tracks: &HashSet<i64>) {
        self.yaw_history
            .retain(|&(c, t), _| c != cam_id || live_tracks.contains(&t));
        self.height_baseline
            .retain(|&(c, t), _| c != cam_id || live_tracks.contains(&t));
        self.aim_streak
            .retain(|&(c, t), _| c != cam_id || live_tracks.contains(&t));
        self.debounce
            .retain(|&(c, t), _| c != cam_id || live_tracks.contains(&t));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aim_posture_requires_hold_frames() {
        let mut clf = PoseClassifier::default();
        let mut kp = [[0.0f32; 3]; 17];
        // Upright person facing camera, wrists held close together in front of chest.
        kp[NOSE] = [200.0, 100.0, 0.9];
        kp[L_SHLDR] = [170.0, 150.0, 0.9];
        kp[R_SHLDR] = [230.0, 150.0, 0.9];
        kp[L_ELBOW] = [175.0, 185.0, 0.9];
        kp[R_ELBOW] = [225.0, 185.0, 0.9];
        kp[L_WRIST] = [195.0, 165.0, 0.9];
        kp[R_WRIST] = [205.0, 165.0, 0.9];
        kp[L_HIP] = [180.0, 260.0, 0.9];
        kp[R_HIP] = [220.0, 260.0, 0.9];
        kp[L_KNEE] = [180.0, 340.0, 0.9];
        kp[R_KNEE] = [220.0, 340.0, 0.9];
        kp[L_ANKLE] = [180.0, 420.0, 0.9];
        kp[R_ANKLE] = [220.0, 420.0, 0.9];

        assert!(!clf.classify(0, 1, &kp).chest_aim);
        assert!(!clf.classify(0, 1, &kp).chest_aim);
        assert!(clf.classify(0, 1, &kp).chest_aim);
    }
}
