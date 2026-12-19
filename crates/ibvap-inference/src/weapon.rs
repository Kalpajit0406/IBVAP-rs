//! Firearm object detector (`weapon_detector.onnx`, imgsz=640) + person
//! containment/wrist association + temporal voting (`weapon.py` parity).
use crate::{build_ort_session_with_fallback, InferError, Provider, ResizePlan};
use ibvap_core::{Config, Letterbox, WeaponHit};
use ndarray::ArrayView4;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct PersonContext {
    pub bbox: [f32; 4],
    pub track_id: i64,
    pub aiming: bool,
    pub wrists: Vec<[f32; 2]>,
}

pub struct WeaponDetector {
    _env: ort::environment::Environment,
    session: ort::session::Session,
    pub imgsz: u32,
    pub max_batch: usize,
    pub min_conf: f32,
    pub confirm_conf: f32,
    pub min_box_area: f32,
    pub max_frame_frac: f32,
    pub max_person_frac: f32,
    pub person_contain_min: f32,
    pub wrist_margin: f32,
    pub hold_hits: usize,
    pub hold_window: usize,
    pub confirm_on_aim: bool,
    pub detect_every: u64,
    pub hit_ttl_s: f64,
    pub provider: Provider,
    pass_no: u64,
    history: HashMap<(i64, i64), VecDeque<(u64, f32)>>,
    fresh_hits: HashMap<(i64, i64), (WeaponHit, f64)>,
    tensor_buf: Vec<f32>,
    plans: HashMap<(u32, u32), Arc<ResizePlan>>,
}

impl WeaponDetector {
    pub fn load(
        weights: &std::path::Path,
        cfg: Option<&Config>,
        max_batch: usize,
        preferred: Provider,
    ) -> Result<Self, InferError> {
        let imgsz = cfg
            .map(|c| c.usize_path(&["weapon", "imgsz"], 640) as u32)
            .unwrap_or(640);
        let min_conf = cfg
            .map(|c| c.f64_path(&["weapon", "min_conf"], 0.30) as f32)
            .unwrap_or(0.30);
        let confirm_conf = cfg
            .map(|c| c.f64_path(&["weapon", "confirm_conf"], 0.40) as f32)
            .unwrap_or(0.40)
            .max(min_conf);
        let hold_hits = cfg
            .map(|c| c.usize_path(&["weapon", "hold_hits"], 2))
            .unwrap_or(2)
            .max(1);
        let hold_window = cfg
            .map(|c| c.usize_path(&["weapon", "hold_window"], 4))
            .unwrap_or(4)
            .max(hold_hits);
        let max_batch = max_batch.max(1);
        let (env, session, actual) =
            build_ort_session_with_fallback(weights, preferred, max_batch, imgsz)?;
        let plane = 3 * imgsz as usize * imgsz as usize;
        Ok(Self {
            _env: env,
            session,
            imgsz,
            max_batch,
            min_conf,
            confirm_conf,
            min_box_area: cfg
                .map(|c| c.f64_path(&["weapon", "min_box_area"], 400.0) as f32)
                .unwrap_or(400.0),
            max_frame_frac: cfg
                .map(|c| c.f64_path(&["weapon", "max_box_frame_frac"], 0.20) as f32)
                .unwrap_or(0.20),
            max_person_frac: cfg
                .map(|c| c.f64_path(&["weapon", "max_box_person_frac"], 0.55) as f32)
                .unwrap_or(0.55),
            person_contain_min: cfg
                .map(|c| c.f64_path(&["weapon", "person_contain_min"], 0.5) as f32)
                .unwrap_or(0.5),
            wrist_margin: cfg
                .map(|c| c.f64_path(&["weapon", "wrist_margin"], 0.12) as f32)
                .unwrap_or(0.12),
            hold_hits,
            hold_window,
            confirm_on_aim: cfg
                .map(|c| c.bool_path(&["weapon", "confirm_on_aim"], true))
                .unwrap_or(true),
            detect_every: cfg
                .map(|c| c.usize_path(&["weapon", "detect_every"], 3) as u64)
                .unwrap_or(3)
                .max(1),
            hit_ttl_s: cfg
                .map(|c| c.f64_path(&["weapon", "hit_ttl_s"], 1.5))
                .unwrap_or(1.5),
            provider: actual,
            pass_no: 0,
            history: HashMap::new(),
            fresh_hits: HashMap::new(),
            tensor_buf: vec![114.0 / 255.0; max_batch * plane],
            plans: HashMap::new(),
        })
    }

    pub fn detect_batch(
        &mut self,
        per_cam: &[(i64, &image::RgbImage, Vec<PersonContext>)],
        tick: u64,
        now_s: f64,
    ) -> Result<HashMap<i64, Vec<WeaponHit>>, InferError> {
        if per_cam.is_empty() {
            return Ok(HashMap::new());
        }
        if !tick.is_multiple_of(self.detect_every) {
            return Ok(self.fresh_by_cam(now_s));
        }

        let sz = self.imgsz as usize;
        let plane = 3 * sz * sz;
        let mut out_by_cam: HashMap<i64, Vec<WeaponHit>> = HashMap::new();
        self.pass_no += 1;

        for chunk in per_cam.chunks(self.max_batch) {
            let n = chunk.len();
            let mut lbs = Vec::with_capacity(n);
            for (idx, (_, img, _)) in chunk.iter().enumerate() {
                let (w, h) = img.dimensions();
                let lb = Letterbox::new(w, h, self.imgsz);
                let plan = self
                    .plans
                    .entry((w, h))
                    .or_insert_with(|| {
                        let nw = (w as f32 * lb.scale).round() as u32;
                        let nh = (h as f32 * lb.scale).round() as u32;
                        Arc::new(ResizePlan::new(w, h, nw, nh))
                    })
                    .clone();
                let (ox, oy) = (lb.pad_x.round() as u32, lb.pad_y.round() as u32);
                plan.letterbox_into(
                    img,
                    self.imgsz,
                    ox,
                    oy,
                    &mut self.tensor_buf[idx * plane..(idx + 1) * plane],
                );
                lbs.push((lb, w, h));
            }

            let (dims, data) = {
                // Always run the full fixed batch (see `fixed_batch_size`) so
                // the CUDA EP does not re-plan kernels as the camera count changes.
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
                (
                    shape.iter().map(|d| *d as usize).collect::<Vec<_>>(),
                    data.to_vec(),
                )
            };

            if let [b, k, 6] = dims.as_slice() {
                for (idx, (cam_id, _, persons)) in chunk.iter().enumerate() {
                    if idx >= *b {
                        break;
                    }
                    let (lb, fw, fh) = lbs[idx];
                    let frame_area = (fw as f32) * (fh as f32);
                    let slice = &data[idx * k * 6..(idx + 1) * k * 6];
                    let mut hits = Vec::new();
                    for r in 0..*k {
                        let row = &slice[r * 6..(r + 1) * 6];
                        let conf = row[4];
                        if conf < self.min_conf {
                            continue;
                        }
                        let bbox = lb.unmap([row[0], row[1], row[2], row[3]], fw, fh);
                        if let Some(hit) =
                            self.classify_box(*cam_id, bbox, conf, frame_area, persons, now_s)
                        {
                            hits.push(hit);
                        }
                    }
                    out_by_cam.insert(*cam_id, hits);
                }
            } else {
                return Err(InferError::Shape(dims));
            }
        }

        // Expire old history windows.
        let oldest = self.pass_no.saturating_sub(self.hold_window as u64);
        self.history.retain(|_, hist| {
            while hist.front().is_some_and(|&(p, _)| p <= oldest) {
                hist.pop_front();
            }
            !hist.is_empty()
        });

        // Fold in still-fresh confirmed hits so overlays do not flicker between passes.
        for (cam_id, fresh) in self.fresh_by_cam(now_s) {
            let entry = out_by_cam.entry(cam_id).or_default();
            for fh in fresh {
                if !entry.iter().any(|h| h.person_track == fh.person_track) {
                    entry.push(fh);
                }
            }
        }
        Ok(out_by_cam)
    }

    fn associate(&self, gbox: [f32; 4], persons: &[PersonContext]) -> i64 {
        let g_area = ((gbox[2] - gbox[0]) * (gbox[3] - gbox[1])).max(1.0);
        let gcx = (gbox[0] + gbox[2]) * 0.5;
        let gcy = (gbox[1] + gbox[3]) * 0.5;
        let mut best_track = -1;
        let mut best_score = 0.0f32;
        for p in persons {
            let [px1, py1, px2, py2] = p.bbox;
            if !(px1 <= gcx && gcx <= px2 && py1 <= gcy && gcy <= py2) {
                continue;
            }
            let gw = (px2 - px1) * 0.10;
            let gh = (py2 - py1) * 0.10;
            let ix = (gbox[2].min(px2 + gw) - gbox[0].max(px1 - gw)).max(0.0);
            let iy = (gbox[3].min(py2 + gh) - gbox[1].max(py1 - gh)).max(0.0);
            let score = ix * iy / g_area;
            if score < self.person_contain_min || score <= best_score {
                continue;
            }
            if !p.wrists.is_empty() {
                let m = (py2 - py1) * self.wrist_margin;
                if !p.wrists.iter().any(|w| {
                    w[0] >= gbox[0] - m
                        && w[0] <= gbox[2] + m
                        && w[1] >= gbox[1] - m
                        && w[1] <= gbox[3] + m
                }) {
                    continue;
                }
            }
            best_track = p.track_id;
            best_score = score;
        }
        best_track
    }

    fn classify_box(
        &mut self,
        cam_id: i64,
        gbox: [f32; 4],
        conf: f32,
        frame_area: f32,
        persons: &[PersonContext],
        now_s: f64,
    ) -> Option<WeaponHit> {
        let area = (gbox[2] - gbox[0]).max(0.0) * (gbox[3] - gbox[1]).max(0.0);
        if area < self.min_box_area || area > self.max_frame_frac * frame_area {
            return None;
        }
        let ptrack = self.associate(gbox, persons);
        let mut aiming = false;
        if ptrack >= 0 {
            if let Some(holder) = persons.iter().find(|p| p.track_id == ptrack) {
                let p_area = ((holder.bbox[2] - holder.bbox[0])
                    * (holder.bbox[3] - holder.bbox[1]))
                    .max(1.0);
                if area > self.max_person_frac * p_area {
                    return None;
                }
                aiming = holder.aiming;
            }
        }
        let mut confirmed = false;
        if ptrack >= 0 {
            let key = (cam_id, ptrack);
            let hist = self.history.entry(key).or_default();
            if let Some(last) = hist.back_mut() {
                if last.0 == self.pass_no {
                    last.1 = last.1.max(conf);
                } else {
                    hist.push_back((self.pass_no, conf));
                }
            } else {
                hist.push_back((self.pass_no, conf));
            }
            let oldest = self.pass_no.saturating_sub(self.hold_window as u64);
            while hist.front().is_some_and(|&(p, _)| p <= oldest) {
                hist.pop_front();
            }
            let voted =
                hist.len() >= self.hold_hits && hist.iter().any(|&(_, c)| c >= self.confirm_conf);
            confirmed = voted || (self.confirm_on_aim && aiming);
        }
        let hit = WeaponHit {
            bbox: gbox,
            conf,
            cls_name: "gun".to_string(),
            person_track: ptrack,
            confirmed,
        };
        if confirmed && ptrack >= 0 {
            self.fresh_hits
                .insert((cam_id, ptrack), (hit.clone(), now_s));
        }
        Some(hit)
    }

    fn fresh_by_cam(&mut self, now_s: f64) -> HashMap<i64, Vec<WeaponHit>> {
        self.fresh_hits
            .retain(|_, (_, ts)| now_s - *ts <= self.hit_ttl_s);
        let mut out: HashMap<i64, Vec<WeaponHit>> = HashMap::new();
        for (&(cam_id, _), (hit, _)) in &self.fresh_hits {
            out.entry(cam_id).or_default().push(hit.clone());
        }
        out
    }
}
