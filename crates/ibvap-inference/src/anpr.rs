//! Two-stage ANPR: YOLO plate detector (`license_plate_detector.onnx`, imgsz=320)
//! + `fast-plate-ocr` ONNX (`cct_s_v2_global.onnx`, NHWC uint8 `[B, 64, 128, 3]`)
//! + Indian registration grammar decoder & multi-frame probability fusion (`anpr.py` parity).
use crate::{build_ort_session_with_fallback, crop_rgb, InferError, Provider, ResizePlan};
use ibvap_core::{Config, Letterbox, PlateReading};
use ndarray::ArrayView4;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

pub const IN_STATES: &[&str] = &[
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN", "GA", "GJ", "HP", "HR", "JH", "JK",
    "KA", "KL", "LA", "LD", "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "OR", "PB", "PY", "RJ", "SK",
    "TG", "TN", "TR", "TS", "UK", "UP", "WB",
];

#[derive(Debug, Clone, Deserialize)]
pub struct PlateOcrConfig {
    pub max_plate_slots: usize,
    pub alphabet: String,
    pub pad_char: char,
    pub img_height: u32,
    pub img_width: u32,
    #[serde(default)]
    pub image_color_mode: String,
}

impl Default for PlateOcrConfig {
    fn default() -> Self {
        Self {
            max_plate_slots: 10,
            alphabet: "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_".to_string(),
            pad_char: '_',
            img_height: 64,
            img_width: 128,
            image_color_mode: "rgb".to_string(),
        }
    }
}

pub fn edit_distance(a: &str, b: &str) -> usize {
    let ab: Vec<char> = a.chars().collect();
    let bb: Vec<char> = b.chars().collect();
    let mut d: Vec<usize> = (0..=bb.len()).collect();
    for &ca in &ab {
        let mut prev = d[0];
        d[0] += 1;
        for (j, &cb) in bb.iter().enumerate() {
            let tmp = d[j + 1];
            d[j + 1] = if ca == cb {
                prev
            } else {
                1 + prev.min(d[j]).min(d[j + 1])
            };
            prev = tmp;
        }
    }
    d[bb.len()]
}

#[derive(Debug, Clone)]
pub struct DecodedPlate {
    pub text: String,
    pub geo_conf: f32,
    pub min_char_conf: f32,
    pub aligned_seq: Vec<Vec<f32>>,
}

#[derive(Debug, Clone)]
struct TrackRead {
    text: String,
    conf: f32,
    seq: Vec<Vec<f32>>,
}

pub struct AnprEngine {
    _det_env: ort::environment::Environment,
    det_session: ort::session::Session,
    _ocr_env: ort::environment::Environment,
    ocr_session: ort::session::Session,
    ocr_cfg: PlateOcrConfig,
    alphabet: Vec<char>,
    pad_idx: usize,
    letter_indices: Vec<usize>,
    digit_indices: Vec<usize>,
    state_pairs: Vec<(usize, usize)>,

    pub region: String,
    pub yolo_conf: f32,
    pub ocr_min_conf: f32,
    pub min_plate_area: f32,
    pub min_plate_width: f32,
    pub detect_every: u64,
    pub cooldown_s: f64,
    pub plate_imgsz: u32,
    pub max_boxes: usize,
    pub plate_pad_x: f32,
    pub plate_pad_y: f32,
    pub read_min_conf: f32,
    pub confirm_conf: f32,
    pub confirm_share: f32,
    pub drop_max: f32,
    pub dup_window: f64,
    pub two_line_ratio: f32,
    pub ocr_bgr: bool,
    pub confirm_reads: usize,
    pub single_read_conf: f32,
    pub stop_after_reads: usize,
    pub vote_max: usize,
    pub provider: Provider,

    det_buf: Vec<f32>,
    det_plans: HashMap<(u32, u32), Arc<ResizePlan>>,
    reads: HashMap<(i64, i64), Vec<TrackRead>>,
    plates: HashMap<(i64, i64), PlateReading>,
    recent_confirmed: HashMap<i64, Vec<(String, i64, f64)>>,
    pub plates_detected: u64,
    pub ocr_runs: u64,
    pub valid_reads: u64,
}

impl AnprEngine {
    pub fn load(
        det_weights: &std::path::Path,
        ocr_weights: &std::path::Path,
        ocr_cfg_path: &std::path::Path,
        cfg: Option<&Config>,
        preferred: Provider,
    ) -> Result<Self, InferError> {
        let plate_imgsz = cfg
            .map(|c| c.usize_path(&["anpr", "plate_imgsz"], 320) as u32)
            .unwrap_or(320);
        let ocr_cfg: PlateOcrConfig = std::fs::read_to_string(ocr_cfg_path)
            .ok()
            .and_then(|t| serde_yaml::from_str(&t).ok())
            .unwrap_or_default();

        let (det_env, det_session, actual) =
            build_ort_session_with_fallback(det_weights, preferred, 8, plate_imgsz)?;
        // Small 5 MB OCR model runs cleanly on CUDA or CPU without TRT engine build overhead.
        let ocr_pref = match preferred {
            Provider::Cpu => Provider::Cpu,
            _ => Provider::Cuda,
        };
        let (ocr_env, ocr_session, _) =
            build_ort_session_with_fallback(ocr_weights, ocr_pref, 8, ocr_cfg.img_width)?;

        let alphabet: Vec<char> = ocr_cfg.alphabet.chars().collect();
        let pad_idx = alphabet
            .iter()
            .position(|&c| c == ocr_cfg.pad_char)
            .unwrap_or(alphabet.len().saturating_sub(1));
        let letter_indices: Vec<usize> = alphabet
            .iter()
            .enumerate()
            .filter(|(_, c)| c.is_ascii_alphabetic())
            .map(|(i, _)| i)
            .collect();
        let digit_indices: Vec<usize> = alphabet
            .iter()
            .enumerate()
            .filter(|(_, c)| c.is_ascii_digit())
            .map(|(i, _)| i)
            .collect();
        let state_pairs: Vec<(usize, usize)> = IN_STATES
            .iter()
            .filter_map(|st| {
                let mut cs = st.chars();
                let c1 = cs.next()?;
                let c2 = cs.next()?;
                let a = alphabet.iter().position(|&c| c == c1)?;
                let b = alphabet.iter().position(|&c| c == c2)?;
                Some((a, b))
            })
            .collect();

        let confirm_reads = cfg
            .map(|c| c.usize_path(&["anpr", "confirm_min_reads"], 2))
            .unwrap_or(2)
            .max(1);
        let stop_after_reads = cfg
            .map(|c| c.usize_path(&["anpr", "stop_after_confirmed_reads"], 3))
            .unwrap_or(3)
            .max(confirm_reads);
        let ocr_color = cfg
            .map(|c| c.str_path(&["anpr", "ocr_color"], "bgr"))
            .unwrap_or_else(|| "bgr".into());
        let plane = 3 * plate_imgsz as usize * plate_imgsz as usize;

        Ok(Self {
            _det_env: det_env,
            det_session,
            _ocr_env: ocr_env,
            ocr_session,
            ocr_cfg,
            alphabet,
            pad_idx,
            letter_indices,
            digit_indices,
            state_pairs,
            region: cfg
                .map(|c| c.str_path(&["anpr", "region"], "IN"))
                .unwrap_or_else(|| "IN".into())
                .to_uppercase(),
            yolo_conf: cfg
                .map(|c| c.f64_path(&["anpr", "yolo_conf"], 0.15) as f32)
                .unwrap_or(0.15),
            ocr_min_conf: cfg
                .map(|c| c.f64_path(&["anpr", "ocr_min_conf"], 0.20) as f32)
                .unwrap_or(0.20),
            min_plate_area: cfg
                .map(|c| c.f64_path(&["anpr", "min_plate_area"], 300.0) as f32)
                .unwrap_or(300.0),
            min_plate_width: cfg
                .map(|c| c.f64_path(&["anpr", "min_plate_width"], 28.0) as f32)
                .unwrap_or(28.0),
            detect_every: cfg
                .map(|c| c.usize_path(&["anpr", "plate_detect_every"], 1) as u64)
                .unwrap_or(1)
                .max(1),
            cooldown_s: cfg
                .map(|c| c.f64_path(&["anpr", "cooldown_s"], 8.0))
                .unwrap_or(8.0),
            plate_imgsz,
            max_boxes: cfg
                .map(|c| c.usize_path(&["anpr", "max_plates_per_vehicle"], 2))
                .unwrap_or(2)
                .max(1),
            plate_pad_x: cfg
                .map(|c| c.f64_path(&["anpr", "plate_pad_x"], 0.10) as f32)
                .unwrap_or(0.10),
            plate_pad_y: cfg
                .map(|c| c.f64_path(&["anpr", "plate_pad_y"], 0.08) as f32)
                .unwrap_or(0.08),
            read_min_conf: cfg
                .map(|c| c.f64_path(&["anpr", "read_min_conf"], 0.45) as f32)
                .unwrap_or(0.45),
            confirm_conf: cfg
                .map(|c| c.f64_path(&["anpr", "confirm_min_conf"], 0.50) as f32)
                .unwrap_or(0.50),
            confirm_share: cfg
                .map(|c| c.f64_path(&["anpr", "confirm_min_share"], 0.50) as f32)
                .unwrap_or(0.50),
            drop_max: cfg
                .map(|c| c.f64_path(&["anpr", "edge_drop_max_conf"], 0.60) as f32)
                .unwrap_or(0.60),
            dup_window: cfg
                .map(|c| c.f64_path(&["anpr", "near_duplicate_window_s"], 30.0))
                .unwrap_or(30.0),
            two_line_ratio: cfg
                .map(|c| c.f64_path(&["anpr", "two_line_ratio"], 0.42) as f32)
                .unwrap_or(0.42),
            ocr_bgr: ocr_color.eq_ignore_ascii_case("bgr"),
            confirm_reads,
            single_read_conf: cfg
                .map(|c| c.f64_path(&["anpr", "single_read_min_char_conf"], 0.97) as f32)
                .unwrap_or(0.97),
            stop_after_reads,
            vote_max: cfg
                .map(|c| c.usize_path(&["anpr", "vote_max_reads"], 12))
                .unwrap_or(12)
                .max(3),
            provider: actual,
            det_buf: vec![114.0 / 255.0; 16 * plane],
            det_plans: HashMap::new(),
            reads: HashMap::new(),
            plates: HashMap::new(),
            recent_confirmed: HashMap::new(),
            plates_detected: 0,
            ocr_runs: 0,
            valid_reads: 0,
        })
    }

    pub fn is_settled(&self, cam_id: i64, track_id: i64, now_s: f64) -> bool {
        if let Some(r) = self.plates.get(&(cam_id, track_id)) {
            return r.confirmed
                && r.reads >= self.stop_after_reads
                && (now_s - r.ts) < self.cooldown_s;
        }
        false
    }

    pub fn reading(&self, cam_id: i64, track_id: i64) -> Option<&PlateReading> {
        self.plates.get(&(cam_id, track_id))
    }

    pub fn readings_for_cam(
        &self,
        cam_id: i64,
        max_age_s: f64,
        now_s: f64,
    ) -> HashMap<i64, PlateReading> {
        self.plates
            .iter()
            .filter(|(&(c, _), r)| c == cam_id && (now_s - r.ts) <= max_age_s)
            .map(|(&(_, tid), r)| (tid, r.clone()))
            .collect()
    }

    pub fn flush_track(&mut self, cam_id: i64, track_id: i64) {
        self.plates.remove(&(cam_id, track_id));
        self.reads.remove(&(cam_id, track_id));
    }

    /// Run stage 1 (plate detection on vehicle crops) + stage 2 (plate OCR + fusion).
    /// `items`: `(cam_id, track_id, frame, vehicle_bbox)`.
    pub fn process_vehicles(
        &mut self,
        items: &[(i64, i64, &image::RgbImage, [f32; 4])],
        now_s: f64,
    ) -> Result<Vec<PlateReading>, InferError> {
        let mut updated = Vec::new();
        if items.is_empty() {
            return Ok(updated);
        }
        let imgsz = self.plate_imgsz;
        let sz = imgsz as usize;
        let plane = 3 * sz * sz;

        // Build vehicle crops
        let mut crops = Vec::new();
        for &(cam_id, tid, frame, bbox) in items {
            if self.is_settled(cam_id, tid, now_s) {
                continue;
            }
            let (fw, fh) = frame.dimensions();
            let bw = (bbox[2] - bbox[0]).max(1.0);
            let bh = (bbox[3] - bbox[1]).max(1.0);
            let px = (bw * 0.06).max(8.0);
            let py = (bh * 0.06).max(8.0);
            let padded = [
                (bbox[0] - px).max(0.0),
                (bbox[1] - py).max(0.0),
                (bbox[2] + px).min(fw as f32),
                (bbox[3] + py).min(fh as f32),
            ];
            if let Some(crop) = crop_rgb(frame, padded) {
                if crop.width() >= 24 && crop.height() >= 24 {
                    crops.push((cam_id, tid, frame, padded[0], padded[1], crop));
                }
            }
        }
        if crops.is_empty() {
            return Ok(updated);
        }

        let mut ocr_jobs: Vec<(i64, i64, image::RgbImage, [f32; 4])> = Vec::new();
        for chunk in crops.chunks(16) {
            let n = chunk.len();
            let mut lbs = Vec::with_capacity(n);
            for (idx, (_, _, _, _, _, crop)) in chunk.iter().enumerate() {
                let (w, h) = crop.dimensions();
                let lb = Letterbox::new(w, h, imgsz);
                let plan = self
                    .det_plans
                    .entry((w, h))
                    .or_insert_with(|| {
                        let nw = (w as f32 * lb.scale).round() as u32;
                        let nh = (h as f32 * lb.scale).round() as u32;
                        Arc::new(ResizePlan::new(w, h, nw, nh))
                    })
                    .clone();
                let (ox, oy) = (lb.pad_x.round() as u32, lb.pad_y.round() as u32);
                plan.letterbox_into(
                    crop,
                    imgsz,
                    ox,
                    oy,
                    &mut self.det_buf[idx * plane..(idx + 1) * plane],
                );
                lbs.push((lb, w, h));
            }
            // Constant full batch (see `fixed_batch_size`) keeps CUDA from
            // re-planning kernels for every distinct vehicle count.
            let nb = crate::fixed_batch_size(n, 16);
            let view = ArrayView4::from_shape((nb, 3, sz, sz), &self.det_buf[..nb * plane])
                .map_err(|e| InferError::Ort(e.to_string()))?;
            let input = ort::value::TensorRef::from_array_view(view)
                .map_err(|e| InferError::Ort(e.to_string()))?;
            let outputs = self
                .det_session
                .run(ort::inputs![input])
                .map_err(|e| InferError::Ort(e.to_string()))?;
            let (shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| InferError::Ort(e.to_string()))?;
            let dims: Vec<usize> = shape.iter().map(|d| *d as usize).collect();

            if let [b, k, 6] = dims.as_slice() {
                for (idx, &(cam_id, tid, frame, ox, oy, _)) in chunk.iter().enumerate() {
                    if idx >= *b {
                        break;
                    }
                    let (lb, cw, ch) = lbs[idx];
                    let slice = &data[idx * k * 6..(idx + 1) * k * 6];
                    let mut boxes: Vec<(f32, [f32; 4])> = Vec::new();
                    for r in 0..*k {
                        let row = &slice[r * 6..(r + 1) * 6];
                        if row[4] >= self.yolo_conf {
                            boxes
                                .push((row[4], lb.unmap([row[0], row[1], row[2], row[3]], cw, ch)));
                        }
                    }
                    boxes
                        .sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                    let (fw, fh) = frame.dimensions();
                    let mut taken = 0usize;
                    for (_, bb) in boxes {
                        let pw = bb[2] - bb[0];
                        let ph = bb[3] - bb[1];
                        if pw < self.min_plate_width || ph < 8.0 || pw * ph < self.min_plate_area {
                            continue;
                        }
                        let aspect = pw / ph.max(1.0);
                        if !(0.9..=8.0).contains(&aspect) {
                            continue;
                        }
                        let fx1 = bb[0] + ox;
                        let fy1 = bb[1] + oy;
                        let fx2 = bb[2] + ox;
                        let fy2 = bb[3] + oy;
                        let padx = pw * self.plate_pad_x;
                        let pady = ph * self.plate_pad_y;
                        let padded_plate = [
                            (fx1 - padx).max(0.0),
                            (fy1 - pady).max(0.0),
                            (fx2 + padx).min(fw as f32),
                            (fy2 + pady).min(fh as f32),
                        ];
                        if let Some(pimg) = crop_rgb(frame, padded_plate) {
                            self.plates_detected += 1;
                            ocr_jobs.push((cam_id, tid, pimg, [fx1, fy1, fx2, fy2]));
                            taken += 1;
                            if taken >= self.max_boxes {
                                break;
                            }
                        }
                    }
                }
            }
        }

        for (cam_id, tid, plate_img, bbox) in ocr_jobs {
            if let Some(pr) = self.run_ocr_on_crop(cam_id, tid, &plate_img, bbox, now_s)? {
                updated.push(pr);
            }
        }
        Ok(updated)
    }

    fn ocr_probs(&mut self, imgs: &[image::RgbImage]) -> Result<Vec<Vec<Vec<f32>>>, InferError> {
        if imgs.is_empty() {
            return Ok(vec![]);
        }
        let n = imgs.len();
        let h = self.ocr_cfg.img_height;
        let w = self.ocr_cfg.img_width;
        // 1 or 3 line crops per plate (full + top/bottom halves for split
        // plates); pad to the fixed batch so the OCR session sees one shape.
        let nb = crate::fixed_batch_size(n, 3);
        let mut buf = vec![0u8; nb * h as usize * w as usize * 3];
        for (idx, img) in imgs.iter().enumerate() {
            let (iw, ih) = img.dimensions();
            let resized = ResizePlan::new(iw, ih, w, h).resize_rgb(img);
            let dst = &mut buf[idx * (h * w * 3) as usize..(idx + 1) * (h * w * 3) as usize];
            if self.ocr_bgr {
                for (d, s) in dst
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .zip(resized.as_raw().as_chunks::<3>().0.iter())
                {
                    d[0] = s[2];
                    d[1] = s[1];
                    d[2] = s[0];
                }
            } else {
                dst.copy_from_slice(resized.as_raw());
            }
        }
        let view = ArrayView4::from_shape((nb, h as usize, w as usize, 3), &buf)
            .map_err(|e| InferError::Ort(e.to_string()))?;
        let input = ort::value::TensorRef::from_array_view(view)
            .map_err(|e| InferError::Ort(e.to_string()))?;
        let outputs = self
            .ocr_session
            .run(ort::inputs![input])
            .map_err(|e| InferError::Ort(e.to_string()))?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| InferError::Ort(e.to_string()))?;
        let dims: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
        let (slots, alpha_len) = match dims.as_slice() {
            [_, s, a] => (*s, *a),
            [_, flat] => (
                self.ocr_cfg.max_plate_slots,
                flat / self.ocr_cfg.max_plate_slots.max(1),
            ),
            other => return Err(InferError::Shape(other.to_vec())),
        };
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let mut seq = Vec::new();
            for s in 0..slots {
                let row = &data[(i * slots + s) * alpha_len..(i * slots + s + 1) * alpha_len];
                // Normalize with softmax if logits rather than probabilities.
                let sum: f32 = row.iter().sum();
                let mut probs: Vec<f32> =
                    if row.iter().any(|&v| v < 0.0) || (sum - 1.0).abs() > 0.05 {
                        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let exps: Vec<f32> = row.iter().map(|&v| (v - mx).exp()).collect();
                        let ssum: f32 = exps.iter().sum();
                        exps.into_iter().map(|v| v / ssum.max(1e-9)).collect()
                    } else {
                        row.to_vec()
                    };
                let argmax = probs
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(idx, _)| idx)
                    .unwrap_or(self.pad_idx);
                if argmax == self.pad_idx && !seq.is_empty() {
                    // Trim trailing pads below after loop; push all for now.
                }
                let _ = &mut probs;
                seq.push(probs);
            }
            while let Some(last) = seq.last() {
                let argmax = last
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(idx, _)| idx)
                    .unwrap_or(self.pad_idx);
                if argmax == self.pad_idx {
                    seq.pop();
                } else {
                    break;
                }
            }
            out.push(seq);
        }
        Ok(out)
    }

    fn patterns_for(n: usize) -> Vec<String> {
        let mut pats = Vec::new();
        for rto in [1usize, 2] {
            for series in 0..=3usize {
                if 2 + rto + series + 4 == n {
                    pats.push(format!(
                        "SS{}{}{}",
                        "D".repeat(rto),
                        "A".repeat(series),
                        "DDDD"
                    ));
                }
            }
        }
        for suffix in [1usize, 2] {
            if 8 + suffix == n {
                pats.push(format!("DDBHDDDD{}", "A".repeat(suffix)));
            }
        }
        pats
    }

    pub fn decode_seq(&self, seq: &[Vec<f32>], allow_drop: bool) -> Option<DecodedPlate> {
        if seq.is_empty() {
            return None;
        }
        if self.region != "IN" {
            let mut text = String::new();
            let mut probs = Vec::with_capacity(seq.len());
            for col in seq {
                let (idx, &p) = col
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))?;
                text.push(self.alphabet.get(idx).copied().unwrap_or('_'));
                probs.push(p.max(1e-6));
            }
            let has_alpha = text.chars().any(|c| c.is_ascii_alphabetic());
            let has_digit = text.chars().any(|c| c.is_ascii_digit());
            if !(4..=10).contains(&text.len()) || !has_alpha || !has_digit || text.contains('_') {
                return None;
            }
            let geo = (probs.iter().map(|&p| (p as f64).ln()).sum::<f64>() / probs.len() as f64)
                .exp() as f32;
            let mn = probs.iter().copied().fold(f32::MAX, f32::min);
            return Some(DecodedPlate {
                text,
                geo_conf: geo,
                min_char_conf: mn,
                aligned_seq: seq.to_vec(),
            });
        }

        let mut views: Vec<(&[Vec<f32>], f32)> = vec![(seq, 1.0)];
        if allow_drop && seq.len() >= 9 {
            let first_max = seq[0].iter().copied().fold(0.0f32, f32::max);
            let last_max = seq[seq.len() - 1].iter().copied().fold(0.0f32, f32::max);
            if first_max < self.drop_max {
                views.push((&seq[1..], 0.9));
            }
            if last_max < self.drop_max {
                views.push((&seq[..seq.len() - 1], 0.9));
            }
        }

        let mut best: Option<DecodedPlate> = None;
        for (view, penalty) in views {
            for pat in Self::patterns_for(view.len()) {
                let pbytes = pat.as_bytes();
                let mut chars = String::with_capacity(view.len());
                let mut probs = Vec::with_capacity(view.len());
                let start = if pbytes[0] == b'S' {
                    let mut best_pair = (-1.0f32, 0usize, 0usize);
                    for &(a, b) in &self.state_pairs {
                        let pv = view[0][a] * view[1][b];
                        if pv > best_pair.0 {
                            best_pair = (pv, a, b);
                        }
                    }
                    chars.push(self.alphabet[best_pair.1]);
                    chars.push(self.alphabet[best_pair.2]);
                    probs.push(view[0][best_pair.1]);
                    probs.push(view[1][best_pair.2]);
                    2
                } else {
                    0
                };
                for (i, &want) in pbytes[start..].iter().enumerate() {
                    let col = &view[start + i];
                    let k = match want {
                        b'A' => *self
                            .letter_indices
                            .iter()
                            .max_by(|&&x, &&y| {
                                col[x]
                                    .partial_cmp(&col[y])
                                    .unwrap_or(std::cmp::Ordering::Equal)
                            })
                            .unwrap_or(&0),
                        b'D' => *self
                            .digit_indices
                            .iter()
                            .max_by(|&&x, &&y| {
                                col[x]
                                    .partial_cmp(&col[y])
                                    .unwrap_or(std::cmp::Ordering::Equal)
                            })
                            .unwrap_or(&0),
                        lit => self
                            .alphabet
                            .iter()
                            .position(|&c| c == lit as char)
                            .unwrap_or(0),
                    };
                    chars.push(self.alphabet[k]);
                    probs.push(col[k]);
                }
                let geo = (probs
                    .iter()
                    .map(|&p| (p.max(1e-6) as f64).ln())
                    .sum::<f64>()
                    / probs.len() as f64)
                    .exp() as f32
                    * penalty;
                let mn = probs.iter().copied().fold(f32::MAX, f32::min) * penalty;
                if best.as_ref().is_none_or(|b| geo > b.geo_conf) {
                    best = Some(DecodedPlate {
                        text: chars,
                        geo_conf: geo,
                        min_char_conf: mn,
                        aligned_seq: view.to_vec(),
                    });
                }
            }
        }
        best
    }

    fn fuse_reads(&self, reads: &[TrackRead]) -> Option<(String, f32)> {
        if reads.is_empty() {
            return None;
        }
        let mut by_len: HashMap<usize, f32> = HashMap::new();
        let mut total_w = 0.0f32;
        for r in reads {
            *by_len.entry(r.seq.len()).or_insert(0.0) += r.conf;
            total_w += r.conf;
        }
        let target_len = by_len
            .into_iter()
            .max_by(|a, b| {
                a.1.partial_cmp(&b.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.0.cmp(&b.0))
            })
            .map(|(l, _)| l)?;
        if target_len == 0 {
            return None;
        }
        let alpha_len = reads[0].seq[0].len();
        let mut fused = vec![vec![0.0f32; alpha_len]; target_len];
        let mut wsum = 0.0f32;
        for r in reads.iter().filter(|r| r.seq.len() == target_len) {
            wsum += r.conf;
            for (s, col) in r.seq.iter().enumerate() {
                for (a, &p) in col.iter().enumerate() {
                    fused[s][a] += p * r.conf;
                }
            }
        }
        let denom = wsum.max(1e-9);
        for col in &mut fused {
            for p in col {
                *p /= denom;
            }
        }
        let decoded = self.decode_seq(&fused, false)?;
        let share = wsum / total_w.max(1e-9);
        Some((decoded.text, decoded.geo_conf * (0.5 + 0.5 * share)))
    }

    fn near_duplicate(&mut self, cam_id: i64, tid: i64, text: String, now_s: f64) -> String {
        let recent = self.recent_confirmed.entry(cam_id).or_default();
        recent.retain(|(_, _, ts)| now_s - *ts <= self.dup_window);
        for (other, other_tid, _) in recent.iter() {
            if *other_tid != tid && *other != text && edit_distance(other, &text) <= 1 {
                return other.clone();
            }
        }
        if !recent.iter().any(|(t, t_id, _)| t == &text && *t_id == tid) {
            recent.push((text.clone(), tid, now_s));
        }
        text
    }

    fn run_ocr_on_crop(
        &mut self,
        cam_id: i64,
        tid: i64,
        crop: &image::RgbImage,
        bbox: [f32; 4],
        now_s: f64,
    ) -> Result<Option<PlateReading>, InferError> {
        self.ocr_runs += 1;
        let (cw, ch) = crop.dimensions();
        let two_line = (ch as f32 / cw.max(1) as f32) >= self.two_line_ratio;
        let mut imgs = vec![crop.clone()];
        if two_line && ch >= 12 {
            let top_h = ((ch as f32 * 0.56).round() as u32).max(2).min(ch);
            let bot_y = ((ch as f32 * 0.44).round() as u32).min(ch.saturating_sub(2));
            imgs.push(image::imageops::crop_imm(crop, 0, 0, cw, top_h).to_image());
            imgs.push(image::imageops::crop_imm(crop, 0, bot_y, cw, ch - bot_y).to_image());
        }
        let seqs = self.ocr_probs(&imgs)?;
        let mut candidates: Vec<DecodedPlate> = Vec::new();
        if let Some(d) = self.decode_seq(&seqs[0], true) {
            candidates.push(d);
        }
        if seqs.len() == 3 {
            let mut joined = seqs[1].clone();
            joined.extend_from_slice(&seqs[2]);
            if let Some(d) = self.decode_seq(&joined, true) {
                candidates.push(d);
            }
        }
        let best = candidates.into_iter().max_by(|a, b| {
            a.geo_conf
                .partial_cmp(&b.geo_conf)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let Some(best) = best else {
            return Ok(None);
        };
        if best.geo_conf < self.read_min_conf {
            return Ok(None);
        }
        self.valid_reads += 1;

        let key = (cam_id, tid);
        let buf = self.reads.entry(key).or_default();
        buf.push(TrackRead {
            text: best.text,
            conf: best.geo_conf,
            seq: best.aligned_seq,
        });
        if buf.len() > self.vote_max {
            let excess = buf.len() - self.vote_max;
            buf.drain(0..excess);
        }
        let snapshot = buf.clone();
        let Some((mut fused_text, fused_conf)) = self.fuse_reads(&snapshot) else {
            return Ok(None);
        };
        let support = snapshot.iter().filter(|r| r.text == fused_text).count();
        let share = support as f32 / snapshot.len() as f32;
        let confirmed = (support >= self.confirm_reads
            && fused_conf >= self.confirm_conf
            && share >= self.confirm_share)
            || (snapshot.len() == 1 && best.min_char_conf >= self.single_read_conf);
        if confirmed {
            fused_text = self.near_duplicate(cam_id, tid, fused_text, now_s);
        }

        let pr = PlateReading {
            text: fused_text,
            conf: (fused_conf * 1000.0).round() / 1000.0,
            bbox,
            cam_id,
            track_id: tid,
            ts: now_s,
            valid: true,
            reads: support,
            confirmed,
        };
        let update = match self.plates.get(&key) {
            None => true,
            Some(prev) => {
                !prev.confirmed || (confirmed && support >= prev.reads) || (now_s - prev.ts > 4.0)
            }
        };
        if update {
            self.plates.insert(key, pr.clone());
        }
        Ok(Some(pr))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edit_distance_basic() {
        assert_eq!(edit_distance("DL8CAY4767", "DL8CAY4777"), 1);
        assert_eq!(edit_distance("WB06AB1234", "WB06AB1234"), 0);
    }
}
