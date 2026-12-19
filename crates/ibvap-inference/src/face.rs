//! Face detection + ArcFace recognition against `models/face/gallery.json` (`face.py` parity).
//!
//! Uses InsightFace `buffalo_l` ONNX weights (`det_10g.onnx` SCRFD + `w600k_r50.onnx` ArcFace).
//! **Licence note:** `buffalo_l` weights are non-commercial-research only; replace before
//! commercial deployment.
use crate::{build_ort_session_with_fallback, crop_rgb, InferError, Provider, ResizePlan};
use ibvap_core::{Config, FaceHit};
use ndarray::ArrayView4;
use serde::Deserialize;

/// ArcFace 112x112 canonical landmark reference coordinates.
const ARCFACE_DST: [[f32; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

#[derive(Debug, Clone)]
pub struct GalleryIdentity {
    pub id: String,
    pub name: String,
    pub embedding: Vec<f32>,
}

#[derive(Debug, Deserialize)]
struct RawGallery {
    #[serde(default)]
    match_threshold: Option<f32>,
    #[serde(default)]
    identities: Vec<RawIdentity>,
}

#[derive(Debug, Deserialize)]
struct RawIdentity {
    id: String,
    #[serde(default)]
    name: Option<String>,
    embedding: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct FaceCapture {
    pub hit: FaceHit,
    pub face_crop: image::RgbImage,
    pub person_crop: Option<image::RgbImage>,
}

pub struct FaceEngine {
    _det_env: ort::environment::Environment,
    det_session: ort::session::Session,
    _rec_env: ort::environment::Environment,
    rec_session: ort::session::Session,
    pub identities: Vec<GalleryIdentity>,
    pub match_threshold: f32,
    pub det_score_min: f32,
    pub capture_score_min: f32,
    pub det_size: u32,
    pub max_persons: usize,
    pub pad_frac: f32,
    pub face_pad_frac: f32,
    pub always_capture: bool,
    pub head_box_fallback: bool,
    pub save_person_crop: bool,
    pub provider: Provider,
    qw: [f32; 4],
}

impl FaceEngine {
    pub fn load(
        det_weights: &std::path::Path,
        rec_weights: &std::path::Path,
        gallery_path: &std::path::Path,
        cfg: Option<&Config>,
        preferred: Provider,
    ) -> Result<Self, InferError> {
        let text = std::fs::read_to_string(gallery_path)
            .map_err(|e| InferError::Io(format!("gallery {}: {e}", gallery_path.display())))?;
        let raw: RawGallery = serde_json::from_str(&text)
            .map_err(|e| InferError::Io(format!("gallery parse: {e}")))?;
        let identities: Vec<GalleryIdentity> = raw
            .identities
            .into_iter()
            .map(|g| {
                let norm: f32 = g
                    .embedding
                    .iter()
                    .map(|v| v * v)
                    .sum::<f32>()
                    .sqrt()
                    .max(1e-9);
                let emb = g.embedding.into_iter().map(|v| v / norm).collect();
                GalleryIdentity {
                    name: g.name.unwrap_or_else(|| g.id.clone()),
                    id: g.id,
                    embedding: emb,
                }
            })
            .collect();
        if identities.is_empty() {
            return Err(InferError::Io("face gallery has no identities".into()));
        }

        let det_size = cfg
            .map(|c| c.usize_path(&["face", "det_size"], 320) as u32)
            .unwrap_or(320);
        // `det_10g.onnx` has dynamic H/W and fixed batch 1; CUDA EP runs fast without TRT churn.
        let ep = match preferred {
            Provider::Cpu => Provider::Cpu,
            _ => Provider::Cuda,
        };
        let (det_env, det_session, actual) =
            build_ort_session_with_fallback(det_weights, ep, 1, det_size)?;
        let (rec_env, rec_session, _) = build_ort_session_with_fallback(rec_weights, ep, 1, 112)?;

        let cfg_thresh = cfg
            .map(|c| c.f64_path(&["face", "match_threshold"], 0.38) as f32)
            .unwrap_or(0.38);
        let match_threshold = raw.match_threshold.unwrap_or(cfg_thresh);

        Ok(Self {
            _det_env: det_env,
            det_session,
            _rec_env: rec_env,
            rec_session,
            identities,
            match_threshold,
            det_score_min: cfg
                .map(|c| c.f64_path(&["face", "det_score_min"], 0.55) as f32)
                .unwrap_or(0.55),
            capture_score_min: cfg
                .map(|c| c.f64_path(&["face", "capture_score_min"], 0.20) as f32)
                .unwrap_or(0.20),
            det_size,
            max_persons: cfg
                .map(|c| c.usize_path(&["face", "max_persons_per_pass"], 8))
                .unwrap_or(8)
                .max(1),
            pad_frac: cfg
                .map(|c| c.f64_path(&["face", "crop_pad_frac"], 0.25) as f32)
                .unwrap_or(0.25),
            face_pad_frac: cfg
                .map(|c| c.f64_path(&["face", "face_crop_pad_frac"], 0.35) as f32)
                .unwrap_or(0.35),
            always_capture: cfg
                .map(|c| c.bool_path(&["face", "always_capture"], true))
                .unwrap_or(true),
            head_box_fallback: cfg
                .map(|c| c.bool_path(&["face", "head_box_fallback"], true))
                .unwrap_or(true),
            save_person_crop: cfg
                .map(|c| c.bool_path(&["face", "save_person_crop"], true))
                .unwrap_or(true),
            provider: actual,
            qw: [
                cfg.map(|c| c.f64_path(&["face", "quality_weights", "det"], 0.35) as f32)
                    .unwrap_or(0.35),
                cfg.map(|c| c.f64_path(&["face", "quality_weights", "area"], 0.30) as f32)
                    .unwrap_or(0.30),
                cfg.map(|c| c.f64_path(&["face", "quality_weights", "sharp"], 0.25) as f32)
                    .unwrap_or(0.25),
                cfg.map(|c| c.f64_path(&["face", "quality_weights", "frontal"], 0.10) as f32)
                    .unwrap_or(0.10),
            ],
        })
    }

    pub fn identify_persons(
        &mut self,
        frame: &image::RgbImage,
        persons: &[(i64, [f32; 4])],
    ) -> Result<Vec<FaceCapture>, InferError> {
        let mut out = Vec::new();
        let (fw, fh) = frame.dimensions();
        for &(tid, bbox) in persons.iter().take(self.max_persons) {
            let bw = (bbox[2] - bbox[0]).max(1.0);
            let bh = (bbox[3] - bbox[1]).max(1.0);
            let px = bw * self.pad_frac;
            let py = bh * self.pad_frac;
            let cx1 = (bbox[0] - px).max(0.0);
            let cy1 = (bbox[1] - py).max(0.0);
            let cx2 = (bbox[2] + px).min(fw as f32);
            let cy2 = (bbox[3] + py).min(fh as f32);
            let Some(crop) = crop_rgb(frame, [cx1, cy1, cx2, cy2]) else {
                continue;
            };
            let pcrop = if self.save_person_crop && bw > 1.0 && bh > 1.0 {
                crop_rgb(frame, bbox)
            } else {
                None
            };

            let faces = if crop.width() >= 20 && crop.height() >= 20 {
                self.detect_faces(&crop)?
            } else {
                Vec::new()
            };

            if faces.is_empty() {
                if !(self.always_capture && self.head_box_fallback) {
                    continue;
                }
                let hbox = head_box_estimate(bbox, fw as f32, fh as f32);
                if let Some(hcrop) = self.pad_face_crop(frame, hbox) {
                    let q = self.quality(&hcrop, 0.15, None);
                    out.push(FaceCapture {
                        hit: FaceHit {
                            person_track: tid,
                            bbox: hbox,
                            det_score: 0.0,
                            matched_id: None,
                            matched_name: None,
                            similarity: 0.0,
                            on_watchlist: false,
                            trusted: false,
                            source: "head_box".to_string(),
                            quality: q,
                        },
                        face_crop: hcrop,
                        person_crop: pcrop,
                    });
                }
                continue;
            }

            let best = faces
                .into_iter()
                .max_by(|a, b| {
                    a.score
                        .partial_cmp(&b.score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap();
            let trusted = best.score >= self.det_score_min;
            let abs_box = [
                cx1 + best.bbox[0],
                cy1 + best.bbox[1],
                cx1 + best.bbox[2],
                cy1 + best.bbox[3],
            ];
            let abs_kps: [[f32; 2]; 5] =
                std::array::from_fn(|i| [cx1 + best.kps[i][0], cy1 + best.kps[i][1]]);

            let (mut matched_id, mut matched_name, mut best_sim) = (None, None, 0.0f32);
            if trusted {
                let aligned = warp_face_112(frame, &abs_kps);
                let emb = self.embed_face(&aligned)?;
                let mut top_sim = -1.0f32;
                let mut top_id = None;
                let mut top_name = None;
                for g in &self.identities {
                    let sim: f32 = emb.iter().zip(g.embedding.iter()).map(|(a, b)| a * b).sum();
                    if sim > top_sim {
                        top_sim = sim;
                        top_id = Some(g.id.clone());
                        top_name = Some(g.name.clone());
                    }
                }
                best_sim = top_sim.max(0.0);
                if best_sim >= self.match_threshold {
                    matched_id = top_id;
                    matched_name = top_name;
                }
            }
            let on_watchlist = trusted && matched_id.is_some();
            if let Some(fcrop) = self.pad_face_crop(frame, abs_box) {
                let q = self.quality(&fcrop, best.score, Some(&abs_kps));
                out.push(FaceCapture {
                    hit: FaceHit {
                        person_track: tid,
                        bbox: abs_box,
                        det_score: best.score,
                        matched_id,
                        matched_name,
                        similarity: (best_sim * 1000.0).round() / 1000.0,
                        on_watchlist,
                        trusted,
                        source: "face".to_string(),
                        quality: q,
                    },
                    face_crop: fcrop,
                    person_crop: pcrop,
                });
            }
        }
        Ok(out)
    }

    fn pad_face_crop(&self, frame: &image::RgbImage, b: [f32; 4]) -> Option<image::RgbImage> {
        let (fw, fh) = frame.dimensions();
        let px = (b[2] - b[0]) * self.face_pad_frac;
        let py = (b[3] - b[1]) * self.face_pad_frac;
        crop_rgb(
            frame,
            [
                (b[0] - px).max(0.0),
                (b[1] - py).max(0.0),
                (b[2] + px).min(fw as f32),
                (b[3] + py).min(fh as f32),
            ],
        )
    }

    fn quality(&self, crop: &image::RgbImage, det: f32, kps: Option<&[[f32; 2]; 5]>) -> f32 {
        let (w, h) = crop.dimensions();
        if w < 2 || h < 2 {
            return 0.0;
        }
        let area_n = (((w * h) as f32).sqrt() / 112.0).clamp(0.0, 1.0);
        let small = ResizePlan::new(w, h, 112, 112).resize_rgb(crop);
        // Greyscale Laplacian variance sharpness estimate
        let mut grey = [0.0f32; 112 * 112];
        for (i, p) in small.pixels().enumerate() {
            grey[i] = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
        }
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut cnt = 0usize;
        for y in 1..111usize {
            for x in 1..111usize {
                let c = grey[y * 112 + x];
                let lap = (grey[(y - 1) * 112 + x]
                    + grey[(y + 1) * 112 + x]
                    + grey[y * 112 + (x - 1)]
                    + grey[y * 112 + (x + 1)]
                    - 4.0 * c) as f64;
                sum += lap;
                sum_sq += lap * lap;
                cnt += 1;
            }
        }
        let mean = sum / cnt as f64;
        let lapvar = (sum_sq / cnt as f64 - mean * mean).max(0.0);
        let sharp_n = ((1.0 + lapvar).log10() / 301.0f64.log10()).clamp(0.0, 1.0) as f32;
        let frontal = if let Some(k) = kps {
            let span = (k[1][0] - k[0][0]).abs().max(1.0);
            let sym = ((k[2][0] - k[0][0]).abs() - (k[1][0] - k[2][0]).abs()).abs() / span;
            1.0 - sym.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let q =
            self.qw[0] * det + self.qw[1] * area_n + self.qw[2] * sharp_n + self.qw[3] * frontal;
        (q.clamp(0.0, 1.0) * 1000.0).round() / 1000.0
    }

    fn detect_faces(&mut self, crop: &image::RgbImage) -> Result<Vec<ScrfdFace>, InferError> {
        detect_faces_raw(
            &mut self.det_session,
            self.det_size,
            self.capture_score_min,
            crop,
        )
    }

    fn embed_face(&mut self, aligned_112: &image::RgbImage) -> Result<Vec<f32>, InferError> {
        embed_aligned(&mut self.rec_session, aligned_112)
    }
}

fn detect_faces_raw(
    det_session: &mut ort::session::Session,
    det_size: u32,
    capture_score_min: f32,
    crop: &image::RgbImage,
) -> Result<Vec<ScrfdFace>, InferError> {
    let sz = det_size;
    let (cw, ch) = crop.dimensions();
    let scale = (sz as f32 / cw as f32).min(sz as f32 / ch as f32);
    let nw = ((cw as f32 * scale).round() as u32).max(1).min(sz);
    let nh = ((ch as f32 * scale).round() as u32).max(1).min(sz);
    let resized = ResizePlan::new(cw, ch, nw, nh).resize_rgb(crop);

    // NCHW f32 padded with 0 (InsightFace det_10g normalization: (px - 127.5) / 128.0)
    let s = sz as usize;
    let plane = s * s;
    let mut tensor = vec![0.0f32; 3 * plane];
    let raw = resized.as_raw();
    for y in 0..nh as usize {
        for x in 0..nw as usize {
            let p = &raw[(y * nw as usize + x) * 3..];
            let d = y * s + x;
            tensor[d] = (p[0] as f32 - 127.5) / 128.0;
            tensor[plane + d] = (p[1] as f32 - 127.5) / 128.0;
            tensor[2 * plane + d] = (p[2] as f32 - 127.5) / 128.0;
        }
    }
    let view = ArrayView4::from_shape((1, 3, s, s), &tensor)
        .map_err(|e| InferError::Ort(e.to_string()))?;
    let input =
        ort::value::TensorRef::from_array_view(view).map_err(|e| InferError::Ort(e.to_string()))?;
    let outputs = det_session
        .run(ort::inputs![input])
        .map_err(|e| InferError::Ort(e.to_string()))?;

    // det_10g outputs 9 tensors: 3 scores, 3 bboxes, 3 kps for strides [8, 16, 32] (2 anchors/cell).
    let strides = [8usize, 16, 32];
    let mut cands: Vec<ScrfdFace> = Vec::new();
    for (idx, &stride) in strides.iter().enumerate() {
        let (_, scores) = outputs[idx]
            .try_extract_tensor::<f32>()
            .map_err(|e| InferError::Ort(e.to_string()))?;
        let (_, bboxes) = outputs[idx + 3]
            .try_extract_tensor::<f32>()
            .map_err(|e| InferError::Ort(e.to_string()))?;
        let (_, kps) = outputs[idx + 6]
            .try_extract_tensor::<f32>()
            .map_err(|e| InferError::Ort(e.to_string()))?;
        let cols = s / stride;
        let rows = s / stride;
        let mut a_idx = 0usize;
        for r in 0..rows {
            for c in 0..cols {
                let cx = (c * stride) as f32;
                let cy = (r * stride) as f32;
                for _ in 0..2 {
                    if a_idx >= scores.len() {
                        break;
                    }
                    let sc = scores[a_idx];
                    if sc >= capture_score_min {
                        let b = &bboxes[a_idx * 4..a_idx * 4 + 4];
                        let x1 = (cx - b[0] * stride as f32) / scale;
                        let y1 = (cy - b[1] * stride as f32) / scale;
                        let x2 = (cx + b[2] * stride as f32) / scale;
                        let y2 = (cy + b[3] * stride as f32) / scale;
                        let kp = &kps[a_idx * 10..a_idx * 10 + 10];
                        let mut pts = [[0.0f32; 2]; 5];
                        for p in 0..5 {
                            pts[p] = [
                                (cx + kp[p * 2] * stride as f32) / scale,
                                (cy + kp[p * 2 + 1] * stride as f32) / scale,
                            ];
                        }
                        cands.push(ScrfdFace {
                            bbox: [x1, y1, x2, y2],
                            score: sc,
                            kps: pts,
                        });
                    }
                    a_idx += 1;
                }
            }
        }
    }
    cands.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut kept: Vec<ScrfdFace> = Vec::new();
    for c in cands {
        if kept.iter().all(|k| ibvap_core::iou(k.bbox, c.bbox) < 0.4) {
            kept.push(c);
        }
    }
    Ok(kept)
}

fn embed_aligned(
    rec_session: &mut ort::session::Session,
    aligned_112: &image::RgbImage,
) -> Result<Vec<f32>, InferError> {
    let plane = 112 * 112;
    let mut tensor = vec![0.0f32; 3 * plane];
    for (i, p) in aligned_112.pixels().enumerate() {
        tensor[i] = (p[0] as f32 - 127.5) / 127.5;
        tensor[plane + i] = (p[1] as f32 - 127.5) / 127.5;
        tensor[2 * plane + i] = (p[2] as f32 - 127.5) / 127.5;
    }
    let view = ArrayView4::from_shape((1, 3, 112, 112), &tensor)
        .map_err(|e| InferError::Ort(e.to_string()))?;
    let input =
        ort::value::TensorRef::from_array_view(view).map_err(|e| InferError::Ort(e.to_string()))?;
    let outputs = rec_session
        .run(ort::inputs![input])
        .map_err(|e| InferError::Ort(e.to_string()))?;
    let (_, data) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| InferError::Ort(e.to_string()))?;
    let norm = data.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-9);
    Ok(data.iter().map(|v| v / norm).collect())
}

/// Locate the InsightFace pack ONNX files. Python parity (`ibvap/face.py`):
/// `<model_root>/models/<pack_name>/{det_10g,w600k_r50}.onnx` with
/// `<model_root>/<file>` accepted for older flat layouts.
pub fn resolve_face_pack(
    face_root: &std::path::Path,
    pack_name: &str,
    models_dir: &std::path::Path,
) -> Option<(std::path::PathBuf, std::path::PathBuf)> {
    let pack = if pack_name.trim().is_empty() {
        "ibvap_face"
    } else {
        pack_name.trim()
    };
    let roots = [
        face_root.join("models").join(pack),
        face_root.to_path_buf(),
        models_dir.join("face").join("models").join(pack),
        models_dir.join("face"),
        models_dir.join(pack),
    ];
    for r in roots {
        let det = r.join("det_10g.onnx");
        let rec = r.join("w600k_r50.onnx");
        if det.is_file() && rec.is_file() {
            return Some((det, rec));
        }
    }
    None
}

/// Result of embedding one enrollment photo.
#[derive(Debug, Clone)]
pub struct EnrolledFace {
    /// L2-normalised 512-d ArcFace embedding.
    pub embedding: Vec<f32>,
    pub bbox: [f32; 4],
    pub det_score: f32,
    /// Padded face crop (callers resize it into a gallery thumbnail).
    pub crop: image::RgbImage,
}

/// Detector + recognizer pair for live face enrollment (`POST /api/face/enroll`).
/// Unlike [`FaceEngine`] it does not need a non-empty gallery to load.
pub struct FaceEmbedder {
    _det_env: ort::environment::Environment,
    det_session: ort::session::Session,
    _rec_env: ort::environment::Environment,
    rec_session: ort::session::Session,
    pub det_size: u32,
    pub min_score: f32,
    pub provider: Provider,
}

impl FaceEmbedder {
    pub fn load(
        det_weights: &std::path::Path,
        rec_weights: &std::path::Path,
        cfg: Option<&Config>,
        preferred: Provider,
    ) -> Result<Self, InferError> {
        let det_size = cfg
            .map(|c| c.usize_path(&["face", "det_size"], 320) as u32)
            .unwrap_or(320);
        let ep = match preferred {
            Provider::Cpu => Provider::Cpu,
            _ => Provider::Cuda,
        };
        let (det_env, det_session, actual) =
            build_ort_session_with_fallback(det_weights, ep, 1, det_size)?;
        let (rec_env, rec_session, _) = build_ort_session_with_fallback(rec_weights, ep, 1, 112)?;
        let min_score = cfg
            .map(|c| c.f64_path(&["face", "enroll_min_score"], 0.35) as f32)
            .unwrap_or(0.35);
        Ok(Self {
            _det_env: det_env,
            det_session,
            _rec_env: rec_env,
            rec_session,
            det_size,
            min_score,
            provider: actual,
        })
    }

    /// Detect the highest-scoring face in `frame`, align it to the ArcFace
    /// 112x112 canonical pose and return its normalised embedding plus a
    /// padded crop for the gallery thumbnail.
    pub fn embed_largest(&mut self, frame: &image::RgbImage) -> Result<EnrolledFace, InferError> {
        let faces = detect_faces_raw(&mut self.det_session, self.det_size, self.min_score, frame)?;
        let best = faces
            .into_iter()
            .max_by(|a, b| {
                a.score
                    .partial_cmp(&b.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .ok_or_else(|| InferError::Io("no face detected in enrollment image".into()))?;
        let aligned = warp_face_112(frame, &best.kps);
        let embedding = embed_aligned(&mut self.rec_session, &aligned)?;
        let (fw, fh) = frame.dimensions();
        let bw = (best.bbox[2] - best.bbox[0]).max(1.0);
        let bh = (best.bbox[3] - best.bbox[1]).max(1.0);
        let pad = 0.35;
        let crop = crate::crop_rgb(
            frame,
            [
                (best.bbox[0] - bw * pad).max(0.0),
                (best.bbox[1] - bh * pad).max(0.0),
                (best.bbox[2] + bw * pad).min(fw as f32),
                (best.bbox[3] + bh * pad).min(fh as f32),
            ],
        )
        .unwrap_or(aligned);
        Ok(EnrolledFace {
            embedding,
            bbox: best.bbox,
            det_score: best.score,
            crop,
        })
    }
}

#[derive(Debug, Clone)]
struct ScrfdFace {
    bbox: [f32; 4],
    score: f32,
    kps: [[f32; 2]; 5],
}

fn head_box_estimate(pbox: [f32; 4], fw: f32, fh: f32) -> [f32; 4] {
    let w = (pbox[2] - pbox[0]).max(1.0);
    let h = (pbox[3] - pbox[1]).max(1.0);
    let clipped = pbox[1] <= 2.0;
    let head_h = if clipped {
        0.30 * h
    } else {
        (0.22 * h).max(0.9 * w)
    };
    let head_w = (0.62 * w).min(1.3 * head_h);
    let cx = pbox[0] + w * 0.5;
    [
        (cx - head_w * 0.5).max(0.0),
        pbox[1].max(0.0),
        (cx + head_w * 0.5).min(fw),
        (pbox[1] + head_h).min(fh),
    ]
}

/// 2D similarity transform alignment from 5 landmarks to ArcFace 112x112 canonical coords.
pub fn warp_face_112(img: &image::RgbImage, src: &[[f32; 2]; 5]) -> image::RgbImage {
    let (mut sx, mut sy, mut dx, mut dy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..5 {
        sx += src[i][0] as f64;
        sy += src[i][1] as f64;
        dx += ARCFACE_DST[i][0] as f64;
        dy += ARCFACE_DST[i][1] as f64;
    }
    sx /= 5.0;
    sy /= 5.0;
    dx /= 5.0;
    dy /= 5.0;

    let (mut num_a, mut num_b, mut den) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..5 {
        let ux = src[i][0] as f64 - sx;
        let uy = src[i][1] as f64 - sy;
        let vx = ARCFACE_DST[i][0] as f64 - dx;
        let vy = ARCFACE_DST[i][1] as f64 - dy;
        num_a += ux * vx + uy * vy;
        num_b += ux * vy - uy * vx;
        den += ux * ux + uy * uy;
    }
    let den = den.max(1e-9);
    // Forward transform M: dst = [a -b tx; b a ty] * src
    let a = num_a / den;
    let b = num_b / den;
    let tx = dx - (a * sx - b * sy);
    let ty = dy - (b * sx + a * sy);
    // Inverse transform for sampling src from dst: M^-1
    let det = (a * a + b * b).max(1e-9);
    let ia = a / det;
    let ib = b / det;

    let (iw, ih) = img.dimensions();
    let raw = img.as_raw();
    let stride = iw as usize * 3;
    let mut out = image::RgbImage::new(112, 112);
    for y in 0..112u32 {
        for x in 0..112u32 {
            let rx = x as f64 - tx;
            let ry = y as f64 - ty;
            let fx = (ia * rx + ib * ry) as f32;
            let fy = (-ib * rx + ia * ry) as f32;
            if fx < 0.0 || fy < 0.0 || fx >= (iw - 1) as f32 || fy >= (ih - 1) as f32 {
                continue;
            }
            let x0 = fx.floor() as usize;
            let y0 = fy.floor() as usize;
            let wx = fx - x0 as f32;
            let wy = fy - y0 as f32;
            let i00 = y0 * stride + x0 * 3;
            let i10 = i00 + 3;
            let i01 = i00 + stride;
            let i11 = i01 + 3;
            let mut px = [0u8; 3];
            for c in 0..3 {
                let top = raw[i00 + c] as f32 * (1.0 - wx) + raw[i10 + c] as f32 * wx;
                let bot = raw[i01 + c] as f32 * (1.0 - wx) + raw[i11 + c] as f32 * wx;
                px[c] = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
            }
            out.put_pixel(x, y, image::Rgb(px));
        }
    }
    out
}
