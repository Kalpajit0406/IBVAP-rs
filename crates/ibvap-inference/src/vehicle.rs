//! 8-way vehicle-type classifier (`vehicle_type_classifier.onnx`, imgsz=224)
//! with COCO coarse fallback (`vehicle_type.py` parity).
use crate::{build_ort_session_with_fallback, InferError, Provider, ResizePlan};
use ibvap_core::{Config, VehicleTypeResult};
use ndarray::ArrayView4;
use std::collections::HashMap;

pub fn coco_fallback(coco_class_id: i64, enabled: bool, now_s: f64) -> VehicleTypeResult {
    let label = if !enabled {
        "unknown"
    } else {
        match coco_class_id {
            2 => "car",
            3 => "two_wheeler",
            5 => "van",
            7 => "truck",
            _ => "unknown",
        }
    };
    VehicleTypeResult {
        label: label.to_string(),
        conf: 0.0,
        fallback: true,
        ts: now_s,
    }
}

pub struct VehicleTypeClassifier {
    _env: ort::environment::Environment,
    session: ort::session::Session,
    pub imgsz: u32,
    pub min_conf: f32,
    pub fallback_coco: bool,
    pub provider: Provider,
    names: Vec<String>,
    tensor_buf: Vec<f32>,
}

impl VehicleTypeClassifier {
    pub fn load(
        weights: &std::path::Path,
        classes_json: Option<&std::path::Path>,
        cfg: Option<&Config>,
        preferred: Provider,
    ) -> Result<Self, InferError> {
        let imgsz = cfg
            .map(|c| c.usize_path(&["vehicle_type", "imgsz"], 224) as u32)
            .unwrap_or(224);
        let min_conf = cfg
            .map(|c| c.f64_path(&["vehicle_type", "min_conf"], 0.35) as f32)
            .unwrap_or(0.35);
        let fallback_coco = cfg
            .map(|c| c.bool_path(&["vehicle_type", "fallback_coco"], true))
            .unwrap_or(true);

        // Load exact checkpoint class index mapping (alphabetical ImageFolder order).
        let mut names = vec![
            "auto_rickshaw".to_string(),
            "car".to_string(),
            "jeep".to_string(),
            "pickup_truck".to_string(),
            "tanker".to_string(),
            "truck".to_string(),
            "two_wheeler".to_string(),
            "van".to_string(),
        ];
        if let Some(p) = classes_json {
            if let Ok(text) = std::fs::read_to_string(p) {
                if let Ok(map) = serde_json::from_str::<HashMap<String, String>>(&text) {
                    let mut pairs: Vec<(usize, String)> = map
                        .into_iter()
                        .filter_map(|(k, v)| k.parse::<usize>().ok().map(|i| (i, v)))
                        .collect();
                    pairs.sort_by_key(|(i, _)| *i);
                    if !pairs.is_empty() {
                        names = pairs.into_iter().map(|(_, v)| v).collect();
                    }
                }
            }
        }

        let (env, session, actual) = build_ort_session_with_fallback(weights, preferred, 8, imgsz)?;
        let plane = 3 * imgsz as usize * imgsz as usize;
        Ok(Self {
            _env: env,
            session,
            imgsz,
            min_conf,
            fallback_coco,
            provider: actual,
            names,
            tensor_buf: vec![0.0; 16 * plane],
        })
    }

    pub fn classify_batch(
        &mut self,
        items: &[(i64, i64, &image::RgbImage, i64)],
        now_s: f64,
    ) -> Result<HashMap<(i64, i64), VehicleTypeResult>, InferError> {
        let mut out = HashMap::new();
        if items.is_empty() {
            return Ok(out);
        }
        let s = self.imgsz;
        let sz = s as usize;
        let plane = 3 * sz * sz;
        for chunk in items.chunks(16) {
            for (idx, (_, _, crop, _)) in chunk.iter().enumerate() {
                let (cw, ch) = crop.dimensions();
                ResizePlan::new(cw, ch, s, s)
                    .stretch_into_nchw(crop, &mut self.tensor_buf[idx * plane..(idx + 1) * plane]);
            }
            // Constant full batch (see `fixed_batch_size`) keeps CUDA from
            // re-planning kernels for every distinct vehicle count.
            let nb = crate::fixed_batch_size(chunk.len(), 16);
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
            if let [b, nc] = dims.as_slice() {
                for (idx, &(cam_id, tid, _, coco_cid)) in chunk.iter().enumerate() {
                    if idx >= *b {
                        break;
                    }
                    let probs = &data[idx * nc..(idx + 1) * nc];
                    let (best_i, &best_p) = probs
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                        .unwrap_or((0, &0.0));
                    let res = if best_p >= self.min_conf {
                        if let Some(label) = self.names.get(best_i) {
                            VehicleTypeResult {
                                label: label.clone(),
                                conf: best_p,
                                fallback: false,
                                ts: now_s,
                            }
                        } else {
                            coco_fallback(coco_cid, self.fallback_coco, now_s)
                        }
                    } else {
                        coco_fallback(coco_cid, self.fallback_coco, now_s)
                    };
                    out.insert((cam_id, tid), res);
                }
            } else {
                return Err(InferError::Shape(dims));
            }
        }
        Ok(out)
    }
}
