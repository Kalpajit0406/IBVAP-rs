
//! ort inference: YOLO26 detector pre/post-processing + session wrapper.
//! Pre/post exactness is the parity game: letterbox pad 114, RGB, /255,
//! per-class conf floors, class filter [0,2,3,5,7], max_det 300,
//! YOLO26 NMS-free head decode (detector.py semantics).
use ibvap_core::{conf_floor, label_for, Config, Detection, Letterbox};
use ndarray::Array4;

#[derive(Debug, thiserror::Error)]
pub enum InferError {
    #[error("ort: {0}")] Ort(String),
    #[error("bad output shape: {0:?}")] Shape(Vec<usize>),
}

/// RGB image -> NCHW f32 tensor, letterboxed to `size`, pad value 114.
pub fn preprocess(img: &image::RgbImage, size: u32) -> (Array4<f32>, Letterbox) {
    let (w, h) = img.dimensions();
    let lb = Letterbox::new(w, h, size);
    let nw = (w as f32 * lb.scale).round() as u32;
    let nh = (h as f32 * lb.scale).round() as u32;
    let resized = resize_bilinear_cv2(img, nw, nh);
    let mut t = Array4::<f32>::from_elem((1, 3, size as usize, size as usize), 114.0 / 255.0);
    let (ox, oy) = (lb.pad_x.round() as u32, lb.pad_y.round() as u32);
    for y in 0..nh { for x in 0..nw {
        let p = resized.get_pixel(x, y);
        for c in 0..3 {
            t[[0, c, (y + oy) as usize, (x + ox) as usize]] = p[c] as f32 / 255.0;
        }
    }}
    (t, lb)
}

/// OpenCV INTER_LINEAR resize, matching ultralytics preprocessing.
/// Unlike `image::imageops::resize` (Triangle), the kernel is NOT widened
/// on downscale: each destination pixel bilinearly samples the source at
/// (x+0.5)*scale-0.5. The widened kernel changed confidences by up to
/// 0.19 vs the Python pipeline (parity investigation 2026-12-16).
pub fn resize_bilinear_cv2(img: &image::RgbImage, nw: u32, nh: u32) -> image::RgbImage {
    let (w, h) = img.dimensions();
    let mut out = image::RgbImage::new(nw, nh);
    let sx = w as f32 / nw as f32;
    let sy = h as f32 / nh as f32;
    for y in 0..nh {
        let fy = ((y as f32 + 0.5) * sy - 0.5).max(0.0);
        let y0 = fy.floor() as u32;
        let y1 = (y0 + 1).min(h - 1);
        let wy = fy - y0 as f32;
        for x in 0..nw {
            let fx = ((x as f32 + 0.5) * sx - 0.5).max(0.0);
            let x0 = fx.floor() as u32;
            let x1 = (x0 + 1).min(w - 1);
            let wx = fx - x0 as f32;
            let mut px = [0u8; 3];
            for (c, v) in px.iter_mut().enumerate() {
                let top = img.get_pixel(x0, y0)[c] as f32 * (1.0 - wx)
                    + img.get_pixel(x1, y0)[c] as f32 * wx;
                let bot = img.get_pixel(x0, y1)[c] as f32 * (1.0 - wx)
                    + img.get_pixel(x1, y1)[c] as f32 * wx;
                *v = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
            }
            out.put_pixel(x, y, image::Rgb(px));
        }
    }
    out
}

/// Letterbox-resize `img` directly into one NCHW f32 plane set
/// (3*size*size, pad 114/255), OpenCV INTER_LINEAR sampling.
pub fn preprocess_into(img: &image::RgbImage, size: u32, out: &mut [f32]) -> Letterbox {
    let (w, h) = img.dimensions();
    let lb = Letterbox::new(w, h, size);
    let nw = (w as f32 * lb.scale).round() as u32;
    let nh = (h as f32 * lb.scale).round() as u32;
    let (ox, oy) = (lb.pad_x.round() as u32, lb.pad_y.round() as u32);
    let sz = size as usize;
    for v in out.iter_mut() { *v = 114.0 / 255.0; }
    let sx = w as f32 / nw as f32;
    let sy = h as f32 / nh as f32;
    for y in 0..nh {
        let fy = ((y as f32 + 0.5) * sy - 0.5).max(0.0);
        let y0 = fy.floor() as u32;
        let y1 = (y0 + 1).min(h - 1);
        let wy = fy - y0 as f32;
        for x in 0..nw {
            let fx = ((x as f32 + 0.5) * sx - 0.5).max(0.0);
            let x0 = fx.floor() as u32;
            let x1 = (x0 + 1).min(w - 1);
            let wx = fx - x0 as f32;
            let raw = img.as_raw();
            let stride = w as usize * 3;
            let (i00, i10) = (y0 as usize * stride + x0 as usize * 3,
                              y0 as usize * stride + x1 as usize * 3);
            let (i01, i11) = (y1 as usize * stride + x0 as usize * 3,
                              y1 as usize * stride + x1 as usize * 3);
            for c in 0..3 {
                let top = raw[i00 + c] as f32 * (1.0 - wx)
                    + raw[i10 + c] as f32 * wx;
                let bot = raw[i01 + c] as f32 * (1.0 - wx)
                    + raw[i11 + c] as f32 * wx;
                let v = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0);
                out[c * sz * sz + (y + oy) as usize * sz + (x + ox) as usize] = v / 255.0;
            }
        }
    }
    lb
}

/// Decode YOLO26 output. Handles NMS-free head [1, N, 6]
/// (x1,y1,x2,y2,conf,class) and classic [1, 4+nc, anchors] (cx,cy,w,h,...).
pub fn decode(data: &[f32], shape: &[usize], lb: &Letterbox, src_w: u32, src_h: u32,
              cfg: Option<&Config>) -> Result<Vec<Detection>, InferError> {
    let mut out = vec![];
    let keep = |class_id: i64, conf: f32| -> bool {
        matches!(class_id, 0|2|3|5|7) && conf >= conf_floor(class_id, cfg)
    };
    match shape {
        [1, n, 6] => {
            for i in 0..*n {
                let r = &data[i*6..i*6+6];
                let (conf, class_id) = (r[4], r[5].round() as i64);
                if conf <= 0.0 || !keep(class_id, conf) { continue; }
                out.push(Detection { class_id, label: label_for(class_id), conf,
                    bbox: lb.unmap([r[0], r[1], r[2], r[3]], src_w, src_h), track_id: None });
            }
        }
        [1, c, anchors] if *c > 6 => {
            let nc = c - 4;
            for a in 0..*anchors {
                let (mut best_conf, mut best_cls) = (0f32, 0i64);
                for k in 0..nc {
                    let v = data[(4 + k) * anchors + a];
                    if v > best_conf { best_conf = v; best_cls = k as i64; }
                }
                if !keep(best_cls, best_conf) { continue; }
                let (cx, cy) = (data[a], data[anchors + a]);
                let (bw, bh) = (data[2*anchors + a], data[3*anchors + a]);
                out.push(Detection { class_id: best_cls, label: label_for(best_cls), conf: best_conf,
                    bbox: lb.unmap([cx-bw/2., cy-bh/2., cx+bw/2., cy+bh/2.], src_w, src_h),
                    track_id: None });
            }
            // classic head needs NMS
            out.sort_by(|a, b| b.conf.partial_cmp(&a.conf).unwrap_or(std::cmp::Ordering::Equal));
            let mut kept: Vec<Detection> = vec![];
            for d in out {
                if kept.iter().all(|k| ibvap_core::iou(k.bbox, d.bbox) < 0.5) { kept.push(d); }
            }
            out = kept;
        }
        other => return Err(InferError::Shape(other.to_vec())),
    }
    out.sort_by(|a, b| b.conf.partial_cmp(&a.conf).unwrap_or(std::cmp::Ordering::Equal));
    out.truncate(300);
    Ok(out)
}

/// Execution provider selection. `IBVAP_EP=cpu|cuda|tensorrt` overrides;
/// default is tensorrt > cuda > cpu by compiled feature. GPU providers
/// use error_on_failure: no silent CPU fallback (parity/latency claims
/// must name the provider that actually ran).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provider { Cpu, Cuda, TensorRt }
impl Provider {
    pub fn from_env() -> Self {
        match std::env::var("IBVAP_EP").ok().as_deref() {
            Some("cpu") => Provider::Cpu,
            Some("cuda") => Provider::Cuda,
            Some("tensorrt") | Some("trt") => Provider::TensorRt,
            _ => {
                #[cfg(feature = "tensorrt")] { Provider::TensorRt }
                #[cfg(all(not(feature = "tensorrt"), feature = "cuda"))] { Provider::Cuda }
                #[cfg(all(not(feature = "tensorrt"), not(feature = "cuda")))] { Provider::Cpu }
            }
        }
    }
    pub fn name(&self) -> &'static str {
        match self { Provider::Cpu => "cpu", Provider::Cuda => "cuda",
                     Provider::TensorRt => "tensorrt" }
    }
}

pub struct Detector { _env: ort::environment::Environment, session: ort::session::Session, pub size: u32, pub batch: usize, pub input_fp16: bool, pub provider: Provider, pub last_preprocess_ms: f64, pub last_infer_ms: f64 }
impl Detector {
    pub fn load(path: &std::path::Path) -> Result<Self, InferError> {
        Self::load_batch(path, 8)
    }
    /// Exported model has fixed input (max_batch,3,640,640); short
    /// batches are padded (detector.py / config model.max_batch=8).
    pub fn load_batch(path: &std::path::Path, batch: usize) -> Result<Self, InferError> {
        Self::load_batch_provider(path, batch, Provider::from_env())
    }
    pub fn load_batch_provider(path: &std::path::Path, batch: usize,
                               provider: Provider) -> Result<Self, InferError> {
        let env = ort::init().build().map_err(|e| InferError::Ort(e.to_string()))?;
        #[allow(unused_mut)]
        let mut builder = ort::session::Session::builder(&env)
            .map_err(|e| InferError::Ort(e.to_string()))?;
        match provider {
            Provider::Cpu => {}
            Provider::Cuda => {
                #[cfg(feature = "cuda")]
                { builder = builder.with_execution_providers([
                    ort::ep::CUDA::default().build().error_on_failure(),
                ]).map_err(|e| InferError::Ort(e.to_string()))?; }
                #[cfg(not(feature = "cuda"))]
                return Err(InferError::Ort(
                    "IBVAP_EP=cuda but built without --features cuda".into()));
            }
            Provider::TensorRt => {
                #[cfg(feature = "tensorrt")]
                {
                    // Engine + timing cache: first load builds the TRT
                    // engine (slow), later loads reuse it. Cache dir is
                    // per-machine (engine is GPU/TRT-version specific).
                    let cache = std::env::var("IBVAP_TRT_CACHE")
                        .unwrap_or_else(|_| "trt-cache".to_string());
                    let _ = std::fs::create_dir_all(&cache);
                    builder = builder.with_execution_providers([
                        ort::ep::TensorRT::default()
                            .with_fp16(true)
                            .with_engine_cache(true)
                            .with_engine_cache_path(cache.clone())
                            .with_timing_cache(true)
                            .with_timing_cache_path(cache)
                            .with_builder_optimization_level(std::env::var("IBVAP_TRT_OPT_LEVEL").ok().and_then(|v| v.parse().ok()).unwrap_or(3))
                            .with_detailed_build_log(std::env::var("IBVAP_TRT_BUILD_LOG").is_ok())
                            .with_profile_min_shapes("images:1x3x640x640")
                            .with_profile_opt_shapes(format!("images:{batch}x3x640x640"))
                            .with_profile_max_shapes(format!("images:{batch}x3x640x640"))
                            .build().error_on_failure(),
                        // TRT EP leaves unsupported nodes to CUDA EP;
                        // register CUDA second when compiled in.
                        #[cfg(feature = "cuda")]
                        ort::ep::CUDA::default().build().error_on_failure(),
                    ]).map_err(|e| InferError::Ort(e.to_string()))?;
                }
                #[cfg(not(feature = "tensorrt"))]
                return Err(InferError::Ort(
                    "IBVAP_EP=tensorrt but built without --features tensorrt".into()));
            }
        }
        let session = builder
            .commit_from_file(path)
            .map_err(|e| InferError::Ort(e.to_string()))?;
        // FP16-exported models (ultralytics quantize=16) take f16 input;
        // feeding f32 is a hard ORT type error, so detect and convert.
        let input_fp16 = matches!(
            session.inputs().first().map(|i| i.dtype()),
            Some(ort::value::ValueType::Tensor {
                ty: ort::value::TensorElementType::Float16, .. }));
        Ok(Self { _env: env, session, size: 640, batch, input_fp16, provider, last_preprocess_ms: 0.0, last_infer_ms: 0.0 })
    }
    pub fn detect(&mut self, img: &image::RgbImage, cfg: Option<&Config>)
        -> Result<Vec<Detection>, InferError> {
        Ok(self.detect_batch(&[img], cfg)?.into_iter().next().unwrap_or_default())
    }
    pub fn detect_batch(&mut self, imgs: &[&image::RgbImage], cfg: Option<&Config>)
        -> Result<Vec<Vec<Detection>>, InferError> {
        let t_pre = std::time::Instant::now();
        let size = self.size as usize;
        let mut tensor = Array4::<f32>::from_elem((self.batch, 3, size, size), 114.0 / 255.0);
        // Preprocess streams in parallel, writing directly into the
        // NCHW tensor (no intermediate image/tensor copies): resize is
        // the CPU bottleneck in front of the GPU at 10 streams.
        let size_u = self.size;
        let n = imgs.len().min(self.batch);
        let lbs: Vec<Letterbox> = std::thread::scope(|scope| {
            let mut rest = tensor.as_slice_mut().expect("contiguous tensor");
            let plane = 3 * size * size;
            let mut handles = vec![];
            for img in imgs.iter().take(n) {
                let (chunk, tail) = rest.split_at_mut(plane);
                rest = tail;
                handles.push(scope.spawn(move || {
                    preprocess_into(img, size_u, chunk)
                }));
            }
            handles.into_iter().map(|h| h.join().expect("preprocess thread")).collect()
        });
        self.last_preprocess_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        let t_inf = std::time::Instant::now();
        let outputs = if self.input_fp16 {
            let t16 = tensor.mapv(half::f16::from_f32);
            let input = ort::value::Tensor::from_array(t16)
                .map_err(|e| InferError::Ort(e.to_string()))?;
            self.session.run(ort::inputs![input])
                .map_err(|e| InferError::Ort(e.to_string()))?
        } else {
            let input = ort::value::Tensor::from_array(tensor)
                .map_err(|e| InferError::Ort(e.to_string()))?;
            self.session.run(ort::inputs![input])
                .map_err(|e| InferError::Ort(e.to_string()))?
        };
        self.last_infer_ms = t_inf.elapsed().as_secs_f64() * 1000.0;
        let (shape, data) = outputs[0].try_extract_tensor::<f32>()
            .map_err(|e| InferError::Ort(e.to_string()))?;
        let shape: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
        let mut out = vec![];
        match shape.as_slice() {
            [b, n, 6] => {
                for i in 0..imgs.len().min(*b) {
                    let slice = &data[i * n * 6..(i + 1) * n * 6];
                    let (w, h) = imgs[i].dimensions();
                    out.push(decode(slice, &[1, *n, 6], &lbs[i], w, h, cfg)?);
                }
            }
            [1, _, _] => {
                let (w, h) = imgs[0].dimensions();
                out.push(decode(data, &shape, &lbs[0], w, h, cfg)?);
            }
            other => return Err(InferError::Shape(other.to_vec())),
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decode_nms_free_head() {
        let lb = Letterbox::new(1280, 720, 640);
        // one person conf .9 at model box, one low-conf car filtered, one dog filtered
        let data = vec![
            320., 320., 400., 500., 0.9, 0.,
            0., 0., 50., 50., 0.2, 2.,
            0., 0., 50., 50., 0.99, 16.,
        ];
        let dets = decode(&data, &[1, 3, 6], &lb, 1280, 720, None).unwrap();
        assert_eq!(dets.len(), 1);
        assert_eq!(dets[0].label, "person");
        assert!((dets[0].bbox[0] - 640.).abs() < 1.0);
    }
    #[test]
    fn decode_classic_head_with_nms() {
        let lb = Letterbox::new(640, 640, 640);
        // [1, 84, 2]: two overlapping person anchors
        let mut data = vec![0f32; 84 * 2];
        for a in 0..2 {
            data[a] = 320.; data[2 + a] = 320.; data[4 + a] = 100.; data[6 + a] = 200.;
            data[8 + a] = if a == 0 { 0.9 } else { 0.8 }; // class 0 score row 4
        }
        let dets = decode(&data, &[1, 84, 2], &lb, 640, 640, None).unwrap();
        assert_eq!(dets.len(), 1);
        assert!((dets[0].conf - 0.9).abs() < 1e-6);
    }
    #[test]
    fn preprocess_shape_and_pad() {
        let img = image::RgbImage::from_pixel(1280, 720, image::Rgb([255, 0, 0]));
        let (t, lb) = preprocess(&img, 640);
        assert_eq!(t.shape(), &[1, 3, 640, 640]);
        assert!((t[[0,0,0,0]] - 114.0/255.0).abs() < 1e-6); // pad row
        assert!((t[[0,0,320,320]] - 1.0).abs() < 0.05);     // red centre
        assert!((lb.scale - 0.5).abs() < 1e-6);
    }

    #[test]
    fn resize_bilinear_cv2_no_kernel_widening() {
        // 4x1 ramp downscaled to 2x1: cv2 samples at src 0.5 and 2.5,
        // giving midpoints 50 and 150; a widened (area) kernel would
        // average pairs and give the same here, so use a spike instead:
        // spike at x=1 must survive at dst x=0 with weight 0.5.
        let mut img = image::RgbImage::new(4, 1);
        img.put_pixel(1, 0, image::Rgb([255, 0, 0]));
        let out = resize_bilinear_cv2(&img, 2, 1);
        assert_eq!(out.get_pixel(0, 0)[0], 128); // round(255*0.5)
        assert_eq!(out.get_pixel(1, 0)[0], 0);
    }
    #[test]
    fn bad_shape_named() {
        let lb = Letterbox::new(640, 640, 640);
        assert!(decode(&[0.], &[7], &lb, 640, 640, None).is_err());
    }
}
