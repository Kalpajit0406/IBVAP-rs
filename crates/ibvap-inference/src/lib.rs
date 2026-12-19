//! ort inference: YOLO26 primary detector + 5 secondary pipelines (ANPR,
//! Face, Weapon, Pose, Vehicle Type).
//!
//! Pre/post exactness is the parity game: letterbox pad 114, RGB, /255,
//! per-class conf floors, class filter [0,2,3,5,7], max_det 300,
//! YOLO26 NMS-free head decode (detector.py semantics).
//!
//! Optimisations:
//! - Pre-allocated NCHW tensor buffer (`tensor_buf` / `f16_buf`) reused across
//!   batches via `TensorRef::from_array_view`, eliminating ~39 MB heap allocs
//!   and redundant border memsets per batch.
//! - Precomputed `ResizePlan` (row/col bilinear weights computed once per
//!   resolution pair) with exact OpenCV `INTER_LINEAR` sampling math.
use ibvap_core::{conf_floor, label_for, Config, Detection, Letterbox};
use ndarray::{Array4, ArrayView4};
use std::collections::HashMap;
use std::sync::Arc;

pub mod anpr;
pub mod face;
pub mod pose;
pub mod vehicle;
pub mod weapon;

#[derive(Debug, thiserror::Error)]
pub enum InferError {
    #[error("ort: {0}")]
    Ort(String),
    #[error("bad output shape: {0:?}")]
    Shape(Vec<usize>),
    #[error("io: {0}")]
    Io(String),
}

/// Precomputed bilinear interpolation weights matching OpenCV `INTER_LINEAR`.
#[derive(Debug, Clone)]
pub struct ResizePlan {
    pub src_w: u32,
    pub src_h: u32,
    pub dst_w: u32,
    pub dst_h: u32,
    x_idx0: Vec<usize>,
    x_idx1: Vec<usize>,
    x_w0: Vec<f32>,
    x_w1: Vec<f32>,
    y_idx0: Vec<usize>,
    y_idx1: Vec<usize>,
    y_w0: Vec<f32>,
    y_w1: Vec<f32>,
}

impl ResizePlan {
    pub fn new(src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Self {
        let sx = src_w as f32 / dst_w.max(1) as f32;
        let sy = src_h as f32 / dst_h.max(1) as f32;
        let mut x_idx0 = Vec::with_capacity(dst_w as usize);
        let mut x_idx1 = Vec::with_capacity(dst_w as usize);
        let mut x_w0 = Vec::with_capacity(dst_w as usize);
        let mut x_w1 = Vec::with_capacity(dst_w as usize);
        for x in 0..dst_w {
            let fx = ((x as f32 + 0.5) * sx - 0.5).max(0.0);
            let x0 = (fx.floor() as u32).min(src_w.saturating_sub(1));
            let x1 = (x0 + 1).min(src_w.saturating_sub(1));
            let wx = fx - x0 as f32;
            x_idx0.push(x0 as usize * 3);
            x_idx1.push(x1 as usize * 3);
            x_w0.push(1.0 - wx);
            x_w1.push(wx);
        }
        let mut y_idx0 = Vec::with_capacity(dst_h as usize);
        let mut y_idx1 = Vec::with_capacity(dst_h as usize);
        let mut y_w0 = Vec::with_capacity(dst_h as usize);
        let mut y_w1 = Vec::with_capacity(dst_h as usize);
        let stride = src_w as usize * 3;
        for y in 0..dst_h {
            let fy = ((y as f32 + 0.5) * sy - 0.5).max(0.0);
            let y0 = (fy.floor() as u32).min(src_h.saturating_sub(1));
            let y1 = (y0 + 1).min(src_h.saturating_sub(1));
            let wy = fy - y0 as f32;
            y_idx0.push(y0 as usize * stride);
            y_idx1.push(y1 as usize * stride);
            y_w0.push(1.0 - wy);
            y_w1.push(wy);
        }
        Self {
            src_w,
            src_h,
            dst_w,
            dst_h,
            x_idx0,
            x_idx1,
            x_w0,
            x_w1,
            y_idx0,
            y_idx1,
            y_w0,
            y_w1,
        }
    }

    /// Letterbox-resize `img` directly into a pre-filled NCHW f32 plane set
    /// (3*sz*sz, pad already filled with `114.0/255.0`).
    pub fn letterbox_into(
        &self,
        img: &image::RgbImage,
        size: u32,
        ox: u32,
        oy: u32,
        out: &mut [f32],
    ) {
        let raw = img.as_raw();
        let sz = size as usize;
        let plane_sz = sz * sz;
        let nw = self.dst_w as usize;
        let nh = self.dst_h as usize;
        let ox = ox as usize;
        let oy = oy as usize;
        let (r_plane, rest) = out.split_at_mut(plane_sz);
        let (g_plane, b_plane) = rest.split_at_mut(plane_sz);
        const INV255: f32 = 1.0 / 255.0;

        for y in 0..nh {
            let row0 = &raw[self.y_idx0[y]..];
            let row1 = &raw[self.y_idx1[y]..];
            let wy0 = self.y_w0[y];
            let wy1 = self.y_w1[y];
            let dst_off = (y + oy) * sz + ox;
            for x in 0..nw {
                let i0 = self.x_idx0[x];
                let i1 = self.x_idx1[x];
                let wx0 = self.x_w0[x];
                let wx1 = self.x_w1[x];

                let r0 = row0[i0] as f32 * wx0 + row0[i1] as f32 * wx1;
                let r1 = row1[i0] as f32 * wx0 + row1[i1] as f32 * wx1;
                let r = (r0 * wy0 + r1 * wy1).round().clamp(0.0, 255.0) * INV255;

                let g0 = row0[i0 + 1] as f32 * wx0 + row0[i1 + 1] as f32 * wx1;
                let g1 = row1[i0 + 1] as f32 * wx0 + row1[i1 + 1] as f32 * wx1;
                let g = (g0 * wy0 + g1 * wy1).round().clamp(0.0, 255.0) * INV255;

                let b0 = row0[i0 + 2] as f32 * wx0 + row0[i1 + 2] as f32 * wx1;
                let b1 = row1[i0 + 2] as f32 * wx0 + row1[i1 + 2] as f32 * wx1;
                let b = (b0 * wy0 + b1 * wy1).round().clamp(0.0, 255.0) * INV255;

                let d = dst_off + x;
                r_plane[d] = r;
                g_plane[d] = g;
                b_plane[d] = b;
            }
        }
    }

    /// Stretch-resize `img` directly into NCHW f32 plane set (no letterbox pad).
    pub fn stretch_into_nchw(&self, img: &image::RgbImage, out: &mut [f32]) {
        self.letterbox_into(img, self.dst_w, 0, 0, out);
    }

    /// Stretch-resize `img` into a new `RgbImage`.
    pub fn resize_rgb(&self, img: &image::RgbImage) -> image::RgbImage {
        let raw = img.as_raw();
        let nw = self.dst_w as usize;
        let nh = self.dst_h as usize;
        let mut out = vec![0u8; nw * nh * 3];
        for y in 0..nh {
            let row0 = &raw[self.y_idx0[y]..];
            let row1 = &raw[self.y_idx1[y]..];
            let wy0 = self.y_w0[y];
            let wy1 = self.y_w1[y];
            let dst_row = &mut out[y * nw * 3..(y + 1) * nw * 3];
            for x in 0..nw {
                let i0 = self.x_idx0[x];
                let i1 = self.x_idx1[x];
                let wx0 = self.x_w0[x];
                let wx1 = self.x_w1[x];
                for c in 0..3 {
                    let top = row0[i0 + c] as f32 * wx0 + row0[i1 + c] as f32 * wx1;
                    let bot = row1[i0 + c] as f32 * wx0 + row1[i1 + c] as f32 * wx1;
                    dst_row[x * 3 + c] = (top * wy0 + bot * wy1).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        image::RgbImage::from_raw(self.dst_w, self.dst_h, out).expect("resized dims")
    }
}

/// RGB image -> NCHW f32 tensor, letterboxed to `size`, pad value 114.
pub fn preprocess(img: &image::RgbImage, size: u32) -> (Array4<f32>, Letterbox) {
    let mut t = Array4::<f32>::from_elem((1, 3, size as usize, size as usize), 114.0 / 255.0);
    let lb = preprocess_into(img, size, t.as_slice_mut().expect("contiguous"));
    (t, lb)
}

/// OpenCV INTER_LINEAR resize, matching ultralytics preprocessing.
/// Unlike `image::imageops::resize` (Triangle), the kernel is NOT widened
/// on downscale: each destination pixel bilinearly samples the source at
/// `(x+0.5)*scale-0.5`.
pub fn resize_bilinear_cv2(img: &image::RgbImage, nw: u32, nh: u32) -> image::RgbImage {
    let (w, h) = img.dimensions();
    ResizePlan::new(w, h, nw, nh).resize_rgb(img)
}

/// Letterbox-resize `img` directly into one NCHW f32 plane set
/// (3*size*size, pad 114/255), OpenCV INTER_LINEAR sampling.
pub fn preprocess_into(img: &image::RgbImage, size: u32, out: &mut [f32]) -> Letterbox {
    let (w, h) = img.dimensions();
    let lb = Letterbox::new(w, h, size);
    let nw = (w as f32 * lb.scale).round() as u32;
    let nh = (h as f32 * lb.scale).round() as u32;
    let (ox, oy) = (lb.pad_x.round() as u32, lb.pad_y.round() as u32);
    out.fill(114.0 / 255.0);
    ResizePlan::new(w, h, nw, nh).letterbox_into(img, size, ox, oy, out);
    lb
}

/// Decode YOLO26 output. Handles NMS-free head `[1, N, 6]`
/// `(x1,y1,x2,y2,conf,class)` and classic `[1, 4+nc, anchors]` `(cx,cy,w,h,...)`.
pub fn decode(
    data: &[f32],
    shape: &[usize],
    lb: &Letterbox,
    src_w: u32,
    src_h: u32,
    cfg: Option<&Config>,
) -> Result<Vec<Detection>, InferError> {
    let mut out = vec![];
    let keep = |class_id: i64, conf: f32| -> bool {
        matches!(class_id, 0 | 2 | 3 | 5 | 7) && conf >= conf_floor(class_id, cfg)
    };
    match shape {
        [1, n, 6] => {
            for i in 0..*n {
                let r = &data[i * 6..i * 6 + 6];
                let (conf, class_id) = (r[4], r[5].round() as i64);
                if conf <= 0.0 || !keep(class_id, conf) {
                    continue;
                }
                out.push(Detection {
                    class_id,
                    label: label_for(class_id),
                    conf,
                    bbox: lb.unmap([r[0], r[1], r[2], r[3]], src_w, src_h),
                    track_id: None,
                });
            }
        }
        [1, c, anchors] if *c > 6 => {
            let nc = c - 4;
            for a in 0..*anchors {
                let (mut best_conf, mut best_cls) = (0f32, 0i64);
                for k in 0..nc {
                    let v = data[(4 + k) * anchors + a];
                    if v > best_conf {
                        best_conf = v;
                        best_cls = k as i64;
                    }
                }
                if !keep(best_cls, best_conf) {
                    continue;
                }
                let (cx, cy) = (data[a], data[anchors + a]);
                let (bw, bh) = (data[2 * anchors + a], data[3 * anchors + a]);
                out.push(Detection {
                    class_id: best_cls,
                    label: label_for(best_cls),
                    conf: best_conf,
                    bbox: lb.unmap(
                        [cx - bw / 2., cy - bh / 2., cx + bw / 2., cy + bh / 2.],
                        src_w,
                        src_h,
                    ),
                    track_id: None,
                });
            }
            out.sort_by(|a, b| {
                b.conf
                    .partial_cmp(&a.conf)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut kept: Vec<Detection> = vec![];
            for d in out {
                if kept.iter().all(|k| ibvap_core::iou(k.bbox, d.bbox) < 0.5) {
                    kept.push(d);
                }
            }
            out = kept;
        }
        other => return Err(InferError::Shape(other.to_vec())),
    }
    out.sort_by(|a, b| {
        b.conf
            .partial_cmp(&a.conf)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    out.truncate(300);
    Ok(out)
}

/// Execution provider selection. `IBVAP_EP=cpu|cuda|tensorrt` overrides;
/// default is tensorrt > cuda > cpu by compiled feature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provider {
    Cpu,
    Cuda,
    TensorRt,
}
impl Provider {
    pub fn from_env() -> Self {
        match std::env::var("IBVAP_EP").ok().as_deref() {
            Some("cpu") => Provider::Cpu,
            Some("cuda") => Provider::Cuda,
            Some("tensorrt") | Some("trt") => Provider::TensorRt,
            _ => {
                #[cfg(feature = "tensorrt")]
                {
                    Provider::TensorRt
                }
                #[cfg(all(not(feature = "tensorrt"), feature = "cuda"))]
                {
                    Provider::Cuda
                }
                #[cfg(all(not(feature = "tensorrt"), not(feature = "cuda")))]
                {
                    Provider::Cpu
                }
            }
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            Provider::Cpu => "cpu",
            Provider::Cuda => "cuda",
            Provider::TensorRt => "tensorrt",
        }
    }
}

/// Process-wide ORT environment. `ort` 2.0-rc permits exactly one
/// `Environment` per process (`ort::init().build()` errors with "only one
/// environment is allowed per process" on the second call), so every model
/// session — detector, pose, weapon, ANPR, vehicle type, face detect +
/// recognise, embedder — must be created from this shared handle. Without it
/// only the first model loaded in a process succeeded and every secondary
/// model silently failed to load.
static SHARED_ORT_ENV: std::sync::OnceLock<Result<ort::environment::Environment, String>> =
    std::sync::OnceLock::new();

fn shared_ort_env() -> Result<ort::environment::Environment, InferError> {
    match SHARED_ORT_ENV.get_or_init(|| ort::init().build().map_err(|e| e.to_string())) {
        Ok(env) => Ok(env.clone()),
        Err(e) => Err(InferError::Ort(e.clone())),
    }
}

/// Batch size the secondary models run their sessions at, whatever the number
/// of crops on screen.
///
/// The secondary models (pose, weapon, ANPR detector, vehicle classifier, OCR)
/// take a variable number of crops per pass — one per person or vehicle on
/// screen. ONNX Runtime's CUDA execution provider benchmarks cuDNN kernels
/// with an EXHAUSTIVE search whenever it sees an input shape other than the
/// one it ran last (measured on the pose model: ~140 ms for every call whose
/// batch size differed from the previous call, ~8 ms when the batch size was
/// unchanged, even for shapes seen earlier in the same session). Under six
/// cameras the person/vehicle count changes every pass, so each secondary
/// call became a ~1 second stall inside the shared pipeline tick. Every call
/// therefore pads its input to the model's full fixed batch (`cap`) and
/// ignores the padded rows on output: the shape never changes after the first
/// call. `n` is accepted for call-site readability and clamping.
pub fn fixed_batch_size(n: usize, cap: usize) -> usize {
    let _ = n;
    cap.max(1)
}

/// Build an ORT session for any model (`path`) with the requested execution provider.
#[allow(unused_variables)]
pub fn build_ort_session(
    path: &std::path::Path,
    provider: Provider,
    trt_batch: usize,
    trt_imgsz: u32,
) -> Result<(ort::environment::Environment, ort::session::Session), InferError> {
    let env = shared_ort_env()?;
    #[allow(unused_mut)]
    let mut builder =
        ort::session::Session::builder(&env).map_err(|e| InferError::Ort(e.to_string()))?;
    match provider {
        Provider::Cpu => {}
        Provider::Cuda => {
            #[cfg(feature = "cuda")]
            {
                builder = builder
                    .with_execution_providers([ort::ep::CUDA::default().build().error_on_failure()])
                    .map_err(|e| InferError::Ort(e.to_string()))?;
            }
            #[cfg(not(feature = "cuda"))]
            return Err(InferError::Ort(
                "IBVAP_EP=cuda but built without --features cuda".into(),
            ));
        }
        Provider::TensorRt => {
            #[cfg(feature = "tensorrt")]
            {
                let cache =
                    std::env::var("IBVAP_TRT_CACHE").unwrap_or_else(|_| "trt-cache".to_string());
                let _ = std::fs::create_dir_all(&cache);
                builder = builder
                    .with_execution_providers([
                        ort::ep::TensorRT::default()
                            .with_fp16(true)
                            .with_engine_cache(true)
                            .with_engine_cache_path(cache.clone())
                            .with_timing_cache(true)
                            .with_timing_cache_path(cache)
                            .with_builder_optimization_level(
                                std::env::var("IBVAP_TRT_OPT_LEVEL")
                                    .ok()
                                    .and_then(|v| v.parse().ok())
                                    .unwrap_or(3),
                            )
                            .with_detailed_build_log(std::env::var("IBVAP_TRT_BUILD_LOG").is_ok())
                            .with_profile_min_shapes(format!("images:1x3x{trt_imgsz}x{trt_imgsz}"))
                            .with_profile_opt_shapes(format!(
                                "images:{trt_batch}x3x{trt_imgsz}x{trt_imgsz}"
                            ))
                            .with_profile_max_shapes(
                                format!("images:{trt_imgsz}x{trt_imgsz}").replace(
                                    &format!("{trt_imgsz}x{trt_imgsz}"),
                                    &format!("{trt_batch}x3x{trt_imgsz}x{trt_imgsz}"),
                                ),
                            )
                            .build()
                            .error_on_failure(),
                        #[cfg(feature = "cuda")]
                        ort::ep::CUDA::default().build().error_on_failure(),
                    ])
                    .map_err(|e| InferError::Ort(e.to_string()))?;
            }
            #[cfg(not(feature = "tensorrt"))]
            return Err(InferError::Ort(
                "IBVAP_EP=tensorrt but built without --features tensorrt".into(),
            ));
        }
    }
    let session = builder
        .commit_from_file(path)
        .map_err(|e| InferError::Ort(e.to_string()))?;
    Ok((env, session))
}

/// Build an ORT session with graceful fallback (`TensorRT -> CUDA -> CPU`) for
/// live runtime / watchdog resilience. Returns `(env, session, actual_provider)`.
pub fn build_ort_session_with_fallback(
    path: &std::path::Path,
    preferred: Provider,
    trt_batch: usize,
    trt_imgsz: u32,
) -> Result<
    (
        ort::environment::Environment,
        ort::session::Session,
        Provider,
    ),
    InferError,
> {
    let order = match preferred {
        Provider::TensorRt => vec![Provider::TensorRt, Provider::Cuda, Provider::Cpu],
        Provider::Cuda => vec![Provider::Cuda, Provider::Cpu],
        Provider::Cpu => vec![Provider::Cpu],
    };
    let mut last_err = None;
    for p in order {
        match build_ort_session(path, p, trt_batch, trt_imgsz) {
            Ok((env, sess)) => return Ok((env, sess, p)),
            Err(e) => last_err = Some(e),
        }
    }
    Err(last_err.unwrap_or_else(|| InferError::Ort("no provider available".into())))
}

pub struct Detector {
    _env: ort::environment::Environment,
    session: ort::session::Session,
    pub size: u32,
    pub batch: usize,
    pub input_fp16: bool,
    pub provider: Provider,
    /// ONNX file this session was loaded from; kept so the pipeline watchdog
    /// can reload the same weights onto `Provider::Cpu` after GPU failures.
    pub weights_path: Option<std::path::PathBuf>,
    pub last_preprocess_ms: f64,
    pub last_infer_ms: f64,
    tensor_buf: Vec<f32>,
    f16_buf: Vec<half::f16>,
    plans: HashMap<(u32, u32), Arc<ResizePlan>>,
}

impl Detector {
    pub fn load(path: &std::path::Path) -> Result<Self, InferError> {
        Self::load_batch(path, 8)
    }

    /// Exported model has fixed input (max_batch,3,640,640); short
    /// batches are padded (detector.py / config model.max_batch=8).
    pub fn load_batch(path: &std::path::Path, batch: usize) -> Result<Self, InferError> {
        Self::load_batch_provider(path, batch, Provider::from_env())
    }

    pub fn load_batch_provider(
        path: &std::path::Path,
        batch: usize,
        provider: Provider,
    ) -> Result<Self, InferError> {
        let (env, session) = build_ort_session(path, provider, batch, 640)?;
        Ok(Self::from_session(
            env,
            session,
            batch,
            provider,
            Some(path.to_path_buf()),
        ))
    }

    pub fn load_batch_with_fallback(
        path: &std::path::Path,
        batch: usize,
        preferred: Provider,
    ) -> Result<Self, InferError> {
        let (env, session, actual) = build_ort_session_with_fallback(path, preferred, batch, 640)?;
        Ok(Self::from_session(
            env,
            session,
            batch,
            actual,
            Some(path.to_path_buf()),
        ))
    }

    fn from_session(
        env: ort::environment::Environment,
        session: ort::session::Session,
        batch: usize,
        provider: Provider,
        weights_path: Option<std::path::PathBuf>,
    ) -> Self {
        let size = 640u32;
        let input_fp16 = matches!(
            session.inputs().first().map(|i| i.dtype()),
            Some(ort::value::ValueType::Tensor {
                ty: ort::value::TensorElementType::Float16,
                ..
            })
        );
        let plane = 3 * size as usize * size as usize;
        let tensor_buf = vec![114.0f32 / 255.0; batch * plane];
        let f16_buf = if input_fp16 {
            vec![half::f16::from_f32(114.0 / 255.0); batch * plane]
        } else {
            Vec::new()
        };
        Self {
            _env: env,
            session,
            size,
            batch,
            input_fp16,
            provider,
            weights_path,
            last_preprocess_ms: 0.0,
            last_infer_ms: 0.0,
            tensor_buf,
            f16_buf,
            plans: HashMap::new(),
        }
    }

    pub fn detect(
        &mut self,
        img: &image::RgbImage,
        cfg: Option<&Config>,
    ) -> Result<Vec<Detection>, InferError> {
        Ok(self
            .detect_batch(&[img], cfg)?
            .into_iter()
            .next()
            .unwrap_or_default())
    }

    pub fn detect_batch(
        &mut self,
        imgs: &[&image::RgbImage],
        cfg: Option<&Config>,
    ) -> Result<Vec<Vec<Detection>>, InferError> {
        let t_pre = std::time::Instant::now();
        let size = self.size as usize;
        let size_u = self.size;
        let n = imgs.len().min(self.batch);
        let plane = 3 * size * size;

        // Ensure cached ResizePlans exist for all frame resolutions in this batch.
        let mut img_plans: Vec<(Arc<ResizePlan>, Letterbox)> = Vec::with_capacity(n);
        for img in imgs.iter().take(n) {
            let (w, h) = img.dimensions();
            let lb = Letterbox::new(w, h, size_u);
            let plan = self
                .plans
                .entry((w, h))
                .or_insert_with(|| {
                    let nw = (w as f32 * lb.scale).round() as u32;
                    let nh = (h as f32 * lb.scale).round() as u32;
                    Arc::new(ResizePlan::new(w, h, nw, nh))
                })
                .clone();
            img_plans.push((plan, lb));
        }

        // Parallel direct-to-pooled-tensor preprocess (zero 39 MB alloc per tick).
        let lbs: Vec<Letterbox> = std::thread::scope(|scope| {
            let mut rest = &mut self.tensor_buf[..n * plane];
            let mut handles = Vec::with_capacity(n);
            for (img, (plan, lb)) in imgs.iter().take(n).zip(img_plans) {
                let (chunk, tail) = rest.split_at_mut(plane);
                rest = tail;
                handles.push(scope.spawn(move || {
                    let (ox, oy) = (lb.pad_x.round() as u32, lb.pad_y.round() as u32);
                    plan.letterbox_into(img, size_u, ox, oy, chunk);
                    lb
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("preprocess thread"))
                .collect()
        });
        self.last_preprocess_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        let t_inf = std::time::Instant::now();
        let outputs = if self.input_fp16 {
            for (dst, &src) in self.f16_buf[..n * plane]
                .iter_mut()
                .zip(self.tensor_buf[..n * plane].iter())
            {
                *dst = half::f16::from_f32(src);
            }
            let view = ArrayView4::from_shape((self.batch, 3, size, size), &self.f16_buf)
                .map_err(|e| InferError::Ort(e.to_string()))?;
            let input = ort::value::TensorRef::from_array_view(view)
                .map_err(|e| InferError::Ort(e.to_string()))?;
            self.session
                .run(ort::inputs![input])
                .map_err(|e| InferError::Ort(e.to_string()))?
        } else {
            let view = ArrayView4::from_shape((self.batch, 3, size, size), &self.tensor_buf)
                .map_err(|e| InferError::Ort(e.to_string()))?;
            let input = ort::value::TensorRef::from_array_view(view)
                .map_err(|e| InferError::Ort(e.to_string()))?;
            self.session
                .run(ort::inputs![input])
                .map_err(|e| InferError::Ort(e.to_string()))?
        };
        self.last_infer_ms = t_inf.elapsed().as_secs_f64() * 1000.0;

        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| InferError::Ort(e.to_string()))?;
        let shape: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
        let mut out = vec![];
        match shape.as_slice() {
            [b, k, 6] => {
                for i in 0..imgs.len().min(*b) {
                    let slice = &data[i * k * 6..(i + 1) * k * 6];
                    let (w, h) = imgs[i].dimensions();
                    out.push(decode(slice, &[1, *k, 6], &lbs[i], w, h, cfg)?);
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

/// Crop an `RgbImage` to `[x1, y1, x2, y2]` clamped to image bounds.
pub fn crop_rgb(img: &image::RgbImage, bbox: [f32; 4]) -> Option<image::RgbImage> {
    let (w, h) = img.dimensions();
    let x1 = (bbox[0].floor() as i64).clamp(0, w as i64) as u32;
    let y1 = (bbox[1].floor() as i64).clamp(0, h as i64) as u32;
    let x2 = (bbox[2].ceil() as i64).clamp(0, w as i64) as u32;
    let y2 = (bbox[3].ceil() as i64).clamp(0, h as i64) as u32;
    if x2 <= x1 + 1 || y2 <= y1 + 1 {
        return None;
    }
    Some(image::imageops::crop_imm(img, x1, y1, x2 - x1, y2 - y1).to_image())
}

/// True when a profile label / weights filename denotes a thermal (IR) model.
pub fn is_thermal_name(name: &str) -> bool {
    name.to_ascii_lowercase().contains("thermal")
}

/// Thermal (IR) contrast stretch. Long-wave IR cameras deliver low-contrast
/// 8-bit luma; a 0.5..99.5 percentile linear stretch (single LUT shared by R/G/B
/// so a greyscale feed stays grey and a false-colour feed keeps its palette)
/// restores edge detail before the detector sees the letterboxed frame.
pub fn thermal_stretch(img: &image::RgbImage) -> image::RgbImage {
    let raw = img.as_raw();
    if raw.len() < 3 {
        return img.clone();
    }
    let mut hist = [0u64; 256];
    let pixels = raw.len() / 3;
    let step = (pixels / 65_536).max(1);
    let mut n = 0u64;
    let mut idx = 0usize;
    while idx + 2 < raw.len() {
        let y = (77 * raw[idx] as u32 + 150 * raw[idx + 1] as u32 + 29 * raw[idx + 2] as u32) >> 8;
        hist[(y as usize).min(255)] += 1;
        n += 1;
        idx += step * 3;
    }
    if n == 0 {
        return img.clone();
    }
    let lo_target = (n as f64 * 0.005).ceil() as u64;
    let hi_target = (n as f64 * 0.995).ceil() as u64;
    let mut acc = 0u64;
    let mut lo = 0usize;
    let mut hi = 255usize;
    let mut lo_set = false;
    for (v, &c) in hist.iter().enumerate() {
        acc += c;
        if !lo_set && acc >= lo_target {
            lo = v;
            lo_set = true;
        }
        if acc >= hi_target {
            hi = v;
            break;
        }
    }
    if hi <= lo + 4 {
        return img.clone();
    }
    let span = (hi - lo) as f32;
    let mut lut = [0u8; 256];
    for (v, slot) in lut.iter_mut().enumerate() {
        *slot = (((v as f32 - lo as f32) / span) * 255.0)
            .round()
            .clamp(0.0, 255.0) as u8;
    }
    let mut out = vec![0u8; raw.len()];
    for (dst, src) in out.iter_mut().zip(raw.iter()) {
        *dst = lut[*src as usize];
    }
    image::RgbImage::from_raw(img.width(), img.height(), out).unwrap_or_else(|| img.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiple_models_share_one_ort_environment() {
        // Regression: ort 2.0-rc allows a single Environment per process, so
        // loading a second model used to fail with "only one environment is
        // allowed per process" (secondary subsystems silently stayed unloaded).
        // The shared environment must let every model kind load side by side.
        let models = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("models");
        let yolo = models.join("yolo26n.onnx");
        let weapon = models.join("weapon_detector.onnx");
        let pose = models.join("yolo26n-pose.onnx");
        let platerec = models.join("license_plate_detector.onnx");
        if !yolo.is_file() {
            return;
        }
        let det =
            Detector::load_batch_with_fallback(&yolo, 1, Provider::Cpu).expect("primary detector");
        assert_eq!(det.provider, Provider::Cpu);
        // Same weights a second time: two sessions, same env.
        let det2 =
            Detector::load_batch_with_fallback(&yolo, 1, Provider::Cpu).expect("second detector");
        assert_eq!(det2.provider, Provider::Cpu);
        // Different model files, separate sessions.
        let mut loaded = 0usize;
        for p in [&weapon, &pose, &platerec] {
            if !p.is_file() {
                continue;
            }
            let d = Detector::load_batch_with_fallback(p, 1, Provider::Cpu)
                .unwrap_or_else(|e| panic!("{} should load with shared env: {e}", p.display()));
            assert_eq!(d.provider, Provider::Cpu);
            loaded += 1;
        }
        assert!(
            loaded >= 1,
            "expected at least one secondary model to exercise the shared env"
        );
        // The shared environment handle is stable across calls.
        let e1 = shared_ort_env().unwrap();
        let e2 = shared_ort_env().unwrap();
        drop(e1);
        drop(e2);
        assert!(SHARED_ORT_ENV.get().is_some());
    }

    #[test]
    fn fixed_batch_size_is_constant_so_cuda_plans_once() {
        // Regression: secondary models run with a variable crop count (number
        // of people/vehicles per pass). Every call whose batch size differed
        // from the previous call made the CUDA EP re-benchmark cuDNN kernels
        // (~140 ms per call), stalling the tick at six cameras. Padding every
        // call to the same cap keeps the input shape constant.
        for n in 1..=24 {
            assert_eq!(fixed_batch_size(n, 24), 24);
            assert_eq!(fixed_batch_size(n, 16), 16);
        }
        assert_eq!(fixed_batch_size(0, 0), 1);
        assert_eq!(fixed_batch_size(3, 3), 3);
    }

    #[test]
    fn thermal_stretch_expands_low_contrast_range() {
        // Narrow 80..130 band -> stretched close to the full 0..255 range.
        let mut img = image::RgbImage::new(16, 16);
        for (x, _, p) in img.enumerate_pixels_mut() {
            let v = 80 + (x as u8 * 3).min(50);
            *p = image::Rgb([v, v, v]);
        }
        let out = thermal_stretch(&img);
        let min = out.pixels().map(|p| p[0]).min().unwrap();
        let max = out.pixels().map(|p| p[0]).max().unwrap();
        assert!(min <= 10, "stretched min {min}");
        assert!(max >= 245, "stretched max {max}");
        // Still grey (R == G == B).
        assert!(out.pixels().all(|p| p[0] == p[1] && p[1] == p[2]));
        // Flat frames are returned unchanged rather than amplifying noise.
        let flat = image::RgbImage::from_pixel(8, 8, image::Rgb([90, 90, 90]));
        assert_eq!(thermal_stretch(&flat).as_raw(), flat.as_raw());
        assert!(is_thermal_name("yolo26n_thermal_20260909_211551"));
        assert!(!is_thermal_name("yolo26n"));
    }
    #[test]
    fn decode_nms_free_head() {
        let lb = Letterbox::new(1280, 720, 640);
        let data = vec![
            320., 320., 400., 500., 0.9, 0., 0., 0., 50., 50., 0.2, 2., 0., 0., 50., 50., 0.99, 16.,
        ];
        let dets = decode(&data, &[1, 3, 6], &lb, 1280, 720, None).unwrap();
        assert_eq!(dets.len(), 1);
        assert_eq!(dets[0].label, "person");
        assert!((dets[0].bbox[0] - 640.).abs() < 1.0);
    }
    #[test]
    fn decode_classic_head_with_nms() {
        let lb = Letterbox::new(640, 640, 640);
        let mut data = vec![0f32; 84 * 2];
        for a in 0..2 {
            data[a] = 320.;
            data[2 + a] = 320.;
            data[4 + a] = 100.;
            data[6 + a] = 200.;
            data[8 + a] = if a == 0 { 0.9 } else { 0.8 };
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
        assert!((t[[0, 0, 0, 0]] - 114.0 / 255.0).abs() < 1e-6);
        assert!((t[[0, 0, 320, 320]] - 1.0).abs() < 0.05);
        assert!((lb.scale - 0.5).abs() < 1e-6);
    }

    #[test]
    fn resize_bilinear_cv2_no_kernel_widening() {
        let mut img = image::RgbImage::new(4, 1);
        img.put_pixel(1, 0, image::Rgb([255, 0, 0]));
        let out = resize_bilinear_cv2(&img, 2, 1);
        assert_eq!(out.get_pixel(0, 0)[0], 128);
        assert_eq!(out.get_pixel(1, 0)[0], 0);
    }
    #[test]
    fn bad_shape_named() {
        let lb = Letterbox::new(640, 640, 640);
        assert!(decode(&[0.], &[7], &lb, 640, 640, None).is_err());
    }
}
