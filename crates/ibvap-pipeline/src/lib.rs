//! nvstreammux-style multi-stream pipeline (Rust/ort, NOT NVIDIA
//! DeepStream): per-stream one-deep slots drained on a shared tick,
//! motion gating (port of ibvap/motion_gate.py), adaptive frame
//! skipping (detector.py rate limiter + load adaptation), one batched
//! inference call per chunk, demux to per-stream tracked results with
//! carry-forward extrapolation between detector passes.
use ibvap_core::{Config, Detection, TrackTrail};
use ibvap_inference::{Detector, Provider};
use ibvap_tracking::Tracker;
use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

fn now_epoch_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Raise the calling thread to the highest non-realtime scheduling priority
/// (Windows `THREAD_PRIORITY_HIGHEST`).
///
/// The pipeline thread has to finish a tick (mux, secondary models, parallel
/// preview JPEG encode, per-camera loop) within one preview frame interval.
/// At Normal priority Windows routinely left this bursty thread waiting behind
/// background work: measured on the 6-camera rig, preview JPEG encodes inside
/// the tick took 90-230 ms wall versus 7-15 ms for the same image in a
/// foreground process, and ticks ran at ~3/s. Raising the process to High and
/// this thread to Highest brought the same encodes down to 5-24 ms and ticks
/// to ~15/s. Best-effort: failures are ignored.
pub fn raise_current_thread_priority() {
    use windows::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
    };
    // SAFETY: GetCurrentThread returns a pseudo-handle for the calling thread
    // and SetThreadPriority only adjusts that thread's scheduling priority.
    let _ = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
}

/// Per-camera counters published to `/status` and `/api/health`.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct CamStreamStats {
    pub fps: f64,
    pub frames_in: u64,
    pub frames_inferred: u64,
    pub frames_gated: u64,
    pub frames_rate_skipped: u64,
    pub last_frame_ts: f64,
}

pub mod async_runner;
pub mod engine;

// ---------- Motion gate (motion_gate.py port) ----------
#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct GateStats {
    pub considered: u64,
    pub passed: u64,
    pub skipped: u64,
    pub forced: u64,
    pub last_ratio: f64,
}
impl GateStats {
    pub fn skip_pct(&self) -> f64 {
        if self.considered == 0 {
            0.0
        } else {
            100.0 * self.skipped as f64 / self.considered as f64
        }
    }
}

pub struct MotionGate {
    pub pixel_threshold: u8,
    pub area_threshold: f64,
    pub force_every: u64,
    pub hold_frames: u64,
    prev: Option<Vec<u8>>,
    since_pass: u64,
    hold: u64,
    pub stats: GateStats,
    pub last_pass_was_motion: bool,
}
impl Default for MotionGate {
    fn default() -> Self {
        Self {
            pixel_threshold: 18,
            area_threshold: 0.002,
            force_every: 8,
            hold_frames: 3,
            prev: None,
            since_pass: 0,
            hold: 0,
            stats: GateStats::default(),
            last_pass_was_motion: false,
        }
    }
}
impl MotionGate {
    pub fn from_config(cfg: Option<&Config>) -> Self {
        let mut g = Self::default();
        if let Some(c) = cfg {
            g.pixel_threshold = c.f64_path(&["model", "motion", "pixel_threshold"], 18.0) as u8;
            g.area_threshold = c.f64_path(&["model", "motion", "area_threshold"], 0.002);
            g.force_every = c
                .f64_path(&["model", "motion", "force_every"], 8.0)
                .max(1.0) as u64;
            g.hold_frames = c.f64_path(&["model", "motion", "hold_frames"], 3.0) as u64;
        }
        g
    }
    /// 160x90 greyscale, box-downscale (INTER_AREA equivalent at integer
    /// ratios), 5x5 gaussian blur (sigma 1.1, cv2 default for ksize 5).
    fn prepare(img: &image::RgbImage) -> Vec<u8> {
        const W: u32 = 160;
        const H: u32 = 90;
        // Bilinear downscale (motion_gate.py uses INTER_AREA; at 8x the
        // changed-pixel ratio is equivalent for gating, and this is
        // ~50x cheaper than naive box averaging with bounds checks).
        let small = ibvap_inference::resize_bilinear_cv2(img, W, H);
        let mut grey = vec![0f32; (W * H) as usize];
        for (i, p) in small.pixels().enumerate() {
            grey[i] = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
        }
        // separable gaussian [1,4,6,4,1]/16 approx of cv2 (5,5) sigma 1.1
        let k = [1f32, 4.0, 6.0, 4.0, 1.0];
        let mut tmp = vec![0f32; grey.len()];
        for y in 0..H as i32 {
            for x in 0..W as i32 {
                let mut s = 0f32;
                for (i, kv) in k.iter().enumerate() {
                    let xx = (x + i as i32 - 2).clamp(0, W as i32 - 1);
                    s += kv * grey[(y * W as i32 + xx) as usize];
                }
                tmp[(y * W as i32 + x) as usize] = s / 16.0;
            }
        }
        let mut out = vec![0u8; grey.len()];
        for y in 0..H as i32 {
            for x in 0..W as i32 {
                let mut s = 0f32;
                for (i, kv) in k.iter().enumerate() {
                    let yy = (y + i as i32 - 2).clamp(0, H as i32 - 1);
                    s += kv * tmp[(yy * W as i32 + x) as usize];
                }
                out[(y * W as i32 + x) as usize] = (s / 16.0).round().clamp(0.0, 255.0) as u8;
            }
        }
        out
    }
    pub fn should_detect(&mut self, img: &image::RgbImage) -> bool {
        self.stats.considered += 1;
        let current = Self::prepare(img);
        let Some(prev) = &self.prev else {
            self.prev = Some(current);
            self.since_pass = 0;
            self.stats.passed += 1;
            self.stats.forced += 1;
            self.last_pass_was_motion = false;
            return true;
        };
        let changed = prev
            .iter()
            .zip(current.iter())
            .filter(|(a, b)| a.abs_diff(**b) > self.pixel_threshold)
            .count();
        let ratio = changed as f64 / current.len() as f64;
        self.stats.last_ratio = ratio;
        self.prev = Some(current);
        let moved = ratio >= self.area_threshold;
        if moved {
            self.hold = self.hold_frames;
        }
        self.since_pass += 1;
        let forced = self.since_pass >= self.force_every;
        if moved || self.hold > 0 || forced {
            self.last_pass_was_motion = moved || self.hold > 0;
            if self.hold > 0 && !moved {
                self.hold -= 1;
            }
            if forced && !moved {
                self.stats.forced += 1;
            }
            self.since_pass = 0;
            self.stats.passed += 1;
            return true;
        }
        self.stats.skipped += 1;
        false
    }
    pub fn reset(&mut self) {
        self.prev = None;
        self.hold = 0;
        self.since_pass = 0;
    }
}

// ---------- Adaptive frame skipping ----------
/// detector.py rate limiter: detect at detect_fps on a stream_fps tick,
/// shared tick so all cameras come due in the same pass (full batch).
/// Load adaptation on top: if measured batch latency exceeds the tick
/// budget, detect_every grows (max 4x base); with headroom it relaxes
/// back toward base. Never below base.
#[derive(Debug, Clone)]
pub struct AdaptiveSkip {
    pub stream_fps: f64,
    pub detect_fps: f64,
    pub base_every: u64,
    pub detect_every: u64,
    ema_ms: f64,
    pub adjustments: u64,
}
impl AdaptiveSkip {
    pub fn new(stream_fps: f64, detect_fps: f64) -> Self {
        let base = ((stream_fps / detect_fps.max(0.1)).round() as u64).max(1);
        Self {
            stream_fps,
            detect_fps,
            base_every: base,
            detect_every: base,
            ema_ms: 0.0,
            adjustments: 0,
        }
    }
    pub fn from_config(cfg: Option<&Config>) -> Self {
        match cfg {
            Some(c) => Self::new(
                c.f64_path(&["model", "stream_fps"], 24.0),
                c.f64_path(&["model", "detect_fps"], 8.0),
            ),
            None => Self::new(24.0, 8.0),
        }
    }
    /// Feed measured batch latency; budget = one tick (1000/stream_fps)
    /// times detect_every (detector passes are that far apart).
    pub fn observe_latency(&mut self, batch_ms: f64) {
        self.ema_ms = if self.ema_ms == 0.0 {
            batch_ms
        } else {
            0.7 * self.ema_ms + 0.3 * batch_ms
        };
        let budget = 1000.0 / self.stream_fps * self.detect_every as f64;
        if self.ema_ms > budget && self.detect_every < self.base_every * 4 {
            self.detect_every += 1;
            self.adjustments += 1;
        } else if self.ema_ms < budget * 0.4 && self.detect_every > self.base_every {
            self.detect_every -= 1;
            self.adjustments += 1;
        }
    }
    pub fn ema_ms(&self) -> f64 {
        self.ema_ms
    }
}

// ---------- Stream muxer ----------
#[derive(Debug, Clone, serde::Serialize)]
pub struct StreamResult {
    pub cam_id: i64,
    pub seq: u64,
    pub inferred: bool,
    pub gated: bool,
    pub detections: Vec<Detection>,
}
#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct MuxStats {
    pub ticks: u64,
    pub frames_in: u64,
    pub frames_inferred: u64,
    pub frames_gated: u64,
    pub frames_rate_skipped: u64,
    pub detector_passes: u64,
    pub padded_frames: u64,
    pub last_batch: usize,
    pub last_infer_ms: f64,
}
impl MuxStats {
    pub fn skip_pct(&self) -> f64 {
        if self.frames_in == 0 {
            0.0
        } else {
            100.0 * (self.frames_gated + self.frames_rate_skipped) as f64 / self.frames_in as f64
        }
    }
}

struct CamState {
    gate: MotionGate,
    tracker: Tracker,
    last_detect_tick: i64,
    last_dets: Vec<Detection>,
    prev_dets: Vec<Detection>,
    slot: Option<(u64, image::RgbImage)>,
    frames_in: u64,
    frames_inferred: u64,
    frames_gated: u64,
    frames_rate_skipped: u64,
    last_frame_ts: f64,
    fps_ema: f64,
}

pub struct StreamMuxer {
    detector: Detector,
    cfg: Option<Config>,
    pub skip: AdaptiveSkip,
    pub motion_gating: bool,
    pub max_batch: usize,
    tick: i64,
    cams: HashMap<i64, CamState>,
    pub stats: MuxStats,
    /// GPU -> CPU watchdog state (published to `/api/health`).
    consecutive_infer_errors: u32,
    pub last_infer_error: Option<String>,
    pub degraded: bool,
    pub infer_errors: u64,
    pub failover_events: u32,
    pub failover_attempts: u32,
}
impl StreamMuxer {
    pub fn new(detector: Detector, cfg: Option<Config>) -> Self {
        let skip = AdaptiveSkip::from_config(cfg.as_ref());
        let motion_gating = cfg
            .as_ref()
            .and_then(|c| c.get_path(&["model", "motion_gating"]))
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let max_batch = cfg
            .as_ref()
            .map(|c| c.f64_path(&["model", "max_batch"], 8.0) as usize)
            .unwrap_or(8)
            .max(1);
        Self {
            detector,
            cfg,
            skip,
            motion_gating,
            max_batch,
            tick: -1,
            cams: HashMap::new(),
            stats: MuxStats::default(),
            consecutive_infer_errors: 0,
            last_infer_error: None,
            degraded: false,
            infer_errors: 0,
            failover_events: 0,
            failover_attempts: 0,
        }
    }

    /// Feed one failed primary-inference call through the watchdog. After 3
    /// consecutive failures (and whenever 3 more accumulate after a failed
    /// reload) the detector is reloaded onto `Provider::Cpu` and `degraded`
    /// stays true until a fresh detector is swapped in from the API.
    pub fn record_infer_error(&mut self, err: &str) {
        self.consecutive_infer_errors += 1;
        self.infer_errors += 1;
        self.last_infer_error = Some(err.to_string());
        if self.consecutive_infer_errors >= 3 {
            self.consecutive_infer_errors = 0;
            self.failover_to_cpu();
        }
    }

    fn failover_to_cpu(&mut self) {
        self.failover_attempts += 1;
        self.degraded = true;
        let failing_provider = self.detector.provider;
        if failing_provider == Provider::Cpu {
            // Already on CPU: nothing to reload; the error stays surfaced.
            return;
        }
        let Some(path) = self.detector.weights_path.clone() else {
            let last = self.last_infer_error.clone().unwrap_or_default();
            self.last_infer_error = Some(format!(
                "{} inference failed and the detector has no weights path for CPU reload: {last}",
                failing_provider.name()
            ));
            return;
        };
        let batch = self.detector.batch;
        match Detector::load_batch_provider(&path, batch, Provider::Cpu) {
            Ok(det) => {
                println!(
                    "ibvap-pipeline: watchdog reloaded {} onto CPU after repeated {} inference errors",
                    path.display(),
                    failing_provider.name()
                );
                self.detector = det;
                self.failover_events += 1;
            }
            Err(e) => {
                let last = self.last_infer_error.clone().unwrap_or_default();
                self.last_infer_error = Some(format!(
                    "{} inference failed ({last}); CPU reload of {} failed: {e}",
                    failing_provider.name(),
                    path.display()
                ));
            }
        }
    }

    /// Test hook: label the detector as a CUDA provider and push `times`
    /// synthetic inference failures through the watchdog. No GPU is required
    /// because the reload path loads the same weights on `Provider::Cpu`.
    pub fn simulate_gpu_failures(&mut self, times: u32, msg: &str) {
        self.detector.provider = Provider::Cuda;
        for _ in 0..times {
            self.record_infer_error(msg);
        }
    }
    fn cam(&mut self, id: i64) -> &mut CamState {
        let cfg = self.cfg.clone();
        self.cams.entry(id).or_insert_with(|| CamState {
            gate: MotionGate::from_config(cfg.as_ref()),
            tracker: Tracker::new(),
            last_detect_tick: -1_000_000,
            last_dets: vec![],
            prev_dets: vec![],
            slot: None,
            frames_in: 0,
            frames_inferred: 0,
            frames_gated: 0,
            frames_rate_skipped: 0,
            last_frame_ts: 0.0,
            fps_ema: 0.0,
        })
    }
    /// One-deep slot per stream (nvstreammux-style): newest frame wins,
    /// older unprocessed frames are dropped, never queued.
    pub fn push_frame(&mut self, cam_id: i64, seq: u64, img: image::RgbImage) {
        self.cam(cam_id).slot = Some((seq, img));
    }
    pub fn provider_name(&self) -> &'static str {
        self.detector.provider.name()
    }
    pub fn detector_mut(&mut self) -> &mut Detector {
        &mut self.detector
    }
    /// Install a freshly loaded detector (API model switch) and clear the
    /// watchdog's degraded/error state.
    pub fn swap_detector(&mut self, detector: Detector) {
        self.detector = detector;
        self.degraded = false;
        self.last_infer_error = None;
        self.consecutive_infer_errors = 0;
    }
    pub fn trails(&self, cam_id: i64, frame_w: f32, frame_h: f32) -> Vec<TrackTrail> {
        self.cams
            .get(&cam_id)
            .map(|c| c.tracker.trails(frame_w, frame_h))
            .unwrap_or_default()
    }
    pub fn gate_stats(&self, cam_id: i64) -> Option<GateStats> {
        self.cams.get(&cam_id).map(|c| c.gate.stats.clone())
    }
    /// Snapshot of per-camera frame counts, gating and FPS for the status API.
    pub fn camera_stats(&self) -> HashMap<i64, CamStreamStats> {
        self.cams
            .iter()
            .map(|(&id, c)| {
                (
                    id,
                    CamStreamStats {
                        fps: c.fps_ema,
                        frames_in: c.frames_in,
                        frames_inferred: c.frames_inferred,
                        frames_gated: c.frames_gated,
                        frames_rate_skipped: c.frames_rate_skipped,
                        last_frame_ts: c.last_frame_ts,
                    },
                )
            })
            .collect()
    }
    /// Drain all slots on one shared tick; returns one result per stream
    /// that had a frame. Inferred streams went through ONE batched call
    /// per max_batch chunk; others carry tracks forward extrapolated.
    pub fn process_tick(&mut self) -> Vec<StreamResult> {
        self.tick += 1;
        self.stats.ticks += 1;
        let tick = self.tick;
        let detect_every = self.skip.detect_every as i64;
        let mut ids: Vec<i64> = self.cams.keys().cloned().collect();
        ids.sort();
        let mut to_infer: Vec<(i64, u64, image::RgbImage)> = vec![];
        let mut results: Vec<StreamResult> = vec![];
        for id in ids {
            let Some((seq, img)) = self.cam(id).slot.take() else {
                continue;
            };
            self.stats.frames_in += 1;
            let now = now_epoch_s();
            {
                let st = self.cam(id);
                st.frames_in += 1;
                if st.last_frame_ts > 0.0 {
                    let dt = now - st.last_frame_ts;
                    if dt > 1e-3 {
                        let inst = 1.0 / dt;
                        st.fps_ema = if st.fps_ema == 0.0 {
                            inst
                        } else {
                            0.85 * st.fps_ema + 0.15 * inst
                        };
                    }
                }
                st.last_frame_ts = now;
            }
            if tick - self.cam(id).last_detect_tick < detect_every {
                self.stats.frames_rate_skipped += 1;
                self.cam(id).frames_rate_skipped += 1;
                results.push(self.carry(id, seq, false));
                continue;
            }
            if self.motion_gating && !self.cam(id).gate.should_detect(&img) {
                self.stats.frames_gated += 1;
                self.cam(id).frames_gated += 1;
                self.cam(id).last_detect_tick = tick;
                results.push(self.carry(id, seq, true));
                continue;
            }
            to_infer.push((id, seq, img));
        }
        for chunk in to_infer.chunks(self.max_batch) {
            let refs: Vec<&image::RgbImage> = chunk.iter().map(|c| &c.2).collect();
            let t0 = std::time::Instant::now();
            match self.detector.detect_batch(&refs, self.cfg.as_ref()) {
                Ok(outputs) => {
                    self.consecutive_infer_errors = 0;
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    self.stats.detector_passes += 1;
                    self.stats.frames_inferred += chunk.len() as u64;
                    self.stats.padded_frames +=
                        (self.detector.batch - chunk.len().min(self.detector.batch)) as u64;
                    self.stats.last_batch = chunk.len();
                    self.stats.last_infer_ms = ms;
                    self.skip.observe_latency(ms);
                    for ((id, seq, _), dets) in chunk.iter().zip(outputs) {
                        let st = self.cam(*id);
                        st.last_detect_tick = tick;
                        st.frames_inferred += 1;
                        st.prev_dets = st.last_dets.clone();
                        let tracked = st.tracker.update(dets);
                        st.last_dets = tracked.clone();
                        results.push(StreamResult {
                            cam_id: *id,
                            seq: *seq,
                            inferred: true,
                            gated: false,
                            detections: tracked,
                        });
                    }
                }
                Err(e) => {
                    // Never panic the pipeline thread on an ORT failure: count it,
                    // degrade to carried-forward tracks, and let the watchdog
                    // reload the models onto CPU after 3 consecutive errors.
                    self.record_infer_error(&e.to_string());
                    for (id, seq, _) in chunk {
                        results.push(self.carry(*id, *seq, false));
                    }
                }
            }
        }
        results.sort_by_key(|r| r.cam_id);
        results
    }
    fn carry(&mut self, id: i64, seq: u64, gated: bool) -> StreamResult {
        // Linear extrapolation by per-track velocity between passes.
        let every = self.skip.detect_every as f32;
        let st = self.cam(id);
        let dets = st
            .last_dets
            .iter()
            .map(|d| {
                let mut d = d.clone();
                if let Some(prev) = st
                    .prev_dets
                    .iter()
                    .find(|p| p.track_id.is_some() && p.track_id == d.track_id)
                {
                    for i in 0..4 {
                        d.bbox[i] += (d.bbox[i] - prev.bbox[i]) / every;
                    }
                }
                d
            })
            .collect();
        StreamResult {
            cam_id: id,
            seq,
            inferred: false,
            gated,
            detections: dets,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn frame(v: u8, box_x: Option<u32>) -> image::RgbImage {
        let mut img = image::RgbImage::from_pixel(1280, 720, image::Rgb([v, v, v]));
        if let Some(x) = box_x {
            for y in 200..500 {
                for xx in x..x + 200 {
                    img.put_pixel(xx, y, image::Rgb([255, 255, 255]));
                }
            }
        }
        img
    }
    #[test]
    fn gate_static_skips_then_forces() {
        let mut g = MotionGate::default(); // force_every 8
        assert!(g.should_detect(&frame(40, None))); // first
        let mut passed = 0;
        for _ in 0..16 {
            if g.should_detect(&frame(40, None)) {
                passed += 1;
            }
        }
        assert_eq!(passed, 2); // forced every 8 gate calls
        assert!(g.stats.skipped >= 14);
    }
    #[test]
    fn gate_motion_passes_and_holds() {
        let mut g = MotionGate::default();
        assert!(g.should_detect(&frame(40, None)));
        assert!(g.should_detect(&frame(40, Some(100)))); // big new box
        assert!(g.last_pass_was_motion);
        // hold tail: static again but gate stays open briefly
        assert!(g.should_detect(&frame(40, Some(100))));
    }
    #[test]
    fn adaptive_skip_load_response() {
        let mut s = AdaptiveSkip::new(24.0, 8.0);
        assert_eq!(s.base_every, 3);
        for _ in 0..20 {
            s.observe_latency(500.0);
        } // way over budget
        assert!(s.detect_every > 3 && s.detect_every <= 12);
        let raised = s.detect_every;
        for _ in 0..40 {
            s.observe_latency(1.0);
        } // headroom
        assert!(s.detect_every < raised);
        assert!(s.detect_every >= 3); // never below base
    }

    #[test]
    fn watchdog_reloads_cpu_after_three_gpu_failures() {
        let model = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("models")
            .join("yolo26n.onnx");
        if !model.is_file() {
            return;
        }
        let det = Detector::load_batch_with_fallback(&model, 1, Provider::Cpu).unwrap();
        let mut mux = StreamMuxer::new(det, None);
        assert_eq!(mux.provider_name(), "cpu");
        assert!(!mux.degraded);

        // Two failures are below the threshold: no failover yet.
        mux.simulate_gpu_failures(2, "simulated CUDA error");
        assert!(!mux.degraded);
        assert_eq!(mux.failover_events, 0);
        assert_eq!(mux.infer_errors, 2);

        // Third consecutive failure triggers the CUDA -> CPU reload.
        mux.simulate_gpu_failures(1, "simulated CUDA error");
        assert!(mux.degraded);
        assert_eq!(mux.failover_events, 1);
        assert_eq!(mux.failover_attempts, 1);
        assert_eq!(mux.provider_name(), "cpu");
        assert!(mux
            .last_infer_error
            .as_deref()
            .unwrap()
            .contains("simulated CUDA error"));

        // The pipeline keeps producing results (no panic) while degraded, and
        // the degraded flag persists after a successful inference pass.
        mux.push_frame(0, 1, frame(40, None));
        let out = mux.process_tick();
        assert_eq!(out.len(), 1);
        assert!(mux.degraded);

        // Swapping in a fresh detector via the API clears the degraded state.
        let fresh = Detector::load_batch_with_fallback(&model, 1, Provider::Cpu).unwrap();
        mux.swap_detector(fresh);
        assert!(!mux.degraded);
        assert!(mux.last_infer_error.is_none());
    }
}
