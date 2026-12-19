//! Live capture, inference pipeline orchestration, `/ws/live` broadcaster, and alert sink forwarder.
use ibvap_capture::rtsp::{spawn_rtsp_source_with_h264, RtspHandle};
use ibvap_capture::screen::ScreenSource;
use ibvap_capture::webcam_file::MediaFoundationSource;
use ibvap_capture::ws_phone::PhoneIngestHub;
use ibvap_capture::{FrameSource, H264AnnexBEncoder};
use ibvap_core::{Config, Fence, WatchlistFile};
use ibvap_inference::{Detector, Provider};
use ibvap_logic::clips::H264Packet;
use ibvap_logic::event_store::EventStore;
use ibvap_logic::sinks::{build_sinks, drain_once, SinkRunnerState};
use ibvap_logic::watchlist::WatchlistStore;
use ibvap_logic::EvidenceChain;
use ibvap_pipeline::async_runner::{AsyncPipelineHandle, PipelineCmd, PipelineMetrics};
use ibvap_pipeline::engine::{FrameOutput, FullPipeline, SecondaryModels};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::broadcast;

/// Detect the reachable LAN IPv4 with a UDP route lookup. `connect` on a UDP
/// socket sends no packets; it only asks the OS which local interface routes
/// to the target. Returns `None` when no route exists.
pub fn detect_lan_ip() -> Option<String> {
    let sock = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    sock.connect("8.8.8.8:80").ok()?;
    let ip = sock.local_addr().ok()?.ip();
    if ip.is_unspecified() || ip.is_loopback() {
        None
    } else {
        Some(ip.to_string())
    }
}

/// Configured LAN IP unless it is empty/loopback; then use the detected route IP.
pub fn effective_lan_ip(configured: &str) -> String {
    let c = configured.trim();
    if !c.is_empty() && !c.eq_ignore_ascii_case("localhost") && c != "127.0.0.1" && c != "0.0.0.0" {
        return c.to_string();
    }
    detect_lan_ip().unwrap_or_else(|| {
        if c.is_empty() {
            "127.0.0.1".to_string()
        } else {
            c.to_string()
        }
    })
}

fn now_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[derive(Clone, Debug)]
pub enum LiveBroadcast {
    FrameJpeg { cam_id: i64, jpeg: Vec<u8> },
    MetaJson { cam_id: i64, json: String },
}

struct WorkerSlot {
    stop: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
    rtsp_stats: Option<Arc<Mutex<ibvap_capture::rtsp::RtspStats>>>,
}

impl WorkerSlot {
    fn stop_and_join(mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

pub struct RuntimeHub {
    pub phone_hub: PhoneIngestHub,
    pub watchlists: Mutex<WatchlistStore>,
    pub clips_dir: PathBuf,
    pub live_tx: broadcast::Sender<LiveBroadcast>,
    pipeline: Mutex<Option<AsyncPipelineHandle>>,
    workers: Mutex<HashMap<i64, WorkerSlot>>,
    forwarder_stop: Arc<AtomicBool>,
    switching: Arc<AtomicBool>,
    switch_error: Arc<Mutex<Option<String>>>,
    loaded_model: Arc<Mutex<Option<String>>>,
}

impl RuntimeHub {
    pub fn new(watchlists_path: PathBuf, clips_dir: PathBuf) -> Arc<Self> {
        let _ = std::fs::create_dir_all(&clips_dir);
        let (live_tx, _) = broadcast::channel(128);
        Arc::new(Self {
            phone_hub: PhoneIngestHub::new(),
            watchlists: Mutex::new(WatchlistStore::open(watchlists_path)),
            clips_dir,
            live_tx,
            pipeline: Mutex::new(None),
            workers: Mutex::new(HashMap::new()),
            forwarder_stop: Arc::new(AtomicBool::new(false)),
            switching: Arc::new(AtomicBool::new(false)),
            switch_error: Arc::new(Mutex::new(None)),
            loaded_model: Arc::new(Mutex::new(None)),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn start_live_pipeline(
        self: &Arc<Self>,
        cfg_val: &Value,
        data_dir: &Path,
        models_dir: &Path,
        fences: Vec<Fence>,
        store: EventStore,
        chain_path: PathBuf,
        streams: &[Value],
    ) {
        let cfg = Config {
            raw: serde_json::to_string(cfg_val)
                .ok()
                .and_then(|s| serde_yaml::from_str(&s).ok())
                .unwrap_or(serde_yaml::Value::Null),
        };
        // Default live server to CUDA -> CPU for fast (<2s) cold start unless IBVAP_EP=tensorrt is explicitly requested.
        let preferred = match std::env::var("IBVAP_EP").ok().as_deref() {
            Some("tensorrt") => Provider::TensorRt,
            Some("cpu") => Provider::Cpu,
            _ => {
                if cfg!(feature = "cuda") {
                    Provider::Cuda
                } else {
                    Provider::Cpu
                }
            }
        };
        let batch = cfg.usize_path(&["model", "max_batch"], 8).max(1);
        let weights_cfg = cfg.str_path(&["model", "weights"], "");
        let candidates = [
            if !weights_cfg.is_empty() {
                Some(PathBuf::from(&weights_cfg))
            } else {
                None
            },
            Some(models_dir.join(format!("yolo26n-batch{batch}.onnx"))),
            Some(models_dir.join("yolo26n.onnx")),
            Some(models_dir.join("yolo26m.onnx")),
        ];
        let Some(weights_path) = candidates.into_iter().flatten().find(|p| p.is_file()) else {
            println!(
                "ibvap-server: no primary ONNX weights found in {}; running API/relay mode",
                models_dir.display()
            );
            return;
        };

        let det = match Detector::load_batch_with_fallback(&weights_path, batch, preferred) {
            Ok(d) => d,
            Err(e) => {
                eprintln!(
                    "ibvap-server: failed loading detector {}: {e}",
                    weights_path.display()
                );
                return;
            }
        };
        println!(
            "ibvap-server: primary detector loaded {} (provider={}, batch={})",
            weights_path.display(),
            det.provider.name(),
            det.batch
        );

        // Secondary models (pose, weapon, ANPR, vehicle type, face) share the
        // primary detector's provider. Their inference calls pad variable crop
        // counts up to fixed batch buckets (see `ibvap_inference::padded_batch`)
        // so the CUDA EP plans cuDNN kernels once per bucket instead of on
        // every person/vehicle count, which used to stall the pipeline tick.
        let sec = SecondaryModels::load_from_dir(models_dir, Some(&cfg), det.provider);
        println!(
            "ibvap-server: secondary models pose={:?} weapon={:?} anpr={:?} vehicle_type={:?} face={:?}",
            sec.pose.as_ref().map(|m| m.provider.name()),
            sec.weapon.as_ref().map(|m| m.provider.name()),
            sec.anpr.as_ref().map(|m| m.provider.name()),
            sec.vehicle_cls.as_ref().map(|m| m.provider.name()),
            sec.face.as_ref().map(|m| m.provider.name()),
        );
        let wl = WatchlistStore::open(self.watchlists.lock().unwrap().path.clone());
        let shared_store = Arc::new(store);
        let shared_ev = Arc::new(Mutex::new(EvidenceChain::new(chain_path)));
        let mut full = FullPipeline::new(
            det,
            sec,
            Some(cfg.clone()),
            data_dir,
            shared_store.clone(),
            shared_ev,
            wl,
            fences,
        );
        if let Some(stem) = weights_path.file_stem().and_then(|s| s.to_str()) {
            full.set_model_name(stem);
            *self.loaded_model.lock().unwrap() = Some(stem.to_string());
        }
        full.set_models_dir(models_dir);
        // Thermal (IR) profile: weights filename, model.name or model.profile
        // containing `thermal` enables the percentile contrast stretch.
        let thermal = ibvap_inference::is_thermal_name(&weights_path.to_string_lossy())
            || ibvap_inference::is_thermal_name(&cfg.str_path(&["model", "name"], ""))
            || ibvap_inference::is_thermal_name(&cfg.str_path(&["model", "profile"], ""));
        full.set_thermal(thermal);

        let (handle, out_rx) = AsyncPipelineHandle::spawn(full);
        *self.pipeline.lock().unwrap() = Some(handle);

        // Broadcast bridge thread: AsyncPipeline outputs -> `/ws/live` subscribers.
        let hub_b = self.clone();
        std::thread::Builder::new()
            .name("ibvap-live-bcast".into())
            .spawn(move || {
                while let Ok(batch) = out_rx.recv() {
                    for item in batch {
                        if !item.jpeg.is_empty() {
                            let _ = hub_b.live_tx.send(LiveBroadcast::FrameJpeg {
                                cam_id: item.cam_id,
                                jpeg: item.jpeg.clone(),
                            });
                        }
                        let mut meta = item;
                        meta.jpeg = Vec::new();
                        if let Ok(json) = serde_json::to_string(&meta) {
                            let _ = hub_b.live_tx.send(LiveBroadcast::MetaJson {
                                cam_id: meta.cam_id,
                                json,
                            });
                        }
                    }
                }
            })
            .ok();

        // Alert sinks forwarder thread (Webhook, Syslog CEF, MQTT, Telegram, Local Audio).
        let sinks = build_sinks(Some(&cfg));
        if !sinks.is_empty() {
            let mut states: Vec<SinkRunnerState> =
                sinks.into_iter().map(SinkRunnerState::new).collect();
            let stop_f = self.forwarder_stop.clone();
            let store_f = shared_store;
            std::thread::Builder::new()
                .name("ibvap-alert-sinks".into())
                .spawn(move || {
                    while !stop_f.load(Ordering::Relaxed) {
                        let _ = drain_once(&store_f, &mut states, 5.0, 120.0, 25);
                        std::thread::sleep(Duration::from_millis(500));
                    }
                })
                .ok();
        }

        // Start capture workers for enabled streams.
        self.sync_streams(streams);
    }

    pub fn sync_streams(self: &Arc<Self>, streams: &[Value]) {
        if self.pipeline.lock().unwrap().is_none() {
            return;
        }
        let mut desired: HashMap<i64, Value> = HashMap::new();
        for s in streams {
            let enabled = s.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true);
            if !enabled {
                continue;
            }
            if let Some(id) = s.get("id").and_then(|v| v.as_i64()) {
                desired.insert(id, s.clone());
            }
        }
        let existing_ids: Vec<i64> = self.workers.lock().unwrap().keys().copied().collect();
        for id in existing_ids {
            if !desired.contains_key(&id) {
                if let Some(w) = self.workers.lock().unwrap().remove(&id) {
                    w.stop_and_join();
                }
            }
        }
        for (id, cfg) in desired {
            let has_worker = self.workers.lock().unwrap().contains_key(&id);
            if !has_worker {
                self.spawn_stream_worker(id, &cfg);
            }
        }
    }

    pub fn restart_stream(self: &Arc<Self>, cam_id: i64, stream_cfg: &Value) -> bool {
        if let Some(w) = self.workers.lock().unwrap().remove(&cam_id) {
            w.stop_and_join();
        }
        if self.pipeline.lock().unwrap().is_none() {
            return false;
        }
        self.spawn_stream_worker(cam_id, stream_cfg);
        true
    }

    fn spawn_stream_worker(self: &Arc<Self>, cam_id: i64, s: &Value) {
        let url = s
            .get("url")
            .and_then(|v| v.as_str())
            .unwrap_or("ws")
            .trim()
            .to_string();
        let decode_fps = s
            .get("decode_fps")
            .and_then(|v| v.as_f64())
            .unwrap_or(24.0)
            .clamp(1.0, 60.0);
        let interval = Duration::from_millis((1000.0 / decode_fps).round() as u64);
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let hub = self.clone();

        let lower = url.to_ascii_lowercase();
        if lower.starts_with("rtsp://") || lower.starts_with("rtsps://") {
            let handle: RtspHandle = spawn_rtsp_source_with_h264(&url, cam_id);
            let rtsp_stats = handle.stats.clone();
            let join = std::thread::Builder::new()
                .name(format!("cap-rtsp-{cam_id}"))
                .spawn(move || {
                    while !stop2.load(Ordering::Relaxed) {
                        if let Some(h264_rx) = &handle.h264_rx {
                            while let Ok(pkt) = h264_rx.try_recv() {
                                hub.push_h264(
                                    cam_id,
                                    H264Packet {
                                        ts_s: now_s(),
                                        is_keyframe: pkt.is_keyframe,
                                        width: pkt.width,
                                        height: pkt.height,
                                        annex_b: pkt.data,
                                    },
                                );
                            }
                        }
                        match handle.rx.recv_timeout(Duration::from_millis(50)) {
                            Ok(f) => hub.push_frame(f.cam_id, f.seq, f.image),
                            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                        }
                    }
                    handle.stop();
                })
                .ok();
            self.workers.lock().unwrap().insert(
                cam_id,
                WorkerSlot {
                    stop,
                    join,
                    rtsp_stats: Some(rtsp_stats),
                },
            );
            return;
        }

        let kind = if lower == "screen"
            || lower.starts_with("monitor:")
            || lower.starts_with("screen:")
            || lower.starts_with("region:")
        {
            "screen"
        } else if lower.is_empty()
            || matches!(lower.as_str(), "ws" | "phone" | "mobile" | "browser")
        {
            "phone"
        } else if lower.starts_with("webcam:") || url.chars().all(|c| c.is_ascii_digit()) {
            "webcam"
        } else if crate::api::media_kind(&url) == "youtube" {
            "youtube"
        } else {
            "file"
        }
        .to_string();

        let kind_c = kind.clone();
        let join = std::thread::Builder::new()
            .name(format!("cap-{kind_c}-{cam_id}"))
            .spawn(move || {
                let mut enc: Option<H264AnnexBEncoder> = None;
                let mut seq = 0u64;
                if kind_c == "phone" {
                    let phone_src = hub.phone_hub.clone();
                    while !stop2.load(Ordering::Relaxed) {
                        if let Some(f) = phone_src.take_latest(cam_id) {
                            Self::maybe_encode_h264(&hub, &mut enc, cam_id, &f.image, seq * 40);
                            seq += 1;
                            hub.push_frame(cam_id, f.seq, f.image);
                        } else {
                            std::thread::sleep(Duration::from_millis(10));
                        }
                    }
                    return;
                }

                let mut src: Box<dyn FrameSource + Send> = if kind_c == "youtube" {
                    Box::new(MediaFoundationSource::open_ytdlp(cam_id, &url))
                } else if kind_c == "screen" {
                    Box::new(ScreenSource::new(cam_id, &url))
                } else if kind_c == "webcam" {
                    let idx = url
                        .strip_prefix("webcam:")
                        .unwrap_or(&url)
                        .parse()
                        .unwrap_or(0);
                    Box::new(MediaFoundationSource::open_webcam(cam_id, idx))
                } else {
                    Box::new(MediaFoundationSource::open_file(cam_id, &url, true))
                };
                while !stop2.load(Ordering::Relaxed) {
                    let frame = src.next_frame();
                    let got_frame = frame.is_some();
                    if let Some(f) = frame {
                        Self::maybe_encode_h264(
                            &hub,
                            &mut enc,
                            cam_id,
                            &f.image,
                            seq * interval.as_millis() as u64,
                        );
                        seq += 1;
                        hub.push_frame(cam_id, f.seq, f.image);
                    }
                    if src.self_paced() {
                        // The YouTube source sleeps to the stream FPS when it has
                        // a reader. Only back off while waiting for a reconnect.
                        if !got_frame {
                            std::thread::sleep(Duration::from_millis(25));
                        }
                    } else {
                        std::thread::sleep(interval);
                    }
                }
            })
            .ok();
        self.workers.lock().unwrap().insert(
            cam_id,
            WorkerSlot {
                stop,
                join,
                rtsp_stats: None,
            },
        );
    }

    fn maybe_encode_h264(
        hub: &Arc<Self>,
        enc: &mut Option<H264AnnexBEncoder>,
        cam_id: i64,
        img: &image::RgbImage,
        pts_ms: u64,
    ) {
        let (w, h) = img.dimensions();
        if w < 16 || h < 16 {
            return;
        }
        if enc.is_none() {
            *enc = H264AnnexBEncoder::new(w.min(1280), h.min(720)).ok();
        }
        if let Some(e) = enc.as_mut() {
            if let Some(pkt) = e.encode(img, pts_ms) {
                hub.push_h264(
                    cam_id,
                    H264Packet {
                        ts_s: now_s(),
                        is_keyframe: pkt.is_keyframe,
                        width: pkt.width,
                        height: pkt.height,
                        annex_b: pkt.data,
                    },
                );
            }
        }
    }

    pub fn push_frame(&self, cam_id: i64, seq: u64, img: image::RgbImage) {
        if let Some(p) = self.pipeline.lock().unwrap().as_ref() {
            p.push_frame(cam_id, seq, img);
        }
    }

    pub fn push_h264(&self, cam_id: i64, packet: H264Packet) {
        if let Some(p) = self.pipeline.lock().unwrap().as_ref() {
            p.push_h264(cam_id, packet);
        }
    }

    pub fn reload_fences(&self, fences: Vec<Fence>) {
        if let Some(p) = self.pipeline.lock().unwrap().as_ref() {
            p.send(PipelineCmd::ReloadFences(fences));
        }
    }

    /// Hot-reload the face gallery (`POST /api/face/enroll`,
    /// `DELETE /api/face/gallery/{id}`). Returns false when no live pipeline
    /// is running (API-only / `--no-pipeline` mode).
    pub fn reload_gallery(
        &self,
        det_weights: PathBuf,
        rec_weights: PathBuf,
        gallery_path: PathBuf,
        cfg: Option<Config>,
        provider: Provider,
    ) -> bool {
        if let Some(p) = self.pipeline.lock().unwrap().as_ref() {
            return p.send(PipelineCmd::ReloadGallery {
                det_weights,
                rec_weights,
                gallery_path,
                cfg,
                provider,
            });
        }
        false
    }

    /// Ask the live pipeline to load a new detector. Returns once the command
    /// is queued; the worker monitors completion and publishes `switching` and
    /// `switch_error` for `/status` and `/api/models`.
    pub fn swap_detector(
        &self,
        weights: PathBuf,
        max_batch: usize,
        label: Option<String>,
    ) -> Result<(), String> {
        let (tx, rx) = mpsc::sync_channel::<Result<String, String>>(1);
        {
            let guard = self.pipeline.lock().unwrap();
            let Some(p) = guard.as_ref() else {
                let msg = "no live inference pipeline is running".to_string();
                *self.switch_error.lock().unwrap() = Some(msg.clone());
                return Err(msg);
            };
            self.switching.store(true, Ordering::Relaxed);
            *self.switch_error.lock().unwrap() = None;
            if !p.send(PipelineCmd::SwapDetector {
                weights: weights.clone(),
                max_batch,
                provider: Provider::from_env(),
                label,
                done: Some(tx),
            }) {
                let msg = "live inference pipeline command channel is closed".to_string();
                self.switching.store(false, Ordering::Relaxed);
                *self.switch_error.lock().unwrap() = Some(msg.clone());
                return Err(msg);
            }
        }
        let sw = self.switching.clone();
        let err = self.switch_error.clone();
        let loaded = self.loaded_model.clone();
        let sw_fail = self.switching.clone();
        let err_fail = self.switch_error.clone();
        let target = weights;
        let monitor = std::thread::Builder::new()
            .name("ibvap-model-swap".into())
            .spawn(move || {
                let result = rx
                    .recv_timeout(Duration::from_secs(120))
                    .unwrap_or_else(|_| Err("detector swap timed out after 120 s".to_string()));
                match result {
                    Ok(name) => {
                        *err.lock().unwrap() = None;
                        *loaded.lock().unwrap() = Some(name.clone());
                        println!("ibvap-server: detector swapped to {name}");
                    }
                    Err(e) => {
                        eprintln!(
                            "ibvap-server: detector swap failed for {}: {e}",
                            target.display()
                        );
                        *err.lock().unwrap() = Some(e);
                    }
                }
                sw.store(false, Ordering::Relaxed);
            });
        match monitor {
            Ok(_) => Ok(()),
            Err(e) => {
                let msg = format!("model swap worker failed to start: {e}");
                *err_fail.lock().unwrap() = Some(msg.clone());
                sw_fail.store(false, Ordering::Relaxed);
                Err(msg)
            }
        }
    }

    pub fn switching(&self) -> bool {
        self.switching.load(Ordering::Relaxed)
    }

    pub fn switch_error(&self) -> Option<String> {
        self.switch_error.lock().unwrap().clone()
    }

    /// Detector name that finished loading; `None` before first load or when
    /// only the API relay is running.
    pub fn active_model(&self) -> Option<String> {
        self.loaded_model.lock().unwrap().clone()
    }

    pub fn calibrate(
        &self,
        action: &str,
        cam_id: Option<i64>,
        person_delta: Option<f64>,
        vehicle_delta: Option<f64>,
    ) -> Result<(), String> {
        {
            let guard = self.pipeline.lock().unwrap();
            let Some(p) = guard.as_ref() else {
                return Err("no live inference pipeline is running".into());
            };
            p.send(PipelineCmd::Calibrate {
                action: action.to_string(),
                cam_id,
                person_delta,
                vehicle_delta,
            });
        }
        Ok(())
    }

    /// Remove disconnected dynamic phone slots with no frames for `max_idle_s`.
    pub fn prune_idle_phones(&self, max_idle_s: f64) -> usize {
        self.phone_hub.prune_idle_phones(max_idle_s)
    }

    pub fn subsystems_status(&self) -> Value {
        let m = self.metrics().unwrap_or_default();
        let active = self.pipeline_active();
        let behaviour = if m.behaviour.is_null() {
            serde_json::json!({"enabled": false})
        } else {
            m.behaviour.clone()
        };
        serde_json::json!({
            "anpr": {"enabled": m.anpr_enabled && active, "loaded": m.anpr_loaded},
            "vehicle_type": {"enabled": m.vehicle_type_enabled && active, "loaded": m.vehicle_type_loaded},
            "weapon": {"enabled": m.weapon_enabled && active, "loaded": m.weapon_loaded},
            "face": {"enabled": m.face_enabled && active, "loaded": m.face_loaded},
            "anpr_results": {
                "enabled": m.anpr_enabled && active, "loaded": m.anpr_loaded,
                "written": m.anpr_writer_written
            },
            "face_results": {
                "enabled": m.face_enabled && active, "loaded": m.face_loaded,
                "written": m.face_writer_written
            },
            "snapshots": {
                "enabled": m.snapshots_enabled && active,
                "dir": m.snapshots_dir,
                "written": m.snapshots_written,
                "escalate_posture": m.snapshots_escalate_posture
            },
            "behaviour": behaviour,
            "harvester": {
                "harvested": m.harvester_harvested,
                "kept": m.harvester_kept,
                "pending": m.harvester_pending
            },
            "geofence": {
                "crossings": m.geofence_crossings,
                "dwelling": m.geofence_dwelling,
                "active": m.geofence_active,
                "active_breaches": m
                    .geofence_active
                    .values()
                    .map(|per_cam| per_cam.values().filter(|v| **v).count())
                    .sum::<usize>(),
                "counts": m.geofence_counts,
                "dwelling_tracks": m.geofence_dwelling_list
            }
        })
    }

    pub fn reload_watchlists(&self, wf: WatchlistFile) {
        let mut wl = self.watchlists.lock().unwrap();
        wl.data = wf;
        let _ = wl.save();
        let cloned = WatchlistStore {
            path: wl.path.clone(),
            data: wl.data.clone(),
        };
        drop(wl);
        if let Some(p) = self.pipeline.lock().unwrap().as_ref() {
            p.send(PipelineCmd::ReloadWatchlists(cloned));
        }
    }

    pub fn latest_for(&self, cam_id: i64) -> Option<FrameOutput> {
        self.pipeline.lock().unwrap().as_ref()?.latest_for(cam_id)
    }

    pub fn latest_snapshot(&self) -> HashMap<i64, FrameOutput> {
        self.pipeline
            .lock()
            .unwrap()
            .as_ref()
            .map(|p| p.latest_snapshot())
            .unwrap_or_default()
    }

    pub fn pipeline_active(&self) -> bool {
        self.pipeline.lock().unwrap().is_some()
    }

    pub fn metrics(&self) -> Option<PipelineMetrics> {
        self.pipeline.lock().unwrap().as_ref().map(|p| p.metrics())
    }

    pub fn rtsp_stats_for(&self, cam_id: i64) -> Option<ibvap_capture::rtsp::RtspStats> {
        let map = self.workers.lock().unwrap();
        let w = map.get(&cam_id)?;
        let st = w.rtsp_stats.as_ref()?;
        let out = Some(st.lock().unwrap().clone());
        out
    }

    pub fn clips_recorder_list(
        &self,
        cam_id: Option<i64>,
        limit: usize,
    ) -> Vec<ibvap_core::IncidentClip> {
        ibvap_logic::clips::list_clips(&self.clips_dir, cam_id, limit)
    }

    /// Stop capture workers, the inference thread and the alert forwarder.
    pub fn shutdown(&self) {
        self.forwarder_stop.store(true, Ordering::Relaxed);
        let workers: Vec<WorkerSlot> = self
            .workers
            .lock()
            .map(|mut w| w.drain().map(|(_, slot)| slot).collect())
            .unwrap_or_default();
        for slot in workers {
            slot.stop_and_join();
        }
        let pipeline = self.pipeline.lock().ok().and_then(|mut p| p.take());
        if let Some(handle) = pipeline {
            handle.stop();
        }
    }
}

impl Drop for RuntimeHub {
    fn drop(&mut self) {
        self.shutdown();
    }
}
