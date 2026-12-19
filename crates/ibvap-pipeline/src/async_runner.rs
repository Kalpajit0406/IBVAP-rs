//! Double-buffered asynchronous pipeline runner overlapping frame capture/decode
//! with batched GPU/CPU inference (`FullPipeline`) without blocking HTTP/WS handlers.

use crate::engine::{FrameOutput, FullPipeline};
use ibvap_core::{CameraHealth, Config, Fence, IncidentClip};
use ibvap_inference::face::FaceEngine;
use ibvap_inference::{Detector, Provider};
use ibvap_logic::clips::H264Packet;
use ibvap_logic::watchlist::WatchlistStore;
use image::RgbImage;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

fn now_epoch_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[derive(Debug)]
pub enum PipelineCmd {
    PushFrame {
        cam_id: i64,
        seq: u64,
        image: RgbImage,
    },
    PushH264 {
        cam_id: i64,
        packet: H264Packet,
    },
    ReloadFences(Vec<Fence>),
    ReloadWatchlists(WatchlistStore),
    ReloadGallery {
        det_weights: PathBuf,
        rec_weights: PathBuf,
        gallery_path: PathBuf,
        cfg: Option<Config>,
        provider: Provider,
    },
    SwapDetector {
        weights: PathBuf,
        max_batch: usize,
        provider: Provider,
        label: Option<String>,
        done: Option<mpsc::SyncSender<Result<String, String>>>,
    },
    Calibrate {
        action: String,
        cam_id: Option<i64>,
        person_delta: Option<f64>,
        vehicle_delta: Option<f64>,
    },
    Stop,
}

/// Per-camera counters derived from the muxer on each tick.
#[derive(Debug, Clone, Default)]
pub struct CameraMetric {
    pub fps: f64,
    pub frames_in: u64,
    pub frames_inferred: u64,
    pub frames_gated: u64,
    pub frames_rate_skipped: u64,
    pub last_frame_ts: f64,
}

#[derive(Debug, Default, Clone)]
pub struct PipelineMetrics {
    pub tick_ms_ema: f64,
    pub total_ticks: u64,
    pub total_frames_in: u64,
    pub total_events: u64,
    pub active_provider: String,
    pub camera_health: HashMap<i64, CameraHealth>,
    pub camera_metrics: HashMap<i64, CameraMetric>,
    pub frames_inferred: u64,
    pub frames_gated: u64,
    pub frames_rate_skipped: u64,
    pub detector_passes: u64,
    pub last_batch: usize,
    pub last_infer_ms: f64,
    pub mean_batch: f64,
    pub gpu_saving_pct: f64,
    pub geofence_crossings: u64,
    pub geofence_dwelling: usize,
    /// `{cam_id: {fence_id: is_hot}}` for every enabled fence.
    pub geofence_active: std::collections::HashMap<i64, std::collections::BTreeMap<String, bool>>,
    /// Today's per-direction crossing tallies (`{date, by_camera}`).
    pub geofence_counts: serde_json::Value,
    /// Tracks currently dwelling inside a polygon zone.
    pub geofence_dwelling_list: Vec<serde_json::Value>,
    pub anpr_active: Vec<serde_json::Value>,
    pub anpr_confirmed: u64,
    pub anpr_enabled: bool,
    pub anpr_loaded: bool,
    pub vehicle_type_enabled: bool,
    pub vehicle_type_loaded: bool,
    pub weapon_enabled: bool,
    pub weapon_loaded: bool,
    pub face_enabled: bool,
    pub face_loaded: bool,
    pub harvester_harvested: u64,
    pub harvester_pending: u64,
    pub harvester_kept: u64,
    pub calibrator: serde_json::Value,
    pub snapshots_enabled: bool,
    pub snapshots_written: u64,
    pub snapshots_dir: String,
    pub snapshots_escalate_posture: bool,
    pub anpr_writer_written: u64,
    pub face_writer_written: u64,
    pub behaviour: serde_json::Value,
    pub fps: f64,
    pub worker_bps: f64,
    pub muxer_tps: f64,
    pub snapshots_dropped: u64,
    /// GPU->CPU watchdog state, surfaced by `/api/health`.
    pub degraded: bool,
    pub last_error: Option<String>,
}

pub struct AsyncPipelineHandle {
    tx: mpsc::SyncSender<PipelineCmd>,
    latest: Arc<Mutex<HashMap<i64, FrameOutput>>>,
    metrics: Arc<Mutex<PipelineMetrics>>,
    on_output: Arc<Mutex<Option<mpsc::SyncSender<Vec<FrameOutput>>>>>,
    stop: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl AsyncPipelineHandle {
    pub fn spawn(mut pipeline: FullPipeline) -> (Self, mpsc::Receiver<Vec<FrameOutput>>) {
        let (tx, rx) = mpsc::sync_channel::<PipelineCmd>(256);
        let (out_tx, out_rx) = mpsc::sync_channel::<Vec<FrameOutput>>(64);
        let latest = Arc::new(Mutex::new(HashMap::new()));
        let metrics = Arc::new(Mutex::new(PipelineMetrics {
            active_provider: pipeline.mux.provider_name().to_string(),
            ..Default::default()
        }));
        let on_output = Arc::new(Mutex::new(Some(out_tx)));
        let stop = Arc::new(AtomicBool::new(false));

        let latest_w = latest.clone();
        let metrics_w = metrics.clone();
        let out_w = on_output.clone();
        let stop_w = stop.clone();

        let join = std::thread::Builder::new()
            .name("ibvap-pipeline".into())
            .spawn(move || {
                // Keep ticks (and the preview JPEG encodes they spawn) from
                // being starved by background load — see the doc comment on
                // `raise_current_thread_priority`.
                crate::raise_current_thread_priority();
                let mut tick_interval = Duration::from_millis(
                    (1000.0 / pipeline.mux.skip.stream_fps.clamp(5.0, 60.0)).round() as u64,
                );
                if tick_interval.as_millis() < 10 {
                    tick_interval = Duration::from_millis(16);
                }
                let mut win_start = Instant::now();
                let mut win_frames = 0u64;
                let mut win_batches = 0u64;
                let mut win_ticks = 0u64;
                let mut last_pool_check: Option<Instant> = None;
                let mut cached_pool = (0u64, 0u64);
                while !stop_w.load(Ordering::Relaxed) {
                    // Wait briefly for at least one command so idle CPU stays near 0%.
                    match rx.recv_timeout(tick_interval) {
                        Ok(cmd) => {
                            if !apply_cmd(&mut pipeline, cmd) {
                                break;
                            }
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                    // Drain all queued latest frames/commands before executing one batched pass.
                    while let Ok(cmd) = rx.try_recv() {
                        if !apply_cmd(&mut pipeline, cmd) {
                            stop_w.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                    if stop_w.load(Ordering::Relaxed) {
                        break;
                    }

                    let t0 = Instant::now();
                    let batch = pipeline.process_tick();
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    win_ticks += 1;
                    let mut dropped_now = false;
                    if !batch.is_empty() {
                        win_frames += batch.len() as u64;
                        win_batches += 1;
                        {
                            let mut map = latest_w.lock().unwrap();
                            for item in &batch {
                                map.insert(item.cam_id, item.clone());
                            }
                        }
                        {
                            let mut m = metrics_w.lock().unwrap();
                            m.total_ticks += 1;
                            m.tick_ms_ema = if m.tick_ms_ema == 0.0 {
                                elapsed_ms
                            } else {
                                0.8 * m.tick_ms_ema + 0.2 * elapsed_ms
                            };
                            m.active_provider = pipeline.mux.provider_name().to_string();
                            for item in &batch {
                                m.total_events += item.events_emitted.len() as u64;
                                let h = m.camera_health.entry(item.cam_id).or_insert_with(|| {
                                    CameraHealth {
                                        cam_id: item.cam_id,
                                        name: format!("cam{}", item.cam_id),
                                        kind: "stream".into(),
                                        ..Default::default()
                                    }
                                });
                                h.live = true;
                                h.frames_in += 1;
                            }
                        }
                        dropped_now = if let Some(otx) = out_w.lock().unwrap().as_ref() {
                            otx.try_send(batch).is_err()
                        } else {
                            false
                        };
                    }
                    // Publish telemetry every pass (even gated-only passes update counters).
                    {
                        let stats = &pipeline.mux.stats;
                        let cam_stats = pipeline.mux.camera_stats();
                        let sub = pipeline.subsystem_state();
                        let now = Instant::now();
                        let pool_due = last_pool_check
                            .map(|t| now.duration_since(t) >= Duration::from_secs(1))
                            .unwrap_or(true);
                        if pool_due {
                            cached_pool = pipeline.harvester.pool_counts();
                            last_pool_check = Some(now);
                        }
                        let (kept, pending) = cached_pool;
                        let calib = pipeline.calibrator.status();
                        let anpr_recent = pipeline.recent_anpr();
                        let anpr_total = pipeline.anpr_confirmed_total;
                        let crossings = pipeline.geofence.total_crossings;
                        let dwelling = pipeline.geofence.active_dwelling;
                        let geo_active = pipeline.geofence_active();
                        let geo_counts = pipeline.geofence.crossing_counts();
                        let geo_dwelling_list = pipeline.geofence.dwelling(now_epoch_s());
                        let harvested = pipeline.harvester.harvested_total;
                        let mut m = metrics_w.lock().unwrap();
                        m.total_frames_in = stats.frames_in;
                        m.frames_inferred = stats.frames_inferred;
                        m.frames_gated = stats.frames_gated;
                        m.frames_rate_skipped = stats.frames_rate_skipped;
                        m.detector_passes = stats.detector_passes;
                        m.last_batch = stats.last_batch;
                        m.last_infer_ms = stats.last_infer_ms;
                        m.mean_batch = if stats.detector_passes > 0 {
                            stats.frames_inferred as f64 / stats.detector_passes as f64
                        } else {
                            0.0
                        };
                        m.gpu_saving_pct = stats.skip_pct();
                        m.camera_metrics = cam_stats
                            .into_iter()
                            .map(|(id, c)| {
                                (
                                    id,
                                    CameraMetric {
                                        fps: c.fps,
                                        frames_in: c.frames_in,
                                        frames_inferred: c.frames_inferred,
                                        frames_gated: c.frames_gated,
                                        frames_rate_skipped: c.frames_rate_skipped,
                                        last_frame_ts: c.last_frame_ts,
                                    },
                                )
                            })
                            .collect();
                        m.geofence_crossings = crossings;
                        m.geofence_dwelling = dwelling;
                        m.geofence_active = geo_active;
                        m.geofence_counts = geo_counts;
                        m.geofence_dwelling_list = geo_dwelling_list;
                        m.anpr_active = anpr_recent;
                        m.anpr_confirmed = anpr_total;
                        m.anpr_enabled = sub.anpr_enabled;
                        m.anpr_loaded = sub.anpr_loaded;
                        m.vehicle_type_enabled = sub.vehicle_type_enabled;
                        m.vehicle_type_loaded = sub.vehicle_type_loaded;
                        m.weapon_enabled = sub.weapon_enabled;
                        m.weapon_loaded = sub.weapon_loaded;
                        m.face_enabled = sub.face_enabled;
                        m.face_loaded = sub.face_loaded;
                        m.harvester_harvested = harvested;
                        m.harvester_kept = kept;
                        m.harvester_pending = pending;
                        m.calibrator = calib;
                        m.snapshots_enabled = pipeline.snapshots.enabled;
                        m.snapshots_written = pipeline.snapshots.written;
                        m.snapshots_dir = pipeline.snapshots.dir.to_string_lossy().into_owned();
                        m.snapshots_escalate_posture = pipeline.snapshots.escalate_posture;
                        m.anpr_writer_written = pipeline.anpr_writer.written;
                        m.face_writer_written = pipeline.face_writer.written;
                        m.degraded = pipeline.is_degraded();
                        m.last_error = pipeline.last_infer_error();
                        m.active_provider = pipeline.mux.provider_name().to_string();
                        let be = &pipeline.behaviour;
                        m.behaviour = serde_json::json!({
                            "enabled": be.enabled,
                            "running": {
                                "enabled": be.run_on,
                                "events": be.running_alerts,
                                "speed_bh_s": be.run_speed
                            },
                            "group": {
                                "enabled": be.grp_on,
                                "events": be.group_alerts,
                                "min_size": be.grp_min,
                                "radius_bh": be.grp_radius,
                                "min_duration_s": be.grp_min_s
                            }
                        });
                        if dropped_now {
                            m.snapshots_dropped += 1;
                        }
                        let wall = win_start.elapsed().as_secs_f64();
                        if wall >= 1.0 {
                            m.fps = win_frames as f64 / wall;
                            m.worker_bps = win_batches as f64 / wall;
                            m.muxer_tps = win_ticks as f64 / wall;
                            win_start = Instant::now();
                            win_frames = 0;
                            win_batches = 0;
                            win_ticks = 0;
                        }
                    }
                }
            })
            .expect("spawn pipeline thread");

        (
            Self {
                tx,
                latest,
                metrics,
                on_output,
                stop,
                join: Some(join),
            },
            out_rx,
        )
    }

    pub fn push_frame(&self, cam_id: i64, seq: u64, image: RgbImage) {
        let _ = self
            .tx
            .try_send(PipelineCmd::PushFrame { cam_id, seq, image });
    }

    pub fn push_h264(&self, cam_id: i64, packet: H264Packet) {
        let _ = self.tx.try_send(PipelineCmd::PushH264 { cam_id, packet });
    }

    pub fn send(&self, cmd: PipelineCmd) -> bool {
        self.tx.send(cmd).is_ok()
    }

    pub fn latest_for(&self, cam_id: i64) -> Option<FrameOutput> {
        self.latest.lock().unwrap().get(&cam_id).cloned()
    }

    pub fn latest_snapshot(&self) -> HashMap<i64, FrameOutput> {
        self.latest.lock().unwrap().clone()
    }

    pub fn metrics(&self) -> PipelineMetrics {
        self.metrics.lock().unwrap().clone()
    }

    pub fn stop(mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = self.tx.try_send(PipelineCmd::Stop);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
        let _ = self.on_output.lock().unwrap().take();
    }
}

fn apply_cmd(pipeline: &mut FullPipeline, cmd: PipelineCmd) -> bool {
    match cmd {
        PipelineCmd::PushFrame { cam_id, seq, image } => pipeline.push_frame(cam_id, seq, image),
        PipelineCmd::PushH264 { cam_id, packet } => {
            let _clips: Vec<IncidentClip> = pipeline.push_h264(cam_id, packet);
        }
        PipelineCmd::ReloadFences(fences) => pipeline.set_fences(fences),
        PipelineCmd::ReloadWatchlists(wl) => pipeline.watchlists = wl,
        PipelineCmd::ReloadGallery {
            det_weights,
            rec_weights,
            gallery_path,
            cfg,
            provider,
        } => {
            if let Ok(eng) = FaceEngine::load(
                &det_weights,
                &rec_weights,
                &gallery_path,
                cfg.as_ref(),
                provider,
            ) {
                pipeline.models.face = Some(eng);
            }
        }
        PipelineCmd::SwapDetector {
            weights,
            max_batch,
            provider,
            label,
            done,
        } => {
            let result = match Detector::load_batch_with_fallback(&weights, max_batch, provider) {
                Ok(det) => {
                    let fallback = weights
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("detector")
                        .to_string();
                    let name = label.filter(|s| !s.trim().is_empty()).unwrap_or(fallback);
                    let thermal = ibvap_inference::is_thermal_name(&name)
                        || ibvap_inference::is_thermal_name(&weights.to_string_lossy());
                    pipeline.mux.swap_detector(det);
                    pipeline.set_model_name(name.clone());
                    pipeline.set_thermal(thermal);
                    Ok(name)
                }
                Err(e) => Err(format!(
                    "could not load detector {}: {e}",
                    weights.display()
                )),
            };
            if let Some(tx) = done {
                let _ = tx.send(result);
            }
        }
        PipelineCmd::Calibrate {
            action,
            cam_id,
            person_delta,
            vehicle_delta,
        } => {
            let cal_now = now_epoch_s();
            pipeline
                .calibrator
                .apply_action(&action, cam_id, person_delta, vehicle_delta);
            if pipeline.calibrator.enabled {
                let path = pipeline.calibration_path.clone();
                if let Err(e) = pipeline.calibrator.save(&path, cal_now) {
                    eprintln!("ibvap-pipeline: calibration save failed: {e}");
                }
            }
        }
        PipelineCmd::Stop => return false,
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::SecondaryModels;
    use ibvap_logic::event_store::EventStore;
    use ibvap_logic::watchlist::WatchlistStore;
    use ibvap_logic::EvidenceChain;
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex};

    fn test_pipeline(tag: &str) -> Option<(FullPipeline, PathBuf)> {
        let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("models")
            .join("yolo26n.onnx");
        if !model_path.is_file() {
            return None;
        }
        let tmp = std::env::temp_dir().join(format!("ibvap_runner_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let det = Detector::load_batch_with_fallback(&model_path, 1, Provider::Cpu).ok()?;
        let store =
            Arc::new(EventStore::open(&tmp.join("events.db").to_string_lossy(), None).unwrap());
        let ev = Arc::new(Mutex::new(EvidenceChain::new(tmp.join("evidence.jsonl"))));
        let wl = WatchlistStore::open(tmp.join("watchlists.json"));
        let pipe = FullPipeline::new(
            det,
            SecondaryModels::default(),
            None,
            &tmp,
            store,
            ev,
            wl,
            Vec::new(),
        );
        Some((pipe, tmp))
    }

    #[test]
    fn calibrate_command_changes_state_without_restart() {
        let Some((mut pipe, tmp)) = test_pipeline("calib") else {
            return;
        };
        apply_cmd(
            &mut pipe,
            PipelineCmd::Calibrate {
                action: "set".into(),
                cam_id: Some(0),
                person_delta: Some(0.12),
                vehicle_delta: Some(0.04),
            },
        );
        let snap = pipe.calibrator.snapshot(0.0);
        let cam = &snap["cams"]["0"];
        assert!((cam["person_delta"].as_f64().unwrap() - 0.12).abs() < 1e-6);
        assert!(cam["manual"].as_bool().unwrap());
        apply_cmd(
            &mut pipe,
            PipelineCmd::Calibrate {
                action: "freeze".into(),
                cam_id: Some(0),
                person_delta: None,
                vehicle_delta: None,
            },
        );
        assert!(pipe.calibrator.snapshot(0.0)["cams"]["0"]["frozen"]
            .as_bool()
            .unwrap());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn metrics_update_after_frames() {
        let Some((pipe, tmp)) = test_pipeline("metrics") else {
            return;
        };
        let (handle, _rx) = AsyncPipelineHandle::spawn(pipe);
        let img = image::RgbImage::from_pixel(320, 240, image::Rgb([40, 40, 40]));
        handle.push_frame(0, 1, img);
        let mut seen = false;
        for _ in 0..100 {
            let m = handle.metrics();
            if m.total_frames_in >= 1 && m.camera_metrics.contains_key(&0) {
                assert!(m.calibrator.is_object() || m.calibrator.is_null());
                seen = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        handle.stop();
        let _ = std::fs::remove_dir_all(&tmp);
        assert!(seen, "pipeline metrics did not update after a frame");
    }
}
