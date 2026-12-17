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
use std::time::{Duration, Instant};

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
    },
    Stop,
}

#[derive(Debug, Default, Clone)]
pub struct PipelineMetrics {
    pub tick_ms_ema: f64,
    pub total_ticks: u64,
    pub total_frames_in: u64,
    pub total_events: u64,
    pub active_provider: String,
    pub camera_health: HashMap<i64, CameraHealth>,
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
                let mut tick_interval = Duration::from_millis(
                    (1000.0 / pipeline.mux.skip.stream_fps.clamp(5.0, 60.0)).round() as u64,
                );
                if tick_interval.as_millis() < 10 {
                    tick_interval = Duration::from_millis(16);
                }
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
                    if !batch.is_empty() {
                        {
                            let mut map = latest_w.lock().unwrap();
                            for item in &batch {
                                map.insert(item.cam_id, item.clone());
                            }
                        }
                        {
                            let mut m = metrics_w.lock().unwrap();
                            m.total_ticks += 1;
                            m.total_frames_in = pipeline.mux.stats.frames_in;
                            m.tick_ms_ema = if m.tick_ms_ema == 0.0 {
                                elapsed_ms
                            } else {
                                0.8 * m.tick_ms_ema + 0.2 * elapsed_ms
                            };
                            m.active_provider = pipeline.mux.provider_name().to_string();
                            for item in &batch {
                                m.total_events += item.events_emitted.len() as u64;
                                let h = m.camera_health.entry(item.cam_id).or_insert_with(|| CameraHealth {
                                    cam_id: item.cam_id,
                                    name: format!("cam{}", item.cam_id),
                                    kind: "stream".into(),
                                    ..Default::default()
                                });
                                h.live = true;
                                h.frames_in += 1;
                            }
                        }
                        if let Some(otx) = out_w.lock().unwrap().as_ref() {
                            let _ = otx.try_send(batch);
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
        let _ = self.tx.try_send(PipelineCmd::PushFrame { cam_id, seq, image });
    }

    pub fn push_h264(&self, cam_id: i64, packet: H264Packet) {
        let _ = self.tx.try_send(PipelineCmd::PushH264 { cam_id, packet });
    }

    pub fn send(&self, cmd: PipelineCmd) {
        let _ = self.tx.send(cmd);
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
            if let Ok(eng) = FaceEngine::load(&det_weights, &rec_weights, &gallery_path, cfg.as_ref(), provider) {
                pipeline.models.face = Some(eng);
            }
        }
        PipelineCmd::SwapDetector {
            weights,
            max_batch,
            provider,
        } => {
            if let Ok(det) = Detector::load_batch_with_fallback(&weights, max_batch, provider) {
                pipeline.mux.swap_detector(det);
                if let Some(stem) = weights.file_stem().and_then(|s| s.to_str()) {
                    pipeline.set_model_name(stem);
                }
            }
        }
        PipelineCmd::Stop => return false,
    }
    true
}
