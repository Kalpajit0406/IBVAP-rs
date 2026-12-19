//! Phase 0 parity harness: freeze golden set (hash manifest of test
//! videos) and diff Rust vs recorded Python detections against the bands
//! stated in PROMPT_IBVAP_RS.md (set before measuring, never widened).
//!
//! Commands:
//!   ibvap-bench freeze <dir>
//!   ibvap-bench bands
//!   ibvap-bench parity <golden.json> <frames_dir> <model.onnx> [config.yaml]
//!   ibvap-bench time <model.onnx> <image.png> <runs> <batch>
use ibvap_core::{iou, Config, Detection};
use sha2::{Digest, Sha256};
use std::io::Read;

pub const BAND_CLASS_MATCH: f64 = 0.99;
pub const BAND_IOU: f32 = 0.9;
pub const BAND_CONF_DELTA: f32 = 0.02;
pub const BAND_PLATE_EXACT: f64 = 0.98;
pub const BAND_FACE_COSINE: f64 = 0.99;
pub const BAND_TRACK_SWITCH_PCT: f64 = 10.0;

#[derive(Debug, serde::Serialize)]
pub struct GoldenEntry {
    pub file: String,
    pub bytes: u64,
    pub sha256: String,
}

pub fn freeze(dir: &std::path::Path) -> std::io::Result<Vec<GoldenEntry>> {
    let mut out = vec![];
    let mut entries: Vec<_> = std::fs::read_dir(dir)?.filter_map(|e| e.ok()).collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let path = e.path();
        if !path.is_file() {
            continue;
        }
        let mut f = std::fs::File::open(&path)?;
        let mut h = Sha256::new();
        let mut buf = [0u8; 65536];
        let mut bytes = 0u64;
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
            bytes += n as u64;
        }
        out.push(GoldenEntry {
            file: e.file_name().to_string_lossy().into_owned(),
            bytes,
            sha256: format!("{:x}", h.finalize()),
        });
    }
    Ok(out)
}

#[derive(Debug, serde::Serialize, Clone)]
pub struct DiffReport {
    pub python_dets: usize,
    pub rust_dets: usize,
    pub matched: usize,
    pub class_match_rate: f64,
    pub max_conf_delta: f32,
    pub mean_conf_delta: f32,
    pub min_matched_iou: f32,
    pub pass: bool,
}

pub fn diff_detections(python: &[Detection], rust: &[Detection]) -> DiffReport {
    let mut used = vec![false; rust.len()];
    let (mut matched, mut max_delta, mut sum_delta, mut min_iou) = (0usize, 0f32, 0f32, 1f32);
    for p in python {
        let mut best: Option<(usize, f32)> = None;
        for (i, r) in rust.iter().enumerate() {
            if used[i] || r.class_id != p.class_id {
                continue;
            }
            let v = iou(p.bbox, r.bbox);
            if v >= BAND_IOU && best.map(|(_, bv)| v > bv).unwrap_or(true) {
                best = Some((i, v));
            }
        }
        if let Some((i, v)) = best {
            used[i] = true;
            matched += 1;
            let d = (p.conf - rust[i].conf).abs();
            max_delta = max_delta.max(d);
            sum_delta += d;
            min_iou = min_iou.min(v);
        }
    }
    let rate = if python.is_empty() {
        1.0
    } else {
        matched as f64 / python.len() as f64
    };
    DiffReport {
        python_dets: python.len(),
        rust_dets: rust.len(),
        matched,
        class_match_rate: rate,
        max_conf_delta: max_delta,
        mean_conf_delta: if matched == 0 {
            0.0
        } else {
            sum_delta / matched as f32
        },
        min_matched_iou: if matched == 0 { 0.0 } else { min_iou },
        pass: rate >= BAND_CLASS_MATCH && max_delta <= BAND_CONF_DELTA,
    }
}

#[derive(serde::Deserialize)]
struct Golden {
    frames: Vec<GoldenFrame>,
}
#[derive(serde::Deserialize)]
struct GoldenFrame {
    video: String,
    frame_index: u64,
    image: String,
    detections: Vec<Detection>,
}

fn parity(golden_path: &str, frames_dir: &str, model: &str, config: Option<&str>) -> i32 {
    let golden: Golden =
        serde_json::from_str(&std::fs::read_to_string(golden_path).expect("read golden"))
            .expect("parse golden");
    let cfg = config.map(|p| Config::load(std::path::Path::new(p)).expect("load config"));
    let t0 = std::time::Instant::now();
    let mut det = ibvap_inference::Detector::load(std::path::Path::new(model)).expect("model load");
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut per_frame = vec![];
    let (mut py_all, mut rust_all) = (vec![], vec![]);
    // Aggregate matching is per-frame (boxes only match within a frame);
    // totals are summed from per-frame diffs.
    let (mut tot_py, mut tot_rust, mut tot_matched, mut tot_max_delta) =
        (0usize, 0usize, 0usize, 0f32);
    let mut times = vec![];
    for chunk in golden.frames.chunks(8) {
        let imgs: Vec<image::RgbImage> = chunk
            .iter()
            .map(|f| {
                image::open(std::path::Path::new(frames_dir).join(&f.image))
                    .expect("open frame")
                    .to_rgb8()
            })
            .collect();
        let refs: Vec<&image::RgbImage> = imgs.iter().collect();
        let t = std::time::Instant::now();
        let results = det.detect_batch(&refs, cfg.as_ref()).expect("detect_batch");
        times.push(t.elapsed().as_secs_f64() * 1000.0);
        for (f, rust) in chunk.iter().zip(results.iter()) {
            let d = diff_detections(&f.detections, rust);
            tot_py += d.python_dets;
            tot_rust += d.rust_dets;
            tot_matched += d.matched;
            tot_max_delta = tot_max_delta.max(d.max_conf_delta);
            per_frame.push(serde_json::json!({
                "video": f.video, "frame_index": f.frame_index, "image": f.image,
                "diff": d, "rust_detections": rust,
            }));
            py_all.extend(f.detections.iter().cloned());
            rust_all.extend(rust.iter().cloned());
        }
    }
    let rate = if tot_py == 0 {
        1.0
    } else {
        tot_matched as f64 / tot_py as f64
    };
    let pass = rate >= BAND_CLASS_MATCH && tot_max_delta <= BAND_CONF_DELTA;
    let report = serde_json::json!({
        "model": model, "model_load_ms": load_ms,
        "batch8_detect_ms": times,
        "aggregate": {
            "python_dets": tot_py, "rust_dets": tot_rust, "matched": tot_matched,
            "class_match_rate": rate, "max_conf_delta": tot_max_delta,
            "bands": {"class_match": BAND_CLASS_MATCH, "iou": BAND_IOU,
                      "conf_delta": BAND_CONF_DELTA},
            "pass": pass,
        },
        "frames": per_frame,
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    if pass {
        0
    } else {
        3
    }
}

fn time_cmd(model: &str, image_path: &str, runs: usize, batch: usize) -> i32 {
    let img = image::open(image_path).expect("open image").to_rgb8();
    let t0 = std::time::Instant::now();
    let mut det = ibvap_inference::Detector::load_batch(std::path::Path::new(model), batch)
        .expect("model load");
    println!(
        "provider={} model_load_ms={:.1}",
        det.provider.name(),
        t0.elapsed().as_secs_f64() * 1000.0
    );
    let refs: Vec<&image::RgbImage> = vec![&img; batch];
    // warm-up
    let _ = det.detect_batch(&refs, None).expect("warmup");
    let mut times = vec![];
    let mut dets = 0usize;
    for _ in 0..runs {
        let t = std::time::Instant::now();
        let r = det.detect_batch(&refs, None).expect("detect_batch");
        times.push(t.elapsed().as_secs_f64() * 1000.0);
        dets = r.iter().map(|v| v.len()).sum();
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = times[times.len() / 2];
    println!("batch={batch} runs={runs} median_ms={median:.2} preprocess_ms={:.2} infer_ms={:.2} min_ms={:.2} \
              max_ms={:.2} per_frame_ms={:.2} detections={dets}",
             det.last_preprocess_ms, det.last_infer_ms, times[0], times[times.len() - 1], median / batch as f64);
    0
}

fn streams_cmd(
    model: &str,
    frames_dir: &str,
    streams: usize,
    ticks: usize,
    config: Option<&str>,
) -> i32 {
    let mut files: Vec<_> = std::fs::read_dir(frames_dir)
        .expect("frames dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().map(|e| e == "png").unwrap_or(false))
        .collect();
    files.sort();
    let frames: Vec<image::RgbImage> = files
        .iter()
        .map(|p| image::open(p).expect("frame").to_rgb8())
        .collect();
    println!(
        "loaded {} frames, simulating {streams} streams x {ticks} ticks",
        frames.len()
    );
    let cfg = config.map(|p| Config::load(std::path::Path::new(p)).expect("config"));
    let det = ibvap_inference::Detector::load_batch(std::path::Path::new(model), streams)
        .expect("model load");
    let mut mux = ibvap_pipeline::StreamMuxer::new(det, cfg);
    mux.max_batch = streams; // one batched call per detect tick
                             // warm-up tick (CUDA context / kernel autotune)
    for s in 0..streams {
        mux.push_frame(s as i64, 0, frames[s % frames.len()].clone());
    }
    let _ = mux.process_tick();
    let t0 = std::time::Instant::now();
    let mut total_dets = 0usize;
    for tick in 0..ticks {
        for s in 0..streams {
            // offset per stream + advance per tick = moving scenes
            let f = &frames[(tick + s * 7) % frames.len()];
            mux.push_frame(s as i64, tick as u64, f.clone());
        }
        total_dets += mux
            .process_tick()
            .iter()
            .map(|r| r.detections.len())
            .sum::<usize>();
    }
    let wall = t0.elapsed().as_secs_f64();
    let report = serde_json::json!({
        "provider": mux.provider_name(), "streams": streams, "ticks": ticks, "wall_s": wall,
        "ticks_per_s": ticks as f64 / wall,
        "stream_fps_each": ticks as f64 / wall,
        "aggregate_stream_fps": streams as f64 * ticks as f64 / wall,
        "detect_every": mux.skip.detect_every,
        "skip_adjustments": mux.skip.adjustments,
        "infer_ema_ms": mux.skip.ema_ms(),
        "stats": mux.stats, "skip_pct": mux.stats.skip_pct(),
        "total_detections": total_dets,
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    0
}

/// ibvap-bench rtsp <url> <seconds>: single real RTSP stream, decoded
/// frames counted, fps + stats printed. Reconnect behaviour is visible
/// in stats (kill/restart the server mid-run to exercise it).
fn rtsp_cmd(url: &str, seconds: u64) -> i32 {
    let handle = ibvap_capture::spawn_rtsp_source(url, 0);
    let t0 = std::time::Instant::now();
    let mut frames = 0u64;
    let mut first_at: Option<f64> = None;
    while t0.elapsed().as_secs() < seconds {
        match handle
            .rx
            .recv_timeout(std::time::Duration::from_millis(500))
        {
            Ok(_f) => {
                frames += 1;
                if first_at.is_none() {
                    first_at = Some(t0.elapsed().as_secs_f64());
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(_) => break,
        }
    }
    let wall = t0.elapsed().as_secs_f64();
    let st = handle.stats.lock().unwrap().clone();
    println!(
        "{}",
        serde_json::json!({
            "url": st.url_redacted, "codec": st.codec, "seconds": wall,
            "frames_received": frames,
            "fps": frames as f64 / wall,
            "first_frame_s": first_at,
            "connects": st.connects, "reconnects": st.reconnects,
            "frames_decoded": st.frames_decoded,
            "frames_dropped_channel": st.frames_dropped_channel,
            "decode_errors": st.decode_errors, "last_error": st.last_error,
            "width": st.width, "height": st.height,
        })
    );
    handle.stop();
    if frames > 0 {
        0
    } else {
        4
    }
}

/// ibvap-bench rtsp-streams <model> <url> <streams> <seconds> [config]
/// N real RTSP sources (same URL, distinct cam ids) -> muxer + motion
/// gate + adaptive skip, paced at stream_fps ticks. Reports achieved
/// stream fps, detect fps/stream vs 8 target, muxer stats.
fn rtsp_streams_cmd(
    model: &str,
    url: &str,
    streams: usize,
    seconds: u64,
    config: Option<&str>,
) -> i32 {
    let cfg = config.map(|p| Config::load(std::path::Path::new(p)).expect("config"));
    let det = ibvap_inference::Detector::load_batch(std::path::Path::new(model), streams)
        .expect("model load");
    let provider = det.provider.name();
    let mut mux = ibvap_pipeline::StreamMuxer::new(det, cfg);
    mux.max_batch = streams;
    let handles: Vec<_> = (0..streams)
        .map(|i| ibvap_capture::spawn_rtsp_source(url, i as i64))
        .collect();
    let tick_dur = std::time::Duration::from_secs_f64(1.0 / mux.skip.stream_fps);
    let t0 = std::time::Instant::now();
    let mut ticks = 0u64;
    let mut total_dets = 0usize;
    let mut inferred_results = 0u64;
    while t0.elapsed().as_secs() < seconds {
        let tick_start = std::time::Instant::now();
        for (i, h) in handles.iter().enumerate() {
            // newest frame wins: drain channel, keep last
            let mut latest = None;
            while let Ok(f) = h.rx.try_recv() {
                latest = Some(f);
            }
            if let Some(f) = latest {
                mux.push_frame(i as i64, f.seq, f.image);
            }
        }
        let results = mux.process_tick();
        ticks += 1;
        inferred_results += results.iter().filter(|r| r.inferred).count() as u64;
        total_dets += results.iter().map(|r| r.detections.len()).sum::<usize>();
        let spent = tick_start.elapsed();
        if spent < tick_dur {
            std::thread::sleep(tick_dur - spent);
        }
    }
    let wall = t0.elapsed().as_secs_f64();
    let rtsp_stats: Vec<_> = handles
        .iter()
        .map(|h| {
            let st = h.stats.lock().unwrap();
            serde_json::json!({"codec": st.codec, "connects": st.connects,
            "reconnects": st.reconnects, "frames_decoded": st.frames_decoded,
            "dropped_channel": st.frames_dropped_channel,
            "decode_errors": st.decode_errors, "last_error": st.last_error})
        })
        .collect();
    let report = serde_json::json!({
        "provider": provider, "streams": streams, "seconds": wall,
        "ticks": ticks, "stream_fps_each": ticks as f64 / wall,
        "detect_fps_each": inferred_results as f64 / streams as f64 / wall,
        "detect_target_fps": 8.0,
        "detect_every": mux.skip.detect_every,
        "infer_ema_ms": mux.skip.ema_ms(),
        "stats": mux.stats, "skip_pct": mux.stats.skip_pct(),
        "total_detections": total_dets,
        "rtsp": rtsp_stats,
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    for h in handles {
        h.stop();
    }
    0
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let code = match args.get(1).map(String::as_str) {
        Some("freeze") => {
            let dir = args.get(2).map(String::as_str).unwrap_or("test_videos");
            match freeze(std::path::Path::new(dir)) {
                Ok(entries) => {
                    println!("{}", serde_json::to_string_pretty(&entries).unwrap());
                    0
                }
                Err(e) => {
                    eprintln!("freeze failed: {e}");
                    1
                }
            }
        }
        Some("bands") => {
            println!(
                "class_match>={BAND_CLASS_MATCH} iou>={BAND_IOU} \
            conf_delta<={BAND_CONF_DELTA} plate_exact>={BAND_PLATE_EXACT} \
            face_cosine>={BAND_FACE_COSINE} track_switch_pct<={BAND_TRACK_SWITCH_PCT}"
            );
            0
        }
        Some("parity") => parity(
            args.get(2).expect("golden.json"),
            args.get(3).expect("frames_dir"),
            args.get(4).expect("model.onnx"),
            args.get(5).map(String::as_str),
        ),
        Some("time") => time_cmd(
            args.get(2).expect("model.onnx"),
            args.get(3).expect("image.png"),
            args.get(4).and_then(|s| s.parse().ok()).unwrap_or(20),
            args.get(5).and_then(|s| s.parse().ok()).unwrap_or(8),
        ),
        Some("streams") => streams_cmd(
            args.get(2).expect("model.onnx"),
            args.get(3).expect("frames_dir"),
            args.get(4).and_then(|s| s.parse().ok()).unwrap_or(10),
            args.get(5).and_then(|s| s.parse().ok()).unwrap_or(240),
            args.get(6).map(String::as_str),
        ),
        Some("rtsp") => rtsp_cmd(
            args.get(2).expect("rtsp url"),
            args.get(3).and_then(|s| s.parse().ok()).unwrap_or(10),
        ),
        Some("rtsp-streams") => rtsp_streams_cmd(
            args.get(2).expect("model.onnx"),
            args.get(3).expect("rtsp url"),
            args.get(4).and_then(|s| s.parse().ok()).unwrap_or(10),
            args.get(5).and_then(|s| s.parse().ok()).unwrap_or(30),
            args.get(6).map(String::as_str),
        ),
        _ => {
            eprintln!(
                "usage: ibvap-bench freeze <dir> | bands | \
            parity <golden.json> <frames_dir> <model.onnx> [config.yaml] | \
            time <model.onnx> <image.png> <runs> <batch> | \
            streams <model.onnx> <frames_dir> <streams> <ticks> [config.yaml]"
            );
            2
        }
    };
    std::process::exit(code);
}

#[cfg(test)]
mod tests {
    use super::*;
    fn det(conf: f32) -> Detection {
        Detection {
            class_id: 0,
            label: "person".into(),
            conf,
            bbox: [0., 0., 100., 200.],
            track_id: None,
        }
    }
    #[test]
    fn diff_pass_and_fail() {
        assert!(diff_detections(&[det(0.90)], &[det(0.91)]).pass);
        assert!(!diff_detections(&[det(0.90)], &[det(0.80)]).pass); // conf delta
        assert!(!diff_detections(&[det(0.90)], &[]).pass); // missing
    }
}
