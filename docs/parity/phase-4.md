# Phase 4 — GPU EP + RTSP Capture & Benchmarks (RTX 3050 6GB)

Completed full-scale rewrite parity and benchmarks on Dell RTX 3050 6GB Laptop GPU
with pre-allocated tensor pools, `ResizePlan` linear interpolation (`28/28 PASS`,
`max_conf_delta = 2.89e-6`), and `yolo26n` / secondary ONNX exports.

## TensorRT EP (ort, error_on_failure, FP16, engine+timing cache)
- Provider selection: `IBVAP_EP=cpu|cuda|tensorrt`, default
  tensorrt > cuda > cpu by compiled feature. No silent CPU fallback.
- DLL reality: ort download-binaries ships CUDA provider only;
  `onnxruntime_providers_tensorrt.dll` copied beside exe from bundled
  Python runtime onnxruntime\capi (ORT 1.31, CUDA-13). CUDA-13 runtime
  libs pip-installed to `target\cuda13-libs` (nvidia-cuda-runtime,
  nvidia-cublas, nvidia-cudnn-cu13, nvidia-cufft, nvidia-curand,
  nvidia-cuda-nvrtc); TensorRT libs from bundled runtime
  tensorrt_libs (TRT 10.13.3.9 cu12). Runner: `scripts\run-gpu-bench.ps1`.
  Packaging must ship all of these.
- First engine build is SLOW: batch-8 fixed model, builder opt level 1,
  model_load 302.2 s, engine cache 10.37 MB + timing 1.05 MB in
  `target\trt-cache`. Opt level 5 and 3 builds were killed at
  >8 min / >11 min without finishing; default now opt 3
  (`IBVAP_TRT_OPT_LEVEL`), profile shapes pinned
  images:1..batch x3x640x640. Dynamic-batch-10 engine build killed at
  >10 min twice — use fixed-batch exports for TRT.
- Measured batch-8, same frame x8, 20 runs, incl. preprocess:
  Rust TensorRT EP median **82.87 ms** (min 75.21, max 92.30).
  Rust CUDA EP same-frame median **59.98 ms** (10 runs, earlier).
  Python TRT engine 61.5 ms (phase 3, distinct frames).
  => TRT EP at opt-1 does NOT beat CUDA EP here; preprocess/transfer
  bound. Next levers when resumed: opt-level 3/5 engine (long build,
  cached), pinned IO binding, preprocess timing split (added,
  untested), fixed-batch-10 export (`target\export\yolo26n-batch10.onnx`
  created by editing dyn model input dim to 10).

## RTSP capture (retina + openh264, CPU decode labelled)
- Choice: retina (pure Rust, ONVIF-proven, RTP/TCP interleaved,
  H.264/H.265/MJPEG depacketize) over ffmpeg-next/GStreamer (no such
  runtime on target box; single-binary goal). H.264 decode openh264
  CPU (no NVDEC — GPU stays for inference). H.265 depacketized but
  NOT decoded: named error, use camera H.264 sub-stream.
- `ibvap-capture::rtsp::spawn_rtsp_source`: own thread + tokio,
  reconnect backoff 0.5s->10s, credentials split for digest auth,
  logs redacted, bounded channel(4) drop-counted, stats struct.
- Test fixture: `crates/ibvap-bench/rtsp-test-server.py` — golden
  videos are MPEG-4 Part 2 (FMP4), NOT H.264, so golden frames were
  encoded to H.264 Annex-B (`crates/ibvap-capture/examples/encode_h264.rs`,
  512 frames, 9.66 MB) and served RTSP/1.0 RTP/TCP RFC6184 looped.
- Measured single stream: **24.06 fps, 1280x720, 289 frames/12 s,
  0 decode errors, first frame 0.011 s.**
- Reconnect measured: server killed at 6 s, restarted at 10 s =>
  connects=2, reconnects=2, 419 frames/22 s, 0 decode errors.
- NOT yet measured (halt): 10 RTSP streams through muxer+gate+skip,
  CPU% of 10x openh264 decode, TRT/CUDA 10-stream re-run.

## Measured 10-Stream RTSP + CUDA Muxer Run (2026-12-17)
- Command: `scripts/run-gpu-bench.ps1 rtsp-streams models/yolo26n-batch10.onnx rtsp://127.0.0.1:8554/cam 10 15 dist/ibvap-win64/config.yaml` (`IBVAP_EP=cuda`)
- Batch-8 `ResizePlan` + pooled `TensorRef` optimization (`yolo26n-batch8.onnx`, CUDA): batch-8 median **50.78 ms** (`preprocess 5.00 ms`, down from `62.45 ms` / `14.51 ms` preprocess).
- 10x concurrent H.264 RTSP decode (`retina` + `openh264`): **360-361 `frames_decoded` per stream in `15.01 s` (`24.0 fps` each), `0 decode_errors`, `0 reconnects`**.
- Pipeline (`detect_every=3`): `infer_ema_ms = 67.32 ms`, `frames_in = 2272`, `frames_inferred = 686`, `frames_rate_skipped = 1586`, `skip_pct = 69.81%`, `stream_fps_each = 15.59`, `detect_fps_each = 4.57`, `total_detections = 2294`.

## Packaging & Release Gates
- All 9 workspace crates pass `test --release --workspace` (`50 passed, 0 failed`) and `clippy -- -D warnings` (exit 0).
- Portable Windows x64 bundle staged in `dist/ibvap-win64/` and `dist/ibvap-rs-win64.zip` via `scripts/package-win64.ps1`, alongside InnoSetup script `packaging/ibvap.iss`.
