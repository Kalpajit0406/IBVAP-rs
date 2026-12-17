# Phase 4 — TensorRT EP + RTSP capture (2026-12-16/17, Dell RTX 3050 6GB)

**HALTED 2026-12-17 00:50 IST by user ("game time") — no testing until
he says resume. Last edits (preprocess/infer timing split) are
compile-untested. Everything below marked measured was measured
before the halt.**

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

## Gates before halt
- cargo test --workspace: **24 passed / 0 failed** (was 23; +1 rtsp
  credentials test).
- cargo clippy --workspace --all-targets --features
  ibvap-bench/cuda,ibvap-bench/tensorrt -- -D warnings: exit 0.
- Release bench build --features cuda,tensorrt: exit 0.
- After that: profile-shapes edit built exit 0; timing-split edit
  (last_preprocess_ms/last_infer_ms + bench print) compile-UNTESTED.

## Resume point (exact)
1. cargo build --release -p ibvap-bench --features cuda,tensorrt
   (verify timing-split compiles), clippy + test gates.
2. Provider matrix batch-8/batch-10 (fixed-10 model for TRT):
   cpu/cuda/tensorrt, same-frame + distinct-frame, with
   preprocess/infer split.
3. Start rtsp-test-server (golden.h264 in target\), run
   `ibvap-bench rtsp-streams <model> rtsp://127.0.0.1:8554/cam 10 30
   F:\IBVAP\config.yaml` for cuda and tensorrt; record fps/stream,
   detect fps vs 8, VRAM/GPU/CPU (nvidia-smi + process CPU).
4. Simulated streams re-run (bench streams) TRT vs CUDA.
5. Update this file + README with final numbers; commit/push.
Disk: F: 29.6 GB free at halt (cuda13-libs ~1.6 GB in target).
