# Phase 3 — golden parity, CUDA, muxer/gating/skipping, 10 streams (2026-12-16, Dell RTX 3050 6GB)

## Golden capture
- Env: bundled runtime `F:\IBVAP app\backend\runtime` Python 3.11.9,
  torch 2.14.1+cu126, CUDA true, ultralytics 8.4.137, ort 1.31.0.
- Frames: 8/video x 4 golden videos = 32 PNGs, indices
  round(i*(count-1)/7); script `crates/ibvap-bench/py-golden.py`;
  frames gitignored (`docs/parity/frames/`, regenerable).
- Production golden (`golden-detections.json`): yolo26n.engine TRT FP16,
  imgsz 640, predict conf 0.30, iou 0.50, classes [0,2,3,5,7],
  person 0.30 / vehicle 0.40 floors. 29 detections.
  Batch-8 predict ms: 143.3 (first), 35.7/47.4/51.7.

## Parity (bands unchanged: class >=99% @ IoU >=0.9, conf |d| <=0.02)
- Root cause found+fixed: Rust `image` Triangle resize widens its
  kernel on downscale; ultralytics/OpenCV INTER_LINEAR does not.
  Conf deltas up to 0.195. Implemented exact cv2 bilinear sampling
  (`resize_bilinear_cv2`, unit-tested).
- Rust CPU EP vs production FP16 engine golden: 28/29 matched
  (96.6%), max conf delta 0.032 — FAIL vs band. Residual is FP16
  quantization: one person is 0.334 in engine, <0.30 floor in FP32.
- Rust CPU EP vs Python ORT same ONNX+preprocessing
  (`golden-detections-ort-cpu.json`): 28/28, max conf delta 5e-7 — PASS.
  Rust pre/post-processing is exact; band vs FP16 engine is not
  attainable at conf 0.02 for this frame set. Band NOT widened.
- Rust CUDA EP vs engine golden: 28/29, max delta 0.023 — same story.

## CUDA EP
- ort 2.0.0-rc.15 `ort::ep::CUDA`, error_on_failure (no silent CPU
  fallback). Prebuilt binaries are CUDA-13 only (no cuda12 build);
  Dell torch is cu126, so CUDA 13 runtime libs were pip-installed to
  a scratch dir (cublas/cudart/cudnn/cufft/curand) and provider DLLs
  copied beside the exe. Packaging must ship these DLLs.
- Comparable batch-8, same frame, 20 runs, incl. preprocess+decode:
  Rust CPU EP median 209.5 ms; Rust CUDA EP median 109.8 ms;
  Python TRT engine batch-8 median 61.5 ms; Python .pt FP16 85.7 ms.
- FP16-input ONNX supported (input type detected, f32->f16 convert);
  measured no gain vs FP32 dynamic (73.9 vs 74.7 ms batch-10) —
  preprocess/transfer bound, not math bound.

## Muxer / motion gate / adaptive skipping (ibvap-pipeline)
- nvstreammux-style (Rust/ort, not DeepStream): one-deep slot per
  stream, shared tick, rate limiter, motion gate, ONE batched call
  per chunk, demux + ByteTrack + carry-forward extrapolation.
- Motion gate port of motion_gate.py: 160x90 grey, blur, pixel 18,
  area 0.002, force_every 8, hold 3 (config-driven), stats.
- Adaptive skipping: detect_every = round(stream_fps/detect_fps)=3
  base (24/8, detector.py semantics) + load adaptation from measured
  batch latency EMA (grows to 4x base under load, relaxes with
  headroom, never below base). Unit-tested incl. synthetic load.

## 10-stream measurement (simulated, golden frames cycling, unpaced)
- Fixed batch-8 FP32: 12.5 fps/stream (two padded calls per tick).
- Dynamic-batch-10 FP32 ONNX, parallel direct-to-tensor preprocess:
  21.4 fps/stream aggregate 214 stream-fps, VRAM 1.76 GB / 6 GB,
  GPU 60-70%, detect_every adapted 3->4 (detect ~5.4 fps/stream vs
  8 target), skip 76.8% (rate limiter; motion gate passed moving
  scenes). Isolated batch-10 latency 74 ms; in-muxer 155 ms
  (distinct frames, GPU clock idle between passes, shared GPU).
- Honest verdict: 10 streams fit easily in VRAM and run near stream
  rate, but 24 fps/stream with 8 fps detection is NOT yet proven;
  bottleneck is per-pass latency, next levers: TensorRT EP/engine
  in Rust, pinned-memory IO binding, decode offload (RTSP Phase 4).
  Real static scenes will gate far more than this moving simulation.
