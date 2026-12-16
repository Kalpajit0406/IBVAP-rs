# Phase 2 start — inference (2026-12-16, Dell MSVC, release)

ort 2.0.0-rc.15, CPU EP. Model F:\IBVAP\yolo26n.onnx is fixed batch 8
(max_batch); Detector pads short batches. Synthetic 1280x720 frame,
20 runs: model load 173.3 ms, median 288.03 ms per batch-8 call
(~36 ms/frame slot), min 227.82 ms, 0 detections (synthetic gradient).
Python CPU batch-1 median was 24.57 ms — NOT directly comparable
(batch 8 padded vs batch 1; different runtimes). No parity claim.
CUDA EP: feature flag exists (`--features cuda`), not yet built/measured.
Real-frame detections, plate/face/pose/weapon: not yet wired.
