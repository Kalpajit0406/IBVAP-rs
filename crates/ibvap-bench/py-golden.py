#!/usr/bin/env python3
"""Capture Python golden detections on frozen frames (Phase 0/2 parity).

Deterministic frame selection: 8 frames per video at indices
round(i*(count-1)/7) for i in 0..7. Frames are written as PNG so the Rust
side runs on byte-identical images. Predict parameters mirror
ibvap/detector.py + config.yaml model section: imgsz 640, predict conf
floor = min(confidence, person_conf, vehicle_conf) = 0.30, iou 0.50,
classes [0,2,3,5,7], max_det 300, device CUDA 0, FP16 (half: true),
then per-class floors person 0.30 / vehicle 0.40 applied afterwards.

Usage: py-golden.py <videos_dir> <frames_out_dir> <golden_json> [weights]
Weights default: F:\\IBVAP\\yolo26n.engine (production). Pass yolo26n.pt
for the torch reference.
"""
import json
import os
import sys
import time

import cv2
import torch
from ultralytics import YOLO

CLASSES = [0, 2, 3, 5, 7]
LABELS = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
PERSON_CONF, VEHICLE_CONF = 0.30, 0.40
FRAMES_PER_VIDEO = 8


def floor(cls):
    return PERSON_CONF if cls == 0 else VEHICLE_CONF


def main():
    videos_dir, frames_dir, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
    weights = sys.argv[4] if len(sys.argv) > 4 else r"F:\IBVAP\yolo26n.engine"
    os.makedirs(frames_dir, exist_ok=True)
    videos = sorted(f for f in os.listdir(videos_dir) if f.endswith(".mp4"))

    frames_meta, images = [], []
    for video in videos:
        cap = cv2.VideoCapture(os.path.join(videos_dir, video))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        indices = [round(i * (count - 1) / (FRAMES_PER_VIDEO - 1))
                   for i in range(FRAMES_PER_VIDEO)]
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                raise SystemExit(f"frame read failed {video}@{idx}")
            name = f"{os.path.splitext(video)[0]}_f{idx:06d}.png"
            cv2.imwrite(os.path.join(frames_dir, name), frame)
            frames_meta.append({
                "video": video, "frame_index": idx,
                "timestamp_s": round(idx / fps, 4) if fps else None,
                "image": name,
                "width": int(frame.shape[1]), "height": int(frame.shape[0]),
                "detections": [],
            })
            images.append(frame)
        cap.release()
        print(f"{video}: {count} frames @ {fps} fps, picked {indices}", flush=True)

    t0 = time.time()
    model = YOLO(weights)
    load_ms = (time.time() - t0) * 1000
    # warm-up (engine fixed batch 8: pad like detector.py)
    blank = images[0].copy() * 0
    half = os.environ.get("IBVAP_HALF", "1") == "1"
    q = 16 if half else None
    model.predict([blank] * 8, device="0", imgsz=640, verbose=False,
                  quantize=q)
    times = []
    for start in range(0, len(images), 8):
        batch = images[start:start + 8]
        padded = batch + [blank] * (8 - len(batch))
        t = time.time()
        results = model.predict(
            padded, conf=0.30, iou=0.50, device="0", imgsz=640,
            classes=CLASSES, max_det=300, verbose=False, quantize=q)
        times.append((time.time() - t) * 1000)
        for j, res in enumerate(results[:len(batch)]):
            dets = []
            for box in res.boxes:
                cls = int(box.cls[0]); conf = float(box.conf[0])
                if conf < floor(cls):
                    continue
                dets.append({
                    "class_id": cls, "label": LABELS[cls],
                    "conf": round(conf, 6),
                    "bbox": [round(float(v), 3) for v in box.xyxy[0].tolist()],
                })
            dets.sort(key=lambda d: -d["conf"])
            frames_meta[start + j]["detections"] = dets

    total = sum(len(f["detections"]) for f in frames_meta)
    doc = {
        "meta": {
            "weights": weights, "device": "cuda:0",
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__, "imgsz": 640, "iou": 0.50,
            "predict_conf": 0.30, "person_conf": PERSON_CONF,
            "vehicle_conf": VEHICLE_CONF, "classes": CLASSES,
            "max_det": 300, "half": half,
            "frames_per_video": FRAMES_PER_VIDEO,
            "frame_selection": "round(i*(count-1)/7), i in 0..7",
            "model_load_ms": round(load_ms, 1),
            "batch8_predict_ms": [round(t, 2) for t in times],
            "total_detections": total,
        },
        "frames": frames_meta,
    }
    with open(out_json, "w") as f:
        json.dump(doc, f, indent=1)
    print(f"golden: {len(frames_meta)} frames, {total} detections, "
          f"load {load_ms:.1f} ms, batch8 ms {[round(t,1) for t in times]}")
    print(f"wrote {out_json}")


if __name__ == "__main__":
    main()
