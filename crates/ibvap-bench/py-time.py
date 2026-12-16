#!/usr/bin/env python3
"""Comparable batch-8 timing: same frame repeated, warm-up + N runs.
Usage: py-time.py <weights> <image.png> <runs> [half 0/1]
"""
import statistics, sys, time
import cv2
from ultralytics import YOLO

weights, image, runs = sys.argv[1], sys.argv[2], int(sys.argv[3])
half = len(sys.argv) > 4 and sys.argv[4] == "1"
img = cv2.imread(image)
t0 = time.time(); m = YOLO(weights); load = (time.time() - t0) * 1000
kw = dict(conf=0.30, iou=0.50, device="0", imgsz=640,
          classes=[0, 2, 3, 5, 7], max_det=300, verbose=False,
          quantize=16 if half else None)
m.predict([img] * 8, **kw)  # warm-up
times = []
for _ in range(runs):
    t = time.time(); r = m.predict([img] * 8, **kw)
    times.append((time.time() - t) * 1000)
med = statistics.median(times)
print(f"weights={weights} half={half} load_ms={load:.1f} runs={runs} "
      f"batch8_median_ms={med:.2f} min_ms={min(times):.2f} "
      f"per_frame_ms={med/8:.2f} dets_per_frame={len(r[0].boxes)}")
