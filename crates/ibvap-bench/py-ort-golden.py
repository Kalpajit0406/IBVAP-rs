#!/usr/bin/env python3
"""Golden detections from Python onnxruntime, same ONNX + same
preprocessing as Rust (cv2 INTER_LINEAR letterbox square, pad 114).
Isolates Rust correctness from TensorRT FP16 quantization delta.
Usage: py-ort-golden.py <frames_dir> <golden_in.json> <out.json> [provider]
"""
import cv2, json, os, sys, time
import numpy as np
import onnxruntime as ort

frames_dir, golden_in, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
provider = sys.argv[4] if len(sys.argv) > 4 else "CPUExecutionProvider"
LABELS = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

doc = json.load(open(golden_in))
sess = ort.InferenceSession(r"F:\IBVAP\yolo26n.onnx", providers=[provider])
print("providers", sess.get_providers())
times = []
for start in range(0, len(doc["frames"]), 8):
    chunk = doc["frames"][start:start + 8]
    batch = np.full((8, 3, 640, 640), 114 / 255, dtype=np.float32)
    for i, f in enumerate(chunk):
        img = cv2.imread(os.path.join(frames_dir, f["image"]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        scale = min(640 / w, 640 / h)
        nw, nh = round(w * scale), round(h * scale)
        r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        oy, ox = (640 - nh) // 2, (640 - nw) // 2
        canvas[oy:oy + nh, ox:ox + nw] = r
        batch[i] = canvas.transpose(2, 0, 1) / 255.0
        f["_lb"] = (scale, ox, oy, w, h)
    t = time.time()
    out = sess.run(None, {sess.get_inputs()[0].name: batch})[0]
    times.append((time.time() - t) * 1000)
    for i, f in enumerate(chunk):
        scale, ox, oy, w, h = f.pop("_lb")
        dets = []
        for row in out[i]:
            conf, cls = float(row[4]), int(round(float(row[5])))
            if cls not in LABELS or conf < (0.30 if cls == 0 else 0.40):
                continue
            x1, y1, x2, y2 = row[:4]
            bbox = [max(0.0, min(w, (x1 - ox) / scale)),
                    max(0.0, min(h, (y1 - oy) / scale)),
                    max(0.0, min(w, (x2 - ox) / scale)),
                    max(0.0, min(h, (y2 - oy) / scale))]
            dets.append({"class_id": cls, "label": LABELS[cls],
                         "conf": round(conf, 6),
                         "bbox": [round(float(v), 3) for v in bbox]})
        dets.sort(key=lambda d: -d["conf"])
        f["detections"] = dets[:300]
doc["meta"] = {"weights": r"F:\IBVAP\yolo26n.onnx", "runtime": "onnxruntime",
               "provider": provider, "ort": ort.__version__,
               "preprocessing": "cv2 INTER_LINEAR letterbox square pad 114",
               "batch8_ms": [round(t, 2) for t in times],
               "total_detections": sum(len(f["detections"]) for f in doc["frames"])}
json.dump(doc, open(out_json, "w"), indent=1)
print("ort golden", doc["meta"])
