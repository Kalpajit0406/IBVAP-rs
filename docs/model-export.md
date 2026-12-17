# Model Export (Python, Build-Time / Offline)

Ultralytics `8.4.137` pinned (via `F:\IBVAP app\backend\runtime\Scripts\python.exe`).

Run the automated exporter to populate `F:\Projects\IBVAP-rs\models\`:

```powershell
& "F:\IBVAP app\backend\runtime\Scripts\python.exe" scripts\export_models.py
```

This exports:
- Primary detectors: `yolo26n.onnx` (dynamic batch), `yolo26n-batch8.onnx` (fixed 8), `yolo26n-batch10.onnx` (fixed 10), `yolo26m.onnx` (dynamic), `yolo26n_thermal_20260909_211551.onnx` (dynamic) at `imgsz=640`.
- Secondary models:
  - `yolo26n-pose.onnx` (`imgsz=256`, dynamic batch)
  - `weapon_detector.onnx` (`imgsz=640`, dynamic batch)
  - `license_plate_detector.onnx` (`imgsz=320`, dynamic batch)
  - `vehicle_type_classifier.onnx` (`imgsz=224`, dynamic batch)
- Pre-exported ONNX & metadata copied from `F:\IBVAP app\backend\app\models\`:
  - `plate_ocr/cct_s_v2_global.onnx` + `cct_s_v2_global_plate_config.yaml`
  - `face/models/ibvap_face/{det_10g.onnx, w600k_r50.onnx}` + `face/gallery.json` + `face/thumbs/`
  - `registry.json` + `weapon_registry.json` (rewritten to `.onnx` paths)

> **Commercial licence warning:** InsightFace `buffalo_l` (`det_10g.onnx`, `w600k_r50.onnx`) is licensed for non-commercial research only. Replace these weights before any commercial distribution.

Per-GPU TensorRT `.engine` caching is handled at runtime by `ort`'s TensorRT Execution Provider (`IBVAP_TRT_CACHE`), or via Python `export_engine.py` (`tensorrt-cu12 10.13.3.9`).
