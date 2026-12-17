"""Offline ONNX model exporter for IBVAP-rs (runs against bundled Python/Ultralytics).

Exports primary, thermal, pose, weapon, plate-detector, and vehicle-type models
from F:\\IBVAP app\\backend\\app into F:\\Projects\\IBVAP-rs\\models\\ and copies
existing ONNX/config assets (plate_ocr, face, registries) so IBVAP-rs has a
complete self-contained models/ directory.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from ultralytics import YOLO

SRC_APP = Path(r"F:\IBVAP app\backend\app")
SRC_MODELS = SRC_APP / "models"
DST_MODELS = Path(r"F:\Projects\IBVAP-rs\models")


def export_pt(src: Path, dst: Path, imgsz: int, batch: int = 1, dynamic: bool = False) -> None:
    if dst.exists():
        print(f"[skip] {dst.name} already exists")
        return
    if not src.exists():
        print(f"[warn] missing source {src}")
        return
    print(f"[export] {src.name} -> {dst.name} (imgsz={imgsz}, batch={batch}, dynamic={dynamic})")
    model = YOLO(str(src))
    exported = Path(model.export(format="onnx", imgsz=imgsz, batch=batch, dynamic=dynamic, simplify=True))
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(exported), str(dst))


def main() -> None:
    DST_MODELS.mkdir(parents=True, exist_ok=True)

    # 1. Primary detector (dynamic + fixed batch 8/10 for TRT)
    det_pt = SRC_APP / "yolo26n.pt"
    export_pt(det_pt, DST_MODELS / "yolo26n.onnx", imgsz=640, batch=8, dynamic=True)
    export_pt(det_pt, DST_MODELS / "yolo26n-batch8.onnx", imgsz=640, batch=8, dynamic=False)
    export_pt(det_pt, DST_MODELS / "yolo26n-batch10.onnx", imgsz=640, batch=10, dynamic=False)

    # 2. Thermal / medium detectors
    export_pt(SRC_MODELS / "yolo26n_thermal_20260909_211551.pt",
              DST_MODELS / "yolo26n_thermal_20260909_211551.onnx", imgsz=640, batch=8, dynamic=True)
    export_pt(SRC_APP / "yolo26m.pt", DST_MODELS / "yolo26m.onnx", imgsz=640, batch=8, dynamic=True)

    # 3. Secondary models
    export_pt(SRC_APP / "yolo26n-pose.pt", DST_MODELS / "yolo26n-pose.onnx", imgsz=256, batch=1, dynamic=True)
    export_pt(SRC_MODELS / "weapon_detector.pt", DST_MODELS / "weapon_detector.onnx", imgsz=640, batch=1, dynamic=True)
    export_pt(SRC_MODELS / "license_plate_detector.pt", DST_MODELS / "license_plate_detector.onnx", imgsz=320, batch=1, dynamic=True)
    export_pt(SRC_MODELS / "vehicle_type_classifier.pt", DST_MODELS / "vehicle_type_classifier.onnx", imgsz=224, batch=1, dynamic=True)

    # 3b. Save vehicle_type class index mapping from checkpoint
    vt_pt = SRC_MODELS / "vehicle_type_classifier.pt"
    if vt_pt.exists():
        vt_names = YOLO(str(vt_pt)).names
        (DST_MODELS / "vehicle_type_classes.json").write_text(
            json.dumps(vt_names, indent=2), encoding="utf-8"
        )
        print(f"[export] vehicle_type_classes.json: {vt_names}")

    # 4. Copy existing ONNX assets (plate_ocr + face + thumbs) and rewrite registries to .onnx
    for sub in ("plate_ocr", "face"):
        src_sub = SRC_MODELS / sub
        dst_sub = DST_MODELS / sub
        if src_sub.exists() and not dst_sub.exists():
            print(f"[copy] {sub}/")
            shutil.copytree(src_sub, dst_sub)

    for reg_name in ("registry.json", "weapon_registry.json"):
        src_reg = SRC_MODELS / reg_name
        if src_reg.exists():
            text = src_reg.read_text("utf-8").replace(".pt", ".onnx")
            (DST_MODELS / reg_name).write_text(text, encoding="utf-8")
            print(f"[copy] {reg_name} (rewrote .pt -> .onnx)")


if __name__ == "__main__":
    main()
