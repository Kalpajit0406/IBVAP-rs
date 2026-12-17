# Model export (Python, build-time)

Ultralytics 8.4.137 pinned. Export detector to ONNX fixed 640:

    yolo export model=yolo26n.pt format=onnx imgsz=640

Per-GPU TensorRT `.engine` export stays Python (`export_engine.py`,
tensorrt-cu12 10.13.3.9). Rust loads `.onnx` via ort; CUDA EP behind
`--features cuda` on ibvap-inference, CPU EP default.
