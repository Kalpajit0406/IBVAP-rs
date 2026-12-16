import time, statistics
import numpy as np
from ultralytics import YOLO
img = np.zeros((720,1280,3), dtype=np.uint8)
img[:,:,0] = np.arange(1280)[None,:] % 256
img[:,:,1] = np.arange(720)[:,None] % 256
img[:,:,2] = 128
t0=time.time(); m=YOLO(r"F:\IBVAP\yolo26n.pt"); print(f"py_model_load_ms={(time.time()-t0)*1000:.1f}", flush=True)
times=[]
for _ in range(10):
    t=time.time(); r=m.predict(img, imgsz=640, conf=0.25, verbose=False); times.append((time.time()-t)*1000)
print(f"py_runs=10 median_ms={statistics.median(times):.2f} min_ms={min(times):.2f} dets={len(r[0].boxes)} device=cpu", flush=True)
