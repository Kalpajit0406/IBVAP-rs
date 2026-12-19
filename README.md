# IBVAP-rs

**IBVAP-rs** is the Rust runtime rewrite of the **IBVAP** border- and perimeter-surveillance system: a multi-stream AI video analytics server, batched ONNX Runtime inference pipeline, native `egui`/`eframe` desktop command center, and click-through Win32 screen overlay.

Offline dataset preparation, training, and ONNX model export remain in Python (`scripts/export_models.py`, `docs/model-export.md`), while all live capture, decode, tracking, analytics, persistence, and UI run natively in Rust with measured parity gates against the Python baseline (`docs/parity/`).

---

## Table of Contents

- [Architecture & Workspace Crates](#architecture--workspace-crates)
- [Key Capabilities](#key-capabilities)
- [Applications](#applications)
  - [1. `ibvap-server` — Backend, Ingestion & API](#1-ibvap-server--backend-ingestion--api)
  - [2. `ibvap-client` — Native Desktop Command Center](#2-ibvap-client--native-desktop-command-center)
  - [3. `ibvap-overlay` — Click-Through Screen Detection Overlay](#3-ibvap-overlay--click-through-screen-detection-overlay)
  - [4. `ibvap-bench` — Parity & Latency Benchmarking](#4-ibvap-bench--parity--latency-benchmarking)
- [Models & Measured Parity / Benchmarks](#models--measured-parity--benchmarks)
- [Building from Source (Windows / MSVC)](#building-from-source-windows--msvc)
- [Running Locally](#running-locally)
- [Configuration & Environment Variables](#configuration--environment-variables)
- [Windows Distribution & Installer](#windows-distribution--installer)
- [HTTP & WebSocket API Reference](#http--websocket-api-reference)
- [Licensing & Known Notes](#licensing--known-notes)

---

## Architecture & Workspace Crates

The Cargo workspace (`Cargo.toml`, Rust edition `2021`) is organized into 10 focused crates:

| Crate | Role | Key Dependencies / Highlights |
| :--- | :--- | :--- |
| **`ibvap-core`** | Shared domain types & config | `Detection`, `Letterbox`, `Fence`, `Event`, `Config` (YAML), `WatchlistEntry`, `IncidentClip`, `TrackTrail`, `CameraHealth`, `COCO_LABELS` (`person`, `car`, `motorcycle`, `bus`, `truck`), `iou`, `conf_floor`. |
| **`ibvap-tracking`** | Multi-object tracking | ByteTrack-style two-stage IoU association (`high-conf >= 0.5` first, then low-conf; `match_iou: 0.3`, `max_missed: 30`, `max_trail: 32`), `carry_forward(alpha)` velocity extrapolation for skipped frames, normalized `0..1` ground-point trails. |
| **`ibvap-logic`** | Analytics, storage & alerts | Geofencing, behaviour & risk fusion, adaptive calibration, SQLite event store (`rusqlite`, Crockford Base32 ULIDs), SHA-256 tamper-evident JSONL evidence chain, rolling H.264 MP4 clip muxer & ISO BMFF + `openh264` frame decoder, watchlists, learning harvester, and alert sinks (Webhook, Syslog CEF, MQTT v3.1.1, Telegram, Windows Audio). |
| **`ibvap-inference`** | ONNX Runtime AI engines | `ort` (`2.0.0-rc.10`) with TensorRT → CUDA → CPU fallback: YOLO26 primary detector, `yolo26n-pose` (17 keypoints), weapon detector, ANPR (plate detector + `cct_s_v2_global` OCR + Indian plate grammar), 8-class vehicle classifier, InsightFace `buffalo_l` (`det_10g` + `w600k_r50`), and thermal IR percentile contrast stretch. |
| **`ibvap-capture`** | Video & screen ingestion | `retina` RTSP-over-TCP (H.264, MJPEG, H.265 depacketization), `openh264`, Windows Media Foundation HEVC MFT (`hevc_mft`) & webcam (`IMFSourceReader`), Windows GDI `BitBlt` screen/region capture, ONVIF WS-Discovery (`239.255.255.250:3702`), optional `yt-dlp` probing, `zune-jpeg`/`jpeg-encoder`, adaptive 4-level phone WebSocket uplink tuner. |
| **`ibvap-pipeline`** | Batched multi-stream orchestrator | `StreamMuxer` (one-deep slot per stream, shared tick), `MotionGate` (160×90 greyscale + 5×5 Gaussian blur), `AdaptiveSkip` (rate-limiter + latency-based skip), `FullPipeline`, double-buffered `async_runner`, dual annotated/raw snapshots, and GPU→CPU watchdog failover after 3 consecutive inference errors. |
| **`ibvap-server`** | HTTP/HTTPS/WSS backend & service | `axum` / `tokio-rustls` / `hyper` / `rcgen` server on HTTP (`8090`) & HTTPS/WSS (`8443`), token + loopback auth guard, embedded `/monitor` and `/cam/{id}` HTML views, Windows Service (`--service` / `IBVAPServer`), and optional `ibvap-overlay` launcher. |
| **`ibvap-client`** | Native desktop UI | `eframe`/`egui` `0.32` command-center client (`1360×860`), 9 tabs, live `/ws/live` JPEG + vector overlay mosaic, interactive fence drawing, QR mobile pairing, Cloudflare tunnel manager, and local backend process launcher/console. |
| **`ibvap-overlay`** | Click-through screen overlay | Standalone Win32 layered (`WS_EX_TOPMOST \| WS_EX_TRANSPARENT`) GDI HUD rendering bounding boxes, trails, skeletons, plates, and weapon alerts directly over a monitor or screen region. |
| **`ibvap-bench`** | Parity & performance harness | CLI (`freeze`, `bands`, `parity`, `time`) for verifying Rust vs. Python/ONNX/TensorRT detection parity and measuring batched inference throughput. |

---

## Key Capabilities

- **Batched Multi-Stream Pipeline (`StreamMuxer`)**: One-deep frame slots per camera fed on a shared tick, with `MotionGate` (160×90 greyscale + 5×5 Gaussian blur) and `AdaptiveSkip` latency-aware rate limiting to hit high stream counts on a single mid-range GPU.
- **ByteTrack + Velocity Extrapolation**: Two-stage IoU tracking with `carry_forward(alpha)` extrapolated bounding boxes on skipped frames and normalized ground-point motion trails.
- **Specialist Secondary Inference**:
  - **Pose & Anomaly Detection** (`yolo26n-pose.onnx`, 17 COCO keypoints): lying, crouching, vigorous movement, arms-up, and chest-aim posture flags.
  - **Weapon Detection** (`weapon_detector.onnx`): person containment / wrist association with temporal voting.
  - **ANPR & Vehicle Classification** (`license_plate_detector.onnx` + `plate_ocr/cct_s_v2_global.onnx` + `vehicle_type_classifier.onnx`): Indian state-code plate grammar decoding, multi-frame fusion, and 8-class vehicle typing (`auto_rickshaw`, `car`, `jeep`, `pickup_truck`, `tanker`, `truck`, `two_wheeler`, `van`).
  - **Face Recognition** (InsightFace `buffalo_l` — `det_10g.onnx` SCRFD + `w600k_r50.onnx` ArcFace): live enrollment, paired face+person arrival captures, and similarity matching against `models/face/gallery.json`.
  - **Thermal Contrast Stretch**: Automatic `0.5–99.5` percentile IR contrast stretching when using thermal model profiles.
- **Geofencing, Behaviour & Risk Fusion**:
  - Polygon zone intrusion, directional tripwires (`a2b`, `b2a`, `both`), loitering (`loiter_after_s`), close-following tailgating (`follow_window_s`), and time-of-day arming windows (`armed_from`/`armed_to`).
  - Running speed (body-heights/sec) and transitive group formation.
  - Weighted risk scoring combining zone severity, time-of-day, behaviour, posture, confirmed weapon, and face watchlist hits.
- **Tamper-Evident Evidence & Incident Clips**:
  - SQLite event store (`events.db` schema v2 with 26-char monotonic ULIDs) paired with an append-only SHA-256 JSONL hash chain (`hash_chain.jsonl`, byte-identical serialization via `serde_json` `float_roundtrip` to Python `ibvap/evidence.py`).
  - Rolling pre/post-incident H.264 MP4 ring buffer (`ClipRecorder`) and pure-Rust ISO BMFF + `openh264` frame decoder (`clip_reader`).
- **GPU → CPU Watchdog Failover**: Automatic fallback from TensorRT/CUDA to `Provider::Cpu` after 3 consecutive inference errors, surfacing `degraded` state on `/api/health`.
- **Alert Sinks & Adaptive Learning**: Webhook, Syslog (TCP/UDP CEF), MQTT v3.1.1, Telegram, and Windows audio (`MessageBeep`) sinks, plus high-confidence candidate harvesting (`data/learning/`) and per-camera 32×18 grid suppression calibration.

---

## Applications

### 1. `ibvap-server` — Backend, Ingestion & API

Runs the capture sources, `FullPipeline`, persistence, TLS/HTTP/WebSocket server, and Windows Service dispatcher.

**CLI flags (`crates/ibvap-server/src/main.rs`):**

```text
--port <u16>            HTTP port (default: 8090)
--https-port <u16>      HTTPS/WSS port for mobile & remote intake (default: 8443; 0 disables)
--config <path>         Path to config.yaml (default: config.yaml)
--data-dir <path>       Runtime data directory (default: data)
--models-dir <path>     ONNX models directory (default: models)
--static-dir <path>     Optional static web assets directory
--no-pipeline           Start HTTP/UI server without running the inference pipeline
--mode <mode>           menu | screen | phone | cctv | all (default: all; menu maps to all)
--monitor <N>           1-based monitor index for screen mode (default: 1)
--region <X,Y,W,H>      Capture sub-region for screen mode
--surface <surface>     dashboard | overlay (default: dashboard; overlay spawns ibvap-overlay.exe in screen mode)
--service               Run under Windows Service Control Manager (IBVAPServer)
```

**Security & TLS:**
- Mutating `/api/*` requests are guarded by `write_guard` (controlled by `security.require_token` and `security.allow_loopback_writes`). Tokens are read from `IBVAP_TOKEN` or `security.token_file` (default `data/api_token`, auto-generated 43-char URL-safe base64 if missing).
- When `--https-port > 0`, `ibvap-server` auto-generates self-signed `cert.pem` and `key.pem` via `rcgen` in `cctv.ingest.cert_dir` (default `certs`) with SANs for `localhost`, `127.0.0.1`, and `cctv.ingest.lan_ip`.

---

### 2. `ibvap-client` — Native Desktop Command Center

Built with `eframe`/`egui` (`0.32`) at a default `1360×860` dark command-center viewport (`"IBVAP-rs — Intelligent Surveillance Command"`).

- **Header Readout**: Aggregate threat banner (`NOMINAL` / `ELEVATED` / `CRITICAL`, max risk %, active threats `T`, geofence breaches `B`, unacked alerts `U`), link badge (`LIVE <ms>` / `REST <ms>` / `OFFLINE`), clickable server URL (`ServerDialog`), `ALARMS <n>`, local server status & lifecycle controls (`Start`/`Restart`/`Stop` with confirmation), right-side `Alerts` drawer, `Console` log modal (`Errors only` filter + `Copy All Logs`), and local + Zulu DTG (`DDHHMMZ MMM YY`) clock.
- **Keyboard Shortcuts**:
  - `Ctrl+1` … `Ctrl+9`: Switch between the 9 tabs
  - `F5`: Force refresh
  - `Ctrl+K`: Acknowledge latest unacknowledged alert
  - `Ctrl+Shift+K`: Acknowledge all unacknowledged alerts
- **9 Tabs**:
  1. **Monitor**: Live `/ws/live` mosaic (`grid` and `focus` layouts with up to 4 pinned mains), vector overlays (green/red breached geofences with translucent fill, directional tripwire chevrons, track trails, bounding boxes, 17-keypoint pose skeletons, ANPR tags), inline model switcher chips (`nano`, `medium`, `thermal`, registry entries with `+Δ mAP`), and a 3-tab sidebar (`Alerts`, interactive `Fences` drawer, `Learning`).
  2. **Overview**: Pipeline health (`Engine`, `Provider`, `Active Model`, `Inference EMA`, `FPS`, `Frames In`, `Uptime`, `Unsynced Events`), `Detector Pipeline` batch/skip/gating metrics, and subsystem status cards (`ANPR`, `Vehicle Type`, `Weapon`, `Face`, `Behaviour`, `Uplink`, `Snapshots`).
  3. **Cameras**: 11 stream presets (`Custom RTSP`, `Hikvision ch102`, `Dahua/CP Plus`, `Axis 640x360`, `Uniview`, `Android IP Webcam`, `YouTube URL`, `USB Webcam 0`, `USB Webcam 1`, `Screen Capture` with `region:x,y,w,h` builder, `Mobile Phone Slot`), live `/status` telemetry, ONVIF/RTSP probe, and `ConnectMobileDialog` with 200 px QR pairing (`LAN URL` vs `Public URL`).
  4. **Models**: Profile & registry hot-swap (`POST /api/switch-model`), specialist cards (`Weapon`, `ANPR`, `Posture`), offline retraining controls, and weight listing.
  5. **Snapshots**: Incident clips & snapshots filtered by camera/reason, SHA-256 chain verification badge, `Quick Open` / `Folder`, and preview modal with `100%–600%` wheel zoom & drag pan, `Annotated` / `Raw` toggle, inline `ACK`, and clip timeline scrubber.
  6. **ANPR**: Watchlist editor (`plate_bolo`, `plate_whitelist`) and decoded plate capture feed.
  7. **Faces**: `face_bolo` / `face_vip` watchlists, local image enrollment (`POST /api/face/enroll`), gallery thumbnails/deletion, and paired face + person arrival captures with similarity bars.
  8. **Evidence**: Verified SHA-256 hash-chain status, severity filters, `Ack All Filtered`, `Export CSV`, expandable per-event JSON, and recent hash-chain viewer.
  9. **Settings**: Adaptive calibration, learning review pool & box editor, client settings (`data/client_settings.json`), local backend path/port controls, `cloudflared` Remote Access (`Quick` or `Named` Zero Trust tunnel, `:8443` Phone-only vs `:8090` Full console, `:443` reachability check), and `/api/config` pipeline editor.

**CLI / Env (`ibvap-client`):**
- Optional positional arg 1: server URL override (default `http://127.0.0.1:8090` or `data/client_settings.json`).
- `IBVAP_TOKEN`: API token (falls back to `data/api_token`, `../data/api_token`, or `../../data/api_token`).

---

### 3. `ibvap-overlay` — Click-Through Screen Detection Overlay

A standalone, self-contained Win32 layered transparent overlay (`WS_EX_TOPMOST | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW`, Per-Monitor DPI-Aware v2, `LWA_COLORKEY`) that captures a monitor or screen region directly, runs `FullPipeline`, and paints live boxes, trails, skeletons, plates, weapon banners, and HUD with GDI (`Esc` closes).

```text
ibvap-overlay.exe [OPTIONS]
  --monitor N         1-based monitor index (default: 1)
  --region X,Y,W,H    Explicit screen region
  --models-dir DIR    Models directory (fallback: IBVAP_MODELS_DIR, <exe>/models, ./models)
  --data-dir DIR      Data directory (default: <temp>/ibvap-overlay-data)
  --profile NAME      Model profile (names containing "thermal" enable thermal_stretch)
  --fps N             Target loop FPS, 1..30 (default: 10)
  --once OUT.jpg      Headless single pass: write annotated JPEG and print JSON summary
```

---

### 4. `ibvap-bench` — Parity & Latency Benchmarking

Verifies detection parity against frozen Python/ONNX/TensorRT golden outputs and benchmarks batched EP latency (`IBVAP_EP=cpu|cuda|tensorrt`):

```text
ibvap-bench freeze <dir>
ibvap-bench bands
ibvap-bench parity <golden.json> <frames_dir> <model.onnx> [config.yaml]
ibvap-bench time <model.onnx> <image.png> <runs> <batch>
```

---

## Models & Measured Parity / Benchmarks

Models live under `models/`:
- Primary detectors: `yolo26n.onnx`, `yolo26m.onnx`, `yolo26n-batch8.onnx`, `yolo26n-batch10.onnx`, `yolo26n_thermal_20260909_211551.onnx`
- Specialists: `yolo26n-pose.onnx`, `weapon_detector.onnx`, `license_plate_detector.onnx`, `plate_ocr/cct_s_v2_global.onnx` (+ `cct_s_v2_global_plate_config.yaml`), `vehicle_type_classifier.onnx` (+ `vehicle_type_classes.json`)
- Face pack (`models/face/models/` + `models/face/gallery.json`): InsightFace `buffalo_l` (`det_10g.onnx`, `w600k_r50.onnx`)
- Model registry (`models/registry.json`): tracks fine-tuned models (e.g., `thermal_20260909_211551`, `LLVIP (+ FLIR ADAS)`, mAP50 `0.6181` → `0.8412`).

**Measured Parity & Throughput (`docs/parity/phase-3.md`, Dell RTX 3050 6GB):**
- **Golden Parity (32 frames)**: Rust CPU EP vs. Python ORT (same ONNX + bilinear preprocessing) matched `28/28` detections with max confidence delta `5e-7`. Rust CPU/CUDA EP vs. FP16 TensorRT engine matched `28/29` (`96.6%`, max delta `0.032` CPU / `0.023` CUDA).
- **Batch-8 Median Latency (incl. preprocess + decode, 20 runs)**: Rust CPU EP `209.5 ms`, Rust CUDA EP `109.8 ms` (vs. Python `.pt` FP16 `85.7 ms`, Python TRT engine `61.5 ms`).
- **10-Stream Simulation (dynamic-batch-10 FP32 ONNX)**: `21.4 fps/stream` (`214` aggregate stream-fps), `1.76 GB / 6 GB` VRAM, `60–70%` GPU utilization, `76.8%` adaptive+motion skip rate.

---

## Building from Source (Windows / MSVC)

`scripts/cargo-msvc.ps1` sets up the Visual Studio `vcvars64.bat` environment, strips MinGW `CC`/`CXX`/`AR` variables so MSVC crates build cleanly, and isolates build artifacts under `target\msvc`.

### Prerequisites
- Rust toolchain (`cargo`, MSVC target)
- Visual Studio 2022 (or VS 18) with C++ Build Tools
- Optional for GPU inference (`cuda` / `tensorrt` features): CUDA 13 + cuDNN 9 + TensorRT 10 runtime DLLs (or local `ort.pyke.io` binary cache via `ORT_LIB_LOCATION`)

### Build & Test Commands (PowerShell)

```powershell
# Standard CPU workspace build & tests
.\scripts\cargo-msvc.ps1 test --workspace

# Release build + tests with CUDA & TensorRT support (with local ORT cache & DirectML link libs)
$env:RUSTFLAGS = "-l DirectML -l D3D12 -l DXGI -l DXCORE -l dxguid"
.\scripts\cargo-msvc.ps1 test --release --workspace --features "ibvap-bench/cuda,ibvap-bench/tensorrt"

# Build GPU-enabled server & bench binaries
.\scripts\cargo-msvc.ps1 build --release -p ibvap-server --features "cuda,tensorrt"
.\scripts\cargo-msvc.ps1 build --release -p ibvap-client
.\scripts\cargo-msvc.ps1 build --release -p ibvap-overlay
.\scripts\cargo-msvc.ps1 build --release -p ibvap-bench --features "cuda,tensorrt"
```

---

## Running Locally

```powershell
# 1. Start the backend server (HTTP :8090, HTTPS/WSS :8443)
.\target\msvc\release\ibvap-server.exe --config config.yaml --port 8090 --https-port 8443

# 2. Start the desktop command center (connects to http://127.0.0.1:8090 by default)
.\target\msvc\release\ibvap-client.exe

# Or run the standalone click-through screen overlay on Monitor 1 at 10 FPS:
.\target\msvc\release\ibvap-overlay.exe --monitor 1 --fps 10

# Or launch screen overlay mode via the server:
.\target\msvc\release\ibvap-server.exe --mode screen --surface overlay --monitor 1
```

To run GPU benchmarks via `scripts/run-gpu-bench.ps1`:

```powershell
$env:IBVAP_EP = "cuda"   # or "tensorrt" or "cpu"
.\scripts\run-gpu-bench.ps1 time models\yolo26n.onnx docs\parity\frames\cam00_720p24_f000000.png 20 8
```

---

## Configuration & Environment Variables

`config.yaml` (see `dist/ibvap-win64/config.yaml` for a full template) configures:
- `site`, `security` (`require_token`, `allow_loopback_writes`, `token_file`)
- `alerts` (webhook, syslog, MQTT, Telegram, Windows audio sinks)
- `streams`, `youtube`, `cctv`, `ingest` (`cert_dir`, `lan_ip`, adaptive uplink sizing)
- `model_profiles` (`nano`, `medium`, thermal), `model` (`stream_fps`, `detect_fps`, `max_batch`, `motion_gating`)
- `tracker`, `anpr`, `vehicle_type`, `pose`, `weapon`, `face`, `risk`, `geofence`, `clips`

### Key Environment Variables

| Variable | Purpose |
| :--- | :--- |
| `IBVAP_TOKEN` | API authentication token (`X-IBVAP-Token`) for `ibvap-server` and `ibvap-client` |
| `IBVAP_EP` | Execution provider override: `cpu`, `cuda`, or `tensorrt` |
| `IBVAP_TRT_CACHE` | TensorRT engine cache directory (default `target\trt-cache` in `run-gpu-bench.ps1`) |
| `IBVAP_MODELS_DIR` | Fallback models directory for `ibvap-overlay` |
| `IBVAP_MSVC_TARGET_DIR` | Override `CARGO_TARGET_DIR` used by `scripts/cargo-msvc.ps1` (default `target\msvc`) |
| `ORT_LIB_LOCATION` | Path to local `onnxruntime` prebuilt library directory (`ort.pyke.io` cache) |

---

## Windows Distribution & Installer

`scripts/package-win64.ps1` builds `--release --offline` binaries and assembles `dist\ibvap-win64\` + `dist\ibvap-rs-win64.zip` containing `ibvap-server.exe`, `ibvap-client.exe`, `ibvap-overlay.exe`, `ibvap-bench.exe`, `models/`, `config.yaml`, `data/`, `README.txt`, and required ONNX Runtime / CUDA 13 / cuDNN 9 / TensorRT 10 / `DirectML.dll` runtime libraries:

```powershell
.\scripts\package-win64.ps1              # Build + bundle dist\ibvap-win64 + zip
.\scripts\package-win64.ps1 -SkipBuild   # Re-package existing binaries
```

`packaging/ibvap.iss` (Inno Setup 6) compiles `dist\ibvap-setup-win64.exe` with optional tasks for a desktop shortcut, Windows Firewall rules for TCP `8090` & `8443`, and registering `IBVAPServer` (`ibvap-server.exe --service`) as a Windows Service.

---

## HTTP & WebSocket API Reference

| Category | Endpoints |
| :--- | :--- |
| **Pages & Live Media** | `GET /`, `GET /monitor`, `GET /cam/{cam_id}`, `GET /camera/{cam_id}`, `GET /stream`, `GET /stream/mjpeg`, `GET /stream/{cam_id}` |
| **Snapshots & Clips** | `GET /snap/{cam_id}/{name}`, `GET /anpr_snap/{cam_id}/{name}`, `GET /face_snap/{cam_id}/{name}`, `GET /face_gallery_thumb/{name}`, `GET /learn/thumb/{item_id}`, `GET /clips/{cam_id}/{file}` |
| **WebSockets** | `GET /ws/live` (`?cam_id=N`; binary `[4B BE cam_id \| JPEG]` + metadata JSON), `GET /ws/camera/{cam_id}` (phone uplink `hello`/`synced`/`tune`/`ack` + JPEG frames) |
| **Status & Health** | `GET /status`, `GET /devices`, `GET /meta/{cam_id}`, `GET /api/health`, `GET /api/mobile-info` |
| **Models & Config** | `GET /api/models`, `POST /api/switch-model`, `GET / POST /api/config`, `POST /api/layout`, `POST /api/shutdown` |
| **Streams & Discovery** | `GET / POST / PUT /api/streams`, `DELETE / POST / PUT /api/streams/{cam_id}`, `POST /api/reconnect/{cam_id}`, `POST /api/streams/probe`, `POST /api/streams/discover` |
| **Fences, Events & Evidence** | `GET / POST /api/fences`, `DELETE /api/fences/{fence_id}`, `GET /api/events`, `GET /api/events/export`, `GET /api/events/stream`, `POST /api/events/{event_id}/ack`, `GET /api/evidence/recent`, `GET /api/evidence/verify` |
| **Clips, Snapshots & Specialists** | `GET /api/clips`, `GET /api/clips/{cam_id}/{file}/info`, `GET /api/clips/{cam_id}/{file}/frame`, `GET /api/snapshots`, `GET /api/anpr/results`, `GET /api/face/results`, `GET /api/face/gallery`, `POST /api/face/enroll`, `DELETE /api/face/gallery/{id}`, `GET / POST /api/watchlists`, `DELETE /api/watchlists/{id}` |
| **Adaptive Learning** | `GET /api/learn/pool`, `POST /api/learn/review`, `POST /api/learn/calibration`, `POST /api/learn/retrain` |

---

## Licensing & Known Notes

- **Workspace License**: `MIT OR Apache-2.0` (`Cargo.toml`).
- **Face Model License Notice**: InsightFace `buffalo_l` face weights (`det_10g.onnx`, `w600k_r50.onnx`) carry a **non-commercial-research** license and must be replaced or licensed separately prior to any commercial deployment.
- **Inline Clip Scrubber**: In `ibvap-client`, the clip preview modal fetches the frame at the scrubber position from `GET /api/clips/{cam_id}/{file}/frame?t=..&q=85` (0.1 s buckets) and reads `GET /api/clips/{cam_id}/{file}/info` when the clip row lacks a duration; the backend decodes frames with pure-CPU OpenH264, and external playback stays available alongside it. A failed frame fetch falls back to the still when the clip row provides one.
