# IBVAP-rs Full-Scale Implementation Plan

> **Target Workspace:** `F:\Projects\IBVAP-rs` (baseline head `5f5c77d`)  
> **Reference Source of Truth:** `F:\IBVAP app` (Flutter Windows client + FastAPI/Python backend)  
> **Non-Commercial Licence Warning:** InsightFace `buffalo_l` (`det_10g.onnx`, `w600k_r50.onnx`) is licensed for non-commercial research only. Carry this warning in docs/UI and replace before commercial sale.

This document is the shared master plan for agents implementing what remains of the **IBVAP-rs** rewrite alongside agreed performance optimisations and operational surveillance features.

---

## 1. Design Decisions Locked In

1. **Execution Strategy:** Full-scale implementation covering remaining rewrite parity, core performance optimisations, and new surveillance features.
2. **Detection Cadence:** Streams ingest/display/record at `stream_fps` (default 24 fps). `AdaptiveSkip` runs primary detection on **every 3rd frame (`8 detect fps` per stream)** paired with `MotionGate` and `Tracker` velocity carry-forward on intermediate frames.
3. **Secondary AI Models (all 5 ported to `ibvap-inference` via `ort`):**
   - **ANPR:** YOLO plate detector ONNX + `plate_ocr/cct_s_v2_global.onnx` + `cct_s_v2_global_plate_config.yaml` (no EasyOCR).
   - **Face:** `det_10g.onnx` + `w600k_r50.onnx` + `gallery.json` cosine match (`buffalo_l` non-commercial notice retained).
   - **Weapon:** `weapon_detector.onnx` + `weapon_registry.json` + temporal persistence.
   - **Pose / Posture:** `yolo26n-pose.onnx` / `yolo26m-pose.onnx` keypoint decode + posture classifier.
   - **Vehicle Type:** `vehicle_type_classifier.onnx` crop classification.
4. **Capture & Decode (`ibvap-capture`):**
   - Keep `retina` pure-Rust RTSP + add Windows Media Foundation (`D3D11VA`/`NVDEC`) hardware H.264/H.265 decode with `openh264` CPU H.264 fallback.
   - Port Phone WS intake (`:8443` TLS `/ws/camera/{cam_id}`), DXGI Desktop Duplication screen capture, webcam/local file playback, ONVIF WS-Discovery + stream probe, and optional `yt-dlp` subprocess for YouTube URLs if `yt-dlp` is on `PATH`.
5. **Optimisations:**
   - Pre-allocated tensor buffer pool + ORT `IoBinding` (eliminate per-batch ~39 MB allocs & synchronous copies).
   - SIMD / GPU preprocessing matching OpenCV `INTER_LINEAR` within parity bands (`IoU >= 0.9`, `conf |Δ| <= 0.02`).
   - Async double-buffered muxer (CPU capture/preprocess overlapped with GPU batch inference).
   - `turbojpeg` (`libjpeg-turbo`) for 5–10× faster MJPEG/snapshot encoding & Phone WS JPEG decoding.
   - Vector client-side overlays: clean frame stream + `/ws/live` metadata so `egui` draws crisp 60 Hz overlays without server-side frame annotation overhead.
6. **Server, Web UI & Client (`ibvap-server`, `ibvap-client`):**
   - Preserve all 44 HTTP routes + `config.yaml` + `data/` compatibility for Flutter & web clients.
   - Add `/ws/live` (binary frames + live tracks/boxes/alerts/health JSON) and `/api/clips` + `/clips/{cam_id}/{file}` (HTTP Range MP4).
   - Embed `static/monitor.html` and `static/camera.html` into `ibvap-server.exe` via `include_str!` (with `--static-dir` override) and enhance for incident clips & health telemetry.
   - `ibvap-client` (`egui`) supervises `ibvap-server.exe` as a child process (or attaches remotely) and integrates `cloudflared` tunnel + QR pairing.
7. **New Surveillance Features:**
   - **10s pre- and 10s post-incident video capture** (20s MP4/H.264 ring-buffer clips triggered on critical alerts, hashed in `EvidenceChain`).
   - **Plate & Face Watchlists** (BOLO / Whitelist / VIP alerts).
   - **Rich Alert Sinks:** Windows desktop toast + audio alarm, Telegram Bot API, MQTT, HTTP webhook forwarding, cooldown/dedup rules.
   - **Trajectory Trails & Timeline Clip Playback** in `ibvap-client`.
   - **GPU/Camera Health Watchdog + Windows Service Mode** (`--service`).
8. **Packaging & Migration:**
   - Portable Windows x64 bundle (`ibvap-server.exe`, `ibvap-client.exe`, `models/`, `config.yaml`, CUDA-13 + TRT DLLs) + InnoSetup/NSIS installer script, with non-destructive compatibility for existing `F:\IBVAP app\backend\app\data\`.

---

## 2. Crate-by-Crate Architecture & File Targets

### `crates/ibvap-core`
- `src/lib.rs` (expand / split into submodules `config.rs`, `types.rs`, `watchlist.rs`):
  - Full `Detection`, `Track`, `Keypoint`, `PostureState`, `PlateRead`, `FaceMatch`, `WeaponHit`, `VehicleClass`, `IncidentClip`, `HealthMetrics`.
  - Unknown-key preserving `Fence` / `FenceFile` (`#[serde(flatten)]` catch-all).
  - Full `Config` accessors for all `config.yaml` sections + new `clips`, `watchlists`, `sinks`, `watchdog` sections with safe defaults.

### `crates/ibvap-inference`
- `src/lib.rs` — Tensor buffer pool, ORT `IoBinding`, provider fallback (`TRT -> CUDA -> CPU`), SIMD/fast `resize_bilinear_cv2`.
- `src/anpr.rs` — YOLO plate detector + `cct_s_v2_global.onnx` CTC OCR + config parser (`cct_s_v2_global_plate_config.yaml`).
- `src/face.rs` — `det_10g.onnx` SCRFD landmarks + 5-point similarity affine warp + `w600k_r50.onnx` ArcFace embedding + `gallery.json` cosine matcher.
- `src/weapon.rs` — `weapon_detector.onnx` + `weapon_registry.json` + temporal confirmation window.
- `src/pose.rs` — YOLO-Pose (`17 × 3` keypoints) decode + geometric posture classifier (`standing`, `crouching`, `climbing`, `hands_up`, `fallen`).
- `src/vehicle.rs` — `vehicle_type_classifier.onnx` softmax crop classifier.

### `crates/ibvap-tracking`
- `src/lib.rs` — Enhanced ByteTrack with per-track smoothed velocity, trajectory history ring (`VecDeque<[f32; 2]>`), dwell timestamps, and cross-frame carry-forward.

### `crates/ibvap-logic`
- `src/lib.rs` — Geofence zone + tripwire crossing with directional (`inbound`/`outbound`) sign check and `armed_from`/`armed_to` schedule windows.
- `src/behaviour.rs` — Loitering/dwell detection, tailgating (`follow_window_s`), speed spikes, posture risk escalation.
- `src/risk.rs` — Multi-signal `risk_engine.py` port (person/vehicle base + geofence + weapon + posture + BOLO watchlist).
- `src/calibration.rs` — `calibration.py` threshold auto-calibration.
- `src/snapshots.rs` — Cooldown-gated snapshot saving + optional JPEG annotation + disk retention pruning.
- `src/clips.rs` — **20s Incident Ring-Buffer & MP4 Muxer:** per-camera compressed H.264/Annex-B packet ring buffer (`>= 10 s` starting at nearest IDR keyframe prior to trigger) + 10s post-event capture -> MP4 file via pure-Rust `mp4` muxer + SHA-256 digest into `EvidenceChain`.
- `src/watchlist.rs` — Plate BOLO/Whitelist + Face BOLO/VIP store (`data/watchlists.json`).
- `src/sinks.rs` — Webhook/HTTP alert forwarder, Telegram Bot sender, MQTT publisher, Windows toast/sound trigger, per-camera/rule cooldowns.
- `src/learn.rs` — Harvester candidate pool (`data/learning/`) + review state + Python `retrain.py` subprocess launcher.
- `src/event_store.rs` — Existing SQLite store extended with `clips`, `watchlists`, `anpr_events`, `face_events` tables/queries.

### `crates/ibvap-capture`
- `src/lib.rs` — `Frame` (with optional raw compressed NAL packet for zero-reencode ring buffer), `turbojpeg` helpers (`encode_jpeg_fast`, `decode_jpeg_fast`).
- `src/rtsp.rs` — `retina` RTSP + decoder abstraction (`WmfDecoder` via Windows Media Foundation `D3D11VA`/`NVDEC` for H.264/H.265, `OpenH264Decoder` fallback), credential redaction, exponential backoff reconnect.
- `src/ws_phone.rs` — Phone WS frame intake & `uplink_tuner` adaptive quality/FPS feedback.
- `src/screen.rs` — Windows DXGI/GDI screen capture (`server --mode screen`).
- `src/webcam_file.rs` — Local video file loop + webcam capture + optional `yt-dlp` YouTube stream resolver.
- `src/discover.rs` — ONVIF WS-Discovery multicast probe + RTSP stream probe (`30s` timeout).

### `crates/ibvap-pipeline`
- `src/lib.rs` — Async double-buffered `StreamMuxer`: `8 detect fps` (`detect_every = 3`), `MotionGate`, batched primary inference, selective crop dispatch to secondary models (ANPR on vehicles, Face/Pose/Weapon on persons), full `ibvap-logic` evaluation, packet ring-buffer feed, and live telemetry snapshot broadcast.

### `crates/ibvap-server`
- `src/main.rs` — CLI (`--config`, `--data-dir`, `--models-dir`, `--port`, `--https-port`, `--static-dir`, `--mode`, `--service`), startup preflight, Windows Service host, HTTP `:8090` + HTTPS `:8443` (`rustls` + `rcgen` fallback cert) + watchdog task.
- `src/api.rs` — Live wired versions of all 44 routes + `/api/clips`, `/api/watchlists`, `/api/health`, `/api/events/stream` SSE.
- `src/media.rs` — Live MJPEG (`/stream`, `/stream/{cam_id}`), Range-enabled `/clips/{cam_id}/{file}`, embedded `monitor.html` / `camera.html` (`include_str!`), `/ws/camera/{cam_id}`, `/ws/live`.
- `assets/monitor.html`, `assets/camera.html` — Embedded enhanced web UIs.

### `crates/ibvap-client`
- `src/main.rs` + `src/app.rs`, `src/client.rs`, `src/live_ws.rs`, `src/managers.rs`, `src/panels/*.rs`, `src/widgets/*.rs`:
  - Full `egui` command console matching `F:\IBVAP app\lib\` screens + new Incident Clip Timeline player, Trajectory Trails, Watchlist editor, Health/GPU dashboard, Interactive Polygon/Tripwire Fence Editor, `ibvap-server.exe` child-process supervisor, `cloudflared` tunnel manager, QR pairing (`qrcode` crate), and Windows audio/toast cues.

### `scripts/` & `packaging/`
- `scripts/export_models.py` — Offline Ultralytics ONNX export for plate detector, weapon detector, pose, vehicle classifier, thermal, and fixed-batch primary detectors.
- `scripts/package-win64.ps1` — Builds release binaries, stages CUDA-13 + TRT DLLs + `models/` + `config.yaml`, generates portable ZIP & InnoSetup `.iss` script.
