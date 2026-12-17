# Remaining Work & Parity Closure Plan (`IBVAP app` -> `IBVAP-rs`)

> **Target Workspace:** `F:\Projects\IBVAP-rs`  
> **Reference Source of Truth:** `F:\IBVAP app` (Flutter Windows client + FastAPI/Python backend)  
> **Non-Commercial Licence Warning:** InsightFace `buffalo_l` (`det_10g.onnx`, `w600k_r50.onnx`) is licensed for non-commercial research only.

## Goal Description
While **IBVAP-rs** (`F:\Projects\IBVAP-rs`) already builds cleanly across all 9 crates and implements the core AI pipeline (`yolo26n` batch detection + pose/weapon/ANPR/vehicle/face ONNX modules), geofencing/behaviour/risk/clip-recorder logic, live HTTP/WSS routes, and a multi-tab `egui` desktop client, a direct side-by-side audit against the reference **IBVAP app** (`F:\IBVAP app`) identified concrete remaining parity stubs, incomplete backend bindings, capture edge cases, and missing desktop UI workflows.

This plan closes every identified gap so `IBVAP-rs` achieves 100% functional parity with `IBVAP app` while retaining Rust's performance optimizations and new features (20s MP4 incident clips, watchlists, Syslog CEF/MQTT/Telegram sinks, trajectory trails).

---

## Architecture Comparison (Current Gaps)

```mermaid
flowchart LR
    subgraph "Remaining Backend & Pipeline Gaps"
        A["POST /api/switch-model<br/>(profile & weights_ref stubs)"] --> P["AsyncPipelineHandle"]
        B["POST /api/learn/calibration<br/>(stubbed, not queued)"] --> P
        C["GET /stream + /status<br/>(cam-0 only, static subsystem stubs)"] --> M["Mosaic & Live Telemetry"]
        D["POST /api/learn/retrain<br/>(missing args + log_tail stream)"] --> R["Python Subprocess"]
    end

    subgraph "Remaining Capture & Inference Gaps"
        E["webcam_file.rs<br/>(yt-dlp format + expiry refresh)"]
        F["screen.rs<br/>(custom X,Y,W,H crop region)"]
        G["hwdec.rs<br/>(HEVC MFT when installed)"]
    end

    subgraph "Remaining Desktop UI Gaps (ibvap-client)"
        H["Monitor Focus Mode + Per-Tile Actions"]
        I["Full Fence Fields (direction/inbound/targets/armed)"]
        J["Thumbnails + Box Editor (Learning, Faces, ANPR)"]
        K["Hot-Reload API/WS URL + Backend Console Log Viewer"]
    end
```

---

## Proposed Changes

### 1. Server API, Mosaic, Calibration & Hot-Swap Parity (`ibvap-server`, `ibvap-pipeline`)

#### `crates/ibvap-pipeline/src/async_runner.rs`
- Add `PipelineCmd::Calibrate { action: String, cam_id: Option<i64>, person_delta: Option<f64>, vehicle_delta: Option<f64> }` to drive `pipeline.calibrator.apply_action(...)` live without stopping inference.
- Track shared telemetry inside `PipelineMetrics` from `FullPipeline`:
  - Per-camera FPS/gated/inferred counts, last frame timestamp, `geofence` crossings & active dwelling, active `anpr` confirmed reads, `weapon` & `face` module enabled/loaded state, `harvester` kept/pending counts, and `calibrator` snapshots per camera.

#### `crates/ibvap-server/src/runtime.rs`
- Expose `calibrate(...)`, `subsystems_status()`, `prune_idle_phones(20.0)` (matching Python `WebSocketCapture.STALE_AFTER` / 20 s prune for unconfigured dynamic phones).
- Track `switching: bool` and `switch_error: Option<String>` in `RuntimeHub` / `Inner` around `PipelineCmd::SwapDetector` so `GET /status` and `/api/models` accurately reflect live model switching state until the new ORT session finishes loading (and clears `switching` cleanly on failure).
- Add `_lan_ip()` UDP socket route helper (`0.0.0.0` -> `8.8.8.8:80` `local_addr().ip()`, sending no packets) when `cctv.ingest.lan_ip` is missing or `127.0.0.1` so phone QR codes use the actual reachable LAN IPv4 automatically.

#### `crates/ibvap-server/src/api.rs`
- **`switch_model`:** Resolve `weights_ref` -> `registry.json` `weights` path AND `profile` -> `config.yaml` `model_profiles.<profile>.weights`, resolve relative paths inside `models_dir`, verify file existence (or report `400` if missing), and invoke `s.runtime.swap_detector(...)` for **all three modes** (`weights_ref`, `weights`, `profile`).
- **`models`:** Merge `registry` entries into `profiles` with `"ref": true`, `"delta"`, `"base_mAP"`, `"ft_mAP"`, matching `F:\IBVAP app\backend\app\server.py` lines 1087–1118; wire live `weapon_active` and `anpr_active`.
- **`status`:** Populate real `pipeline`, `buffered_bgr` (`{cam_id: true}` map), `anpr`, `vehicle_type`, `anpr_results`, `weapon`, `face`, `face_results`, `behaviour`, `snapshots`, `uplink`, `geofence.crossings` / `dwelling`, and `learning.calibration` objects from `RuntimeHub`.
- **`learn_calibration`:** Forward validated command to `s.runtime.calibrate(...)`.
- **`learn_retrain`:** Support full Python CLI parity (`training/retrain.py`, `train_anpr.py`, `train_thermal.py`, `train_weapon.py`), stream child stdout/stderr lines into `last_train["log_tail"]` (last 40 lines), parse `RETRAIN_RESULT`/`THERMAL_RESULT`/`WEAPON_RESULT`/`ANPR_RESULT` JSON payloads, and transition `last_train["state"]` (`running` -> `done` | `failed`).
- **`streams_probe`:** Return `width`, `height`, `fps`, `latency_ms` alongside `ok`/`codec`/`error`.

#### `crates/ibvap-server/src/media.rs`
- Upgrade `GET /stream` (`mjpeg_mosaic`) to composite a real multi-camera JPEG grid on the async request task matching `g.layout` (`mode: "grid" | "focus"`, `mains`) and `mosaic_value(...)` coordinates.

#### `crates/ibvap-server/src/svc.rs` [NEW] & `crates/ibvap-server/src/main.rs`
- Implement Windows Service Control Manager dispatch (`StartServiceCtrlDispatcherW`, `RegisterServiceCtrlHandlerW`, `SetServiceStatus`) when `--service` CLI flag is passed, cleanly shutting down `RuntimeHub` and HTTP listeners on `SERVICE_CONTROL_STOP`.

---

### 2. Capture & Media Completion (`ibvap-capture`)

#### `crates/ibvap-capture/src/webcam_file.rs`
- Match `F:\IBVAP app\backend\app\ibvap\youtube_capture.py`: select H.264 video-only/compatible format via `yt-dlp`: `bestvideo[vcodec^=avc][height<=720]/bestvideo[height<=720]/best[height<=720]/best` + `--dump-single-json` probe (`probe_ytdlp`), parse URL `?expire=` / `/expire/` epoch timestamps for refresh before expiry, and pace Media Foundation playback to stream FPS.

#### `crates/ibvap-capture/src/screen.rs`
- Parse optional `region:x,y,w,h` specification alongside `monitor:N` in `ScreenSource::new(cam_id, spec)` to grab arbitrary screen regions cleanly.

#### `crates/ibvap-capture/src/discover.rs`
- Enhance `probe_rtsp_url` to measure connect latency (`latency_ms`) and extract video dimensions (`width`, `height`) and frame rate (`fps`).

#### `crates/ibvap-capture/src/hwdec.rs`
- Add optional Windows Media Foundation H.265/HEVC decoder MFT lookup (`MFT_CATEGORY_VIDEO_DECODER` -> `MFVideoFormat_HEVC`) before returning the named HEVC error, decoding H.265 automatically when Microsoft HEVC Video Extension is present.

---

### 3. Native Desktop UI Parity & Workflow Polish (`ibvap-client`)

#### `crates/ibvap-client/src/main.rs` & `client.rs`
- Hot-recreate `ApiClient`, restart `LiveWsClient`, and restart background poller whenever `server_url` or `api_token` is changed and saved in **Learning & Settings** (zero restart required).
- Add top-bar **Alert Notification Drawer / Unacked Counter Badge** and **Backend Console Log Modal** showing live `ServerManager.logs`.

#### `crates/ibvap-client/src/panels.rs`
- **Monitor & Fence Editor:** Grid / Focus (`mains` pin/unpin up to 4 cameras) toggle calling `POST /api/layout`, per-camera quick actions (`Reconnect`, `Focus`, `Remove`), and full `FenceDraft` fields (`direction`, `inbound`, `targets`, `loiter_after_s`, `follow_window_s`, `armed_from`/`armed_to`).
- **ANPR, Faces & Watchlists:** Load & cache JPEG thumbnails via `egui::TextureHandle` for `/anpr_snap/{file}`, `/face_snap/{file}`, and `/face_gallery_thumb/{file}`.
- **Learning & Retrain:** Render thumbnails from `/learn/thumb/{id}.jpg` alongside an interactive **bounding-box review canvas** (`boxes: [{cls, xywhn}]`), live `last_train` log tail viewer, and training flag controls (`dry_run`, `epochs`, `batch`, `anpr --ocr`).
- **Streams & Models:** Allow editing existing stream settings, and display model profiles alongside fine-tuned registry entries with `+Δ mAP` badges and `switching` progress indicator.
- **Clips & Snapshots:** Add event-linked filters (`cam_id`, reason), SHA-256 chain status indicator on snapshots/clips, and quick-open + folder reveal.

---

## Verification Plan

### Automated Tests
```powershell
.\scripts\cargo-msvc.ps1 test --release --workspace --offline --features "ibvap-bench/cuda,ibvap-bench/tensorrt"
.\scripts\cargo-msvc.ps1 clippy --release --workspace --all-targets --offline --features "ibvap-bench/cuda,ibvap-bench/tensorrt" '--' -D warnings
```
Add new unit/integration tests for:
- `ibvap-server`: `switch_model` (`profile` & `weights_ref`), `learn_calibration`, `learn_retrain` dry-run/`log_tail`, multi-cam `/stream` mosaic frame check.
- `ibvap-capture`: `ScreenSource` `region:x,y,w,h` crop, `youtube` expiry parser.
- `ibvap-client`: hot-reload URL & full `FenceDraft` roundtrip.

### Manual Verification
1. Launch `ibvap-server.exe` + `ibvap-client.exe` from rebuilt `dist\ibvap-win64\`.
2. Switch model (`nano` -> `medium` / registry ref) and verify `/status` `switching` transitions cleanly.
3. Connect 2+ sources (`screen` + phone `/cam/1`), verify `/stream` renders multi-tile mosaic grid matching `layout` (`grid` and `focus`).
4. Sketch a tripwire fence with `direction`, `inbound`, and `armed_from`/`armed_to`, verifying persistence across restart.
5. Verify `--service` registration via `sc.exe`.
