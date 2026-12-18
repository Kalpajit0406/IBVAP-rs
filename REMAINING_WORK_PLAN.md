# Master Parity & Remaining Work Plan: `IBVAP app` -> `IBVAP-rs`

> **Target Repo:** `F:\Projects\IBVAP-rs` (`HEAD` `9a58ac6`)  
> **Reference Source of Truth:** `F:\IBVAP app` (FastAPI Python backend + Flutter Windows command center)  
> **Non-Commercial Licence Warning:** InsightFace `buffalo_l` (`det_10g.onnx`, `w600k_r50.onnx`) is for non-commercial research only.

---

## Goal Description

At commit `9a58ac6`, **IBVAP-rs** passes **71/71 release tests** and `clippy -- -D warnings` across all 9 crates, and already implements the core ONNX inference stack (`yolo26n` + Pose, Weapon, ANPR, Vehicle Type, Face), stateful geofencing/behaviour/risk/calibration/harvester logic, 20s MP4 incident clips, watchlists, alert sinks, RTSP/PhoneWS/Screen(+region)/MediaFoundation/`yt-dlp`/ONVIF capture, Windows SCM `--service`, live `/ws/live` + `:8443` TLS intake, and a 9-tab `egui` desktop client (`2987` lines in `panels.rs`, `1086` lines in `main.rs`, `theme.rs`).

This plan documents **every remaining functional, behavioral, visual, and UX gap** between `F:\IBVAP app` and `F:\Projects\IBVAP-rs` across **Backend Runtime/API**, **Capture & Inference**, **Full Flutter-to-`egui` UI Parity**, and **Packaging**, so any agent can execute it end-to-end without rediscovery.

---

## User Review Required

1. **Click-Through Desktop Overlay (`screen_watch.py` parity):** `F:\IBVAP app\backend\app\scripts\screen_watch.py` paints a transparent always-on-top click-through HWND overlay directly over the monitor/region. Decide whether to add a lightweight Win32/egui overlay mode (`ibvap-overlay` or `ibvap-client --overlay`) or skip it.
2. **Live Face Enrollment (`gallery.json`) UI & Endpoint:** `F:\IBVAP app` uses CLI script `training/enroll_faces.py`. Adding `POST /api/face/enroll` + in-app enrollment dialog in `ibvap-client` improves UX beyond Flutter — confirm whether to include it.
3. **In-App Video Scrubber vs External Player:** Decide whether `Clips & Snaps` should decode H.264 frames inline inside `egui` alongside the existing "Play" external launcher.

---

## Architecture Gap Overview

```mermaid
flowchart TB
    subgraph "1. ibvap-client UI Gaps vs Flutter F:\IBVAP app\lib"
        U1["Header & Chrome<br/>(_ThreatReadout + Latency + ServerDialog + BackendBtn + DTG Z-clock)"]
        U2["Shortcuts & Confirmations<br/>(F5, Ctrl+K, Ctrl+Shift+K, ConfirmDialog, Copy Logs)"]
        U3["Monitor Screen<br/>(Live Red Active-Breach Fill + Crossing Arrows + Undo/Cancel + Inline ModelSwitcher)"]
        U4["Snapshots & Alert Viewer<br/>(Annotated <-> Raw Toggle + 1x-6x Pan/Zoom + Inline ACK)"]
        U5["Cameras & Phone Pairing<br/>(11 URL Presets, cam_id/tcp/sensitivity/fps fields, Dedicated ConnectMobileDialog)"]
        U6["Remote Access (Cloudflared)<br/>(Named Tunnel Token+Hostname, Phone-Only vs Full-Console, Log Viewer, URL Verify)"]
        U7["Models, Evidence & Faces<br/>(Weapon/ANPR/Posture Sub-Cards, Chain Recent Viewer, Batch ACK, Paired Face+Person Crops)"]
    end

    subgraph "2. Backend & Inference Gaps vs F:\IBVAP app\backend\app"
        B1["Pipeline GPU->CPU Watchdog Auto-Failover"]
        B2["SnapshotWriter Annotated + Raw Pair Generation"]
        B3["Live Face Enrollment API + Gallery Reload"]
        B4["Thermal Frame Preprocessing / Contrast Mode"]
        B5["Server --mode / --monitor / --region CLI Parity"]
        B6["Config Read/Write API (/api/config)"]
    end

    subgraph "3. Capture & Packaging Gaps"
        C1["Full HEVC/H.265 MFT ProcessInput/ProcessOutput Loop (hwdec.rs)"]
        C2["Click-Through Screen Overlay Mode (screen_watch.py parity)"]
        C3["In-App MP4 Frame Scrubber & Updated dist/ibvap-win64 Bundle"]
    end
```

---

## Proposed Changes

### Component 1: `ibvap-client` UI & Desktop Parity (`crates/ibvap-client/src/`)

Reference: `F:\IBVAP app\lib\{theme.dart, screens\*, widgets\*, services\*}` vs `F:\Projects\IBVAP-rs\crates\ibvap-client\src\{main.rs, panels.rs, live_ws.rs, managers.rs, client.rs, theme.rs}`.

#### 1.1 Command Header, Global Shortcuts & Confirmations
##### [MODIFY] `crates/ibvap-client/src/main.rs` & `crates/ibvap-client/src/theme.rs`
- **Threat Picture Readout (`command_chrome.dart` lines 60–120):** Compute aggregate threat tier (`NOMINAL` / `ELEVATED` / `CRITICAL`), max risk score, and active threats/breaches count across all live camera feeds + status metadata; display directly in `show_header` beside the brand mark.
- **Connection Latency + Server Connection Modal (`server_dialog.dart`):** Measure REST `/status` round-trip latency in `PolledData::latency_ms` (`22 ms`) and render it inside the `LIVE` status badge; make the Server URL badge clickable to open a **`ServerDialog`** modal (switch server URL, reset to `http://127.0.0.1:8090`, warn that switching clears active alert state).
- **DTG Military Clock + Header Backend Button (`command_chrome.dart` lines 13–57, 104):** Display both local `HH:MM:SS` and Zulu DTG (`DDHHMMZ MMM YY`), plus a direct header `Start` / `Restart` / `Stop` backend control pill (`BackendControlButton`).
- **Missing Keyboard Shortcuts (`home_screen.dart` lines 85–112):**
  - `F5`: trigger immediate `force_refresh`
  - `Ctrl+K`: acknowledge latest unacknowledged alert
  - `Ctrl+Shift+K`: acknowledge **all** unacknowledged alerts
- **Reusable Confirmation Dialog (`confirm_dialog.dart`) & Copy Logs (`backend_console_dialog.dart`):**
  - Wire confirmation modals before destructive actions (`Stop`/`Shutdown` server, `Delete` stream, `Exposing Full Console` over Cloudflare Tunnel, `Start Training`).
  - Add **Copy All Logs** (via `arboard`, already in `Cargo.lock`) + filter (`Errors only`) in `show_console_modal`.

```rust
// Keyboard shortcuts to add alongside Ctrl+1..9 in IbvapApp::update
if i.key_pressed(egui::Key::F5) { force_refresh = true; }
if (i.modifiers.ctrl || i.modifiers.command) && i.key_pressed(egui::Key::K) {
    if i.modifiers.shift { ack_all = true; } else { ack_latest = true; }
}
```

#### 1.2 Monitor Mosaic, Live Fence Breaching State & Inline Model Switcher
##### [MODIFY] `crates/ibvap-client/src/live_ws.rs` & `crates/ibvap-client/src/panels.rs`
- **Live Active-Breach Fence Highlighting (`fence_overlay.dart` lines 93–145):**
  - Pass `/status.geofence.active` (`{cam_id: {fence_id: bool}}`) into `draw_overlays(...)`.
  - When `active` is true, render polygon borders in `theme::RED` with **translucent red fill (`Color32::from_rgba_unmultiplied(255, 64, 64, 56)`)**; otherwise render enabled fences in `theme::GREEN` (`fence_overlay.dart` parity).
  - For `line` tripwires, draw midpoint **directional normal arrows & `a2b`/`b2a`/`inbound` chevron labels** matching `fence_overlay.dart`.
- **Interactive Fence Editor Controls (`fence_editor.dart`, `fences_section.dart`):**
  - Add **Undo Last Point**, **Cancel Draft**, **Select Existing Fence** (inspect/edit/toggle `enabled` flag via `POST /api/fences`), and **Snap/Preview Closing Segment**.
- **Monitor Inline Model Switcher Bar (`monitor_screen.dart` + `model_switcher.dart`):**
  - Render compact top model switcher chips (`nano`, `medium`, `thermal`, fine-tuned refs with `+Δ mAP`) above the mosaic stage (matching both Flutter `MonitorScreen` and `monitor.html`).

#### 1.3 Snapshots & Alert Viewer (Annotated <-> Raw Toggle + Pan/Zoom)
##### [MODIFY] `crates/ibvap-client/src/panels.rs`
- Upgrade `show_preview_modal` (and `AlertViewer` in `main.rs`) to match `F:\IBVAP app\lib\widgets\alert_viewer.dart` & `snapshots_panel.dart`:
  - **Pan & Zoom (`1.0x`–`6.0x`):** Mouse wheel zoom + drag pan inside modal + `Reset 1:1` button.
  - **Annotated ⇄ Raw Toggle:** Switch between `snap/<cam>/<stem>.jpg` and `snap/<cam>/<stem>_raw.jpg` when `raw_file` is present on the snapshot record.
  - **Inline ACK + Next/Prev Navigation:** Acknowledge unacked alert directly inside the preview modal and step through filtered snapshots/alerts with Left/Right arrow buttons.
  - **20s MP4 Clip Scrubber:** Decode keyframes/frames on demand via `openh264` or external player launch with timeline position display & metadata badge (`duration_s`, `pre_s`/`post_s`, `sha256`).

#### 1.4 Cameras (`AddCameraDialog`), Presets & Mobile Pairing (`ConnectMobileDialog`)
##### [MODIFY] `crates/ibvap-client/src/panels.rs`
- **Rich Stream Add/Edit Form (`add_camera_dialog.dart` lines 38–120):**
  - Add **Preset Templates Dropdown** (11 presets: Custom RTSP, Hikvision ch102, Dahua/CP Plus, Axis 640x360, Uniview, Android IP Webcam, YouTube URL, USB Webcam 0/1, Screen Capture, Mobile Phone Slot).
  - Add explicit controls for numeric **`id` (`cam_id`)**, **`transport`** (`tcp` / `udp`), **`zone_sensitivity`** (`0.1`–`1.0` slider), **`decode_fps`** (`1`–`30` slider), **`enabled`** toggle, and **`region:x,y,w,h` helper** when Screen Capture is chosen.
  - Display YouTube detection helper note & full probe result (`WxH`, `FPS`, `latency_ms`, `note`).
- **Live Camera Card Telemetry (`streams_panel.dart`):**
  - Merge `/status.devices` into each stream card in `show_cameras` (`CONNECTED`/`OFFLINE` badge, delivered FPS, latency, infer/gated %).
- **Dedicated `ConnectMobileDialog` (`connect_mobile_dialog.dart`):**
  - Modal dialog showing server HTTPS readiness (`have_cert`), `lan_phone_intake` warning banner if disabled, LAN vs Cloudflare Public URL tabs, Copy URL button (`arboard`), live phone socket status, and 200px QR matrix.

#### 1.5 Cloudflare Remote Access Panel Parity
##### [MODIFY] `crates/ibvap-client/src/managers.rs` & `crates/ibvap-client/src/panels.rs`
- Port full `F:\IBVAP app\lib\widgets\remote_access_panel.dart` & `services\tunnel_manager.dart`:
  - **Tunnel Type:** `Quick (free, random trycloudflare.com)` OR **`Named (Cloudflare Zero Trust)`** with `Public Hostname` + obscured `Tunnel Token` inputs (`cloudflared tunnel run --token <tok>`).
  - **Expose Target Selector:** `Phone cameras only (https://localhost:8443)` vs `Full console (http://localhost:8090)` (with confirmation warning if `require_token` is false).
  - **Auto-detect `cloudflared` path** + custom path override + **public URL reachability verification** (`verifying` -> `running`) + **collapsible live tunnel log viewer** + copy button.

#### 1.6 Models, Evidence, ANPR, Faces & Settings Parity
##### [MODIFY] `crates/ibvap-client/src/panels.rs`
- **Models Tab (`models_panel.dart` lines 165–680):**
  - Add **Specialized Sub-Model Cards** (`Weapon` active/registry list & per-class metrics, `ANPR` detector+OCR card, `Posture` keypoints/rules card).
  - Add **Offline Retrain Controls** with full options (`mode`: `detector|posture|anpr|thermal|weapon`, `dry_run`, `epochs`, `batch`, `freeze`, `anpr` `--detector`/`--ocr`) + confirmation modal directly in `Models` tab as well as `Settings`.
- **Evidence Tab (`evidence_panel.dart`):**
  - Expandable JSON `details` inspection per event row.
  - **`Ack All Filtered`** button.
  - **`Recent Hash Chain Records`** panel calling `GET /api/evidence/recent` and rendering `timestamp`, `prev_hash`, `hash`, and nested `event` payload, alongside genesis/tip summary from `/api/evidence/verify`.
- **Faces Tab (`faces_panel.dart`):**
  - Show **paired Face Crop + Person Context Crop** side-by-side in detail preview, plus `votes/of` majority vote count and `similarity` progress bar.
  - Add **Enroll New Face Identity** form (select image file -> `POST /api/face/enroll`) + hot-reload gallery.
- **Settings Tab (`settings_panel.dart`):**
  - Add **Local Server Paths & Restart** (`Restart` button, `--config` / `--models-dir` / `--data-dir` path fields, `--port` / `--https-port` inputs).
  - Add **Pipeline Configuration Editor** (`GET/POST /api/config`) so operators can tune `risk`, `geofence`, `pose`, `weapon`, `anpr`, and `sinks` without manually editing `config.yaml`.

---

### Component 2: Backend, Inference & Logic Parity (`ibvap-server`, `ibvap-pipeline`, `ibvap-inference`)

#### 2.1 Dual Annotated + Raw Snapshots
##### [MODIFY] `crates/ibvap-pipeline/src/engine.rs`
- Currently `self.snapshots.capture_bytes(..., Some(&jpeg), None, now_s)` passes `raw_jpg: None`.
- Encode a clean raw frame (`raw_jpg`) alongside an annotated frame (bounding boxes + breach label burned in via fast RGB box/rect rasterizer) so `SnapshotWriter` writes both `<stem>.jpg` and `<stem>_raw.jpg`, unlocking the **Annotated ⇄ Raw** toggle in `ibvap-client` and `monitor.html`.

#### 2.2 GPU -> CPU Watchdog Auto-Failover
##### [MODIFY] `crates/ibvap-pipeline/src/engine.rs` & `crates/ibvap-pipeline/src/async_runner.rs`
- Catch repeated ORT inference failures (`consecutive_infer_errors >= 3`) when running on CUDA/TensorRT inside `FullPipeline` / `StreamMuxer::process_tick()` instead of panicking/stalling, reload primary + secondary models onto `Provider::Cpu`, and surface `degraded: true` + `last_error` in `/api/health`.

#### 2.3 Live Face Enrollment & Safe Config API
##### [MODIFY] `crates/ibvap-server/src/api.rs`, `media.rs`, `main.rs`
- **`POST /api/face/enroll` & `DELETE /api/face/gallery/{id}`:** Accept image bytes/base64 + `id` + `name`, extract aligned ArcFace embedding via `FaceEngine`, update `models/face/gallery.json` atomically, save thumbnail `models/face/thumbs/{id}.jpg`, and dispatch `PipelineCmd::ReloadGallery`.
- **`GET /api/config` & `POST /api/config`:** Return sanitized YAML sections (`risk`, `geofence`, `pose`, `weapon`, `anpr`, `sinks`, `clips`, `model`) and persist validated updates to `config.yaml` with `.bak` backup.
- **`--mode`, `--monitor`, `--region` CLI Flags (`main.rs`):** Match `server.py` lines 2687–2728 (`--mode menu|screen|phone|cctv|all`, `--monitor <N>`, `--region X,Y,W,H`).

#### 2.4 Thermal Contrast Preprocessing
##### [MODIFY] `crates/ibvap-inference/src/lib.rs` & `crates/ibvap-pipeline/src/engine.rs`
- When switching to `profile == "thermal"` (or weights filename contains `"thermal"`), apply optional thermal frame normalization / contrast stretch and map detector metadata accordingly.

---

### Component 3: Capture, HEVC & Desktop Overlay (`ibvap-capture` + Optional Overlay)

#### 3.1 Windows Media Foundation H.265/HEVC Decode Loop
##### [MODIFY] `crates/ibvap-capture/src/hwdec.rs`
- Replace the named HEVC error with full `IMFTransform` setup (`MFTEnumEx` for `MFT_CATEGORY_VIDEO_DECODER` + `MFVideoFormat_HEVC`, set NV12/RGB32 output type, `ProcessInput`/`ProcessOutput`, NV12->RGB24 conversion), retaining the clear error only if no HEVC MFT is installed on the host.

#### 3.2 In-App MP4 H.264 Frame Decoder for Clip Scrubbing
##### [NEW] Clip Reader Helper in `crates/ibvap-logic/src/clips.rs` or `ibvap-client`
- Parse `moov`/`stss`/`stsz`/`mdat` from saved `.mp4` incident clips and decode frames with `openh264` so `ibvap-client` can display inline scrubbable video frames without shelling out.

#### 3.3 Click-Through Screen Overlay (`screen_watch.py` Parity — Optional)
##### [NEW] `crates/ibvap-client/src/overlay.rs` or `--overlay` mode
- Borderless, always-on-top, click-through `eframe::NativeOptions` transparent window (`with_transparent(true)`, `with_decorations(false)`, `with_always_on_top()`, `WS_EX_TRANSPARENT`) rendering live detections/skeletons/weapons directly over the target monitor/region.

---

### Component 4: Packaging & Installer (`dist/`, `packaging/`, Docs)
- Rebuild release binaries (`ibvap-server.exe`, `ibvap-client.exe`, `ibvap-bench.exe`) at final `HEAD`, refresh `dist/ibvap-win64/` and `dist/ibvap-rs-win64.zip` via `.\scripts\package-win64.ps1`.
- Compile Windows installer `dist/ibvap-setup-win64.exe` from `packaging/ibvap.iss` (once InnoSetup 6 `iscc.exe` is available) and verify clean install/uninstall + `--service` lifecycle.

---

## Verification Plan

### Automated Tests
```powershell
.\scripts\cargo-msvc.ps1 test --release --workspace --offline --features "ibvap-bench/cuda,ibvap-bench/tensorrt"
.\scripts\cargo-msvc.ps1 clippy --release --workspace --all-targets --offline --features "ibvap-bench/cuda,ibvap-bench/tensorrt" '--' -D warnings
```
New tests to add with implementation:
- `ibvap-client`: Shortcut dispatch (`F5`, `Ctrl+K`, `Ctrl+Shift+K`), active-breach fence rendering state, `TunnelConfig` named+token argument construction, preset URL template population.
- `ibvap-pipeline`: Annotated + raw snapshot dual output, simulated GPU->CPU watchdog failover.
- `ibvap-server`: `/api/face/enroll` roundtrip + gallery reload, `/api/config` GET/POST validation.
- `ibvap-capture`: HEVC MFT detection & graceful fallback test.

### Manual Verification
1. Launch `ibvap-server.exe` + `ibvap-client.exe` side by side with `F:\IBVAP app`:
   - Verify top header (`ThreatReadout`, latency, DTG Zulu clock, `ServerDialog`, `BackendControlButton`), Monitor (`active` red fence fill + crossing arrows + inline `ModelSwitcher`), `AlertViewer` (`1x–6x` zoom + Annotated⇄Raw + ACK), Cameras (`11` presets + live device telemetry), `ConnectMobileDialog`, `RemoteAccessPanel` (`Quick` + `Named` tunnel), Models (sub-model cards + retrain flags), Evidence (expandable details + hash chain viewer), Faces (paired crops + enrollment), and Console Log Viewer.
2. Verify packaged cold start (`dist\ibvap-win64\ibvap-server.exe` -> `/status`, `/api/health`, `/monitor`, `/stream`, `/clips/...`).
