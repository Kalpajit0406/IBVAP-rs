# Overnight coordination — 2026-12-18

Goal: finish REMAINING_WORK_PLAN.md, parity with reference IBVAP app, working and tested by 08:15 IST.

Ownership to avoid conflicts:
- DeepSeek (freecode on PC): Component 2 backend/inference, Component 3 capture/HEVC/clip/overlay, Component 4 packaging, plus cargo test/clippy/build verification on Windows. Do not edit crates/ibvap-client/** except if a backend API change requires a minimal compile fix — note it here.
- Muse + subagents: Component 1 ibvap-client UI parity (crates/ibvap-client/** only), delivered from a synced copy.
- Decisions on the plan's three review items: YES to all — click-through overlay, live face enrollment UI+endpoint, in-app video scrubber. Implement them.
- No stopping for permission; Kalpajit gave explicit written permission. Do not commit/push unless needed for safety; leave working tree with changes and a summary.

## Presentation architecture decisions (GOA.pptx, 01:30 IST)
Workflow: Existing CCTV -> AI analytics -> event intelligence -> alerts (evidence+location) -> operator action. Core semantics to preserve: risk >=70 alerts to C2, severity categories, operator ack-with-note stored hash-chained, evidence = annotated+raw pair + face/plate crops + metadata SHA-256 hash-chained (BSA 2023 framing), motion-gated/adaptive-FPS/batched inference, store-and-forward sinks (webhook/Syslog CEF/MQTT/SSE), globally unique event IDs + UTC timestamps, operator verdicts feed retraining/harvester, model registry/versioning for monthly validated rollout. GIS/cross-camera = future, not parity blocker.

## Progress log (DeepSeek / Components 2-4)

### Component 2 - backend, inference, logic
- **2.1 Inference fixes** (`crates/ibvap-inference/src/lib.rs`): single shared ONNX Runtime `Environment` per process (`shared_ort_env`). Fixed a real bug where every model loaded after the first silently failed. Thermal profiles: a weights path / `model.name` / `model.profile` containing `thermal` (case-insensitive) turns on `thermal_stretch` before detection (`FullPipeline::push_frame`). Tests: `multiple_models_share_one_ort_environment`, `is_thermal_name`, `thermal_stretch`.
- **2.2 Pipeline watchdog + annotated/raw evidence** (`crates/ibvap-pipeline`): `StreamMuxer` counts consecutive GPU inference errors and fails over to a CPU reload after 3 (`watchdog_reloads_cpu_after_three_gpu_failures`); state exposed via `PipelineMetrics { degraded, last_error }`; `FullPipeline` has `set_models_dir`, `set_thermal`, `is_degraded`, `last_infer_error`, `reload_secondary_on_cpu`, and a pure `render_annotated_frame`; annotated + raw snapshots are produced as a paired, distinct set (`annotated_and_raw_snapshots_are_paired_and_distinct`).
- **2.3 Server endpoints + CLI** (`crates/ibvap-server`): `POST /api/face/enroll`, `DELETE /api/face/gallery/{id}`, `GET/POST /api/config`, `/api/health` adds `degraded` + `last_error`, CLI `--mode menu|screen|phone|cctv|all` (`menu` maps to `all` for the non-interactive server), `--monitor N`, `--region X,Y,W,H`, `--surface dashboard|overlay`, `--models-dir`, `--data-dir`. Live face enrollment reloads the running pipeline gallery without a restart (`face_enroll_roundtrip_delete_and_reload_gallery`). Client-shaped `GET /api/config` -> edit 8 sections -> `POST` merged map round trip is covered by `config_api_get_post_validation_and_backup`.
- **2.4 Face embedding** (`crates/ibvap-inference/src/face.rs`): `resolve_face_pack`, `EnrolledFace`, `FaceEmbedder::load/embed_largest`, `detect_faces_raw`, `embed_aligned`; wired into `SecondaryModels::load_from_dir`.

### Component 3 - capture, HEVC, clips, overlay
- **3.1 HEVC hardware decode** (`crates/ibvap-capture/src/hwdec.rs`): real Windows Media Foundation HEVC decoder MFT pipeline - output type negotiation (NV12 first, then RGB32), `ProcessInput`/`drain_outputs` loop handling `MF_E_TRANSFORM_NEED_MORE_INPUT`, `MF_E_NOTACCEPTING`, `MF_E_TRANSFORM_STREAM_CHANGE` (renegotiate + resize), BGRA/bottom-up stride conversion, NV12 -> RGB. The backend never silently falls back to OpenH264 H.264 (`hevc_backend_never_silently_uses_open_h264`). Unit tests rasterise synthetic NV12/RGB32 buffers and push empty/malformed Annex-B through the MFT. **Run-proven: MFT present + negotiation + no-panic on empty/malformed input. NOT run-proven: decoding a real recorded HEVC bitstream** (no real HEVC clip on this machine tonight).
- **3.2 In-app clip scrubber backend**: new `crates/ibvap-logic/src/clip_reader.rs` (pure-Rust MP4 `moov` parser + OpenH264 decode, no ONNX needed) and server routes `GET /api/clips/{cam}/{file}/info` and `GET /api/clips/{cam}/{file}/frame?t=SECONDS&q=40..95`. Test `muxed_clip_parses_info_and_decodes_frames` encodes a real H.264 clip with our own encoder and decodes key + non-key frames back; `clip_info_and_frame_endpoints_serve_decoded_frames` covers HTTP, 404 path traversal / non-mp4, 422 corrupt.
- **3.3 Click-through overlay**: new crate `crates/ibvap-overlay` -> `ibvap-overlay.exe` (see contract below).

### Component 1 - client integration (Muse's delivery)
- Copied `client-ui-incoming.zip` (`client-src/*.rs`) over `crates/ibvap-client/src/` (pre-integration copy backed up at `%TEMP%\ibvap-client-src-backup-preintegrate`). Compiles clean; **29/29 client tests pass** together with the new server code (no changes to their logic were needed).
- **One edit inside `crates/ibvap-client`** (clippy only, no behaviour change): `panels.rs` test `retrain_body_includes_specialist_fields` built `UiState::default()` then assigned fields individually; rewritten as struct-update syntax to satisfy `clippy::field_reassign_with_default` under `-D warnings`.

## API contracts (server <-> desktop client)

### `POST /api/face/enroll`
Request (token header if auth enabled): `{ "id": "optional-slug", "name": "Person name", "image_base64": "<jpeg/png base64, optional data: prefix>" }`. Image key aliases accepted: `image_base64`, `image`, `image_b64`, `photo`.
- `201` `{ "ok": true, "saved": { "id", "name", "n_photos", "thumb": "/face_gallery_thumb/<id>.jpg", "det_score", "bbox", "embedding_dim" }, "identities": N, "reloaded": bool }` (`reloaded` true when the live pipeline gallery was refreshed).
- `400` `{ "error": "..." }` bad/missing image or id; `503` face model pack not installed (expected `det_10g.onnx` + `w600k_r50.onnx` under `<face root>/models/<face.pack_name>`); `500` embedding/write failure.

### `DELETE /api/face/gallery/{id}`
- `200` `{ "deleted": "<id>", "identities": N, "reloaded": bool }`; `404` `{ "error": "identity <id> not found" }` (non-slug ids are refused too).

### `GET /api/config`
- `200` `{ "config": { <only the 8 editable sections present in config.yaml> }, "sections": ["risk","geofence","pose","weapon","anpr","sinks","clips","model"], "path": "<config.yaml>", "read_only_keys": ["streams","security","cctv","evidence","face","model_profiles"] }`.
- Client behaviour: reads `v.config`, shows each of the 8 sections as editable JSON, and POSTs the merged map.

### `POST /api/config`
- Request: either the merged section map `{ "risk": {...}, "pose": {...}, ... }` (what the client sends: the 8 sections; `{}` for sections not yet in the file is accepted and is a no-op merge) **or** wrapped `{ "config": { ...sections } }`.
- Only allowlisted keys allowed (`risk, geofence, pose, weapon, anpr, sinks, clips, model`); any other key (e.g. `security`, `streams`) -> `400`.
- Validation: type checks per field, numeric ranges, and `risk.threshold_critical > risk.threshold_high`. Failure -> `400` `{ "error": "..." }` naming the offending `section.key`; nothing written.
- Success `200` `{ "ok": true, "applied": [...], "config": {...updated sections}, "path", "backup": "<config.yaml>.bak", "note": "Saved to config.yaml; pipeline/pipeline-side values take effect on next server start, API reads apply immediately." }`. Previous file copied to `config.yaml.bak` first; in-memory `cfg_json` updated immediately.

### `GET /api/health` (additions)
- Existing fields unchanged, plus `"degraded": bool` (true after a GPU inference failure forced a CPU reload; clears when a model switch installs a fresh detector) and `"last_error": string|null` (last inference error, if any).

### Clip scrubber
- `GET /api/clips/{cam_id}/{file}/info` -> `200` `{ "width", "height", "duration_s", "timescale", "frame_count", "fps", "keyframes_s": [...], "codec": "avc1" }`; `404` missing / unsafe path / non-`.mp4`; `422` `{ "error": "could not parse clip: ..." }` corrupt or non-H.264 file.
- `GET /api/clips/{cam_id}/{file}/frame?t=SECONDS&q=85` (`t` clamped >= 0, default 0; `q` 40..95 default 85; `t` snapped to 0.1 s buckets and cached, 32-entry cache) -> `200` `image/jpeg` with headers `x-clip-ts-s`, `x-clip-frame-index`, `x-clip-duration-s`, `Cache-Control: private, max-age=60`. Same `404`/`422` semantics as `/info`.
- Decode is pure CPU OpenH264 (no ONNX/GPU), so scrubbing never competes with live inference for GPU memory.

### Server CLI flags (new)
- `--mode menu|screen|phone|cctv|all` (default `all`; `menu` = `all`), `--monitor N` (1-based, default 1), `--region X,Y,W,H`, `--surface dashboard|overlay` (default `dashboard`), `--models-dir DIR`, `--data-dir DIR` (alongside existing `--port`, `--https-port`, `--static-dir`, `--config`).

## Click-through overlay (`ibvap-overlay.exe`) - Component 3.3
Standalone binary (crate `crates/ibvap-overlay`), Win32 equivalent of Python's `screen_watch.py` (`Tk -transparentcolor`), with no Tk/Python dependency.
- Captures a monitor or region with `ibvap_capture::screen`, resizes to <=1280 px wide for inference, runs the full `FullPipeline` (YOLO26n detector + tracker + pose skeletons + firearm detector + ANPR + face pack when models exist), and paints boxes/labels/skeletons/plates/trails/HUD/banners back over the same screen rectangle in a **borderless, topmost, layered colour-key (`#000001`) window with `WS_EX_TRANSPARENT`** so mouse clicks pass straight through to whatever is underneath (video player, desktop, another app).
- Colours match `screen_watch.py`: person `#3cdc3c`, vehicle `#f0aa28`, object `#b8b8b8`, skeleton/plate `#12d7e6`, alert/red `#ff3b3b` (armed track box, anomalous posture skeleton + banner), trail `#38bdf8`, HUD `#0c0e12`.
- Banners: confirmed weapon -> `GUN DETECTED`; confirmed weapon + posture anomaly -> `ARMED THREAT - GUN DETECTED`.
- Usage: `ibvap-overlay.exe [--monitor N | --region X,Y,W,H] [--fps N=10, 1..30] [--models-dir DIR] [--data-dir DIR] [--profile NAME] [--once OUT.jpg]`.
  - `--once OUT.jpg`: headless single capture + detection pass, writes annotated JPEG, prints one JSON summary line (`ok`, `region`, `inference_size`, `inferred`, counts, `scene`, `annotated`, `annotated_bytes`), exits.
  - Default: opens the overlay window over the primary monitor; **Esc** (or Ctrl+C / process kill) closes it. Capture/inference errors are logged (throttled) and the window stays alive.
  - `--profile`, or a weights filename containing `thermal`, enables the IR contrast stretch.
  - Motion gating and adaptive frame skipping are disabled for the overlay (always on the fresh frame at the requested fps); JPEG encoding is disabled inside the pipeline.
- Server integration: `ibvap-server --mode screen --surface overlay [--monitor N | --region X,Y,W,H]` spawns `ibvap-overlay.exe` from the same folder as the server (dist layout) with those flags; if the binary is missing the server logs `overlay surface unavailable: ...` and keeps serving the dashboard. Other modes with `--surface overlay` log that it applies to screen mode only.
- Data: uses `<data-dir>/overlay/` for its own events/evidence/watchlists scratch files; it does not talk to the server.
- Tests (7, pure, no window needed): `scene.rs` geometry/colour/skeleton/banner/plate/HUD rules + CLI parsing. **Run-proven on this PC** (checked with a Win32 probe script against the running window): `--once` against a 640x360 primary-screen region ran real inference and wrote an annotated JPEG (`"ok": true, "inferred": true`, also from the packaged dist copy); the GUI window opened at `--region 100,100,400,300` with ex-style `0x800A8` (WS_EX_LAYERED + WS_EX_TRANSPARENT + WS_EX_TOPMOST + WS_EX_TOOLWINDOW), style `WS_POPUP|WS_VISIBLE`, exact screen rect, layered attributes `LWA_COLORKEY` with key `0x000001`; `WindowFromPoint` at 4 points inside the region returned the underlying windows, not the overlay (clicks pass through); posting `WM_KEYDOWN` VK_ESCAPE closed the process within 4 s.

## Built vs run-proven (status at 02:10 IST)
| Area | Built | Run-proven on this PC |
|---|---|---|
| ORT single-env fix, thermal stretch, face embedding | yes | unit tests + **real end-to-end face enroll/delete on the packaged server** (201 in 544 ms, det_score 0.874, 512-dim embedding, `reloaded: true`, gallery back to 3 ids after DELETE); `models/face/models/ibvap_face/{det_10g,w600k_r50}.onnx` are present on host |
| GPU watchdog failover | yes | simulated failures in unit test; real CUDA/TensorRT error path not triggered tonight |
| HEVC MFT decode | yes | MFT present, negotiation + empty/malformed input only; **no real HEVC clip decoded** |
| Clip scrubber | yes | real H.264 clip encoded by our muxer and decoded back; HTTP endpoints tested |
| Client UI (Muse) + server contracts | yes | 29/29 client tests; server contract tests |
| Overlay window | yes | `--once` real inference (dev + dist builds); window styles / colour key / rect / click-through (`WindowFromPoint`) / Esc exit machine-verified with a Win32 probe |
| Installer (`ibvap-setup-win64.exe`) | yes (compiled; see Packaging) | not installed/uninstalled in this session (needs admin + would replace the installed app); clean install/uninstall + `--service` lifecycle left for manual check |

## Verification results (final: 02:16 IST)
Run after the last source edit (only `scripts/package-win64.ps1` and this doc changed after; no Rust source changed after 02:05):
- `scripts\cargo-msvc.ps1 test --release --workspace --offline --features "ibvap-bench/cuda,ibvap-bench/tensorrt"` -> exit 0: **all green** - core 4, capture 16, inference 9, logic 15, pipeline 8, tracking 4, overlay 7, server 20, client 29, bench 1 (0 failed, 0 ignored; 9 test binaries).
- `scripts\cargo-msvc.ps1 clippy --release --workspace --all-targets --offline --features "ibvap-bench/cuda,ibvap-bench/tensorrt" -- -D warnings` -> exit 0 (**clean**, re-checked ibvap-overlay + ibvap-client in release).
- Earlier debug clippy (`--all-targets ... -- -D warnings`) also clean.
- Note: the release test/clippy run reuses `target\msvc` (Admin-owned cache, read-only to this session) - cached test binaries matched the final source; the packaged dist binaries were built fresh from the same source in `%TEMP%\ibvap-pkg-target`.
- Packaging + cold-start smoke of `dist\ibvap-win64`: see "Packaging" section below.

## Packaging (Component 4) - 02:15 IST
- **Release binaries rebuilt at final source** (with the packaging `RUSTFLAGS="-l DirectML -l D3D12 -l DXGI -l DXCORE -l dxguid"` + `ORT_LIB_LOCATION`): `ibvap-server.exe` (37.9 MB, `--features cuda,tensorrt`), `ibvap-client.exe` (9.8 MB), `ibvap-overlay.exe` (27.7 MB, new), `ibvap-bench.exe` (29.7 MB, `--features cuda,tensorrt`).
- **Why not the default target dir**: `scripts/package-win64.ps1` normally builds into `target\msvc\release`, but that folder's files are owned by `BUILTIN\Administrators` and this session runs non-elevated (`BUILTIN\Administrators ... deny only`), so pre-existing files under `target\msvc` cannot be deleted and cargo's rebuild (different RUSTFLAGS) fails with `Access is denied (os error 5)`. The binaries were therefore built into a fresh user-writable target dir (`IBVAP_MSVC_TARGET_DIR=%TEMP%\ibvap-pkg-target`), and `package-win64.ps1` gained `-BinDir <dir>` / `-SkipZip` parameters plus staging logic: it assembles the bundle in `dist\_stage-<pid>` and, if the old `dist\ibvap-win64` cannot be deleted outright, copies the staged files over it. Zip is written to a temp file and copied over `dist\ibvap-rs-win64.zip` for the same reason. Re-running the script on a normally-writable `target\msvc` needs no new flags.
- **`dist\ibvap-win64\`** refreshed: 4 exes + `README.txt` (overlay usage added; steps 1-4) + `config.yaml` + `models/` (+ face pack `det_10g.onnx` 16.9 MB, `w600k_r50.onnx` 174 MB, 3 gallery identities) + ORT / CUDA 13 / TensorRT 10 DLLs. (The pre-existing `certs\` and `data\` folders from the previous bundle remain; this packaging pass does not generate or migrate data.)
- **`dist\ibvap-rs-win64.zip`** rewritten: 2,927.8 MB, 81 entries (includes `ibvap-overlay.exe` and `ibvap-bench.exe`).
- **`dist\ibvap-setup-win64.exe`** compiled with Inno Setup 6.7.3 (`ISCC.exe`, installed per-user via `winget install JRSoftware.InnoSetup --version 6.7.3 --scope user`; `packaging\ibvap.iss` unchanged): 2,777 MB, ProductVersion 2.0.0, all four exes + models/DLLs embedded. **Not run** (installer requires admin and would replace an installed IBVAP): clean install / uninstall and the `--service` lifecycle (sc create/start/stop/delete) still need a manual admin check.
- **Cold-start smoke of `dist\ibvap-win64\ibvap-server.exe`** (copied to `%TEMP%` data dir, ports 18090/18443, bundled `config.yaml` + `models/`):
  - `GET /api/health` -> 200, `{"ok":true,"degraded":false,"last_error":null,"pipeline_active":false,"streams_configured":2,"provider":"none",...}` (no streams connected in a fresh bundle, so the pipeline is idle).
  - `GET /status` 200 (2197 bytes), `/api/config` 200 (2632 bytes, 8 sections), `/api/face/gallery` 200 (3 identities: adrika, alice, promita), `/api/clips` 200 `{"clips":[],"count":0}`, `/api/evidence/recent` 200, `/monitor` 200 (49 KB HTML), `/api/watchlists` 200, `/api/fences` 200; `/stream` -> 503 because no camera is live in a cold bundle (expected).
  - HTTPS phone intake logged `https://0.0.0.0:18443/cam/{id}`; clean shutdown by process kill.
- **Face enrollment end-to-end on the packaged server** (scratch copy of `dist\ibvap-win64\models` in `%TEMP%`, so the bundle gallery is untouched): `POST /api/face/enroll` with `alice-1.jpeg` base64 -> **201 in 544 ms**, `saved: {id:"e2e-check", n_photos:1, det_score:0.874, embedding_dim:512, bbox:[247.2,131.0,435.4,369.4], thumb:"/face_gallery_thumb/e2e-check.jpg"}`, `identities:4`, `reloaded:true`; `GET /api/face/gallery` lists it; `DELETE /api/face/gallery/e2e-check` -> 200 `{deleted, identities:3, reloaded:true}`; gallery back to the 3 original ids.
- **`dist\ibvap-win64\ibvap-overlay.exe --once`** against the 640x360 primary-screen region: real inference, `"ok":true,"inferred":true`, 65 KB annotated JPEG written.
- **`dist\ibvap-win64\ibvap-client.exe` launched** for 8 s: process stays alive, no stderr output, does not auto-start a server or listen on 8090/8443 (the client connects to the URL shown in its Server dialog). Interactive UI clicks were not exercised here (egui windows need a human/desktop session); Muse's own harness (29/29 tests) covers the widgets.
- **Not done / open**: CUDA/TensorRT provider selection was not exercised in the smoke (no live camera and `provider: "none"` on the idle pipeline); real RTSP/HEVC clip decode; manual GUI walkthrough of `ibvap-client.exe` and installer install/uninstall.


## Working tree summary (all uncommitted, HEAD `9a58ac6`)
Modified: `Cargo.toml`, `Cargo.lock`, `REMAINING_WORK_PLAN.md` (pre-existing), `crates/ibvap-capture/Cargo.toml`, `crates/ibvap-capture/src/hwdec.rs`, `crates/ibvap-inference/src/{lib.rs,face.rs}`, `crates/ibvap-logic/Cargo.toml`, `crates/ibvap-logic/src/lib.rs`, `crates/ibvap-pipeline/src/{lib.rs,engine.rs,async_runner.rs}`, `crates/ibvap-server/src/{main.rs,runtime.rs,clips_wl.rs}`, `crates/ibvap-client/src/{client.rs,live_ws.rs,main.rs,managers.rs,panels.rs,theme.rs}` (Muse's delivered UI + one clippy-only test-syntax edit in `panels.rs`), `scripts/package-win64.ps1`.
New (untracked): `crates/ibvap-overlay/` (`Cargo.toml`, `src/main.rs`, `src/scene.rs`), `crates/ibvap-logic/src/clip_reader.rs`, `crates/ibvap-server/src/face_cfg.rs`, `OVERNIGHT_COORDINATION.md`.
Deliverables refreshed (untracked/git-ignored `dist/`): `dist/ibvap-win64/` (4 exes + models + DLLs + README), `dist/ibvap-rs-win64.zip` (2,927.8 MB), `dist/ibvap-setup-win64.exe` (2,777 MB).
Side effects outside the repo: Inno Setup 6.7.3 installed per-user (`%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe`); pre-integration client source backup at `%TEMP%\ibvap-client-src-backup-preintegrate`; release build cache at `%TEMP%\ibvap-pkg-target` (can be deleted).

---

## Scrubber integration - final code pass (19:22 IST, 2026-12-18)

Kalpajit's instruction for this pass: write/commit/push the remaining CODE only - no test, clippy, build or repackage was run.

**Code moved**
- `panels-scrubber-incoming.rs` (250,499 bytes, SHA-256 `67D333A2B3455A2F5FA7218A1417A7E7D699C9FCC16B215ADAB25340AD809EF5`) copied verbatim over `crates/ibvap-client/src/panels.rs` and deleted from the repo root. Net diff: +430 / -6 lines (the 6 removed lines were the old "inline clip decode pending" stub). Pre-merge backup: `%TEMP%\ibvap-panels-backup-pre-scrubber.rs`.
- What it wires: clip preview modal fetches `GET /api/clips/{cam}/{file}/frame?t=..&q=85` at 0.1 s buckets (capped at duration) and `GET /api/clips/{cam}/{file}/info` once when the clip row lacks a duration; per-(item,bucket) error toast; still-frame fallback. Server endpoints were already in `crates/ibvap-server/src/main.rs` at HEAD.
- Static check only (no compile): all called helpers exist (`percent_decode_segment`, `clip_file_basename`, `parse_clips_url`, `clip_cam_file`, `clip_frame_path`, `clip_info_path`, `decode_jpeg_to_egui`, `jf64`, `ji64`, `jstr`, `err_toast`); 5 new `UiState` fields initialised in `Default`; `panels.rs` now has 11 `#[test]` fns (3 new URL-encoding tests for `/frame` and `/info`). Not yet compiled/run - the client test count is expected to be 32 (Muse's harness count; workspace run earlier had 29).
- No other unwritten code found: no `todo!`/`unimplemented!`/TODO/FIXME in `crates/`; every `REMAINING_WORK_PLAN.md` code item is present (only the manual test items below remain).
- `README.md` "Inline Clip Scrubber" bullet updated to describe the wired `/frame` + `/info` behaviour (committed with the README rewrite in `a6930cc` / `99031b7`).
- Junk removed: `CLAUDE_NUDGE_0422.txt`, `CLAUDE_NUDGE_0522.txt`, `CLAUDE_NUDGE_0622.txt`, `client-ui-incoming.zip`. `OVERNIGHT_COORDINATION.md` is kept **tracked** (not gitignored).

**Commit pushed to `origin/feat/ibvap-rs-scaffold`**
- `99031b7` `feat(client): wire inline clip frame scrubbing in panels` (scrubber `panels.rs`, parent `a6930cc` docs: comprehensive README rewrite, parent `95f58fa`). Note: commits `b609eb9` and `99031b7` were created by another git process racing this session; the tree at `99031b7` matches the copied file byte-for-byte (`git hash-object panels.rs` == `99031b7:.../panels.rs`).

**Commands to run later (PowerShell, from `F:\Projects\IBVAP-rs`)**
```powershell
# 1. tests (release, offline, CUDA+TensorRT bench features)
cmd /c "powershell -NoProfile -ExecutionPolicy Bypass -File scripts\cargo-msvc.ps1 test --release --workspace --offline --features \"ibvap-bench/cuda,ibvap-bench/tensorrt\" 2>&1"
# 2. clippy
cmd /c "powershell -NoProfile -ExecutionPolicy Bypass -File scripts\cargo-msvc.ps1 clippy --release --workspace --all-targets --offline --features \"ibvap-bench/cuda,ibvap-bench/tensorrt\" -- -D warnings 2>&1"
# 3. binary build + dist bundle + zip
.\scripts\package-win64.ps1
#    If target\msvc is not writable (Admin-owned cache): build into a temp target dir and stage
#    $env:IBVAP_MSVC_TARGET_DIR = "$env:TEMP\ibvap-pkg-target"
#    $env:ORT_LIB_LOCATION = "<onnxruntime prebuilt dir>"   # if not auto-detected
#    $env:RUSTFLAGS = "-l DirectML -l D3D12 -l DXGI -l DXCORE -l dxguid"
#    cargo build --release --offline -p ibvap-server --features "cuda,tensorrt"  (via scripts\cargo-msvc.ps1)
#    cargo build --release --offline -p ibvap-client ; ... -p ibvap-overlay ; ... -p ibvap-bench --features "cuda,tensorrt"
#    .\scripts\package-win64.ps1 -SkipBuild -SkipZip -BinDir "$env:IBVAP_MSVC_TARGET_DIR\release"
# 4. installer + zip refresh
& "C:\Users\DELL\AppData\Local\Programs\Inno Setup 6\ISCC.exe" packaging\ibvap.iss
Copy-Item / re-zip dist\ibvap-win64 -> dist\ibvap-rs-win64.zip
```
`dist\` is gitignored; the existing `dist\ibvap-win64`, `dist\ibvap-rs-win64.zip`, `dist\ibvap-setup-win64.exe` are from 02:15 IST and predate the scrubber merge (the packaged `ibvap-client.exe` does not yet include the scrubber) - repackage with step 3-4.

**Still manual / run-proof gaps (not code)**: installer clean install/uninstall + `--service` lifecycle (needs admin); real recorded HEVC bitstream decode; live CUDA/TensorRT watchdog failover on real video; human GUI walkthrough of the scrubber in `ibvap-client.exe`.


---

## GUI parity pass - Flutter command-center mirror (code only, 2026-12-18)

Kalpajit's instruction: "Read the IBVAP-App GUI carefully and implement the same GUI." CODE ONLY again - **no cargo test, clippy, build or repackage was run**. Nothing in this section is compile- or run-proven.

- Repo/branch: `F:\Projects\IBVAP-rs`, `feat/ibvap-rs-scaffold`; HEAD before this pass = `a582be2`.
- Commit pushed: `64b5a42` `feat(client): match Flutter command-center GUI in egui shell and panels` (parent `a582be2`). Verified with `git ls-remote origin refs/heads/feat/ibvap-rs-scaffold` -> `64b5a42689ecb6817d9c09612b2c761075761b0b`.
- Diff: 5 files, +5802 / -1375 (`crates/ibvap-client/src/{main.rs, panels.rs, theme.rs, managers.rs}` modified, `icons.rs` new).
- Working tree was clean after the commit. `dist\` artifacts are still the 02:15 IST build - they predate both the scrubber merge and this GUI pass.

### Reference GUI catalogue (`F:\IBVAP app\lib`, Flutter Windows app)

| Reference file | What it defines |
|---|---|
| `theme.dart` | `IbvapColors` palette, 3px radius, `IbvapText` (Segoe UI labels + Consolas data, tracked upper-case labels), dark `ThemeData`, `FilledButton` / `OutlinedButton` / `TextButton` / `InputDecoration` styles |
| `main.dart`, `config\app_config.dart`, `api\ibvap_client.dart` | bootstrap, endpoints (`/status`, `/api/events`, `/api/events/{id}/ack`, `/api/fences`, `/api/reconnect/{cam}`, `/api/learn/*`, `/api/switch-model`, `/api/streams`, ...) |
| `models\{alert,fence,server_status,threat}.dart` | `AlertLog` (`needsAck`), `Fence`/`FenceEditor` JSON, `/status` parsing, `ThreatPicture.from`, `camLabel(id)` = `CAM-${id paddedLeft(2,'0')}` |
| `state\{app_state,alert_log,fence_editor}.dart` | app state, alert log filtering/ack, fence editor draft rules (`canSave`, `settingsError`, `startDraw`, `cancel`, `_resetSettings`) |
| `screens\home_screen.dart` | scaffold: 54px header, 64px nav rail, alarm banner + link warning strips, footer `StatusFooter` |
| `widgets\command_chrome.dart` | header: brand, `ThreatReadout`, `ConnectionBadge`, `_ServerChip`, `DtgClock`, bell + badge, `BackendControlButton` + backend popup menu, pinned monitors, alert-log side drawer |
| `widgets\{panel,confirm_dialog,server_dialog,connection_badge,backend_control_button,backend_actions,backend_offline_card,backend_console_dialog,model_switcher,alert_viewer}.dart` | `Panel` frame, dialog/menu/console/banner building blocks, offline card, model chips |
| `widgets\{add_camera_dialog,connect_mobile_dialog,remote_access_panel,fence_overlay,mjpeg_view}.dart` | camera pairing, remote access, fence overlay drawing, tiled MJPEG canvas |
| `screens\monitor_screen.dart` | Monitor: 42px layout bar (Grid/Focus, mains strip, condition chips, Streams menu, camera action menu), toolbar (Fence/Trails/Skeletons, Draw Fence, model switcher), mosaic stage, draw bar, right sidebar with Alert log / Virtual fences / Continuous learning |
| `screens\panels\alerts_section.dart` | ALL/ALARMS filter, ACK ALL, event rows (accent bar, icon, `CAM-xx`, tracked title, detail, time, ACK pill, snapshot thumb) |
| `screens\panels\fences_section.dart` | fence editor form + configured fence list |
| `screens\panels\learning_section.dart` | harvester stats, candidate strip with K/D/B review, retrain triggers, calibration, training status |
| `screens\panels\overview_panel.dart` | Model switcher panel, Pipeline stat tiles, Cameras list, Subsystem flags |
| `screens\panels\{streams_panel,models_panel,snapshots_panel,anpr_results_panel,faces_panel,evidence_panel,settings_panel}.dart` | the seven other destinations |

### What this pass changed (per file / per screen)

**`theme.rs` (rewritten, 561 lines)** - `IbvapColors` constants (`BG #06080B`, `SURFACE #0C1016`, `SURFACE_ALT #111720`, `RAISED #161D28`, `BORDER #1C2430`, `BORDER_STRONG #2A3445`, `TEXT #D5DCE6`, `MUTED #6A7687`, `FAINT #3D4757`, `GREEN #2ED47A`, `AMBER #F2A516`, `RED #FF4040`, `CYAN #3CC4E6`, `PLATE #F5C518`, `INPUT_BG #090D12`, `STAGE_BG #05070A`, `DRAW_BAR #1B140A`, `RADIUS: u8 = 3`); `tracked()` (uppercase + U+2009 hair spaces), `tint()`, `bold_family()` / `mono_bold_family()` (Segoe UI Bold / Consolas Bold registered from `%WINDIR%\Fonts`, egui defaults as fallback), `severity_color`, `threat_color`, `apply()` (dark visuals, transparent outlined widgets, 3px corner radius, no window/popup shadow, 26px min interact height, type scale); widgets `panel`, `card`, `divider`, `section_header`, `empty_state`, `stat_tile`, `status_badge`, `seg`, `link_button`, `filled_button`, `outline_button`, `icon_button`, text helpers `data`, `data_bold`, `field_label`, `mono`, `small_mono`; `label_text`/`modal`/`kv` kept but `#[allow(dead_code)]`.

**`icons.rs` (new, 302 lines)** - 32 stroke-painted vector icons in an `Icon` enum (Material icons stand-in): `Shield, ShieldCheck, Grid, Dashboard, Camera, CameraOff, Models, Photos, Car, Face, Settings, Bell, Sync, Terminal, Play, Stop, Server, Edit, Close, Check, ChevronDown, Warn, LinkOff, Network, Inbox, Plus, Search, Pin, Fence, Target, Undo, Trash`. 27 are used; `Inbox, Pin, Plus, Search, Undo` are defined for later.

**`main.rs` (shell)** - header rebuilt to `command_chrome.dart`: brand shield + `IBVAP` wordmark, 250px threat readout (`threat_reasons`, `cams_reporting`, tier colour, hover breakdown), `ConnectionBadge` (LINK UP/DEGRADED/CONNECTING/LINK DOWN + `/status` ms), server host chip -> server dialog, RETRAINING spinner, `DtgClock` (local `HH:MM:SS` + Zulu DTG, local offset resolved once via `GetTimeZoneInformation` on Windows / `date +%z` elsewhere), refresh button (F5), bell with unacked badge -> right-hand alert drawer (`show_alert_drawer`, old alert-log content kept: event cards with SNAPSHOT/ACK, recent ANPR, live camera count), backend control pill (`Backend (PID n)` / `Backend Online` / orange `Starting Backend…` while a managed child is alive < 25 s before `/status` answers / green `Turn On Backend` + more menu + console button) with the backend popup menu (Start server + ports hint, Open backend console / View Console Logs, Restart Backend, Stop Backend with confirmation). New `show_banner`: pulsing 38px red `AlarmBanner` for the newest unacked Critical/High event (ACK, ACK ALL with pending count, VIEW opens preview + alert drawer, Ctrl+K / Ctrl+Shift+K wired through `ack_shortcut`) and the amber/red link-warning strip with data age + RETRY. New 24px footer (`DATA, CAMS, COMPUTE, MODEL, FPS, INFER, MODE, BACKEND, TUNNEL, ALARMS`). New 72px nav rail (9 destinations, icon + tracked label, green selection pill, pending badge on Monitor, `Label  (Ctrl+N)` tooltips). New floating toast (`show_toast`, bottom-centre, 4 s auto-dismiss, green/red accent). `ConfirmDialog` and `ServerDialog` restyled as centred frameless cards (Escape closes confirm); `show_console_modal` restyled (status badge, START/RESTART/STOP with confirm, CLEAR LOGS, Errors only). `offline_card` (BackendOfflineCard-style card with RETRY) shown on Monitor and Overview when no `/status` payload exists. Central panel uses 0 padding on Monitor and 14px on every other destination. Existing poller, live WS, sound alarm, shortcuts, reconnect and settings persistence untouched.

**`panels.rs` (Monitor + Overview)** - helpers added: `hms`, `alert_title`, `alert_detail`, `alert_icon`, `fence_settings_summary`, `cam_display_name`, `status_cam_breaching`, `train_message`, `monitor_menu_row`, `cam_readout_chip`, `info_text`, `hhmm_ok`, `fence_settings_error`, `fence_reset_settings`, `hms_from_iso`, `event_time_secs`, `event_acked_at_secs`, `event_acknowledged`, `event_pending`, `alert_color`, `ack_pending_rows`, `alert_ack_pill`, `alert_filter_toggle`, `side_outline_button`, `fence_kind_pill`, `review_mini_button`, `model_chip_button`, `draw_bar_action`, `alert_title_job`, `alert_detail_job`, `fallback_model_chips`, `full_text_edit`, `target_label`, `side_button_in_row`, `push_job_section`, `fence_row_job`, `review_candidate`, `cam_condition`, `streams_button`.
- `show_monitor` (new signature: 12 args, added `error: Option<&str>`; called from `main.rs`): inline "Remove stream?" confirmation card at the top, 344px right sidebar (Alert log -> Virtual fences -> Continuous learning, each under `section_header` + divider), then layout bar, toolbar, stage, draw bar (when arming), popups. Layout mode / mains / ids come from `/status.mosaic` (fallback: ws feed keys). No `/status` -> `offline_card`.
- `monitor_alerts`: surface-alt filter bar (ALL / ALARMS where ALARMS hides `Info` rows, right-aligned `Ack all (n)`), 280px scrolling list of the newest 14 events: 3px severity accent bar, category icon, `CAM-xx` mono-bold, tracked title, right-to-left time + red `ACK` pill (pending) or faint check with ack time, two-line detail, optional snapshot thumb (click -> full preview).
- `monitor_popups`: Streams picker (camera list, each row opens the camera action menu) and camera action menu (header, focus-mode Pin/Remove from mains + Reconnect, divider, red `Remove stream…`); outside-click + Escape dismissal, just-opened guard (same pattern as the header backend menu).
- `monitor_fences`: camera combo (disabled while armed), Zone/Line pills, Targets combo (Any target / Person only / Vehicle only), line-only Direction + Inbound + follow-window, zone Loiter, Label, Severity (clamped to Info/Low/Medium/High/Critical), Armed from/to (`HH:MM` pair validation text), Draw/Clear cam (or disabled `Drawing…`), Clear-cam confirmation card, Save/Save edit + Cancel row (needs 2 pts line / 3 pts zone and valid settings), `EDITING <id>` badge, fence rows: enable checkbox (`/api/fences` toggle payload), rich galley label (`CAM-xx · label  zone|line  summary`), Inspect/Hide, delete icon (`DELETE /api/fences/{id}`). Clicking a fence row now loads it **and arms the editor** (`load_fence_into_draft` sets `active = true`) and toasts "Fence loaded into editor - Save Fence writes it back".
- `monitor_learning`: disabled notice when `/status.learning.enabled == false`; harvester stats line (`harvested · pending · kept · dropped`, with `· N/min` appended only if `/status.learning.rate_per_min` exists); candidate strip from `/api/learn/pool` pending items (horizontal scroll, `/learn/thumb/{id}`, click -> preview, K/D/B mini buttons -> `POST /api/learn/review`), `loading candidates…` / `No candidates to review.`; `Build set (dry-run)` and `Retrain` buttons (both mode `detector`, disabled while a training run is running) -> shared amber `Confirm Retraining` window; train message (`train_message`), Adaptive calibration (`calibration_controls`), Training (`show_train_status`), "Open Settings for box review."
- `retrain_confirm_window` extracted from `retrain_controls` so Settings and Monitor share one dialog (title "Confirm Retraining", buttons Run / Cancel, toasts `Retrain started: <script>` / `Retrain failed: <e>`); `retrain_controls` keeps its mode combo, dry-run, epochs/batch/freeze, ANPR fields and "Start Retrain".
- `monitor_layout_bar`: 42px surface bar - LAYOUT label, Grid/Focus segments (`POST /api/layout` via `apply_layout`), focus-mode `mains` label + horizontal strip of camera segments, right group: Streams button (opens the Streams picker) then condition chips (last <= 12 cameras, `cam_condition` prefers live WS meta and falls back to `/status.meta[cam]`, click or right-click opens the camera action menu), bottom hairline.
- `monitor_toolbar`: Fences / Trails / Skeletons checkboxes (`ClientSettings`), `Draw Fence` segment (amber when armed), `pinned n/4`, then the model switcher row (`refresh_cached_models`, `model_chips`, `fallback_model_chips` from `active_model` when `/api/models` has not answered yet; click -> `POST /api/switch-model`).
- `monitor_stage`: stage backdrop, "No cameras streaming yet." empty state; focus mode = mains `Grid` (1-2 columns) + 190px right strip of the remaining feeds; otherwise 1-4 column `Grid` of tiles; draws through the existing `draw_camera_tile` (overlay, fence drawing clicks, risk badge, scrubber-era tile behaviour unchanged).
- `monitor_draw_bar`: amber-tinted bar under the stage while armed: `Drawing|Editing zone|line on CAM-xx · n pts (k more needed)`, right-to-left UNDO PT / SAVE / CANCEL (`save_fences`, reset via `fence_reset_settings`).
- `show_overview` (new signature: `(ui, api, status, state, health) -> bool`): Model panel (chips, `models: —` when unknown), Pipeline tiles (device as `CUDA` green on GPU else uppercase amber, model, fps in, batch, ms / frame, gpu saved amber, mux tps, dropped, frames, input), Cameras panel `Cameras  (live/total live)` rows (state dot, label, `CAM-xx`, BREACH tag, reconnect icon -> `POST /api/reconnect/{cam}`, state, `fps · gate %`), Subsystems tiles (fences, snapshots written, anpr / weapon / geofence / learning on/off) + muted extras line (unsynced events from `/api/health`, crossings, dwelling, anpr confirmed, harvested, kept, pending, frames inferred, gated, rate-skipped).
- Existing endpoints preserved and still called from these screens: `/status`, `/api/events`, `/api/events/{id}/ack`, `/api/fences` (GET/POST), `/api/fences/{id}` (DELETE), `/api/layout`, `/api/switch-model`, `/api/reconnect/{cam}`, `/api/streams/{cam}` (DELETE), `/api/learn/pool`, `/api/learn/review`, `/api/learn/retrain`, `/api/learn/calibration`, `/api/models`, `/learn/thumb/{id}`, `/snap/...`, ws live feed.

**`managers.rs`** - `ServerManager` gained `started_at: Option<Instant>` plus `pid(&mut self) -> Option<u32>` and `uptime_secs(&mut self) -> Option<u64>` (header pill and footer BACKEND item).

**Not re-laid-out in this pass**: Cameras, Models, Snapshots, ANPR, Faces, Evidence and Settings keep their previous egui layouts. They inherit the new palette, fonts, widget visuals, corner radius and spacing through `theme::apply`, and still call every endpoint they called before. "Same GUI" is therefore complete for the shell + Monitor + Overview, and palette-only for the seven other destinations. The Settings/face/others code still contains the pre-existing `/learn/thumb/{item_id}.jpg` (panels.rs 7263, 7938) and `/face_gallery_thumb/{ident}.jpg` (6813) URLs.

### Server / payload gaps found while matching

1. **Event rows carry no snapshot column.** `event_store.rs` rows have no `snapshot` / `snap` / `file` column, so alert-row thumbnails will normally be absent. `snapshot_url_for_event(ev)` (main.rs) reads `snapshot` -> `snap` -> `file` (paths with `/` -> `/snap/<path>`, bare names -> `/snap/<cam_id>/<file>`) so thumbs appear automatically if the server starts emitting one of those fields.
2. **`/status.learning` has no `rate_per_min` and no pool counts.** The `N/min` fragment is shown only when the field exists; harvested/kept/pending fall back to `/api/learn/pool.counts` (`pending/keep/drop`), which the poller already fetches every 4th tick (reference fetches the pool on init and after each review). `dropped` has no `/status` source and comes only from `counts.drop` (0 until the first pool poll).
3. **Thumb route mismatch (pre-existing).** The Rust server serves `/learn/thumb/{item_id}` (no extension); the Flutter client, the Python reference and `monitor.html` use `.jpg`, and the old client's Settings/other panels still request `.jpg` (would 404 against the Rust server). The new Monitor code uses `/learn/thumb/{id}`. The old panels were left untouched this pass.
4. **`/status.geofence.active` is an integer count** of armed fences (or similar), not the per-camera map the Flutter `OverviewPanel` reads. `status_cam_breaching` handles both shapes and also falls back to `/status.meta[cam].breach`.
5. **On-GPU detection.** Overview Pipeline uses `provider` (not `none`/`cpu`) like the reference; the footer's COMPUTE item prefers `device` and falls back to `provider`.
6. **Alert acknowledgement semantics.** Flutter `AlertLog.needsAck` = `severity == critical && !historical && ackedAt == null`. The event payload has no `historical` flag, so Rust pending = `acked_by` missing/empty, at any severity (a `Normal` unacked row gets the red ACK pill, fill and the banner only picks Critical/High rows).
7. **Camera label base.** Flutter `camLabel(id)` is the raw id padded to 2 digits. Rust `cam_label(id)` is `CAM-{:02}` of `id + 1`, which is what the old client already displayed (tiles, remove/confirm texts, fence rows at HEAD all used `cam_id + 1`), so it was kept to avoid changing every existing label. Consequence: the Overview reconnect toast reproduces Flutter `streams_panel.dart`'s raw `CAM-{cam_id} reconnect requested.`, while the camera action menu uses `cam_label(id)` (matching Flutter `monitor_screen.dart`'s `_reconnect`); the two toasts can differ by one for the same camera. Not resolved.
8. **Remove stream.** Flutter shows a dialog; the egui client shows an inline card at the top of Monitor. Text was shortened to `Remove CAM-xx? This deletes its stream configuration.` with Confirm Remove / Cancel; toasts `CAM-xx removed.` / `Could not remove CAM-xx: <err>`.
9. **Fence list extras.** The Inspect/Hide toggle + pretty-JSON view and the inline delete icon are Rust-only additions kept from the previous client (Flutter rows are label + settings summary + edit). Row-click arms the editor (`active = true`) - new this pass. The toast text says "Save Fence writes it back" but the armed button actually reads `Save edit`; the wording mismatch is cosmetic.
10. **Fence save vs cancel.** Saving does not reset the settings fields to reference defaults (the reference `save()` calls `cancel()`, which resets severity to Critical, clears label/times/inbound and sets loiter/follow to empty); Save/Save edit only clears points, `active` and `editing_fence_id`. Cancel (sidebar row and draw bar) calls `fence_reset_settings`. `save_fences` always emits `enabled: true`; the row checkbox toggles `enabled` through `fence_toggle_payload`.
11. **Clear cam confirm** is the reference's inline card (`Clear fences` / `Remove all fences on CAM-xx?` / Cancel / Clear red) with toast `Fences cleared`.
12. **Retrain from Monitor** only sends `{"mode":"detector"}` (+ `dry_run`), with epochs/batch/freeze left to the Settings form; the confirm dialog is the same amber window.

### egui substitutions (things egui 0.32 cannot match 1:1)

- **Material icon font**: egui ships no icon font; all chrome glyphs are hand-painted strokes (`icons.rs`) that scale with the rect.
- **Letter-spacing**: no tracking in egui; `theme::tracked()` upper-cases and injects U+2009 hair spaces between glyphs (it also uppercases, so callers must not pre-uppercase expecting a different result).
- **Fonts**: Segoe UI / Segoe UI Bold / Consolas / Consolas Bold are read from `%WINDIR%\Fonts` at start-up (`theme::apply`); missing files fall back to egui's default families. No font-feature control (no tabular figures, no true w700/w800 distinction beyond the bold files).
- **Ripples, elevation, shadows**: none; `Shadow::NONE`, 3px radius everywhere, hover = 5-6% white tint.
- **AlertDialog / SnackBar / PopupMenuButton**: `egui::Window` (confirm, server, console, retrain), `ui_state.toast` rendered as a bottom-centre `Area` for 4 s (`show_toast`), and manual `egui::Area`s with outside-click + Escape dismissal (backend menu, Streams picker, camera menu, fence inputs).
- **Alert log fixed height**: the reference uses an `Expanded` list; egui does not know the panel's remaining height at that point in the top-down layout, so 280px is allocated and the list scrolls inside it (newest 14 rows only, vs the reference's full list).
- **Mosaic canvas**: the reference paints one tiled MJPEG canvas; the client keeps per-camera egui textures in a `Grid` (existing `draw_camera_tile`, overlays and fence-draw click handling preserved). Focus mode = mains grid + fixed 190px rest strip.
- **Layout-bar heuristics**: focus-mode mains strip width `= (available - 160).clamp(0, 230)`; at most 12 condition chips with a `budget -= 46px` cutoff after the Streams button; these are estimates, not measured text widths, so chip clipping is possible on narrow windows.
- **Layout state**: server-driven from `/status.mosaic` + `POST /api/layout` (the reference keeps local optimistic state). Chips/labels may trail a click until the next poll (the panel returns `true` to force a refresh).
- **Single-row chrome**: the 54px header, 42px layout bar, banner and footer do not wrap or scroll; at narrow window widths the footer items and the right header cluster can overflow (visual only, unverified without running).
- **Pulse animation**: `update` calls `ctx.request_repaint_after(33 ms)`, so the alarm banner pulse and the 4 s toast timer animate.

### Built vs run-proven (honest status)

- **Built**: nothing was compiled. Static checks only: `rustcheck.py` brace/quote balance OK on all five files; scripted cross-reference checks found zero unresolved `theme::` / `icons::` symbols, zero missing `UiState` fields used from `main.rs`, zero missing `crate::` helpers, all called free functions defined, all `Icon::` variants defined, and every egui/epaint method/field used by the new code confirmed present in the vendored `egui-0.32.3` / `epaint-0.32.3` / `ecolor-0.32.3` sources; the `&String` -> `WidgetText`/`RichText` conversions match patterns already compiled at HEAD.
- **NOT run-proven**: no `cargo check`, test, clippy, build, launch or visual check. First compile may still surface borrow/type errors (most likely spots: `show_server_dialog` holding `dialog = &mut self.server_dialog` across the window closure then assigning `self.server_dialog = None`; the alert-row closures capturing `state`/`api`/`refresh` together; `monitor_fences`' closure borrowing `state.draft.cam_id` while iterating `cams`; unused `Response` / `let _ = status` warnings; `clippy -D warnings` may flag `too_many_arguments` on helpers not annotated).
- Visual gaps that only a human walkthrough can judge: tile sizing at real window widths, header/footer overflow, chip truncation, focus-strip proportions, font fallback appearance, alert-row vertical rhythm.

### Commands to run later (PowerShell, from `F:\Projects\IBVAP-rs`)

Same four steps as the previous section (they now also cover this GUI pass):
```powershell
# 1. tests (release, offline, CUDA+TensorRT bench features) - client test count expected around 32
cmd /c "powershell -NoProfile -ExecutionPolicy Bypass -File scripts\cargo-msvc.ps1 test --release --workspace --offline --features \"ibvap-bench/cuda,ibvap-bench/tensorrt\" 2>&1"
# 2. clippy
cmd /c "powershell -NoProfile -ExecutionPolicy Bypass -File scripts\cargo-msvc.ps1 clippy --release --workspace --all-targets --offline --features \"ibvap-bench/cuda,ibvap-bench/tensorrt\" -- -D warnings 2>&1"
# 3. binary build + dist bundle + zip (repackage needed: dist\ predates both scrubber and GUI pass)
.\scripts\package-win64.ps1
# 4. installer + zip refresh
& "C:\Users\DELL\AppData\Local\Programs\Inno Setup 6\ISCC.exe" packaging\ibvap.iss
```
If `target\msvc` is not writable, use the temp-target staging and env vars from the section above. Then launch `target\msvc\release\ibvap-client.exe` (or the repackaged `dist\ibvap-win64\ibvap-client.exe`) against a running server for the visual walkthrough.

---

## 19 Dec 2026 - Final pass: UI parity fixes, test/lint green, repackage, push

Branch `feat/ibvap-rs-scaffold`, base HEAD `b0f97c1` -> new commit `19bdd1b`.

### Build / test / lint (all on the final tree)

Run with `scripts\cargo-msvc.ps1` (release, offline, features `ibvap-bench/cuda,ibvap-bench/tensorrt`; temp target `%TEMP%\ibvap-pkg-target` because `target\msvc` is admin-owned):

- `cargo fmt --all` - clean, exit 0.
- `cargo check --release --workspace --offline --features "ibvap-bench/cuda,ibvap-bench/tensorrt"` - Finished, no errors, no warnings.
- `cargo test --release --workspace --offline --features "ibvap-bench/cuda,ibvap-bench/tensorrt"` - exit 0, **116 passed / 0 failed** (bench 1, capture 16, client 32, core 4, inference 9, logic 15, overlay 7, pipeline 8, server 20, tracking 4).
- `cargo clippy --release --workspace --all-targets --offline --features "ibvap-bench/cuda,ibvap-bench/tensorrt" -- -D warnings` - exit 0, clean. (Two doc-comment indentation errors and four `iter().cloned().collect()` lints in the new `panels.rs` code were fixed to get here.)

### Fixes made in this pass

Compile fixes on top of the earlier UI rewrite:
- `show_monitor` let-else; `threat_reasons` `let push`; removed unused `info_text`; `theme::RADIUS`; removed dead `UiState` fields (`filter_severity`, `confirm_shutdown`, `snap_cam_filter`, `snap_reason`, `results_reload_nonce`, `ack_event_id`, `evidence_expanded`). (The `UiState` field `show_token` stays - it backs the Settings API-token Show button.)
- Clippy: doc comments in `show_clips_snaps` reworded; `.iter().cloned().collect()` -> `.to_vec()` in the ANPR / Faces / Snapshots / Clips row extraction (4 sites).

Client panels (compared against `F:\IBVAP app\lib`):
- **Thumbnail paths** (`media_path`): server result rows carry `file` as `{cam_id}/{name}.jpg`; the function now builds `{prefix}/{file}` for those and `{prefix}/{cam}/{file}` only for bare names. This fixed all blank thumbnails in ANPR, Snapshots, Faces and the clip preview; absolute paths pass through.
- **ANPR**: 3-column grid with real thumbnails, camera/type chips, caption (CAM-xx, unread/read, time), plate-type line, click opens preview list.
- **Faces**: results grid (image, MATCH + name / sim % when matched, CAM + hms) with camera and All/Matched/Unknown chips; empty state "NO FACE MATCHED"; gallery/enrollment/watchlists moved into a collapsed `GALLERY, ENROLLMENT & WATCHLISTS` section.
- **Snapshots + Clips**: `Snapshots (n/m)` grid with reason/camera chips, then `Incident Clips (n/m)` with SHA-256 chain badge, camera/reason chips, Preview / Quick Open / Folder cards.
- **Evidence**: integrity card (shield, `EVIDENCE CHAIN - SHA-256`, CHAIN INTACT / red tint + UNVERIFIED on error, TIP hash + Copy, VERIFY NOW, checked time + elapsed ms), custom `ev_panel` row layout: Incident log (level + camera chips, TIME (LOCAL)/CAM/LEVEL/SCORE/P/V/DETAIL/EV HASH columns, colour bars, detail summary) and Chain records (latest) with `#hash16 <- prev8` links; initial `/api/evidence/recent` load.
- **Settings**: order Backend Process Management -> Remote Access -> Server Connection -> Polling -> Console -> About -> collapsed ADVANCED (calibration, retraining, box review, pipeline). Row alignment fixed for "Turn On Backend + Logs" and "Reset to defaults + Save Backend Paths" (was wrapped right-to-left inside `horizontal_wrapped`). Poll interval slider (`/status every N ms`) is wired live into the poller through `poll_ms: Arc<AtomicU32>`; saving persists to the settings file. Backend menu -> View Console Logs / the settings Console button opens the Backend Console modal.
- **Models**: sub-model cards stacked; new "Continually Learned & Thermal Models (N)" panel from `/api/models.registry` with delta badge, dataset, base -> fine-tuned mAP and Hot-Swap (`POST /api/switch-model {weights_ref}`); file scanner uses `fname`; "Model Training & Fine-Tuning Studio" moved to the bottom after the file scanner.
- **Monitor**: calibration/training-status block removed from the learning strip; candidate thumbnails use `/learn/thumb/{id}.jpg`; Monitor tile stage still uses explicit cells.

Server:
- `learn_thumb` strips the `.jpg` suffix from the requested item id (`/learn/thumb/{item_id}` route, `.jpg` in URLs).

### Visual walkthrough (built client running against the live server, 1270x1010 window crop)

Live test rig: server `ibvap-server.exe` on :8090/:8443 with 3 live "cameras" fed from OpenCV preview windows ("Gate", "Corridor", "Parking"), CUDA provider, detections flowing (person/truck/motorcycle/vehicle), High-risk events emitted.

- Monitor: layout bar (Grid/Focus, cam chips, Streams picker), Fences/Trails/Skeletons toggles, Draw Fence, model chips (nano/medium/thermal with +16.0 mAP), 3 live tiles with boxes/trails, alert log column, Virtual Fences form (target/label/severity/loiter/armed times), footer stats. **OK.**
- Overview: MODEL chips, PIPELINE table (CUDA, 20 fps in, batch 1.1, 69 ms/frame, 74% GPU saved, 0 dropped), CAMERAS (3/3 LIVE) with fps/gate %, SUBSYSTEMS. **OK.**
- Cameras: add-stream form (preset/name/url/cam id/transport/zone sensitivity/decode fps/enabled, Probe / Add Stream / ONVIF Discover / Connect Phone) and 3 camera cards with CONNECTED badge, stats and Edit/Reconnect/Delete + enabled checkbox. **OK.**
- Models: Active Surveillance Model (Activate buttons), Continually Learned & Thermal Models (1) with Hot-Swap, Specialized Sub-Models, file scanner + training studio lower down. **OK.**
- Snapshots: snapshots grid + incident clips list; Preview opens the modal with Prev/Next, Annotated/Raw tabs, zoom, ACK, Copy URL, -10s / timeline / +10s, Play external, Close. Dragging the timeline on a real incident clip (22.0 s long) to 10.0 s fetched and displayed the new frame. **OK.**
- ANPR: grid with real thumbnails, chips, captions. **OK.**
- Faces: empty state before detection, then live grid with camera chips and unknown tags. **OK.**
- Evidence: chain-intact card, verify, incident log + chain records panels. **OK.**
- Settings: all sections scrolled and checked (Backend top, Remote Access, Server Connection, API token Show/Save, Polling, Console, About, collapsed Advanced). **OK.**
- Header Backend menu (View Console Logs / Restart Backend / Stop Backend) opens; Backend Console modal opens with Local Server IDLE and START/RESTART/STOP; Alert log drawer opens with ACK buttons. **OK.**

Not separately re-shot on the final binaries: fence editor draw/save/delete flow, right-click camera tile menu, toast styling - these were present and unchanged in the code since the previous pass; no code in those paths changed in this pass.

### Smoke tests

- Cold start: after repackaging, `ibvap-server.exe` (new build, pid 22120) + `ibvap-client.exe` (new build, pid 21844) launched cleanly from `target\run\bin`; `/api/health` OK, 3/3 cameras live, CUDA detector loaded (`yolo26n-batch8.onnx`, provider=cuda, batch=8), events emitting. **Pass.**
- Face enrollment: `POST /api/face/enroll` with `{"id":"alice","name":"Alice Smoke","image_base64":...}` (from `models\face\gallery_photos\alice\alice-1.jpeg`) -> `{"identities":1,"ok":true,"reloaded":true,"saved":{...,"embedding_dim":512,"n_photos":1,"thumb":"/face_gallery_thumb/alice.jpg"}}`; thumb route returns 200 (5536 bytes); Faces tab then showed live results (`FACES (6/6)`, CAM-03 unknown, chips All cams/CAM-03, All/Matched/Unknown). **Pass.**
- Clip scrubber on a real incident clip: `/api/clips/0/{file}/info` + `/frame?t=` render and update in the Preview modal. **Pass** (verified visually; the frame at 0 s and at 10.0 s are different frames).
- CUDA: active provider is CUDA in the pipeline table and Overview. **Pass.**
- **Not exercised (and why):**
  - HEVC clip decode: no HEVC sample clip was available in this rig; the incident clips recorded here are H.264 produced by the server's own writer.
  - CUDA/TensorRT failover on a real runtime error: would require forcing the CUDA provider to fail mid-run (e.g. disabling the GPU driver); the TensorRT engine files for this model are not present on this machine, so a real TensorRT switch could not be validated either.
  - Installer clean install / uninstall and `--service` lifecycle: needs admin elevation (installer `PrivilegesRequired=admin`, `sc.exe create IBVAPServer`); not run in this session. The installer itself compiled cleanly.
  - Live RTSP / phone-camera ingestion: no RTSP camera was reachable from this PC; live feeds used the screen-region source instead.
  - Media Foundation H.264 file/RTSP decode: this PC's Media Foundation has no usable H.264 decoder MFT (the bundled `test_videos` are MPEG-4 Part 2), so video-file streams could not be used; region streams were used instead.

### Packaging

- Release binaries rebuilt (temp target `%TEMP%\ibvap-pkg-target\release`), all exit 0:
  - `ibvap-server.exe` 39,769,088 bytes, 19 Dec 16:12
  - `ibvap-client.exe` 10,851,840 bytes, 19 Dec 16:35
  - `ibvap-overlay.exe` 29,057,024 bytes, 19 Dec 16:35
  - `ibvap-bench.exe` 31,126,016 bytes, 19 Dec 16:35
- `scripts\package-win64.ps1 -SkipBuild -BinDir "%TEMP%\ibvap-pkg-target\release"` -> exit 0; `dist\ibvap-win64\` now carries the new exes (checked lengths/timestamps above).
- `ISCC.exe packaging\ibvap.iss` -> exit 0 (one pre-existing benign warning about `[UninstallRun]` without `RunOnceId`).
- Artifacts:
  - `dist\ibvap-rs-win64.zip` 3,070,158,293 bytes, 19 Dec 16:47 (zip entries for the 4 exes match the new sizes/timestamps).
  - `dist\ibvap-setup-win64.exe` 2,911,990,106 bytes, 19 Dec 16:50.
- Note: `dist\ibvap-win64` is partially admin-owned; the script copies over it in place (it cannot delete it). `cublas64_13.dll` in `dist\ibvap-win64` is locked while a server launched with `dist` on its PATH is running, so stop any running IBVAP server before repackaging.

### Commits

- `19bdd1b` - feat(client): complete panel parity with Flutter reference; fix server media path (47 files; includes workspace `cargo fmt --all`).
- Pushed to `origin/feat/ibvap-rs-scaffold`; `git ls-remote` confirms `19bdd1b9de9a405987591b845a40ebc21f2f5399`. Not merged to main.
- Commit was created with the alt-index workaround because `.git/index` and refs are owned by BUILTIN\Administrators; untracked `CCTV_MULTICAM_INSTRUCTION.md` was intentionally left untracked.

### Remaining blockers / caveats

- HEVC decode, TensorRT real-engine switch and failover, admin installer/service lifecycle, live RTSP/phone ingestion and Media Foundation H.264 file decode were not exercisable on this PC (reasons above).
- `git status` is clean after the commit except the untracked `CCTV_MULTICAM_INSTRUCTION.md`; the committed tree is the tested working tree.
- The installer warns about missing `RunOnceId` on `[UninstallRun]` (cosmetic, pre-existing).

**Status: DONE** (all build/test/lint/UI/package/push tasks green; the unexercised smoke items above are hardware/environment limitations, not code failures).
