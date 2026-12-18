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
