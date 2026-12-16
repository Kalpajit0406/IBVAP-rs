# IBVAP-rs — Implementation Prompt: Full Rust Rewrite (Runtime Backend + Native Client)

You are implementing **IBVAP-rs** (`Kalpajit0406/IBVAP-rs`, private, currently
README only): a full Rust rewrite of the IBVAP border-surveillance system —
runtime backend **and** native client. The source of truth is
`Kalpajit0406/IBVAP-App` (private): a Flutter Windows client (~200 KB Dart)
over a bundled Python backend (`backend/app/server.py` ~125 KB FastAPI +
`backend/app/ibvap/` 27 modules ~370 KB + vendored Python/torch runtime).
Read `CLAUDE.md` (74 KB) and `SETUP_AND_OPERATIONS.md` in IBVAP-App before
writing code; they outrank this prompt where they conflict. Where this prompt
names an endpoint, config key or file, it was read from source at head
`d131419`; where it doesn't, read the source first — **never invent an API**.

## 0. End state and migration strategy

**End state:** one Rust backend binary + one egui native client exe + model
files + `config.yaml`. No bundled Python runtime, no torch, no Flutter.
Training, dataset fetching and model export stay Python, offline, forever —
the customer never sees them.

**Strategy: strangler, never big-bang.** The Python pipeline keeps working
until each Rust piece proves parity against it on the Dell (RTX 3050 6 GB,
i5-13450HX, 24 GB). No Python module is retired on a claim — only on a
measured parity gate (Phase 0 harness). No new features during parity;
feature ideas go in a `docs/later.md` list, not into the code.

Honest labels on every claim: design-only / draft / built / compiled /
run-proven, with platform. A Linux build proves the portable subset only;
the shipping gate is Windows/MSVC on the Dell against real cameras/test
videos. Never widen a parity band after measuring; bands are stated in
Phase 0 before any Rust inference runs.

## 1. What exists today (read from source)

### 1.1 Backend (`backend/app/`)
- `server.py` — FastAPI app, 44 routes (below), nvstreammux-style muxer:
  every camera's queue drains into a one-deep slot; on a fixed tick
  (1/stream_fps) all live slots go to the model in ONE batched forward pass.
  Inference on its own worker thread so the ~15–28 ms GPU call never blocks
  the 24 Hz muxer. Measured in config comments: batch 1 = 12.3 ms, batch 8
  ≈ 18 ms on RTX 3050; 8 mobile streams at 192 fps, GPU ~37%.
- `ibvap/detector.py` (59 KB) — one YOLO model shared by all cameras,
  per-camera ByteTrack (`supervision`) + motion gate, adaptive detection
  skipping with full-rate tracking. Default weights `yolo26n.engine`
  (TensorRT 10.13 FP16, fixed input `(max_batch, 3, 640, 640)`, short
  batches padded), fallback `yolo26n.pt`. COCO classes [0,2,3,5,7]
  (person/car/motorcycle/bus/truck), conf 0.40, person_conf 0.30,
  vehicle_conf 0.40, iou 0.50, max_det 300, model_profiles + hot-swap.
- `ibvap/anpr.py` (41 KB) — YOLO plate detector
  (`models/license_plate_detector.pt`) + fast-plate-ocr ONNX OCR
  (`models/plate_ocr/`), EasyOCR fallback.
- `ibvap/face.py` (17 KB) — InsightFace buffalo_l (RetinaFace + ArcFace,
  ONNX, `models/face/`), gallery `models/face/gallery.json`.
  **Licence flag: buffalo_l weights are InsightFace non-commercial-research
  licence — fine for demo, must be resolved before any commercial sale.
  Carry this warning into IBVAP-rs docs verbatim in substance.**
- `ibvap/weapon.py` — `models/weapon_detector.pt` + `weapon_registry.json`;
  `models/registry.json` for detector models.
- Logic modules: `geofence.py` (28 KB, zone + tripwire), `behaviour.py`,
  `posture.py` (26 KB, pose keypoints), `risk_engine.py`, `event_store.py`,
  `evidence.py` (hash chain), `snapshots.py`, `sinks.py`,
  `alert_forward.py`, `calibration.py`, `vehicle_type.py`, `motion_gate.py`,
  `uplink_tuner.py`, `security.py` (token header `X-IBVAP-Token`, listener
  guard), `imaging.py`, `display.py`.
- `ibvap/learn.py` (21 KB) — Harvester: candidate pool under
  `data/learning/` (posture.jsonl, plates/ + plates.jsonl, verdicts),
  review keep/drop/background, feeds `training/retrain.py`.
- Capture: `rtsp_capture.py` (OpenCV, reconnect, credential redaction),
  `ws_capture.py` (phone cameras over WebSocket), `youtube_capture.py`
  (yt-dlp resolves watch URL), `screen_capture.py` (mss).
- `config.yaml` (51 KB) top-level sections: site, alerts, streams, youtube,
  cctv, ingest, model_profiles, model, tracker, anpr, vehicle_type,
  anpr_results, pose, weapon, face, face_results, risk, geofence,
  snapshots, behaviour, learning, display, evidence, network, security.
- Requirements pins that matter: `ultralytics==8.4.137` (YOLO26n NMS-free
  head), torch cu126, `supervision>=0.30`, opencv-python, fastapi/uvicorn,
  fast-plate-ocr[onnx-gpu], easyocr, insightface==0.7.3, tensorrt-cu12
  10.13.3.9 (export only).

### 1.2 HTTP API (44 routes in server.py — the compatibility contract)
- Listeners: HTTP `:8090` dashboard + API; HTTPS `:8443` phone-camera
  intake. Token header `X-IBVAP-Token` when configured.
- GET: `/`, `/monitor`, `/status`, `/devices`, `/cam/{cam_id}`,
  `/camera/{cam_id}`, `/meta/{cam_id}`, `/stream`, `/stream/{cam_id}`
  (MJPEG), `/snap/{cam_id}/{name}`, `/anpr_snap/{cam_id}/{name}`,
  `/face_snap/{cam_id}/{name}`, `/face_gallery_thumb/{name}`,
  `/learn/thumb/{item_id}.jpg`, `/api/models`, `/api/fences`,
  `/api/snapshots`, `/api/anpr/results`, `/api/face/results`,
  `/api/face/gallery`, `/api/learn/pool`, `/api/streams`,
  `/api/mobile-info`, `/api/evidence/recent`, `/api/evidence/verify`,
  `/api/events`, `/api/events/export`, `/api/events/stream`.
- POST: `/api/layout`, `/api/fences` (whole-set replace — see trap §5),
  `/api/switch-model`, `/api/reconnect/{cam_id}`, `/api/streams`,
  `/api/streams/probe`, `/api/streams/discover`, `/api/learn/review`,
  `/api/learn/calibration`, `/api/learn/retrain`, `/api/shutdown`,
  `/api/events/{event_id}/ack`.
- DELETE: `/api/streams/{cam_id}`, `/api/fences/{fence_id}`.
- WebSocket: `/ws/camera/{cam_id}` (phone intake).
- Static dashboard under `backend/app/static/` served at `/` + `/monitor`.
  Decide explicitly (report it): port the dashboard as-is (serve same
  static files from axum) — default yes, it is not the Flutter client.

### 1.3 Client (Flutter, to be replaced by egui)
Screens Monitor/Overview/Snapshots/Settings; MJPEG mosaic + fence overlay;
1 Hz `/status` polling; alert log derived client-side with
unacknowledged-critical behaviour; backend_manager (spawn/health/stop
Python backend); tunnel_manager + QR pairing. Full Dart-file parity
checklist and traps are in the companion prompt
`PROMPT_IBVAP_RUST_CLIENT.md` — that document is Phase 5 of this one;
follow it, with "backend" now meaning the Rust binary.

## 2. Workspace / crate layout (proposal — justify deviations)

```
ibvap-rs/
  Cargo.toml                  workspace
  crates/
    ibvap-core/               types: Detection, Track, Fence, Event, config
                              schema (serde_yaml, same config.yaml), errors
    ibvap-inference/          ort sessions (CUDA EP, TensorRT EP where
                              viable), model registry, pre/post-processing,
                              batched detector, pose, weapon, plate det,
                              plate OCR, face detect+embed
    ibvap-tracking/           ByteTrack own implementation + motion gate
    ibvap-capture/            RTSP (ffmpeg-next), ws intake, screen, file/
                              test-video source, reconnect, redaction
    ibvap-logic/              geofence, behaviour, posture, risk, evidence
                              chain, snapshots, sinks, alert forward,
                              calibration, vehicle type, learn harvester
    ibvap-server/             axum API (44 routes), MJPEG, muxer/scheduler,
                              static dashboard, security/token, shutdown
    ibvap-client/             egui/eframe native client (Phase 5)
    ibvap-bench/              parity harness + golden-dataset runner (Phase 0)
  models/                     .onnx files + registry.json (see §4)
  config.yaml                 same file, same schema (see §6)
  docs/                       parity reports, later.md, licence flags
```

Rules: no crate depends "upward"; logic crates take plain types from core,
never HTTP types; inference owns all `ort` usage; capture owns all ffmpeg.
Windows build via MSVC toolchain; clear CC/CXX env vars before building
(MinGW objects break MSVC linking). `cargo clippy --workspace --all-targets
-- -D warnings` and `cargo test --workspace` green at every phase gate.

## 3. Per-module migration table

| Python | Rust home | Difficulty | Parity test |
|---|---|---|---|
| server.py (muxer, routes) | ibvap-server | Hard (scheduling) | API contract tests vs recorded Python responses; muxer tick/batch behaviour under 8 streams |
| detector.py | ibvap-inference + tracking | Hard | Frame-for-frame detections on golden videos (§7 bands) |
| supervision ByteTrack | ibvap-tracking (own impl) | Medium | Track ID continuity/switches on golden videos vs Python |
| anpr.py | inference (plate det + OCR ONNX) | Medium | Same plate reads (text + conf) on golden crops; EasyOCR dropped, note any read only EasyOCR got |
| face.py | inference (buffalo_l ONNX) | Medium | Same detect boxes + embedding cosine ≥ band; gallery.json compatible |
| weapon.py / posture.py / vehicle_type.py | inference + logic | Medium | Same hits/labels on golden set |
| geofence/behaviour/risk_engine | ibvap-logic | Medium | Unit tests ported + scenario replays (recorded detection streams in, events out, diff empty) |
| event_store/evidence/snapshots/sinks/alert_forward | ibvap-logic | Easy–Med | Existing data dirs readable; evidence chain verifies old + new entries |
| learn.py Harvester | ibvap-logic | Medium | Pool/review round-trip on existing data/learning; retrain trigger launches Python retrain.py unchanged |
| calibration.py | ibvap-logic | Medium | Same adjusted thresholds on recorded inputs |
| rtsp_capture.py | ibvap-capture | Hard | Real camera + recorded RTSP; reconnect timing; credential redaction in logs |
| ws_capture.py | ibvap-capture + server WS | Medium | Phone intake end-to-end on :8443 |
| screen_capture.py | ibvap-capture | Easy | Screen source feeds pipeline |
| youtube_capture.py | decision (§5) | — | — |
| security.py | ibvap-server | Easy | Token/listener behaviour tests |
| uplink_tuner/motion_gate/imaging/display | logic/capture | Easy | Behaviour tests from source |
| Flutter client | ibvap-client | Medium | Companion prompt checklist |
| training/*, export_engine.py, datasets | stays Python | — | Retrain/export still work against Rust-produced data/models dir |

## 4. Inference specifics

- **Export path (Python, build-time):** ultralytics export of yolo26n,
  pose, weapon, plate detector to ONNX (fixed input 640, batch profile to
  `max_batch` from config — read the same key export_engine.py reads).
  Document exact export commands + ultralytics version in
  `docs/model-export.md`. Per-GPU TensorRT `.engine` export stays a Python
  build step; Rust loads `.onnx` via ort CUDA EP by default, TensorRT EP
  only if measured faster and stable — measure, don't assume.
- **Pre/post exactness is the whole game:** letterbox/resize, normalisation,
  colour order, per-class confidence floors (person 0.30 / vehicle 0.40 /
  generic 0.40), class filter [0,2,3,5,7], max_det 300, YOLO26 NMS-free
  head decode — replicate detector.py semantics exactly, cite file/line in
  code comments where behaviour is non-obvious. Any deliberate deviation is
  a named decision with measured effect, never silent drift.
- **Batching:** preserve the muxer contract — one batched call per tick for
  all live cameras, short batches padded only if the exported model needs
  it (dynamic batch ONNX preferred; prove padding unnecessary or keep it).
- **ANPR/face:** reuse existing ONNX (`models/plate_ocr/`, buffalo_l in
  `models/face/`) — no re-export. EasyOCR fallback is **dropped**; if
  golden-set reads regress because of it, report exactly which reads.
- **Model layout:** `models/*.onnx`, `models/registry.json` +
  `weapon_registry.json` schema-compatible (hot-swap `/api/switch-model`
  and mAP deltas in client must keep working); model files are data, not
  code — git-lfs or release assets, decide and document; never commit
  multi-GB runtimes.
- **CPU fallback:** config `device: "cpu"` must work (slow but works, as
  today) via ort CPU EP; label measured fps honestly.

## 5. Capture and source decisions

- **RTSP:** ffmpeg-next (libav) as default; GStreamer only with written
  justification. NVDEC hardware decode where available, software fallback,
  both measured (CPU % at 4/8 streams). Reconnect/backoff and credential
  redaction (`rtsp_capture.redact`) behaviour preserved; probe/discover
  endpoints (`/api/streams/probe` 30 s, `/api/streams/discover` ONVIF
  WS-Discovery) ported with same timeouts.
- **Phone WS intake** on :8443 with existing cert handling
  (`tools/gen_cert.py` stays Python or is ported — decide, document).
- **Screen capture:** Rust equivalent of mss path; `server --mode screen`
  parity.
- **YouTube sources: USER DECISION REQUIRED.** yt-dlp changes constantly.
  Options: (a) call external yt-dlp binary, (b) drop youtube: sources.
  Flag it in the Phase 4 report; do not silently drop a config feature.
- **Tunnel/QR:** tunnel_manager behaviour (cloudflared) + QR payload
  byte-for-byte vs Dart (companion prompt).

**Critical trap (from Dart source):** fence save is read-modify-write of
the WHOLE list — `POST /api/fences` replaces the set, so any field a model
fails to round-trip is silently erased from every fence on every save.
Both Rust server and client fence models carry a `#[serde(flatten)]`
catch-all for unknown keys, proven by a round-trip test with unknown keys
green before any live save.

## 6. Config and data compatibility

- **Read the same `config.yaml`** (51 KB, sections in §1.1) with serde;
  unknown keys preserved/warned, never silently dropped on rewrite.
  If a key must change meaning, ship a converter + migration note — default
  is zero config changes for existing installs.
- **Data dirs compatible:** fences file, snapshots tree (`/snap/...`
  naming), events store, evidence chain, `data/learning/` pool, face
  gallery.json, ANPR/face results. Rust backend must open a data dir
  written by Python and vice versa during migration; test both directions.
- Secrets: RTSP credentials and tokens never logged (redaction parity),
  never committed.

## 7. Phases and gates (bands stated before measuring)

**Phase 0 — Benchmark harness + golden dataset.**
Freeze golden set from `backend/app/test_videos/` + recorded camera clips:
for each, Python pipeline output recorded (detections per frame: class,
box, conf, track_id; plate reads; face matches; events). Harness
(`ibvap-bench`) replays identical frames into Rust and diffs.
**Parity bands (set now, change only by user word):** detection class
match ≥99% of Python detections at IoU ≥0.9, conf |Δ| ≤0.02; plate text
exact-match ≥98% of Python reads; face embedding cosine ≥0.99 vs Python;
track ID switches within ±10% of Python count; events identical on
scenario replays. Performance recorded every run: fps, per-batch ms,
CPU %, RAM, GPU %, startup time — Python baseline measured first, same
machine, same videos.

**Phase 1 — Server skeleton, API parity, stub pipeline.**
axum server, all 44 routes, token security, config load, static dashboard,
MJPEG from a test-video source, stub detections. Gate: contract tests
against recorded Python responses (status/models/fences/snapshots/events
shapes), Flutter client runs against Rust server unmodified.

**Phase 2 — Inference parity.**
Detector + tracking + pose/weapon/plate/face via ort. Gate: Phase 0 bands
met on golden set; FPS/CPU/RAM vs Python baseline reported with numbers;
hot-swap models; CPU fallback measured. If a band misses, stop and report
the miss with cause — do not widen the band.

**Phase 3 — Logic modules.**
Geofence/behaviour/posture/risk/evidence/snapshots/sinks/learn/calibration
ported with scenario-replay parity. Gate: recorded detection streams in →
events/alerts/snapshots out, diff empty (timestamps/IDs normalised);
existing Python data dirs open in Rust and back.

**Phase 4 — Capture + multi-camera scaling.**
RTSP/ws/screen sources, reconnect, probe/discover, muxer under load.
Gate: 4 and 8 simultaneous streams (real cameras + recorded RTSP),
measured fps/CPU/GPU vs Python baseline (config claims 8 streams/192 fps/
GPU 37% — verify or correct with your own numbers); YouTube decision
flagged to user.

**Phase 5 — egui client.**
Per companion prompt `PROMPT_IBVAP_RUST_CLIENT.md` phases 1–6, backend
manager now spawning the Rust binary. Gate: screen-for-screen parity,
fence round-trip test, cold start from client exe alone.

**Phase 6 — Packaging.**
Single backend exe + client exe + models/ + config.yaml; installer or zip
(decide, document); first-run model/engine check with operator-readable
errors; upgrade path from Python install (config/data reused). Gate: clean
machine (or clean folder) install → cameras up → detections flowing,
timed; total download size vs current bundle reported.

Each phase: commit(s) with messages matching diffs, `cargo test` +
clippy `-D warnings` green, parity numbers in `docs/parity/phase-N.md`,
honest labels. Report before pushing/merging; branch per phase.

## 8. Non-goals

- No training/dataset/export rewrite — Python offline stays.
- No new features, endpoints, or config keys during parity (later.md list).
- No deleting IBVAP-App or the Flutter client until the user says swap.
- No commercialisation claims while buffalo_l licence is unresolved.
- No silent accuracy drift: any measured regression is reported by name,
  even if small, even if "probably fine".

## 9. Report format (per phase and final)

- Built what, commits (hash + subject), diffstat.
- Parity: bands vs measured, per golden video; FPS/CPU/RAM/GPU/startup vs
  Python baseline, same machine stated.
- Verification actually run: commands, exit codes, test counts.
- Honest labels per module; what remains unproven (real-camera hours,
  thermal/night models, crowd scenes) stated plainly.
- Decisions needed from user, named (YouTube sources, dashboard port,
  model distribution, installer shape).
- Nothing pushed/merged without the user's word; branch + head stated.
