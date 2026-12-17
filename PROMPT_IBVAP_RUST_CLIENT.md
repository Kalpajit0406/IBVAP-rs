# IBVAP — Rust (egui) client rewrite prompt

Prepared 2026-12-16 from `Kalpajit0406/IBVAP-App` at head `d131419`
(root listing + `lib/api/ibvap_client.dart` read directly; sizes below are
from the tree). This is a plan/prompt, not a build. Nothing here has been
implemented or tested yet.

## Verdict this prompt implements

- **Frontend: rewrite in Rust.** The Flutter client is a thin HTTP client
  (~200 KB Dart; only `http` + `qr_flutter` as real dependencies). An
  egui/eframe client (the stack already used in Blackbird) gives a single
  native Windows exe, no Flutter runtime, lower memory, faster startup.
  Capability gain is zero — this is a distribution/robustness win.
- **Backend: do not rewrite.** `backend/server.py` (~125 KB) plus
  torch/CUDA, ultralytics, OpenCV, EasyOCR, TensorRT and the vendored
  Python runtime stay exactly as they are. Training, OCR and the
  continuous-learning loop have no credible Rust replacement today.
  A later, separately measured experiment may try one hot inference path
  via ONNX Runtime + CUDA, benchmarked against the Python path first.
- **Flutter app stays** until the Rust client reaches screen-for-screen
  parity (below). No big-bang swap.

## Ground rules for the implementing agent

1. Read `CLAUDE.md` (74 KB) and `SETUP_AND_OPERATIONS.md` in the repo
   before writing code; they outrank this prompt where they conflict.
2. The Rust client speaks the **exact same HTTP API**. No backend changes,
   no new endpoints, no API "improvements" in this track.
3. Server listeners (from `lib/config/app_config.dart`): HTTP `:8090`
   dashboard + API (`/status`, `/api/*`, `/snap/*`, `/stream`); HTTPS
   `:8443` phone-camera intake, not used by this client. Default base URL
   is the HTTP listener on localhost; keep it configurable exactly as
   `AppConfig` does today, including the API token sent as the
   `X-IBVAP-Token` header when set.
4. Honest labels: design-only / draft / built / compiled / run-proven.
   A Linux build proves the portable subset only; the Windows exe gate is
   a Dell MSVC build + run against the real backend.
5. Errors must stay operator-readable: port the intent of
   `lib/util/describe_error.dart` (one short actionable line), not raw
   reqwest error strings.

## API surface to cover (from `lib/api/ibvap_client.dart`, 11 KB)

GET: `/status`, devices, `/api/models`, per-camera meta, `/api/fences`
(optional `cam_id`), `/api/snapshots?limit=`, `/api/anpr/results?limit=`,
`/api/face/results?limit=`, `/api/face/gallery`, `/api/learn/pool`
(optional `status`), `/api/streams`, `/api/mobile-info`,
`/api/evidence/recent?limit=`, `/api/events?limit=&cam_id=&level=&since=`.
POST: `/api/streams` (upsert), `/api/streams/probe` (30 s timeout),
`/api/streams/discover`, `/api/layout` (`grid`|`focus` + mains),
`/api/fences` (save whole set), `/api/switch-model`,
`/api/reconnect/<camId>`, `/api/learn/review`
(`keep`|`drop`|`background` + optional boxes), `/api/learn/calibration`,
`/api/learn/retrain` (detector|posture|anpr|thermal|weapon, dry-run,
epochs), `/api/shutdown`, `/api/evidence/verify`.
DELETE: `/api/streams/<camId>`, `/api/fences/<url-encoded id>`.
Media: `/stream`, `/stream/<camId>` (MJPEG), `/snap/<file>`.

Verify each verb/path against the Dart source before coding it — the list
above is a checklist, not a substitute for reading the client.

## Parity checklist (Dart file → Rust responsibility)

- `lib/screens/home_screen.dart` (8 KB) + `monitor_screen.dart` (18 KB)
  + `lib/screens/panels/` — Monitor / Overview / Snapshots / Settings
  screens, MJPEG mosaic (multipart JPEG frames into an egui texture;
  mind per-frame upload cost), fence overlay canvas (egui painter),
  alert log, model hot-swap.
- `lib/state/app_state.dart` (9 KB) — connection owner: poll `/status`
  at 1 Hz, `/api/models`, `/api/snapshots`, `/api/anpr/results` more
  slowly; broadcast latest status, link state, derived threat picture.
  No server push channel exists; do not invent one.
- `lib/state/alert_log.dart` (12 KB) — client-derived alerts from
  `/status` edges (risk level, breach, weapon) + snapshot/ANPR feeds;
  critical entries stay unacknowledged (console keeps signalling) until
  an operator acknowledges them. Preserve that behaviour exactly.
- `lib/state/fence_editor.dart` (9 KB) + `lib/models/fence.dart` (8 KB)
  — **critical trap, documented in the Dart source:** fence save is
  read-modify-write of the WHOLE list (`POST /api/fences` replaces the
  set), so any field the model fails to round-trip is silently erased
  from every fence on every save. The Dart model carries an `extra` map
  for unknown keys for exactly this reason. The Rust model must do the
  same (`#[serde(flatten)]` catch-all) and prove it with a round-trip
  test containing unknown keys. Fence kinds include `line` tripwire
  polylines (2+ points, consecutive pairs are segments).
- `lib/models/server_status.dart`, `threat.dart`, `alert.dart` — typed
  models with the same tolerance for missing/extra fields as the Dart.
- `lib/services/backend_manager.dart` (15 KB) — spawn/health-check/stop
  the bundled Python backend, token header handling.
- `lib/services/tunnel_manager.dart` (19 KB) — tunnel lifecycle + QR
  pairing (replace `qr_flutter` with a Rust QR crate; verify the payload
  format byte-for-byte against the Dart).
- `lib/theme.dart` (8 KB) — match the existing look closely enough that
  operators don't relearn the console; pixel parity is not required.

## Suggested phases, each gated

1. **Skeleton + status:** eframe app, config (base URL + token), `/status`
   polling, link state, error lines. Gate: run against the real backend
   on the Dell; status matches the Flutter app side by side.
2. **Monitor:** MJPEG mosaic + per-camera stream, layout grid/focus,
   reconnect. Gate: sustained multi-camera view, measure CPU/memory vs
   the Flutter client on the same machine; report numbers, don't claim.
3. **Fences:** overlay, editor, whole-set save with unknown-key
   round-trip test green before any live save. Gate: save from Rust,
   read back in Flutter, diff = empty.
4. **Panels:** snapshots, ANPR/face results, learn pool/review/retrain,
   evidence verify/recent, events, model switcher, streams
   CRUD/probe/discover, mobile-info + QR. Gate: each endpoint exercised
   once against the real backend, result compared with Flutter.
5. **Managers:** backend + tunnel lifecycle parity. Gate: cold start
   from the Rust exe alone brings the whole stack up; shutdown is clean.
6. **Swap decision:** only after 1–5, compare exe size, startup, memory;
   keep Flutter in the repo until the owner says swap.

## Explicit non-goals

- No backend rewrite, no ONNX inference experiment in this track.
- No new server endpoints, no push channel, no auth changes.
- No deleting or "cleaning up" the Flutter app during the rewrite.
