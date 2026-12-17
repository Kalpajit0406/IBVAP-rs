# UI parity — egui client vs Flutter client (2026-12-16)

Requirement: UI remains the same. Screens/layout/behaviour checklist
from PROMPT_IBVAP_RUST_CLIENT.md.

| Flutter | Rust egui | State |
|---|---|---|
| Monitor: MJPEG mosaic grid/focus 1-4 main | Mosaic grid tiles (camera name/live/fps) | Layout yes; live MJPEG texture NOT yet |
| Fence overlay painted on mosaic, click to place points | Fence polygons drawn on tiles from /status fence_list | Draw yes; click-to-draw/edit NOT yet |
| Right sidebar: Alert log | Alert log panel (from /status alerts) | Yes (list; thumbnails not yet) |
| Virtual fences draw/edit/enable/delete | Fence list read-only | Partial |
| Continuous learning Keep/Drop/retrain | Learning subsystem state shown | Partial |
| Overview: model hot-swap + mAP, pipeline stats, cameras, subsystems | Overview screen: engine/model, stats, cameras, subsystems | Yes except hot-swap action |
| Snapshots grid + filters + zoom annotated/raw | Snapshots list from /api/snapshots | Partial (no images/filters/zoom yet) |
| Settings: server URL persisted, poll interval, about | Settings screen: URL edit, poll interval, about | Yes except persistence |
| Backend/tunnel control, QR | Not in client yet | Missing |

Receipt: client launched on Dell against Rust server (scheduled
task), window observed live: tabs Monitor/Overview/Snapshots/
Settings, Monitor with Alert log / Virtual fences / Continuous
learning panels rendering server data. Screenshot approval was
pending with the user at report time — no screenshot claimed.
