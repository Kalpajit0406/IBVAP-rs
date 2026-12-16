# Phase 1 — server skeleton (2026-12-16, Dell MSVC)

axum server implements the 44-route contract surface; stub pipeline,
synthetic MJPEG source. Verified live on Dell (port 18090):
- GET /status: real config.yaml sections (18) parsed from F:\IBVAP\config.yaml
- GET /api/models: real registry.json served (thermal entry with mAP)
- POST /api/fences whole-set replace: unknown key `future_field` and
  top-level `_comment` round-tripped and persisted to data/fences.json
- GET /stream: HTTP 200 multipart/x-mixed-replace, 298,020 bytes in 3 s
Dashboard decision: index page is a placeholder; serving Python static/
as-is remains the default plan, not yet done. Token middleware env-gated
stub (IBVAP_TOKEN read, not enforced) — named gap.
Flutter client against Rust server: not yet tested.
