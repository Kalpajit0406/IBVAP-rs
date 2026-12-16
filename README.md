# IBVAP-rs

Rust rewrite of the IBVAP border-surveillance system: runtime backend +
native egui client. Training/dataset/model-export stay Python, offline.

Spec: `PROMPT_IBVAP_RS.md`. Strangler migration with measured parity gates;
no Python module is retired on a claim.

Layout: `crates/ibvap-{core,tracking,logic,inference,capture,pipeline,server,client,bench}`.
Server: `cargo run -p ibvap-server -- --config config.yaml --port 8090`.
Client: `cargo run -p ibvap-client`.

Licence flag: InsightFace buffalo_l face weights are non-commercial-research
licence â€” must be resolved before any commercial sale.

## Pipeline (10-stream target, RTX 3050 6GB)

`ibvap-pipeline`: nvstreammux-style batching (Rust/ort, not DeepStream)
— one-deep slot per stream, shared tick, motion gating
(`motion_gate.py` port), adaptive frame skipping (detector.py rate
limiter + load adaptation), one batched inference call per chunk,
ByteTrack + carry-forward extrapolation. UI screens match the Flutter
client (Monitor/Overview/Snapshots/Settings); see
`docs/parity/ui-parity.md`. Measured parity + 10-stream numbers:
`docs/parity/phase-3.md`.
