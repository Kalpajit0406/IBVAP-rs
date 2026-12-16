# IBVAP-rs

Rust rewrite of the IBVAP border-surveillance system: runtime backend +
native egui client. Training/dataset/model-export stay Python, offline.

Spec: `PROMPT_IBVAP_RS.md`. Strangler migration with measured parity gates;
no Python module is retired on a claim.

Layout: `crates/ibvap-{core,tracking,logic,inference,capture,server,client,bench}`.
Server: `cargo run -p ibvap-server -- --config config.yaml --port 8090`.
Client: `cargo run -p ibvap-client`.

Licence flag: InsightFace buffalo_l face weights are non-commercial-research
licence — must be resolved before any commercial sale.
