
//! IBVAP-rs server: axum implementation of the 44-route Python API
//! contract (server.py). Phase 1: API parity + stub pipeline + real
//! MJPEG from synthetic source; inference wiring is Phase 2.
use axum::{
    body::Body,
    extract::{Path, State},
    http::{header, StatusCode},
    response::{Html, IntoResponse, Json, Response},
    routing::{delete, get, post},
    Router,
};
use ibvap_capture::{encode_jpeg, mjpeg_chunk, FrameSource, SyntheticSource};
use ibvap_core::{Config, Fence, FenceFile};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone)]
struct AppState {
    inner: Arc<Mutex<Inner>>,
    token: Option<String>,
}
struct Inner {
    started: Instant,
    fences: FenceFile,
    fences_path: std::path::PathBuf,
    config_sections: Vec<String>,
    layout: Value,
    streams: Vec<Value>,
    events: Vec<Value>,
    snapshots_dir: std::path::PathBuf,
    models_dir: std::path::PathBuf,
    active_model: String,
    frame_seq: u64,
}

fn ok(v: Value) -> Json<Value> { Json(v) }
fn accepted(v: Value) -> (StatusCode, Json<Value>) { (StatusCode::ACCEPTED, Json(v)) }

async fn status(State(s): State<AppState>) -> Json<Value> {
    let mut g = s.inner.lock().unwrap();
    g.frame_seq += 1;
    ok(json!({
        "ok": true, "engine": "ibvap-rs", "phase": 1,
        "uptime_s": g.started.elapsed().as_secs(),
        "config_sections": g.config_sections,
        "active_model": g.active_model,
        "cameras": [{"cam_id": 0, "name": "synthetic-0", "live": true,
                     "fps": 24, "detections": [], "frame_seq": g.frame_seq}],
        "fences": g.fences.fences.len(),
        "subsystems": {"anpr": false, "weapon": false, "geofence": true,
                       "learning": false, "snapshots": true, "face": false},
    }))
}
async fn devices() -> Json<Value> {
    ok(json!({"devices": [{"cam_id": 0, "name": "synthetic-0", "kind": "synthetic", "live": true}]}))
}
async fn models(State(s): State<AppState>) -> Json<Value> {
    let g = s.inner.lock().unwrap();
    let registry = std::fs::read_to_string(g.models_dir.join("registry.json"))
        .ok().and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .unwrap_or_else(|| json!([]));
    ok(json!({"active": g.active_model, "models": registry}))
}
async fn get_fences(State(s): State<AppState>) -> Json<Value> {
    let g = s.inner.lock().unwrap();
    ok(serde_json::to_value(&g.fences).unwrap_or_else(|_| json!({"fences": []})))
}
/// Whole-set replace. Fence model carries flatten catch-all so unknown
/// keys round-trip (the Dart trap) — proven by ibvap-core tests.
async fn post_fences(State(s): State<AppState>, Json(body): Json<Value>)
    -> (StatusCode, Json<Value>) {
    let parsed: Result<FenceFile, _> = serde_json::from_value(body.clone());
    match parsed {
        Ok(ff) => {
            let mut g = s.inner.lock().unwrap();
            let n = ff.fences.len();
            if let Some(parent) = g.fences_path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let text = serde_json::to_string_pretty(&ff).unwrap_or_default();
            let saved = std::fs::write(&g.fences_path, text).is_ok();
            g.fences = ff;
            accepted(json!({"ok": true, "fences": n, "saved": saved}))
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e.to_string()}))),
    }
}
async fn delete_fence(State(s): State<AppState>, Path(id): Path<String>)
    -> (StatusCode, Json<Value>) {
    let mut g = s.inner.lock().unwrap();
    let before = g.fences.fences.len();
    g.fences.fences.retain(|f: &Fence| f.id != id);
    accepted(json!({"ok": true, "removed": before - g.fences.fences.len()}))
}
async fn snapshots(State(s): State<AppState>) -> Json<Value> {
    let g = s.inner.lock().unwrap();
    let mut items = vec![];
    if let Ok(rd) = std::fs::read_dir(&g.snapshots_dir) {
        for e in rd.flatten() {
            items.push(json!({"name": e.file_name().to_string_lossy(),
                              "path": e.path().to_string_lossy()}));
        }
    }
    ok(json!({"snapshots": items}))
}
async fn snap_file(State(s): State<AppState>, Path((cam, name)): Path<(i64, String)>) -> Response {
    if name.contains("..") || name.contains('/') || name.contains('\\') {
        return (StatusCode::BAD_REQUEST, "bad name").into_response();
    }
    let g = s.inner.lock().unwrap();
    let path = g.snapshots_dir.join(cam.to_string()).join(&name);
    match std::fs::read(&path) {
        Ok(bytes) => ([(header::CONTENT_TYPE, "image/jpeg")], bytes).into_response(),
        Err(_) => (StatusCode::NOT_FOUND, "no such snapshot").into_response(),
    }
}
async fn stream_mjpeg() -> Response {
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Vec<u8>, std::io::Error>>(8);
    tokio::spawn(async move {
        let mut src = SyntheticSource::new(0);
        while let Some(frame) = src.next_frame() {
            let chunk = mjpeg_chunk(&encode_jpeg(&frame.image, 80));
            if tx.send(Ok(chunk)).await.is_err() { break; }
            tokio::time::sleep(Duration::from_millis(42)).await;
        }
    });
    let body = Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(rx));
    Response::builder()
        .header(header::CONTENT_TYPE, "multipart/x-mixed-replace; boundary=frame")
        .body(body).unwrap()
}
async fn index() -> Html<&'static str> {
    Html("<!doctype html><title>IBVAP-rs</title><h1>IBVAP-rs</h1>\
          <p>Phase 1 server. Dashboard port decision: serve Python static/ \
          as-is in Phase 1 follow-up; API at /status.</p>\
          <img src=\"/stream\" style=\"max-width:960px\">")
}
async fn stub_list() -> Json<Value> { ok(json!([])) }
async fn stub_accepted(Json(_b): Json<Value>) -> (StatusCode, Json<Value>) {
    accepted(json!({"ok": true, "phase": 1, "stub": true}))
}
async fn layout(State(s): State<AppState>, Json(b): Json<Value>) -> (StatusCode, Json<Value>) {
    s.inner.lock().unwrap().layout = b;
    accepted(json!({"ok": true}))
}
async fn switch_model(State(s): State<AppState>, Json(b): Json<Value>) -> (StatusCode, Json<Value>) {
    if let Some(name) = b.get("name").and_then(|v| v.as_str()) {
        s.inner.lock().unwrap().active_model = name.to_string();
    }
    accepted(json!({"ok": true, "active": s.inner.lock().unwrap().active_model}))
}
async fn get_streams(State(s): State<AppState>) -> Json<Value> {
    ok(json!({"streams": s.inner.lock().unwrap().streams}))
}
async fn post_streams(State(s): State<AppState>, Json(b): Json<Value>) -> (StatusCode, Json<Value>) {
    s.inner.lock().unwrap().streams.push(b);
    accepted(json!({"ok": true}))
}
async fn delete_stream(State(s): State<AppState>, Path(id): Path<String>) -> (StatusCode, Json<Value>) {
    let mut g = s.inner.lock().unwrap();
    g.streams.retain(|v| v.get("cam_id").map(|c| c.to_string()) != Some(id.clone()));
    accepted(json!({"ok": true}))
}
async fn events(State(s): State<AppState>) -> Json<Value> {
    ok(json!({"events": s.inner.lock().unwrap().events}))
}
async fn ack_event(State(s): State<AppState>, Path(id): Path<String>) -> (StatusCode, Json<Value>) {
    let mut g = s.inner.lock().unwrap();
    for e in g.events.iter_mut() {
        if e.get("id").and_then(|v| v.as_str()) == Some(&id) { e["acked"] = json!(true); }
    }
    accepted(json!({"ok": true, "id": id}))
}
async fn shutdown() -> (StatusCode, Json<Value>) {
    tokio::spawn(async { tokio::time::sleep(Duration::from_millis(200)).await;
        std::process::exit(0); });
    accepted(json!({"ok": true, "shutting_down": true}))
}
async fn meta(Path(cam): Path<i64>) -> Json<Value> {
    ok(json!({"cam_id": cam, "live": true, "detections": [], "phase": 1}))
}
async fn cam_page(Path(cam): Path<i64>) -> Html<String> {
    Html(format!("<!doctype html><title>cam {cam}</title><img src=\"/stream/{cam}\">"))
}
async fn learn_pool() -> Json<Value> { ok(json!({"items": [], "phase": 1})) }
async fn evidence_recent() -> Json<Value> { ok(json!({"entries": [], "phase": 1})) }
async fn evidence_verify() -> Json<Value> {
    // Real chain check over zero entries; file-backed in Phase 3.
    ok(json!({"ok": ibvap_logic::verify_chain(&[]), "entries": 0}))
}
async fn mobile_info() -> Json<Value> {
    ok(json!({"ok": true, "intake_port": 8443, "phase": 1}))
}
async fn thumb_404() -> Response { (StatusCode::NOT_FOUND, "no thumb").into_response() }

fn router(state: AppState) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/monitor", get(index))
        .route("/status", get(status))
        .route("/devices", get(devices))
        .route("/cam/{cam_id}", get(cam_page))
        .route("/camera/{cam_id}", get(cam_page))
        .route("/meta/{cam_id}", get(meta))
        .route("/stream", get(stream_mjpeg))
        .route("/stream/{cam_id}", get(stream_mjpeg))
        .route("/snap/{cam_id}/{name}", get(snap_file))
        .route("/anpr_snap/{cam_id}/{name}", get(snap_file))
        .route("/face_snap/{cam_id}/{name}", get(snap_file))
        .route("/face_gallery_thumb/{name}", get(thumb_404))
        .route("/learn/thumb/{item_id}", get(thumb_404))
        .route("/api/models", get(models))
        .route("/api/fences", get(get_fences).post(post_fences))
        .route("/api/fences/{fence_id}", delete(delete_fence))
        .route("/api/snapshots", get(snapshots))
        .route("/api/anpr/results", get(stub_list))
        .route("/api/face/results", get(stub_list))
        .route("/api/face/gallery", get(stub_list))
        .route("/api/learn/pool", get(learn_pool))
        .route("/api/streams", get(get_streams).post(post_streams))
        .route("/api/mobile-info", get(mobile_info))
        .route("/api/evidence/recent", get(evidence_recent))
        .route("/api/evidence/verify", get(evidence_verify))
        .route("/api/events", get(events))
        .route("/api/events/export", get(events))
        .route("/api/events/stream", get(events))
        .route("/api/layout", post(layout))
        .route("/api/switch-model", post(switch_model))
        .route("/api/reconnect/{cam_id}", post(stub_accepted))
        .route("/api/streams/probe", post(stub_accepted))
        .route("/api/streams/discover", post(stub_accepted))
        .route("/api/learn/review", post(stub_accepted))
        .route("/api/learn/calibration", post(stub_accepted))
        .route("/api/learn/retrain", post(stub_accepted))
        .route("/api/shutdown", post(shutdown))
        .route("/api/events/{event_id}/ack", post(ack_event))
        .route("/api/streams/{cam_id}", delete(delete_stream))
        .with_state(state)
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str, default: &str| -> String {
        args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
            .unwrap_or_else(|| default.to_string())
    };
    let port: u16 = arg("--port", "8090").parse().unwrap_or(8090);
    let config_path = arg("--config", "config.yaml");
    let data_dir = std::path::PathBuf::from(arg("--data-dir", "data"));
    let models_dir = std::path::PathBuf::from(arg("--models-dir", "models"));
    let cfg = Config::load(std::path::Path::new(&config_path)).ok();
    let sections = cfg.as_ref().map(|c| c.sections()).unwrap_or_default();
    let fences_path = data_dir.join("fences.json");
    let fences: FenceFile = std::fs::read_to_string(&fences_path).ok()
        .and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    let token = std::env::var("IBVAP_TOKEN").ok().filter(|t| !t.is_empty());
    let state = AppState {
        token,
        inner: Arc::new(Mutex::new(Inner {
            started: Instant::now(), fences, fences_path,
            config_sections: sections, layout: json!({}), streams: vec![],
            events: vec![], snapshots_dir: data_dir.join("snapshots"),
            models_dir, active_model: "yolo26n".into(), frame_seq: 0,
        })),
    };
    let _ = &state.token; // token middleware: Phase 1 follow-up, env-gated
    let app = router(state);
    let addr = format!("0.0.0.0:{port}");
    println!("ibvap-rs server listening on {addr} (config sections: {})",
             cfg.map(|c| c.sections().len()).unwrap_or(0));
    let listener = tokio::net::TcpListener::bind(&addr).await.expect("bind");
    axum::serve(listener, app).await.expect("serve");
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn router_builds() {
        let state = AppState { token: None, inner: Arc::new(Mutex::new(Inner {
            started: Instant::now(), fences: FenceFile::default(),
            fences_path: "data/fences.json".into(), config_sections: vec![],
            layout: json!({}), streams: vec![], events: vec![],
            snapshots_dir: "data/snapshots".into(), models_dir: "models".into(),
            active_model: "yolo26n".into(), frame_seq: 0 })) };
        let _ = router(state);
    }
}
