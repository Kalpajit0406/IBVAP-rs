//! IBVAP-rs server: axum implementation of the Python API contract
//! (server.py). JSON API handlers live in `api.rs`; file/stream/page routes
//! in `media.rs`. Subsystems that are not wired to a live inference pipeline
//! report `{"enabled": false}` rather than synthetic values.
mod api;
mod clips_wl;
mod media;
mod runtime;
mod svc;
mod ws_routes;

use axum::{
    extract::{ConnectInfo, Request, State},
    http::{Method, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Json, Response},
    routing::{delete, get, post},
    Router,
};
use ibvap_core::{Config, FenceFile};
use ibvap_logic::{EvidenceChain, EventStore};
use serde_json::{json, Value};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const WRITE_DENIED: &str = "write access denied — send the API token in the \
X-IBVAP-Token header (see data/api_token on the server)";

#[derive(Clone)]
pub struct AppState {
    pub inner: Arc<Mutex<Inner>>,
    pub runtime: Arc<runtime::RuntimeHub>,
    pub static_dir: Option<PathBuf>,
    pub token: String,
    pub require_token: bool,
    pub allow_loopback: bool,
}

pub struct Inner {
    pub started: Instant,
    pub cfg_json: Value,
    pub fences: FenceFile,
    pub fences_path: PathBuf,
    pub layout: Value,
    pub streams: Vec<Value>,
    pub streams_path: PathBuf,
    pub snapshots_dir: PathBuf,
    pub anpr_dir: PathBuf,
    pub face_dir: PathBuf,
    pub face_gallery: PathBuf,
    pub face_thumbs: PathBuf,
    pub learn_pool: PathBuf,
    pub models_dir: PathBuf,
    pub registry_path: PathBuf,
    pub weapon_registry_path: PathBuf,
    pub active_model: String,
    pub switch_target: Option<String>,
    pub store: Option<EventStore>,
    pub chain: EvidenceChain,
    pub http_port: u16,
    pub https_port: u16,
    pub lan_phone_intake: bool,
    pub last_train: Value,
    pub frame_seq: u64,
    pub shutdown: bool,
}

pub fn now_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn load_json(path: &std::path::Path) -> Option<Value> {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
}

/// Atomic write: temp file in the same directory then rename.
pub fn atomic_write(path: &std::path::Path, text: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)
}

/// Python `Path.with_suffix(".tmp")`: replaces the last suffix.
pub fn tmp_sibling(path: &std::path::Path) -> std::path::PathBuf {
    path.with_extension("tmp")
}

pub fn bad(msg: impl Into<String>) -> (StatusCode, Json<Value>) {
    (StatusCode::BAD_REQUEST, Json(json!({ "error": msg.into() })))
}

pub fn err(status: StatusCode, msg: impl Into<String>) -> (StatusCode, Json<Value>) {
    (status, Json(json!({ "error": msg.into() })))
}

impl Inner {
    pub fn cfg<'a>(&'a self, path: &[&str]) -> Option<&'a Value> {
        let mut cur = &self.cfg_json;
        for p in path {
            cur = cur.get(*p)?;
        }
        Some(cur)
    }
    pub fn cfg_str(&self, path: &[&str], default: &str) -> String {
        self.cfg(path)
            .and_then(|v| v.as_str())
            .unwrap_or(default)
            .to_string()
    }
    pub fn cfg_f64(&self, path: &[&str], default: f64) -> f64 {
        self.cfg(path).and_then(|v| v.as_f64()).unwrap_or(default)
    }
    pub fn cfg_bool(&self, path: &[&str], default: bool) -> bool {
        self.cfg(path).and_then(|v| v.as_bool()).unwrap_or(default)
    }
}

fn token_chars() -> &'static [u8] {
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
}

/// 32 random bytes as URL-safe base64 without padding (43 chars).
fn new_token() -> String {
    let mut buf = [0u8; 32];
    let _ = getrandom::getrandom(&mut buf);
    let alphabet = token_chars();
    let mut out = String::new();
    let mut i = 0;
    while i < buf.len() {
        let b0 = buf[i] as u32;
        let b1 = if i + 1 < buf.len() { buf[i + 1] as u32 } else { 0 };
        let b2 = if i + 2 < buf.len() { buf[i + 2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(alphabet[((n >> 18) & 63) as usize] as char);
        out.push(alphabet[((n >> 12) & 63) as usize] as char);
        if i + 1 < buf.len() {
            out.push(alphabet[((n >> 6) & 63) as usize] as char);
        }
        if i + 2 < buf.len() {
            out.push(alphabet[(n & 63) as usize] as char);
        }
        i += 3;
    }
    out
}

/// Python `_load_or_create_token`: reuse an existing token when it is at
/// least 24 chars, otherwise mint a new one and persist it with a newline.
pub fn load_or_create_token(path: &std::path::Path) -> String {
    if let Ok(text) = std::fs::read_to_string(path) {
        let t = text.trim().to_string();
        if t.len() >= 24 {
            return t;
        }
    }
    let token = new_token();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(path, format!("{token}\n"));
    token
}

fn constant_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for i in 0..a.len() {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

/// Port of `security.write_guard`: mutating `/api/*` requests need either a
/// loopback client (when `allow_loopback_writes`) or the API token header.
pub async fn write_guard(State(s): State<AppState>, req: Request, next: Next) -> Response {
    let m = req.method().clone();
    let mutating = matches!(
        m,
        Method::POST | Method::PUT | Method::PATCH | Method::DELETE
    );
    if mutating && req.uri().path().starts_with("/api/") && s.require_token {
        let loopback = req
            .extensions()
            .get::<ConnectInfo<SocketAddr>>()
            .map(|c| c.0.ip().is_loopback())
            .unwrap_or(false);
        let header_ok = req
            .headers()
            .get("x-ibvap-token")
            .and_then(|v| v.to_str().ok())
            .map(|t| constant_eq(t.trim(), &s.token))
            .unwrap_or(false);
        if !((loopback && s.allow_loopback) || header_ok) {
            return (StatusCode::UNAUTHORIZED, Json(json!({ "error": WRITE_DENIED }))).into_response();
        }
    }
    next.run(req).await
}

pub fn mosaic_value(mode: &str, mains: &[i64], ids: &[i64]) -> Value {
    let n = ids.len();
    let cols: i64 = if n == 1 {
        1
    } else if n <= 4 {
        2
    } else if n <= 9 {
        3
    } else {
        4
    };
    let rows: i64 = if n == 0 { 0 } else { (n as i64 + cols - 1) / cols };
    let (tw, th) = (480i64, 270i64);
    let mut tiles = Vec::new();
    if mode == "focus" && !mains.is_empty() {
        let m: Vec<i64> = mains.iter().copied().filter(|c| ids.contains(c)).take(4).collect();
        let mcols: i64 = if m.len() == 1 { 1 } else { 2 };
        let mrows: i64 = if m.len() <= 2 { 1 } else { 2 };
        let cw = tw * mcols;
        let ch = th * mrows;
        let strip_w = tw / 2;
        let rest: Vec<i64> = ids.iter().copied().filter(|c| !m.contains(c)).collect();
        let sth: i64 = if rest.is_empty() { 0 } else { (ch / rest.len() as i64).max(1) };
        let canvas = [
            cw + if rest.is_empty() { 0 } else { strip_w },
            ch.max(sth * rest.len() as i64),
        ];
        for (i, c) in m.iter().enumerate() {
            tiles.push(json!({"cam_id": c, "x": (i as i64 % mcols) * tw, "y": (i as i64 / mcols) * th, "w": tw, "h": th}));
        }
        for (i, c) in rest.iter().enumerate() {
            tiles.push(json!({"cam_id": c, "x": cw, "y": i as i64 * sth, "w": strip_w, "h": sth}));
        }
        return json!({
            "ids": ids, "cols": mcols, "tile": [tw, th], "mode": "focus", "mains": m,
            "canvas": canvas, "tiles": tiles
        });
    }
    let canvas = [cols * tw, rows.max(1) * th];
    for (i, c) in ids.iter().enumerate() {
        tiles.push(json!({
            "cam_id": c,
            "x": (i as i64 % cols) * tw,
            "y": (i as i64 / cols) * th,
            "w": tw, "h": th
        }));
    }
    json!({
        "ids": ids, "cols": cols, "tile": [tw, th], "mode": "grid", "mains": mains,
        "canvas": canvas, "tiles": tiles
    })
}

/// `[YYYYMMDD_HHMMSS]` in UTC.
pub fn utc_stamp(ts: f64) -> String {
    let secs = ts.floor() as i64;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (h, mi, s) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}{m:02}{d:02}_{h:02}{mi:02}{s:02}")
}

pub struct Launch {
    pub cfg_path: PathBuf,
    pub data_dir: PathBuf,
    pub models_dir: PathBuf,
    pub port: u16,
    pub https_port: u16,
    pub token: Option<String>,
    pub live_pipeline: bool,
    pub static_dir: Option<PathBuf>,
}

pub fn build_state(l: Launch) -> AppState {
    let cfg = Config::load(&l.cfg_path).ok();
    let cfg_json: Value = cfg
        .as_ref()
        .and_then(|c| serde_json::to_value(&c.raw).ok())
        .unwrap_or_else(|| json!({}));
    let get = |path: &[&str]| -> Option<Value> {
        let mut cur = &cfg_json;
        for p in path {
            cur = cur.get(*p)?;
        }
        Some(cur.clone())
    };
    let s_or = |path: &[&str], default: PathBuf| -> PathBuf {
        get(path)
            .and_then(|v| v.as_str().map(str::to_string))
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or(default)
    };
    let b_or = |path: &[&str], default: bool| -> bool {
        get(path).and_then(|v| v.as_bool()).unwrap_or(default)
    };

    let token_file = s_or(&["security", "token_file"], l.data_dir.join("api_token"));
    let token = l
        .token
        .or_else(|| std::env::var("IBVAP_TOKEN").ok().filter(|t| !t.is_empty()))
        .unwrap_or_else(|| load_or_create_token(&token_file));
    let require_token = b_or(&["security", "require_token"], true);
    let allow_loopback = b_or(&["security", "allow_loopback_writes"], true);

    let fences_path = s_or(&["geofence", "store"], l.data_dir.join("fences.json"));
    let fences: FenceFile = load_json(&fences_path)
        .and_then(|v| serde_json::from_value(v).ok())
        .unwrap_or_default();

    let streams_path = l.data_dir.join("streams.json");
    let mut streams: Vec<Value> = match load_json(&streams_path) {
        Some(v) => v.get("streams").and_then(|s| s.as_array()).cloned().unwrap_or_default(),
        None => get(&["streams"]).and_then(|s| s.as_array().cloned()).unwrap_or_default(),
    };
    for (i, s) in streams.iter_mut().enumerate() {
        if s.get("id").and_then(|v| v.as_i64()).is_none() {
            s["id"] = json!(i as i64);
        }
    }
    streams.sort_by_key(|s| s.get("id").and_then(|v| v.as_i64()).unwrap_or(0));

    let db_path = get(&["evidence", "db_path"])
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_else(|| l.data_dir.join("events.db").to_string_lossy().into_owned());
    let store = EventStore::open(&db_path, get(&["site"]).as_ref()).ok();
    let chain_path = s_or(&["evidence", "hash_chain_path"], l.data_dir.join("hash_chain.jsonl"));

    let models_dir = l.models_dir.clone();
    let face_root = s_or(&["face", "model_root"], models_dir.join("face"));
    let active_model = get(&["model", "name"])
        .and_then(|v| v.as_str().map(str::to_string))
        .or_else(|| get(&["model", "weights"]).and_then(|v| v.as_str().map(stem)))
        .unwrap_or_else(|| "yolo26n".to_string());
    let lan_phone_intake = get(&["cctv", "ingest", "lan_phone_intake"])
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let snapshots_dir = s_or(&["snapshots", "dir"], l.data_dir.join("snapshots"));
    let anpr_dir = s_or(&["anpr_results", "dir"], l.data_dir.join("anpr_results"));
    let face_dir = s_or(&["face", "dir"], l.data_dir.join("face_results"));
    let face_gallery = s_or(&["face", "gallery"], face_root.join("gallery.json"));
    let learn_pool = s_or(&["learning", "paths", "pool"], l.data_dir.join("learning"));
    let registry_path = s_or(&["model", "registry"], models_dir.join("registry.json"));

    let watchlists_path = s_or(&["watchlists", "store"], l.data_dir.join("watchlists.json"));
    let clips_dir = s_or(&["clips", "dir"], l.data_dir.join("clips"));
    let runtime = runtime::RuntimeHub::new(watchlists_path, clips_dir);
    if l.live_pipeline {
        let store_live = EventStore::open(&db_path, get(&["site"]).as_ref()).ok();
        if let Some(st_live) = store_live {
            let rt_bg = runtime.clone();
            let cfg_bg = cfg_json.clone();
            let data_bg = l.data_dir.clone();
            let models_bg = models_dir.clone();
            let fences_bg = fences.fences.clone();
            let chain_bg = chain_path.clone();
            let streams_bg = streams.clone();
            if let Err(e) = std::thread::Builder::new()
                .name("ibvap-model-loader".into())
                .spawn(move || {
                    rt_bg.start_live_pipeline(
                        &cfg_bg,
                        &data_bg,
                        &models_bg,
                        fences_bg,
                        st_live,
                        chain_bg,
                        &streams_bg,
                    );
                })
            {
                eprintln!("ibvap-server: model loader thread failed to start: {e}");
            }
        }
    }

    AppState {
        inner: Arc::new(Mutex::new(Inner {
            started: Instant::now(),
            cfg_json,
            fences,
            fences_path,
            layout: json!({"mode": "grid", "mains": []}),
            streams,
            streams_path,
            snapshots_dir,
            anpr_dir,
            face_dir,
            face_gallery,
            face_thumbs: face_root.join("thumbs"),
            learn_pool,
            registry_path,
            weapon_registry_path: models_dir.join("weapon_registry.json"),
            models_dir,
            active_model,
            switch_target: None,
            store,
            chain: EvidenceChain::new(chain_path),
            http_port: l.port,
            https_port: l.https_port,
            lan_phone_intake,
            last_train: json!({"state": "idle"}),
            frame_seq: 0,
            shutdown: false,
        })),
        runtime,
        static_dir: l.static_dir,
        token,
        require_token,
        allow_loopback,
    }
}

pub fn stem(s: &str) -> String {
    std::path::Path::new(s)
        .file_stem()
        .map(|x| x.to_string_lossy().into_owned())
        .unwrap_or_else(|| s.to_string())
}

pub fn router(state: AppState) -> Router {
    let guard = middleware::from_fn_with_state(state.clone(), write_guard);
    Router::new()
        .route("/", get(media::index))
        .route("/monitor", get(media::monitor))
        .route("/status", get(api::status))
        .route("/devices", get(api::devices))
        .route("/cam/{cam_id}", get(media::cam_page))
        .route("/camera/{cam_id}", get(media::cam_page))
        .route("/meta/{cam_id}", get(api::meta))
        .route("/stream", get(media::stream_mosaic))
        .route("/stream/mjpeg", get(media::stream_mjpeg_all))
        .route("/stream/{cam_id}", get(media::stream_mjpeg_cam))
        .route("/snap/{cam_id}/{name}", get(media::snap_file))
        .route("/anpr_snap/{cam_id}/{name}", get(media::anpr_snap_file))
        .route("/face_snap/{cam_id}/{name}", get(media::face_snap_file))
        .route("/face_gallery_thumb/{name}", get(media::face_gallery_thumb))
        .route("/learn/thumb/{item_id}", get(media::learn_thumb))
        .route("/api/models", get(api::models))
        .route("/api/fences", get(api::get_fences).post(api::post_fences))
        .route("/api/fences/{fence_id}", delete(api::delete_fence))
        .route("/api/snapshots", get(media::snapshots_list))
        .route("/api/anpr/results", get(media::anpr_results))
        .route("/api/face/results", get(media::face_results))
        .route("/api/face/gallery", get(media::face_gallery))
        .route("/api/learn/pool", get(api::learn_pool))
        .route("/api/streams", get(api::get_streams).post(api::post_streams).put(api::post_streams))
        .route("/api/mobile-info", get(api::mobile_info))
        .route("/api/evidence/recent", get(api::evidence_recent))
        .route("/api/evidence/verify", get(api::evidence_verify))
        .route("/api/events", get(api::events))
        .route("/api/events/export", get(api::events_export))
        .route("/api/events/stream", get(api::events_stream))
        .route("/api/layout", post(api::layout))
        .route("/api/switch-model", post(api::switch_model))
        .route("/api/reconnect/{cam_id}", post(api::reconnect))
        .route("/api/streams/probe", post(api::streams_probe))
        .route("/api/streams/discover", post(api::streams_discover))
        .route("/api/learn/review", post(api::learn_review))
        .route("/api/learn/calibration", post(api::learn_calibration))
        .route("/api/learn/retrain", post(api::learn_retrain))
        .route("/api/shutdown", post(api::shutdown))
        .route("/api/events/{event_id}/ack", post(api::ack_event))
        .route(
            "/api/streams/{cam_id}",
            delete(api::delete_stream)
                .post(api::update_stream)
                .put(api::update_stream),
        )
        .route("/ws/live", get(ws_routes::ws_live))
        .route("/ws/camera/{cam_id}", get(ws_routes::ws_camera))
        .route("/api/watchlists", get(clips_wl::get_watchlists).post(clips_wl::post_watchlist))
        .route("/api/watchlists/{id}", delete(clips_wl::delete_watchlist))
        .route("/api/clips", get(clips_wl::list_clips))
        .route("/clips/{cam_id}/{file}", get(clips_wl::serve_clip))
        .route("/api/health", get(clips_wl::health))
        .layer(guard)
        .with_state(state)
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str, default: &str| -> String {
        args.windows(2)
            .find(|w| w[0] == name)
            .map(|w| w[1].clone())
            .unwrap_or_else(|| default.to_string())
    };
    let has_flag = |flag: &str| args.iter().any(|a| a == flag);
    let port: u16 = arg("--port", "8090").parse().unwrap_or(8090);
    let https_port: u16 = arg("--https-port", "8443").parse().unwrap_or(8443);
    let static_dir = args
        .windows(2)
        .find(|w| w[0] == "--static-dir")
        .map(|w| PathBuf::from(&w[1]));
    let launch = Launch {
        cfg_path: PathBuf::from(arg("--config", "config.yaml")),
        data_dir: PathBuf::from(arg("--data-dir", "data")),
        models_dir: PathBuf::from(arg("--models-dir", "models")),
        port,
        https_port,
        token: None,
        live_pipeline: !has_flag("--no-pipeline"),
        static_dir,
    };
    let cfg_path = launch.cfg_path.clone();
    let state = build_state(launch);
    let app = router(state.clone());

    if has_flag("--service") {
        svc::set_desired_state_running();
        if let Err(e) = std::thread::Builder::new()
            .name("ibvap-service-dispatcher".into())
            .spawn(move || {
                if let Err(e) = svc::run_dispatcher("IBVAPServer") {
                    eprintln!("ibvap-server: service dispatcher: {e}");
                }
            })
        {
            eprintln!("ibvap-server: service dispatcher thread failed to start: {e}");
        }
    }

    if https_port > 0 {
        let (cert_dir, lan_ip) = {
            let g = state.inner.lock().unwrap();
            (
                PathBuf::from(g.cfg_str(&["cctv", "ingest", "cert_dir"], "certs")),
                runtime::effective_lan_ip(&g.cfg_str(&["cctv", "ingest", "lan_ip"], "127.0.0.1")),
            )
        };
        let app_tls = app.clone();
        tokio::spawn(async move {
            ws_routes::spawn_https_phone_server(app_tls, https_port, cert_dir, lan_ip).await;
        });
    }

    let addr = format!("0.0.0.0:{port}");
    let have_cfg = cfg_path.exists();
    println!(
        "ibvap-rs server listening on {addr} (config: {}, service: {})",
        if have_cfg { cfg_path.display().to_string() } else { "none — using defaults".into() },
        has_flag("--service")
    );
    let listener = tokio::net::TcpListener::bind(&addr).await.expect("bind");
    let shutdown = async {
        loop {
            if svc::stop_requested() {
                println!("ibvap-server: service stop requested; shutting down");
                break;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    };
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown)
    .await
    .expect("serve");
    println!("ibvap-server: stopping capture workers and pipeline");
    state.runtime.shutdown();
    svc::mark_server_stopped();
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{header, Request};
    use tower::ServiceExt;

    fn test_state(tag: &str) -> (AppState, PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "ibvap-rs-test-{tag}-{}-{}",
            std::process::id(),
            now_s() as u64
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let data_dir = dir.join("data");
        let state = build_state(Launch {
            cfg_path: dir.join("missing.yaml"),
            data_dir,
            models_dir: dir.join("models"),
            port: 0,
            https_port: 8443,
            token: Some("test-token-0123456789abcdefghij".into()),
            live_pipeline: false,
            static_dir: None,
        });
        (state, dir)
    }

    async fn call(app: &Router, method: &str, uri: &str, token: Option<&str>, body: Option<Value>) -> (StatusCode, Value) {
        let mut req = Request::builder()
            .method(method)
            .uri(uri)
            .header(header::CONTENT_TYPE, "application/json");
        if let Some(t) = token {
            req = req.header("x-ibvap-token", t);
        }
        let body = match body {
            Some(v) => Body::from(v.to_string()),
            None => Body::empty(),
        };
        let resp = app.clone().oneshot(req.body(body).unwrap()).await.unwrap();
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let v = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        (status, v)
    }

    #[test]
    fn token_file_roundtrip() {
        let dir = std::env::temp_dir().join(format!("ibvap-tok-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let p = dir.join("api_token");
        let t1 = load_or_create_token(&p);
        assert!(t1.len() >= 24);
        assert_eq!(load_or_create_token(&p), t1);
        assert_eq!(std::fs::read_to_string(&p).unwrap(), format!("{t1}\n"));
        std::fs::write(&p, "short").unwrap();
        let t2 = load_or_create_token(&p);
        assert!(t2.len() >= 24);
    }

    #[test]
    fn utc_stamp_format() {
        assert_eq!(utc_stamp(0.0), "19700101_000000");
        assert_eq!(utc_stamp(1_787_508_291.0), "20260823_180451");
    }

    #[tokio::test]
    async fn write_guard_requires_token() {
        let (state, _dir) = test_state("guard");
        let app = router(state.clone());
        // GET is open.
        let (st, _) = call(&app, "GET", "/status", None, None).await;
        assert_eq!(st, StatusCode::OK);
        // POST /api/* without a token and without loopback ConnectInfo -> 401.
        let (st, v) = call(&app, "POST", "/api/layout", None, Some(json!({"mode": "grid"}))).await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);
        assert_eq!(v["error"], WRITE_DENIED);
        // Wrong token -> 401.
        let (st, _) = call(&app, "POST", "/api/layout", Some("nope"), Some(json!({"mode": "grid"}))).await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);
        // Correct token -> 202.
        let (st, v) = call(&app, "POST", "/api/layout", Some("test-token-0123456789abcdefghij"), Some(json!({"mode": "grid"}))).await;
        assert_eq!(st, StatusCode::ACCEPTED);
        assert_eq!(v["layout"]["mode"], "grid");
    }

    #[tokio::test]
    async fn fences_roundtrip_unknown_keys() {
        let (state, _dir) = test_state("fences");
        let tok = Some("test-token-0123456789abcdefghij");
        let app = router(state.clone());
        let (st, _) = call(&app, "GET", "/api/fences", None, None).await;
        assert_eq!(st, StatusCode::OK);
        // Invalid set -> 400 with errors list.
        let (st, v) = call(&app, "POST", "/api/fences", tok, Some(json!({"fences": [{"kind": "polygon", "points": [[0,0],[1,0]]}]}))).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert!(!v["errors"].as_array().unwrap().is_empty());
        // Missing fences list -> exact Python error.
        let (st, v) = call(&app, "POST", "/api/fences", tok, Some(json!({}))).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(v["errors"][0], "body must be {\"fences\": [...]}");
        // Valid set with unknown keys round-trips to disk and back.
        let fence = json!({
            "cam_id": 0, "kind": "polygon", "points": [[0.1,0.1],[0.9,0.1],[0.9,0.9]],
            "label": "Gate", "future_field": {"x": 1}
        });
        let (st, v) = call(&app, "POST", "/api/fences", tok, Some(json!({"fences": [fence], "_comment": "keep me"}))).await;
        assert_eq!(st, StatusCode::ACCEPTED);
        assert_eq!(v["saved"], 1);
        let (_, v) = call(&app, "GET", "/api/fences?cam_id=0", None, None).await;
        let f = &v["fences"][0];
        assert_eq!(f["label"], "Gate");
        assert_eq!(f["future_field"]["x"], 1);
        assert_eq!(f["direction"], "both");
        assert_eq!(f["targets"][0], "any");
        assert_eq!(f["severity"], "Critical");
        assert!(f["id"].as_str().unwrap().starts_with("f_"));
        let raw = load_json(&state.inner.lock().unwrap().fences_path).unwrap();
        assert_eq!(raw["_comment"], "keep me");
        assert_eq!(raw["fences"][0]["future_field"]["x"], 1);
        // Filter excludes other cams.
        let (_, v) = call(&app, "GET", "/api/fences?cam_id=3", None, None).await;
        assert_eq!(v["fences"].as_array().unwrap().len(), 0);
        // Delete.
        let id = f["id"].as_str().unwrap().to_string();
        let (st, v) = call(&app, "DELETE", &format!("/api/fences/{id}"), tok, None).await;
        assert_eq!(st, StatusCode::ACCEPTED);
        assert_eq!(v["deleted"], id);
        let (_, v) = call(&app, "GET", "/api/fences", None, None).await;
        assert_eq!(v["fences"].as_array().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn layout_streams_and_models() {
        let (state, dir) = test_state("routes");
        let tok = Some("test-token-0123456789abcdefghij");
        let app = router(state.clone());
        // Layout validation.
        let (st, v) = call(&app, "POST", "/api/layout", tok, Some(json!({"mode": "bogus"}))).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(v["error"], "mode: grid|focus");
        let (st, v) = call(&app, "POST", "/api/layout", tok, Some(json!({"mode": "focus", "mains": "x"}))).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(v["error"], "mains: list[int]");
        let (st, v) = call(&app, "POST", "/api/layout", tok, Some(json!({"mode": "focus", "mains": [1, 0, 2, 3, 4]}))).await;
        assert_eq!(st, StatusCode::ACCEPTED);
        assert_eq!(v["layout"]["mains"].as_array().unwrap().len(), 4);
        // Mosaic cols/focus geometry.
        let ids = [0, 1, 2, 3, 4];
        assert_eq!(mosaic_value("grid", &[], &ids)["cols"], 3);
        let focus = mosaic_value("focus", &[1, 2], &ids);
        assert_eq!(focus["cols"], 2);
        assert_eq!(focus["tiles"].as_array().unwrap().len(), 5);
        assert_eq!(focus["tiles"][2]["w"], json!(240));
        // Streams CRUD with id assignment + redaction.
        let (st, v) = call(&app, "POST", "/api/streams", tok, Some(json!({"url": "ws", "name": "One"}))).await;
        assert_eq!(st, StatusCode::ACCEPTED);
        assert_eq!(v["saved"]["id"], 0);
        let (st, v) = call(&app, "POST", "/api/streams", tok, Some(json!({"url": "rtsp://u:p@10.0.0.5:554/s"}))).await;
        assert_eq!(st, StatusCode::ACCEPTED);
        assert_eq!(v["saved"]["id"], 1);
        assert_eq!(v["saved"]["name"], "CAM-02");
        let (_, v) = call(&app, "GET", "/api/streams", None, None).await;
        let s = &v["streams"][1];
        assert!(s["raw_url"].as_str().unwrap().contains("u:p@"));
        assert!(!s["url"].as_str().unwrap().contains("p@"));
        assert_eq!(s["type"], "rtsp");
        assert!(v["streams"][0]["phone_url"].as_str().unwrap().starts_with("https://"));
        assert!(v["streams"][0]["phone_url"].as_str().unwrap().ends_with(":8443/cam/0"));
        assert!(std::fs::read_to_string(dir.join("data/streams.json")).unwrap().contains("streams"));
        let (st, v) = call(&app, "DELETE", "/api/streams/1", tok, None).await;
        assert_eq!(st, StatusCode::ACCEPTED);
        assert_eq!(v["deleted"], 1);
        assert_eq!(v["configured"], true);
        let (st, _) = call(&app, "DELETE", "/api/streams/9", tok, None).await;
        assert_eq!(st, StatusCode::NOT_FOUND);
        // Models: unknown profile error.
        let (st, v) = call(&app, "POST", "/api/switch-model", tok, Some(json!({"profile": "nope"}))).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(v["error"], "Unknown profile 'nope'. Valid profiles: []");
        // Mobile info + probe.
        let (_, v) = call(&app, "GET", "/api/mobile-info", None, None).await;
        assert_eq!(v["https_port"], 8443);
        let (st, v) = call(&app, "POST", "/api/streams/probe", tok, Some(json!({}))).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(v["error"], "URL is required");
        let (st, v) = call(&app, "POST", "/api/streams/probe", tok, Some(json!({"url": "ws"}))).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["ok"], true);
        assert_eq!(v["width"], 0);
        assert_eq!(v["latency_ms"], 0.0);
    }

    #[tokio::test]
    async fn events_learning_evidence() {
        let (state, _dir) = test_state("events");
        let tok = Some("test-token-0123456789abcdefghij");
        // Seed a real event + chain record through the store.
        {
            let g = state.inner.lock().unwrap();
            let st = g.store.as_ref().unwrap();
            let id = st.log(0, "Critical", 0.91, 2, 1, &json!({"zone": "Gate"}), None, "intrusion").unwrap();
            assert!(!id.is_empty());
        }
        let app = router(state.clone());
        let (_, v) = call(&app, "GET", "/api/events?limit=10", None, None).await;
        assert_eq!(v["events"].as_array().unwrap().len(), 1);
        assert_eq!(v["events"][0]["category"], "intrusion");
        assert_eq!(v["counts"]["Breach"], 1);
        let id = v["events"][0]["event_id"].as_str().unwrap().to_string();
        // Ack validation.
        let (st, v) = call(&app, "POST", &format!("/api/events/{id}/ack"), tok, Some(json!({}))).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(v["error"], "operator is required");
        let (st, _) = call(&app, "POST", "/api/events/NOPE/ack", tok, Some(json!({"operator": "ana"}))).await;
        assert_eq!(st, StatusCode::NOT_FOUND);
        let (st, v) = call(&app, "POST", &format!("/api/events/{id}/ack"), tok, Some(json!({"operator": "ana", "note": "ok"}))).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["ok"], true);
        assert_eq!(v["event"]["acked_by"], "ana");
        // Ack is write-once: second ack keeps first operator.
        let (_, v) = call(&app, "POST", &format!("/api/events/{id}/ack"), tok, Some(json!({"operator": "bob"}))).await;
        assert_eq!(v["event"]["acked_by"], "ana");
        // Evidence: chain got the ack record; verify + recent.
        let (_, v) = call(&app, "GET", "/api/evidence/verify", None, None).await;
        assert_eq!(v["ok"], true);
        assert_eq!(v["records"], 1);
        let (_, v) = call(&app, "GET", "/api/evidence/recent?limit=5", None, None).await;
        assert_eq!(v["records"][0]["event"]["type"], "ack");
        // Export CSV header.
        let resp = app.clone().oneshot(Request::builder().uri("/api/events/export").body(Body::empty()).unwrap()).await.unwrap();
        assert!(resp.headers()[header::CONTENT_TYPE].to_str().unwrap().starts_with("text/csv"));
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.starts_with("event_id,ts_utc,site_id,post_name,cam_id"));
        assert!(text.contains(&id));
        let (_, v) = call(&app, "GET", "/api/events/export?fmt=json", None, None).await;
        assert_eq!(v["count"], 1);
        // Learning review validation + persistence.
        let (st, v) = call(&app, "POST", "/api/learn/review", tok, Some(json!({"id": "bad id!", "verdict": "nope"}))).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert!(v["errors"].as_array().unwrap().len() >= 2);
        // Seed item_1 in manifest so learn_pool surfaces it with its review verdict.
        {
            let pool = state.inner.lock().unwrap().learn_pool.clone();
            std::fs::create_dir_all(&pool).unwrap();
            std::fs::write(pool.join("manifest.jsonl"), "{\"id\":\"item_1\",\"ts\":1.0}\n").unwrap();
        }
        let (st, v) = call(&app, "POST", "/api/learn/review", tok, Some(json!({"id": "item_1", "verdict": "keep"}))).await;
        assert_eq!(st, StatusCode::ACCEPTED);
        assert_eq!(v["reviewed"], "item_1");
        let (_, v) = call(&app, "GET", "/api/learn/pool?status=keep", None, None).await;
        assert_eq!(v["counts"]["keep"], 1);
        // Retrain validation.
        let (st, v) = call(&app, "POST", "/api/learn/retrain", tok, Some(json!({"mode": "nope"}))).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(v["error"], "mode: detector|posture|anpr|thermal|weapon");
    }

    #[tokio::test]
    async fn watchlists_clips_health_and_embedded_pages() {
        let (state, _dir) = test_state("new_routes");
        let tok = Some("test-token-0123456789abcdefghij");
        let app = router(state.clone());
        // Embedded monitor & camera pages render directly with zero external static folder.
        let resp = app.clone().oneshot(Request::builder().uri("/monitor").body(Body::empty()).unwrap()).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        assert!(String::from_utf8_lossy(&bytes).contains("Command Monitor"));
        let resp = app.clone().oneshot(Request::builder().uri("/cam/2").body(Body::empty()).unwrap()).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        assert!(String::from_utf8_lossy(&bytes).contains("CAM_ID"));
        // Watchlists CRUD
        let (st, v) = call(&app, "POST", "/api/watchlists", tok, Some(json!({"kind": "plate_bolo", "value": "mh-12 ab 9999", "label": "Stolen"}))).await;
        assert_eq!(st, StatusCode::ACCEPTED);
        assert_eq!(v["saved"]["value"], "MH12AB9999");
        let wid = v["saved"]["id"].as_str().unwrap().to_string();
        let (_, v) = call(&app, "GET", "/api/watchlists", None, None).await;
        assert_eq!(v["entries"].as_array().unwrap().len(), 1);
        let (st, _) = call(&app, "DELETE", &format!("/api/watchlists/{wid}"), tok, None).await;
        assert_eq!(st, StatusCode::ACCEPTED);
        // Health & clips
        let (st, v) = call(&app, "GET", "/api/health", None, None).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["ok"], true);
        let (st, v) = call(&app, "GET", "/api/clips", None, None).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["count"], 0);
    }

    #[tokio::test]
    async fn model_profiles_registry_and_switch_resolution() {
        let (state, _dir) = test_state("model_resolution");
        let tok = Some("test-token-0123456789abcdefghij");
        let models_dir = state.inner.lock().unwrap().models_dir.clone();
        std::fs::create_dir_all(&models_dir).unwrap();
        std::fs::write(models_dir.join("yolo26n.onnx"), b"stub").unwrap();
        std::fs::write(models_dir.join("ft.onnx"), b"stub").unwrap();
        {
            let mut g = state.inner.lock().unwrap();
            g.cfg_json = json!({
                "model_profiles": {
                    "nano": {"label": "Nano", "det_weights": "yolo26n.onnx", "max_batch": 4}
                }
            });
            g.registry_path = models_dir.join("registry.json");
            std::fs::write(
                &g.registry_path,
                r#"[{"name":"thermal_x","weights":"models/ft.onnx","label":"Thermal","base_mAP":{"mAP50":0.61,"mAP50_95":0.36},"ft_mAP":{"mAP50":0.84,"mAP50_95":0.52},"delta":0.16,"kind":"thermal","dataset":"LLVIP","created":1.0}]"#,
            )
            .unwrap();
        }
        let app = router(state.clone());
        let (st, v) = call(&app, "GET", "/api/models", None, None).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["profiles"]["nano"]["weights"], "yolo26n.onnx");
        assert_eq!(v["profiles"]["nano"]["configured"], true);
        assert_eq!(v["profiles"]["thermal_x"]["ref"], true);
        assert_eq!(v["profiles"]["thermal_x"]["base_mAP"], json!(0.36));
        assert_eq!(v["profiles"]["thermal_x"]["ft_mAP"], json!(0.52));
        assert_eq!(v["profiles"]["thermal_x"]["delta"], json!(0.16));

        // Configured profile resolves `det_weights`, then reaches runtime swap.
        let (st, v) = call(
            &app,
            "POST",
            "/api/switch-model",
            tok,
            Some(json!({"profile": "NANO"})),
        )
        .await;
        assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
        assert!(v["error"].as_str().unwrap().contains("no live inference pipeline"));

        // Registry `weights_ref` resolves `models/...` into models_dir.
        let (st, v) = call(
            &app,
            "POST",
            "/api/switch-model",
            tok,
            Some(json!({"weights_ref": "thermal_x"})),
        )
        .await;
        assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
        assert!(v["error"].as_str().unwrap().contains("no live inference pipeline"));

        // Missing file is a named 400 instead of a queued fake switch.
        let (st, v) = call(
            &app,
            "POST",
            "/api/switch-model",
            tok,
            Some(json!({"weights": "does-not-exist.onnx"})),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert!(v["error"].as_str().unwrap().contains("weights file not found"));
        let (st, v) = call(
            &app,
            "POST",
            "/api/switch-model",
            tok,
            Some(json!({"weights_ref": "missing"})),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert!(v["error"].as_str().unwrap().contains("Unknown weights_ref"));
    }

    #[tokio::test]
    async fn status_calibration_retrain_validation_and_forwarding() {
        let (state, _dir) = test_state("calib_status");
        let tok = Some("test-token-0123456789abcdefghij");
        let app = router(state.clone());

        let (st, v) = call(&app, "GET", "/status", None, None).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["buffered_bgr"], json!({}));
        assert!(v["mosaic"]["tiles"].is_array());
        assert!(v["learning"]["calibration"]["enabled"].is_boolean());

        let (st, v) = call(
            &app,
            "POST",
            "/api/learn/calibration",
            tok,
            Some(json!({"action": "bogus"})),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(v["errors"][0], "action: reset|freeze|unfreeze|set");
        let (st, v) = call(
            &app,
            "POST",
            "/api/learn/calibration",
            tok,
            Some(json!({"action": "set", "person_delta": "x", "cam_id": "abc"})),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        let errs = v["errors"].as_array().unwrap();
        assert!(errs.iter().any(|e| e == "person_delta: number"));
        assert!(errs.iter().any(|e| e == "cam_id: int or null"));
        let (st, v) = call(
            &app,
            "POST",
            "/api/learn/calibration",
            tok,
            Some(json!({"action": "set", "cam_id": 0, "person_delta": 0.1})),
        )
        .await;
        assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
        assert!(v["error"].as_str().unwrap().contains("no live inference pipeline"));

        let (st, v) = call(
            &app,
            "POST",
            "/api/learn/retrain",
            tok,
            Some(json!({"mode": "anpr", "target": "bogus"})),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(v["errors"][0], "target must be detector or ocr");
        let (st, _v) = call(
            &app,
            "POST",
            "/api/learn/retrain",
            tok,
            Some(json!({"epochs": 0})),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        // Missing mode defaults to detector; absent training script is a named 503.
        let (st, v) = call(&app, "POST", "/api/learn/retrain", tok, Some(json!({}))).await;
        assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
        assert!(v["error"].as_str().unwrap().contains("training script not found"));
    }
}
