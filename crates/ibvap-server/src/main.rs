//! IBVAP-rs server: axum implementation of the Python API contract
//! (server.py). JSON API handlers live in `api.rs`; file/stream/page routes
//! in `media.rs`. Subsystems that are not wired to a live inference pipeline
//! report `{"enabled": false}` rather than synthetic values.
mod api;
mod clips_wl;
mod face_cfg;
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
use ibvap_logic::{EventStore, EvidenceChain};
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
    pub cfg_path: PathBuf,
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
    (
        StatusCode::BAD_REQUEST,
        Json(json!({ "error": msg.into() })),
    )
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
        let b1 = if i + 1 < buf.len() {
            buf[i + 1] as u32
        } else {
            0
        };
        let b2 = if i + 2 < buf.len() {
            buf[i + 2] as u32
        } else {
            0
        };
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
            return (
                StatusCode::UNAUTHORIZED,
                Json(json!({ "error": WRITE_DENIED })),
            )
                .into_response();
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
    let rows: i64 = if n == 0 {
        0
    } else {
        (n as i64 + cols - 1) / cols
    };
    let (tw, th) = (480i64, 270i64);
    let mut tiles = Vec::new();
    if mode == "focus" && !mains.is_empty() {
        let m: Vec<i64> = mains
            .iter()
            .copied()
            .filter(|c| ids.contains(c))
            .take(4)
            .collect();
        let mcols: i64 = if m.len() == 1 { 1 } else { 2 };
        let mrows: i64 = if m.len() <= 2 { 1 } else { 2 };
        let cw = tw * mcols;
        let ch = th * mrows;
        let strip_w = tw / 2;
        let rest: Vec<i64> = ids.iter().copied().filter(|c| !m.contains(c)).collect();
        let sth: i64 = if rest.is_empty() {
            0
        } else {
            (ch / rest.len() as i64).max(1)
        };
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
    /// `--mode menu|screen|phone|cctv|all` (server.py parity; `menu` maps to
    /// `all` because the Rust server is non-interactive).
    pub mode: String,
    /// `--monitor N` (1-based, screen mode only).
    pub monitor: usize,
    /// `--region X,Y,W,H` (screen mode only).
    pub region: Option<(i32, i32, i32, i32)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputMode {
    All,
    Screen,
    Phone,
    Cctv,
}

pub fn parse_input_mode(s: &str) -> Result<InputMode, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "all" | "menu" => Ok(InputMode::All),
        "screen" => Ok(InputMode::Screen),
        "phone" => Ok(InputMode::Phone),
        "cctv" => Ok(InputMode::Cctv),
        other => Err(format!(
            "--mode must be menu|screen|phone|cctv|all (got '{other}')"
        )),
    }
}

pub fn parse_region(s: &str) -> Result<(i32, i32, i32, i32), String> {
    let parts: Vec<&str> = s.split(',').map(str::trim).collect();
    if parts.len() != 4 {
        return Err("--region must be X,Y,W,H integers".into());
    }
    let mut n = [0i32; 4];
    for (i, p) in parts.iter().enumerate() {
        n[i] = p
            .parse::<i32>()
            .map_err(|_| "--region must be X,Y,W,H integers".to_string())?;
    }
    if n[2] <= 0 || n[3] <= 0 {
        return Err("--region width and height must be positive".into());
    }
    Ok((n[0], n[1], n[2], n[3]))
}

/// A stream slot that waits for a phone to connect (`url` empty / `ws` /
/// `phone` / `mobile` / `browser`).
fn is_phone_stream(s: &Value) -> bool {
    let url = s
        .get("url")
        .and_then(|v| v.as_str())
        .unwrap_or("ws")
        .trim()
        .to_ascii_lowercase();
    url.is_empty() || matches!(url.as_str(), "ws" | "phone" | "mobile" | "browser")
}

/// Port of `_open_configured_streams` mode filtering: `screen` replaces every
/// configured stream with CAM-00 grabbing a monitor or region; `phone` keeps
/// only phone slots; `cctv` keeps only pulled streams; `all` keeps everything.
pub fn filter_streams_for_mode(
    streams: Vec<Value>,
    mode: InputMode,
    monitor: usize,
    region: Option<(i32, i32, i32, i32)>,
) -> Vec<Value> {
    match mode {
        InputMode::All => streams,
        InputMode::Screen => {
            let spec = match region {
                Some((x, y, w, h)) => format!("region:{x},{y},{w},{h}"),
                None => format!("monitor:{}", monitor.max(1)),
            };
            vec![json!({
                "id": 0,
                "name": format!("Screen ({spec})"),
                "url": spec,
                "enabled": true,
                "kind": "screen"
            })]
        }
        InputMode::Phone => streams.into_iter().filter(is_phone_stream).collect(),
        InputMode::Cctv => streams
            .into_iter()
            .filter(|s| !is_phone_stream(s))
            .collect(),
    }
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
        Some(v) => v
            .get("streams")
            .and_then(|s| s.as_array())
            .cloned()
            .unwrap_or_default(),
        None => get(&["streams"])
            .and_then(|s| s.as_array().cloned())
            .unwrap_or_default(),
    };
    for (i, s) in streams.iter_mut().enumerate() {
        if s.get("id").and_then(|v| v.as_i64()).is_none() {
            s["id"] = json!(i as i64);
        }
    }
    let mode = parse_input_mode(&l.mode).unwrap_or(InputMode::All);
    let mut streams = filter_streams_for_mode(streams, mode, l.monitor, l.region);
    streams.sort_by_key(|s| s.get("id").and_then(|v| v.as_i64()).unwrap_or(0));

    let db_path = get(&["evidence", "db_path"])
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_else(|| l.data_dir.join("events.db").to_string_lossy().into_owned());
    let store = EventStore::open(&db_path, get(&["site"]).as_ref()).ok();
    let chain_path = s_or(
        &["evidence", "hash_chain_path"],
        l.data_dir.join("hash_chain.jsonl"),
    );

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
            cfg_path: l.cfg_path.clone(),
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
        .route("/api/face/enroll", post(face_cfg::face_enroll))
        .route("/api/face/gallery/{id}", delete(face_cfg::face_delete))
        .route(
            "/api/config",
            get(face_cfg::get_config).post(face_cfg::post_config),
        )
        .route("/api/learn/pool", get(api::learn_pool))
        .route(
            "/api/streams",
            get(api::get_streams)
                .post(api::post_streams)
                .put(api::post_streams),
        )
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
        .route(
            "/api/watchlists",
            get(clips_wl::get_watchlists).post(clips_wl::post_watchlist),
        )
        .route("/api/watchlists/{id}", delete(clips_wl::delete_watchlist))
        .route("/api/clips", get(clips_wl::list_clips))
        .route("/api/clips/{cam_id}/{file}/info", get(clips_wl::clip_info))
        .route(
            "/api/clips/{cam_id}/{file}/frame",
            get(clips_wl::clip_frame),
        )
        .route("/clips/{cam_id}/{file}", get(clips_wl::serve_clip))
        .route("/api/health", get(clips_wl::health))
        .layer(guard)
        .with_state(state)
}

/// Arguments passed to the standalone ibvap-overlay binary for
/// --surface overlay: whole monitor or an explicit region.
fn overlay_args(
    monitor: usize,
    region: Option<(i32, i32, i32, i32)>,
    models_dir: &std::path::Path,
    data_dir: &std::path::Path,
) -> Vec<String> {
    let mut a = Vec::new();
    match region {
        Some((x, y, w, h)) => a.push(format!("--region {x},{y},{w},{h}")),
        None => a.push(format!("--monitor {monitor}")),
    }
    a.push(format!("--models-dir {}", models_dir.display()));
    a.push(format!("--data-dir {}", data_dir.join("overlay").display()));
    a
}

/// Launch ibvap-overlay.exe from next to this executable (dist layout) or
/// from the cargo target directory (dev layout). Returns its PID.
fn spawn_overlay(
    models_dir: &std::path::Path,
    data_dir: &std::path::Path,
    monitor: usize,
    region: Option<(i32, i32, i32, i32)>,
) -> Result<u32, String> {
    let mut exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    exe.pop();
    exe.push(if cfg!(windows) {
        "ibvap-overlay.exe"
    } else {
        "ibvap-overlay"
    });
    if !exe.is_file() {
        return Err(format!(
            "{} not found next to the server; run ibvap-overlay manually or restore the packaged dist",
            exe.display()
        ));
    }
    let mut cmd = std::process::Command::new(&exe);
    for a in overlay_args(monitor, region, models_dir, data_dir) {
        let (k, v) = a.split_once(' ').unwrap_or((a.as_str(), ""));
        cmd.arg(k).arg(v);
    }
    let child = cmd
        .stdin(std::process::Stdio::null())
        .spawn()
        .map_err(|e| format!("spawn {}: {e}", exe.display()))?;
    Ok(child.id())
}

/// Run the server at High process priority. It is a soft-real-time video
/// pipeline (capture, inference, preview encoding, alerting): at Normal
/// priority Windows starved its threads behind background work, stretching
/// preview JPEG encodes 10x and collapsing 6-camera live FPS to ~2 per camera
/// (see `ibvap_pipeline::raise_current_thread_priority`). Still below
/// RealTime, so the OS and input handling stay responsive.
fn raise_process_priority() {
    use windows::Win32::System::Threading::{GetCurrentProcess, SetPriorityClass, HIGH_PRIORITY_CLASS};
    // SAFETY: GetCurrentProcess returns a pseudo-handle for this process.
    let _ = unsafe { SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS) };
}

#[tokio::main]
async fn main() {
    raise_process_priority();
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
    let mode_arg = arg("--mode", "all");
    if let Err(e) = parse_input_mode(&mode_arg) {
        eprintln!("ibvap-server: {e}");
        std::process::exit(2);
    }
    let monitor: usize = arg("--monitor", "1").parse().unwrap_or(1).max(1);
    let region = match args
        .windows(2)
        .find(|w| w[0] == "--region")
        .map(|w| w[1].as_str())
    {
        Some(r) => match parse_region(r) {
            Ok(v) => Some(v),
            Err(e) => {
                eprintln!("ibvap-server: {e}; ignoring --region");
                None
            }
        },
        None => None,
    };
    let launch = Launch {
        cfg_path: PathBuf::from(arg("--config", "config.yaml")),
        data_dir: PathBuf::from(arg("--data-dir", "data")),
        models_dir: PathBuf::from(arg("--models-dir", "models")),
        port,
        https_port,
        token: None,
        live_pipeline: !has_flag("--no-pipeline"),
        static_dir,
        mode: mode_arg,
        monitor,
        region,
    };
    let cfg_path = launch.cfg_path.clone();
    // --surface dashboard|overlay (server.py parity). The overlay is the
    // standalone click-through ibvap-overlay binary: the server itself stays
    // headless and spawns it for screen mode.
    let surface = arg("--surface", "dashboard");
    let models_dir_for_overlay = launch.models_dir.clone();
    let data_dir_for_overlay = launch.data_dir.clone();
    if surface != "dashboard" && surface != "overlay" {
        eprintln!(
            "ibvap-server: --surface must be dashboard|overlay (got '{surface}'); using dashboard"
        );
    } else if surface == "overlay" {
        if launch.mode.eq_ignore_ascii_case("screen") {
            match spawn_overlay(
                &models_dir_for_overlay,
                &data_dir_for_overlay,
                monitor,
                region,
            ) {
                Ok(pid) => println!(
                    "ibvap-server: screen overlay surface started (ibvap-overlay pid {pid})"
                ),
                Err(e) => eprintln!("ibvap-server: overlay surface unavailable: {e}"),
            }
        } else {
            eprintln!(
                "ibvap-server: --surface overlay applies to --mode screen (got --mode {}); serving the dashboard only",
                launch.mode
            );
        }
    }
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
        if have_cfg {
            cfg_path.display().to_string()
        } else {
            "none — using defaults".into()
        },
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
            mode: "all".into(),
            monitor: 1,
            region: None,
        });
        (state, dir)
    }

    async fn call(
        app: &Router,
        method: &str,
        uri: &str,
        token: Option<&str>,
        body: Option<Value>,
    ) -> (StatusCode, Value) {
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
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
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
        let (st, v) = call(
            &app,
            "POST",
            "/api/layout",
            None,
            Some(json!({"mode": "grid"})),
        )
        .await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);
        assert_eq!(v["error"], WRITE_DENIED);
        // Wrong token -> 401.
        let (st, _) = call(
            &app,
            "POST",
            "/api/layout",
            Some("nope"),
            Some(json!({"mode": "grid"})),
        )
        .await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);
        // Correct token -> 202.
        let (st, v) = call(
            &app,
            "POST",
            "/api/layout",
            Some("test-token-0123456789abcdefghij"),
            Some(json!({"mode": "grid"})),
        )
        .await;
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
        let (st, v) = call(
            &app,
            "POST",
            "/api/fences",
            tok,
            Some(json!({"fences": [{"kind": "polygon", "points": [[0,0],[1,0]]}]})),
        )
        .await;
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
        let (st, v) = call(
            &app,
            "POST",
            "/api/fences",
            tok,
            Some(json!({"fences": [fence], "_comment": "keep me"})),
        )
        .await;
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

    /// Regression: a fence write that fails (disk full, permissions, locked
    /// file) must NOT leave the in-memory list diverged from disk. Both
    /// `POST /api/fences` and `DELETE /api/fences/{id}` used to mutate the
    /// live state before persisting, so a 500 still changed what GET returned
    /// and the fence vanished on the next restart.
    #[tokio::test]
    async fn fence_write_failure_leaves_memory_unchanged() {
        let (state, dir) = test_state("fences-fail");
        let tok = Some("test-token-0123456789abcdefghij");
        let app = router(state.clone());
        let good_path = state.inner.lock().unwrap().fences_path.clone();
        // Seed one fence so there is something a failed write could clobber.
        let fence = json!({
            "cam_id": 0, "kind": "polygon", "points": [[0.1,0.1],[0.9,0.1],[0.9,0.9]],
            "label": "Gate"
        });
        let (st, _) = call(
            &app,
            "POST",
            "/api/fences",
            tok,
            Some(json!({"fences": [fence.clone()]})),
        )
        .await;
        assert_eq!(st, StatusCode::ACCEPTED);
        let (_, v) = call(&app, "GET", "/api/fences", None, None).await;
        let id = v["fences"][0]["id"].as_str().unwrap().to_string();
        let on_disk = std::fs::read_to_string(&good_path).unwrap();

        // Make every subsequent write fail: the store's parent path is a file.
        let blocker = dir.join("blocker");
        std::fs::write(&blocker, b"not a directory").unwrap();
        state.inner.lock().unwrap().fences_path = blocker.join("fences.json");

        // POST a different list -> 500, and memory still holds the seeded fence.
        let (st, v) = call(
            &app,
            "POST",
            "/api/fences",
            tok,
            Some(json!({"fences": [{
                "cam_id": 1, "kind": "polygon", "points": [[0.2,0.2],[0.8,0.2],[0.8,0.8]],
                "label": "Replacement"
            }]})),
        )
        .await;
        assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(v["error"].as_str().unwrap().contains("could not save fences"));
        let (_, v) = call(&app, "GET", "/api/fences", None, None).await;
        let list = v["fences"].as_array().unwrap();
        assert_eq!(list.len(), 1, "failed POST must not change the live list");
        assert_eq!(list[0]["id"], id);
        assert_eq!(list[0]["label"], "Gate");
        // The real store file is untouched.
        assert_eq!(std::fs::read_to_string(&good_path).unwrap(), on_disk);

        // DELETE -> 500, and the fence is still listed and still on disk.
        let (st, v) = call(&app, "DELETE", &format!("/api/fences/{id}"), tok, None).await;
        assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(v["error"].as_str().unwrap().contains("could not save fences"));
        let (_, v) = call(&app, "GET", "/api/fences", None, None).await;
        assert_eq!(v["fences"].as_array().unwrap().len(), 1);
        assert_eq!(v["fences"][0]["id"], id);
        assert_eq!(std::fs::read_to_string(&good_path).unwrap(), on_disk);

        // Once the store is writable again both operations go through.
        state.inner.lock().unwrap().fences_path = good_path.clone();
        let (st, _) = call(&app, "DELETE", &format!("/api/fences/{id}"), tok, None).await;
        assert_eq!(st, StatusCode::ACCEPTED);
        let (_, v) = call(&app, "GET", "/api/fences", None, None).await;
        assert_eq!(v["fences"].as_array().unwrap().len(), 0);
        let raw: Value = load_json(&good_path).unwrap();
        assert_eq!(raw["fences"].as_array().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn layout_streams_and_models() {
        let (state, dir) = test_state("routes");
        let tok = Some("test-token-0123456789abcdefghij");
        let app = router(state.clone());
        // Layout validation.
        let (st, v) = call(
            &app,
            "POST",
            "/api/layout",
            tok,
            Some(json!({"mode": "bogus"})),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(v["error"], "mode: grid|focus");
        let (st, v) = call(
            &app,
            "POST",
            "/api/layout",
            tok,
            Some(json!({"mode": "focus", "mains": "x"})),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(v["error"], "mains: list[int]");
        let (st, v) = call(
            &app,
            "POST",
            "/api/layout",
            tok,
            Some(json!({"mode": "focus", "mains": [1, 0, 2, 3, 4]})),
        )
        .await;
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
        let (st, v) = call(
            &app,
            "POST",
            "/api/streams",
            tok,
            Some(json!({"url": "ws", "name": "One"})),
        )
        .await;
        assert_eq!(st, StatusCode::ACCEPTED);
        assert_eq!(v["saved"]["id"], 0);
        let (st, v) = call(
            &app,
            "POST",
            "/api/streams",
            tok,
            Some(json!({"url": "rtsp://u:p@10.0.0.5:554/s"})),
        )
        .await;
        assert_eq!(st, StatusCode::ACCEPTED);
        assert_eq!(v["saved"]["id"], 1);
        assert_eq!(v["saved"]["name"], "CAM-02");
        let (_, v) = call(&app, "GET", "/api/streams", None, None).await;
        let s = &v["streams"][1];
        assert!(s["raw_url"].as_str().unwrap().contains("u:p@"));
        assert!(!s["url"].as_str().unwrap().contains("p@"));
        assert_eq!(s["type"], "rtsp");
        assert!(v["streams"][0]["phone_url"]
            .as_str()
            .unwrap()
            .starts_with("https://"));
        assert!(v["streams"][0]["phone_url"]
            .as_str()
            .unwrap()
            .ends_with(":8443/cam/0"));
        assert!(std::fs::read_to_string(dir.join("data/streams.json"))
            .unwrap()
            .contains("streams"));
        let (st, v) = call(&app, "DELETE", "/api/streams/1", tok, None).await;
        assert_eq!(st, StatusCode::ACCEPTED);
        assert_eq!(v["deleted"], 1);
        assert_eq!(v["configured"], true);
        let (st, _) = call(&app, "DELETE", "/api/streams/9", tok, None).await;
        assert_eq!(st, StatusCode::NOT_FOUND);
        // Models: unknown profile error.
        let (st, v) = call(
            &app,
            "POST",
            "/api/switch-model",
            tok,
            Some(json!({"profile": "nope"})),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(v["error"], "Unknown profile 'nope'. Valid profiles: []");
        // Mobile info + probe.
        let (_, v) = call(&app, "GET", "/api/mobile-info", None, None).await;
        assert_eq!(v["https_port"], 8443);
        let (st, v) = call(&app, "POST", "/api/streams/probe", tok, Some(json!({}))).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(v["error"], "URL is required");
        let (st, v) = call(
            &app,
            "POST",
            "/api/streams/probe",
            tok,
            Some(json!({"url": "ws"})),
        )
        .await;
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
            let id = st
                .log(
                    0,
                    "Critical",
                    0.91,
                    2,
                    1,
                    &json!({"zone": "Gate"}),
                    None,
                    "intrusion",
                )
                .unwrap();
            assert!(!id.is_empty());
        }
        let app = router(state.clone());
        let (_, v) = call(&app, "GET", "/api/events?limit=10", None, None).await;
        assert_eq!(v["events"].as_array().unwrap().len(), 1);
        assert_eq!(v["events"][0]["category"], "intrusion");
        assert_eq!(v["counts"]["Breach"], 1);
        let id = v["events"][0]["event_id"].as_str().unwrap().to_string();
        // Ack validation.
        let (st, v) = call(
            &app,
            "POST",
            &format!("/api/events/{id}/ack"),
            tok,
            Some(json!({})),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(v["error"], "operator is required");
        let (st, _) = call(
            &app,
            "POST",
            "/api/events/NOPE/ack",
            tok,
            Some(json!({"operator": "ana"})),
        )
        .await;
        assert_eq!(st, StatusCode::NOT_FOUND);
        let (st, v) = call(
            &app,
            "POST",
            &format!("/api/events/{id}/ack"),
            tok,
            Some(json!({"operator": "ana", "note": "ok"})),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["ok"], true);
        assert_eq!(v["event"]["acked_by"], "ana");
        // Ack is write-once: second ack keeps first operator.
        let (_, v) = call(
            &app,
            "POST",
            &format!("/api/events/{id}/ack"),
            tok,
            Some(json!({"operator": "bob"})),
        )
        .await;
        assert_eq!(v["event"]["acked_by"], "ana");
        // Evidence: chain got the ack record; verify + recent.
        let (_, v) = call(&app, "GET", "/api/evidence/verify", None, None).await;
        assert_eq!(v["ok"], true);
        assert_eq!(v["records"], 1);
        let (_, v) = call(&app, "GET", "/api/evidence/recent?limit=5", None, None).await;
        assert_eq!(v["records"][0]["event"]["type"], "ack");
        // Export CSV header.
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/events/export")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert!(resp.headers()[header::CONTENT_TYPE]
            .to_str()
            .unwrap()
            .starts_with("text/csv"));
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.starts_with("event_id,ts_utc,site_id,post_name,cam_id"));
        assert!(text.contains(&id));
        let (_, v) = call(&app, "GET", "/api/events/export?fmt=json", None, None).await;
        assert_eq!(v["count"], 1);
        // Learning review validation + persistence.
        let (st, v) = call(
            &app,
            "POST",
            "/api/learn/review",
            tok,
            Some(json!({"id": "bad id!", "verdict": "nope"})),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert!(v["errors"].as_array().unwrap().len() >= 2);
        // Seed item_1 in manifest so learn_pool surfaces it with its review verdict.
        {
            let pool = state.inner.lock().unwrap().learn_pool.clone();
            std::fs::create_dir_all(&pool).unwrap();
            std::fs::write(
                pool.join("manifest.jsonl"),
                "{\"id\":\"item_1\",\"ts\":1.0}\n",
            )
            .unwrap();
        }
        let (st, v) = call(
            &app,
            "POST",
            "/api/learn/review",
            tok,
            Some(json!({"id": "item_1", "verdict": "keep"})),
        )
        .await;
        assert_eq!(st, StatusCode::ACCEPTED);
        assert_eq!(v["reviewed"], "item_1");
        let (_, v) = call(&app, "GET", "/api/learn/pool?status=keep", None, None).await;
        assert_eq!(v["counts"]["keep"], 1);
        // Retrain validation.
        let (st, v) = call(
            &app,
            "POST",
            "/api/learn/retrain",
            tok,
            Some(json!({"mode": "nope"})),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(v["error"], "mode: detector|posture|anpr|thermal|weapon");
    }

    #[tokio::test]
    async fn watchlists_clips_health_and_embedded_pages() {
        let (state, _dir) = test_state("new_routes");
        let tok = Some("test-token-0123456789abcdefghij");
        let app = router(state.clone());
        // Embedded monitor & camera pages render directly with zero external static folder.
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/monitor")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(String::from_utf8_lossy(&bytes).contains("Command Monitor"));
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/cam/2")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(String::from_utf8_lossy(&bytes).contains("CAM_ID"));
        // Watchlists CRUD
        let (st, v) = call(
            &app,
            "POST",
            "/api/watchlists",
            tok,
            Some(json!({"kind": "plate_bolo", "value": "mh-12 ab 9999", "label": "Stolen"})),
        )
        .await;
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
        assert!(v["error"]
            .as_str()
            .unwrap()
            .contains("no live inference pipeline"));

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
        assert!(v["error"]
            .as_str()
            .unwrap()
            .contains("no live inference pipeline"));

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
        assert!(v["error"]
            .as_str()
            .unwrap()
            .contains("weights file not found"));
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
        assert!(v["error"]
            .as_str()
            .unwrap()
            .contains("no live inference pipeline"));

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
        assert!(v["error"]
            .as_str()
            .unwrap()
            .contains("training script not found"));
    }

    #[test]
    fn cli_mode_monitor_region_parsing_and_stream_filtering() {
        assert_eq!(parse_input_mode("all").unwrap(), InputMode::All);
        assert_eq!(parse_input_mode("menu").unwrap(), InputMode::All);
        assert_eq!(parse_input_mode("screen").unwrap(), InputMode::Screen);
        assert_eq!(parse_input_mode("Phone").unwrap(), InputMode::Phone);
        assert_eq!(parse_input_mode("cctv").unwrap(), InputMode::Cctv);
        assert!(parse_input_mode("bogus").is_err());
        assert_eq!(parse_region("10,20,640,480").unwrap(), (10, 20, 640, 480));
        assert!(parse_region("10,20,640").is_err());
        assert!(parse_region("a,b,c,d").is_err());
        assert!(parse_region("0,0,0,480").is_err());

        let streams = vec![
            json!({"id": 0, "name": "Phone", "url": "ws"}),
            json!({"id": 1, "name": "Gate", "url": "rtsp://10.0.0.5/live"}),
            json!({"id": 2, "name": "Webcam", "url": "webcam:0"}),
            json!({"id": 3, "name": "Mobile", "url": ""}),
        ];
        // all keeps everything.
        assert_eq!(
            filter_streams_for_mode(streams.clone(), InputMode::All, 1, None).len(),
            4
        );
        // phone keeps only ws-style slots.
        let phone = filter_streams_for_mode(streams.clone(), InputMode::Phone, 1, None);
        let ids: Vec<i64> = phone.iter().map(|s| s["id"].as_i64().unwrap()).collect();
        assert_eq!(ids, vec![0, 3]);
        // cctv keeps only pulled sources.
        let cctv = filter_streams_for_mode(streams.clone(), InputMode::Cctv, 1, None);
        let ids: Vec<i64> = cctv.iter().map(|s| s["id"].as_i64().unwrap()).collect();
        assert_eq!(ids, vec![1, 2]);
        // screen ignores config streams and grabs CAM-00 monitor/region.
        let mon = filter_streams_for_mode(streams.clone(), InputMode::Screen, 2, None);
        assert_eq!(mon.len(), 1);
        assert_eq!(mon[0]["id"], 0);
        assert_eq!(mon[0]["url"], "monitor:2");
        let reg = filter_streams_for_mode(streams, InputMode::Screen, 2, Some((10, 20, 640, 480)));
        assert_eq!(reg.len(), 1);
        assert_eq!(reg[0]["url"], "region:10,20,640,480");
        // parse_screen_spec accepts the generated specs.
        let spec =
            ibvap_capture::screen::parse_screen_spec(reg[0]["url"].as_str().unwrap()).unwrap();
        assert_eq!(spec.region, Some((10, 20, 640, 480)));
        let spec =
            ibvap_capture::screen::parse_screen_spec(mon[0]["url"].as_str().unwrap()).unwrap();
        assert_eq!(spec.monitor_index, 2);
        assert!(spec.region.is_none());
    }

    fn cfg_test_state(tag: &str, yaml: &str) -> (AppState, PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "ibvap-rs-cfg-{tag}-{}-{}",
            std::process::id(),
            (now_s() * 1000.0) as u64
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("config.yaml");
        std::fs::write(&cfg_path, yaml).unwrap();
        let state = build_state(Launch {
            cfg_path,
            data_dir: dir.join("data"),
            models_dir: dir.join("models"),
            port: 0,
            https_port: 8443,
            token: Some("test-token-0123456789abcdefghij".into()),
            live_pipeline: false,
            static_dir: None,
            mode: "all".into(),
            monitor: 1,
            region: None,
        });
        (state, dir)
    }

    #[tokio::test]
    async fn config_api_get_post_validation_and_backup() {
        let (state, dir) = cfg_test_state(
            "api",
            "risk:\n  threshold_critical: 70\n  threshold_high: 50\n  weights:\n    zone: 0.4\ntime_of_day: 0.2\nbehaviour: 0.4\n",
        );
        let tok = Some("test-token-0123456789abcdefghij");
        let app = router(state.clone());

        // GET returns only the allowlisted sections plus metadata.
        let (st, v) = call(&app, "GET", "/api/config", None, None).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["config"]["risk"]["threshold_critical"], 70);
        assert!(v["config"].get("security").is_none());
        assert!(v["sections"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s == "sinks"));

        // Non-allowlisted section -> 400.
        let (st, v) = call(
            &app,
            "POST",
            "/api/config",
            tok,
            Some(json!({"security": {"require_token": false}})),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert!(v["error"].as_str().unwrap().contains("not editable"));
        // Wrong type -> 400.
        let (st, v) = call(
            &app,
            "POST",
            "/api/config",
            tok,
            Some(json!({"risk": {"threshold_critical": "high"}})),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert!(v["error"]
            .as_str()
            .unwrap()
            .contains("risk.threshold_critical"));
        // Out-of-range -> 400.
        let (st, _) = call(
            &app,
            "POST",
            "/api/config",
            tok,
            Some(json!({"clips": {"pre_s": -5}})),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        // Ordering -> 400.
        let (st, _) = call(
            &app,
            "POST",
            "/api/config",
            tok,
            Some(json!({"risk": {"threshold_critical": 40, "threshold_high": 50}})),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        // Non-object section -> 400.
        let (st, _) = call(
            &app,
            "POST",
            "/api/config",
            tok,
            Some(json!({"pose": [1, 2]})),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        // Nothing was written by the rejected requests.
        let before = std::fs::read_to_string(dir.join("config.yaml")).unwrap();
        assert!(before.contains("threshold_critical: 70"));

        // Valid update (wrapped form) -> 200, YAML persisted, .bak created.
        let (st, v) = call(
            &app,
            "POST",
            "/api/config",
            tok,
            Some(json!({"config": {
                "risk": {"threshold_critical": 80, "threshold_high": 55, "weights": {"zone": 0.5, "time_of_day": 0.2, "behaviour": 0.3}},
                "clips": {"enabled": true, "pre_s": 5, "post_s": 15},
                "sinks": {"webhook": {"enabled": false, "url": "http://127.0.0.1:9999/hook"}}
            }})),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!(v["config"]["risk"]["threshold_critical"], 80);
        assert_eq!(v["config"]["clips"]["post_s"], 15);
        let disk = std::fs::read_to_string(dir.join("config.yaml")).unwrap();
        assert!(disk.contains("threshold_critical: 80"));
        assert!(disk.contains("post_s: 15"));
        assert!(disk.contains("webhook"));
        let bak = std::fs::read_to_string(dir.join("config.yaml.bak")).unwrap();
        assert!(
            bak.contains("threshold_critical: 70"),
            "backup keeps the previous config"
        );
        // GET reflects the update and in-memory cfg_json is current.
        let (st, v) = call(&app, "GET", "/api/config", None, None).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["config"]["risk"]["threshold_critical"], 80);
        assert_eq!(state.inner.lock().unwrap().cfg_json["clips"]["pre_s"], 5);
        // Bare-map form also accepted; second write refreshes .bak.
        let (st, _) = call(
            &app,
            "POST",
            "/api/config",
            tok,
            Some(json!({"geofence": {"enabled": true, "reentry_cooldown_passes": 4}})),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(std::fs::read_to_string(dir.join("config.yaml.bak"))
            .unwrap()
            .contains("threshold_critical: 80"));
        let disk = std::fs::read_to_string(dir.join("config.yaml")).unwrap();
        assert!(disk.contains("reentry_cooldown_passes: 4"));

        // The desktop client GETs /api/config, edits the eight section text
        // areas and POSTs the merged section map (with `{}` for sections the
        // config file does not define yet). That exact round trip must work.
        let (_, got) = call(&app, "GET", "/api/config", None, None).await;
        let mut merged = serde_json::Map::new();
        for sec in [
            "risk", "geofence", "pose", "weapon", "anpr", "sinks", "clips", "model",
        ] {
            merged.insert(
                sec.to_string(),
                got["config"].get(sec).cloned().unwrap_or_else(|| json!({})),
            );
        }
        assert!(merged.contains_key("pose") && merged["pose"] == json!({}));
        let (st, v) = call(
            &app,
            "POST",
            "/api/config",
            tok,
            Some(serde_json::Value::Object(merged)),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "client-shaped merged POST: {v}");
        assert_eq!(v["config"]["risk"]["threshold_critical"], 80);
        assert_eq!(v["config"]["geofence"]["reentry_cooldown_passes"], 4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn overlay_surface_args_pick_region_or_monitor() {
        let m = std::path::Path::new("models");
        let d = std::path::Path::new("data");
        let a = overlay_args(2, None, m, d);
        assert_eq!(a.len(), 3);
        assert_eq!(a[0], "--monitor 2");
        assert_eq!(a[1], "--models-dir models");
        assert_eq!(a[2], "--data-dir data\\overlay");
        let b = overlay_args(2, Some((10, 20, 640, 360)), m, d);
        assert_eq!(
            b[0], "--region 10,20,640,360",
            "explicit region wins over --monitor"
        );
        // Missing overlay binary next to the test exe is a named error, not a panic.
        let err = spawn_overlay(m, d, 1, None).unwrap_err();
        assert!(err.contains("ibvap-overlay"), "{err}");
    }

    #[tokio::test]
    async fn clip_info_and_frame_endpoints_serve_decoded_frames() {
        let (state, dir) = test_state("clipframes");
        let app = router(state.clone());
        // Build a short real H.264 clip with the same encoder the pipeline uses.
        let mut enc = ibvap_capture::H264AnnexBEncoder::new(64, 48).unwrap();
        let mut packets = Vec::new();
        for i in 0..10u64 {
            let mut img = image::RgbImage::from_pixel(64, 48, image::Rgb([20, 60, 120]));
            let x0 = 4 + (i as u32 * 4) % 36;
            for y in 10..26 {
                for x in x0..x0 + 14 {
                    img.put_pixel(x, y, image::Rgb([230, 40, 40]));
                }
            }
            let pkt = enc.encode(&img, i * 80).expect("encoded frame");
            packets.push(ibvap_logic::H264Packet {
                ts_s: i as f64 * 0.08,
                is_keyframe: pkt.is_keyframe,
                width: pkt.width,
                height: pkt.height,
                annex_b: pkt.data,
            });
        }
        let mp4 = ibvap_logic::mux_h264_mp4(&packets, 64, 48).expect("muxed mp4");
        let cam_dir = state.runtime.clips_dir.join("3");
        std::fs::create_dir_all(&cam_dir).unwrap();
        std::fs::write(cam_dir.join("20261218_010000_breach_abc123.mp4"), &mp4).unwrap();
        std::fs::write(cam_dir.join("broken.mp4"), b"not really an mp4").unwrap();

        let name = "20261218_010000_breach_abc123.mp4";
        // /info: container facts, no decode.
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/clips/3/{name}/info"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let info: Value = serde_json::from_slice(
            &axum::body::to_bytes(resp.into_body(), usize::MAX)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(info["width"], 64);
        assert_eq!(info["height"], 48);
        assert_eq!(info["frame_count"], 10);
        assert_eq!(info["codec"], "avc1");
        assert!(info["duration_s"].as_f64().unwrap() > 0.5);
        assert!(info["keyframes_s"]
            .as_array()
            .unwrap()
            .contains(&json!(0.0)));

        // /frame?t=0 and t=0.56 (sample 7 at 12.5 fps, on a 0.1 s bucket) return
        // decodable JPEGs of the requested frames.
        let mut frames = Vec::new();
        for t in ["0.0", "0.56"] {
            let resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri(format!("/api/clips/3/{name}/frame?t={t}"))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "t={t}");
            assert_eq!(
                resp.headers().get(header::CONTENT_TYPE).unwrap(),
                "image/jpeg"
            );
            let ts_hdr = resp
                .headers()
                .get("x-clip-ts-s")
                .unwrap()
                .to_str()
                .unwrap()
                .to_string();
            let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
                .await
                .unwrap();
            assert!(bytes.starts_with(&[0xFF, 0xD8]), "JPEG magic at t={t}");
            let img = image::load_from_memory(&bytes).unwrap().to_rgb8();
            assert_eq!(img.dimensions(), (64, 48));
            // The red square is somewhere in the frame (top half).
            assert!(
                img.pixels().any(|p| p[0] > 170 && p[2] < 120),
                "red marker missing at t={t}"
            );
            frames.push((ts_hdr, img));
        }
        assert_eq!(frames[0].0, "0.000");
        // 0.56 s sits in the 0.6 s bucket -> nearest sample at/before it is 0.56 s.
        assert!(
            (frames[1].0.parse::<f64>().unwrap() - 0.56).abs() < 0.1,
            "ts header {}",
            frames[1].0
        );
        assert!(frames[1].0.parse::<f64>().unwrap() > 0.0);
        assert_ne!(
            frames[0].1.as_raw(),
            frames[1].1.as_raw(),
            "scrub positions differ"
        );

        // Out-of-range t clamps to the last frame; bad quality is clamped, not an error.
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/clips/3/{name}/frame?t=999&q=999"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(bytes.starts_with(&[0xFF, 0xD8]));

        // Unknown clip / traversal / non-mp4 / corrupt clip.
        for uri in [
            "/api/clips/3/missing.mp4/info".to_string(),
            "/api/clips/9/whatever.mp4/frame?t=1".to_string(),
            "/api/clips/3/..%2Fsecret.mp4/info".to_string(),
            "/api/clips/3/notes.txt/frame".to_string(),
        ] {
            let resp = app
                .clone()
                .oneshot(Request::builder().uri(&uri).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::NOT_FOUND, "{uri}");
        }
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/clips/3/broken.mp4/frame?t=0")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn face_enroll_roundtrip_delete_and_reload_gallery() {
        use base64::Engine as _;
        let repo_models = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("models");
        let pack_dir = repo_models.join("face").join("models").join("ibvap_face");
        let photo = repo_models
            .join("face")
            .join("gallery_photos")
            .join("adrika")
            .join("adrika 1.jpeg");
        if !(pack_dir.join("det_10g.onnx").is_file()
            && pack_dir.join("w600k_r50.onnx").is_file()
            && photo.is_file())
        {
            return;
        }
        let dir = std::env::temp_dir().join(format!(
            "ibvap-rs-enroll-{}-{}",
            std::process::id(),
            (now_s() * 1000.0) as u64
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let face_root = dir.join("face");
        let cfg_path = dir.join("config.yaml");
        std::fs::write(
            &cfg_path,
            format!(
                "face:\n  model_root: {}\n  pack_name: ibvap_face\n  gallery: {}\n",
                face_root.display().to_string().replace('\\', "/"),
                face_root
                    .join("gallery.json")
                    .display()
                    .to_string()
                    .replace('\\', "/")
            ),
        )
        .unwrap();
        let state = build_state(Launch {
            cfg_path,
            data_dir: dir.join("data"),
            models_dir: repo_models.clone(),
            port: 0,
            https_port: 8443,
            token: Some("test-token-0123456789abcdefghij".into()),
            live_pipeline: false,
            static_dir: None,
            mode: "all".into(),
            monitor: 1,
            region: None,
        });
        let app = router(state.clone());
        let tok = Some("test-token-0123456789abcdefghij");

        // Validation errors first.
        let (st, _) = call(
            &app,
            "POST",
            "/api/face/enroll",
            tok,
            Some(json!({"image": "not-base64!!", "name": "X"})),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        let (st, _) = call(
            &app,
            "POST",
            "/api/face/enroll",
            tok,
            Some(json!({"image": "", "name": "X"})),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        let (st, _) = call(
            &app,
            "POST",
            "/api/face/enroll",
            tok,
            Some(json!({"image": "AAAA", "id": "../evil", "name": "X"})),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);

        // Real enroll from a gallery photo as a data URL.
        let bytes = std::fs::read(&photo).unwrap();
        let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
        let data_url = format!("data:image/jpeg;base64,{b64}");
        let (st, v) = call(
            &app,
            "POST",
            "/api/face/enroll",
            tok,
            Some(json!({"image": data_url, "id": "e2e_adrika", "name": "E2E Adrika"})),
        )
        .await;
        assert_eq!(st, StatusCode::CREATED, "{v}");
        assert_eq!(v["ok"], true);
        assert_eq!(v["saved"]["id"], "e2e_adrika");
        assert_eq!(v["saved"]["n_photos"], 1);
        assert_eq!(v["saved"]["embedding_dim"], 512);
        assert_eq!(v["identities"], 1);
        assert_eq!(
            v["reloaded"], false,
            "no live pipeline in API-only test mode"
        );

        // Gallery JSON shape matches the Python reference and keeps top-level keys.
        let gal: Value =
            serde_json::from_str(&std::fs::read_to_string(face_root.join("gallery.json")).unwrap())
                .unwrap();
        assert_eq!(gal["embedding_dim"], 512);
        assert_eq!(gal["metric"], "cosine");
        assert_eq!(gal["model_pack"], "ibvap_face");
        assert!(gal["match_threshold"].is_number());
        assert!(gal["created"].is_string());
        let ids = gal["identities"].as_array().unwrap();
        assert_eq!(ids.len(), 1);
        assert_eq!(ids[0]["id"], "e2e_adrika");
        assert_eq!(ids[0]["name"], "E2E Adrika");
        assert_eq!(ids[0]["embedding"].as_array().unwrap().len(), 512);
        let norm: f64 = ids[0]["embedding"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap().powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-3,
            "embedding should be L2-normalised, norm={norm}"
        );
        // Thumbnail written and served through the existing route.
        assert!(face_root.join("thumbs").join("e2e_adrika.jpg").is_file());
        let listed = {
            let g = state.inner.lock().unwrap();
            assert_eq!(g.face_gallery, face_root.join("gallery.json"));
            assert_eq!(g.face_thumbs, face_root.join("thumbs"));
            true
        };
        assert!(listed);

        // Re-enroll same id: replaced (not duplicated), n_photos increments.
        let (st, v) = call(
            &app,
            "POST",
            "/api/face/enroll",
            tok,
            Some(json!({"image_b64": b64, "id": "e2e_adrika", "name": "E2E Adrika"})),
        )
        .await;
        assert_eq!(st, StatusCode::CREATED, "{v}");
        assert_eq!(v["saved"]["n_photos"], 2);
        assert_eq!(v["identities"], 1);

        // Name-only enroll derives the slug id.
        let (st, v) = call(
            &app,
            "POST",
            "/api/face/enroll",
            tok,
            Some(json!({"image": b64, "name": "Alice Test"})),
        )
        .await;
        assert_eq!(st, StatusCode::CREATED, "{v}");
        assert_eq!(v["saved"]["id"], "alice_test");
        assert_eq!(v["identities"], 2);

        // GET /api/face/gallery lists both identities.
        let (st, v) = call(&app, "GET", "/api/face/gallery", None, None).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["identities"].as_array().unwrap().len(), 2);
        assert_eq!(v["match_threshold"], 0.38);

        // DELETE removes identity, thumb and persists.
        let (st, v) = call(&app, "DELETE", "/api/face/gallery/e2e_adrika", tok, None).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!(v["deleted"], "e2e_adrika");
        assert_eq!(v["identities"], 1);
        assert!(!face_root.join("thumbs").join("e2e_adrika.jpg").exists());
        let gal: Value =
            serde_json::from_str(&std::fs::read_to_string(face_root.join("gallery.json")).unwrap())
                .unwrap();
        assert_eq!(gal["identities"].as_array().unwrap().len(), 1);
        assert_eq!(gal["identities"][0]["id"], "alice_test");
        // Unknown / unsafe ids.
        let (st, _) = call(&app, "DELETE", "/api/face/gallery/e2e_adrika", tok, None).await;
        assert_eq!(st, StatusCode::NOT_FOUND);
        let (st, _) = call(&app, "DELETE", "/api/face/gallery/bad%2Fid", tok, None).await;
        assert!(st == StatusCode::BAD_REQUEST || st == StatusCode::NOT_FOUND);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
