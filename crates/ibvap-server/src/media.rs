//! File, stream and HTML page routes (snapshots, results, gallery, MJPEG).
use crate::{bad, AppState};
use axum::{
    body::Body,
    extract::{Path, Query, State},
    http::{header, StatusCode},
    response::{Html, IntoResponse, Redirect, Response},
    Json,
};
use ibvap_capture::{encode_jpeg, mjpeg_chunk, FrameSource, SyntheticSource};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::time::Duration;

fn is_safe_jpg_name(name: &str) -> bool {
    let b = name.as_bytes();
    if b.is_empty() || !b[0].is_ascii_alphanumeric() || !name.ends_with(".jpg") {
        return false;
    }
    b.iter().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-'))
}

fn serve_jpeg(path: std::path::PathBuf, cache: bool) -> Response {
    match std::fs::read(&path) {
        Ok(bytes) => {
            let mut b = Response::builder()
                .header(header::CONTENT_TYPE, "image/jpeg")
                .header(header::CONTENT_LENGTH, bytes.len());
            if cache {
                b = b.header(header::CACHE_CONTROL, "public, max-age=86400");
            }
            b.body(Body::from(bytes)).unwrap()
        }
        Err(_) => (StatusCode::NOT_FOUND, "not found").into_response(),
    }
}

fn cam_subdir(root: &std::path::Path, cam: &str, name: &str) -> Option<std::path::PathBuf> {
    if !is_safe_jpg_name(name) {
        return None;
    }
    let cam_id: i64 = cam.parse().ok()?;
    Some(root.join(cam_id.to_string()).join(name))
}

pub async fn snap_file(
    State(s): State<AppState>,
    Path((cam, name)): Path<(String, String)>,
) -> Response {
    let root = s.inner.lock().unwrap().snapshots_dir.clone();
    match cam_subdir(&root, &cam, &name) {
        Some(p) => serve_jpeg(p, true),
        None => (StatusCode::NOT_FOUND, "not found").into_response(),
    }
}

pub async fn anpr_snap_file(
    State(s): State<AppState>,
    Path((cam, name)): Path<(String, String)>,
) -> Response {
    let root = s.inner.lock().unwrap().anpr_dir.clone();
    match cam_subdir(&root, &cam, &name) {
        Some(p) => serve_jpeg(p, true),
        None => (StatusCode::NOT_FOUND, "not found").into_response(),
    }
}

pub async fn face_snap_file(
    State(s): State<AppState>,
    Path((cam, name)): Path<(String, String)>,
) -> Response {
    let root = s.inner.lock().unwrap().face_dir.clone();
    match cam_subdir(&root, &cam, &name) {
        Some(p) => serve_jpeg(p, true),
        None => (StatusCode::NOT_FOUND, "not found").into_response(),
    }
}

pub async fn face_gallery_thumb(
    State(s): State<AppState>,
    Path(name): Path<String>,
) -> Response {
    let root = s.inner.lock().unwrap().face_thumbs.clone();
    if !is_safe_jpg_name(&name) {
        return (StatusCode::NOT_FOUND, "not found").into_response();
    }
    serve_jpeg(root.join(name), true)
}

pub async fn learn_thumb(State(s): State<AppState>, Path(item_id): Path<String>) -> Response {
    let g = s.inner.lock().unwrap();
    let ok = !item_id.is_empty()
        && item_id.len() <= 40
        && item_id.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
    if !ok {
        // Python route regex is ^[A-Za-z0-9_-]{1,40}$ — non-matches fall through to 404.
        return (StatusCode::NOT_FOUND, "not found").into_response();
    }
    serve_jpeg(g.learn_pool.join("thumbs").join(format!("{item_id}.jpg")), true)
}

/// Latest `limit` valid JSON rows across per-camera `index.jsonl` files.
fn results_from_dir(dir: &std::path::Path, limit: usize) -> Vec<Value> {
    let mut rows: Vec<Value> = Vec::new();
    let Ok(rd) = std::fs::read_dir(dir) else { return rows };
    for e in rd.flatten() {
        let p = e.path().join("index.jsonl");
        let Ok(text) = std::fs::read_to_string(&p) else { continue };
        let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
        let start = lines.len().saturating_sub(limit);
        for l in &lines[start..] {
            if let Ok(v) = serde_json::from_str::<Value>(l) {
                rows.push(v);
            }
        }
    }
    rows.sort_by(|a, b| {
        let ta = a["ts"].as_f64().unwrap_or(0.0);
        let tb = b["ts"].as_f64().unwrap_or(0.0);
        tb.partial_cmp(&ta).unwrap_or(std::cmp::Ordering::Equal)
    });
    rows.truncate(limit);
    rows
}

pub async fn snapshots_list(
    State(s): State<AppState>,
    Query(q): Query<HashMap<String, String>>,
) -> Json<Value> {
    let limit = q
        .get("limit")
        .and_then(|v| v.trim().parse::<i64>().ok())
        .unwrap_or(30)
        .clamp(1, 200) as usize;
    let dir = s.inner.lock().unwrap().snapshots_dir.clone();
    let only_cam = q
        .get("cam_id")
        .and_then(|v| v.trim().parse::<i64>().ok());
    let mut rows = if let Some(cam) = only_cam {
        results_from_dir(&dir.join(cam.to_string()), limit)
    } else {
        results_from_dir(&dir, limit)
    };
    rows.truncate(limit);
    Json(json!({"snapshots": rows}))
}

pub async fn anpr_results(
    State(s): State<AppState>,
    Query(q): Query<HashMap<String, String>>,
) -> Json<Value> {
    let limit = q
        .get("limit")
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(30)
        .clamp(1, 500);
    let dir = s.inner.lock().unwrap().anpr_dir.clone();
    Json(json!({"results": results_from_dir(&dir, limit)}))
}

pub async fn face_results(
    State(s): State<AppState>,
    Query(q): Query<HashMap<String, String>>,
) -> Json<Value> {
    let limit = q
        .get("limit")
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(30)
        .clamp(1, 500);
    let dir = s.inner.lock().unwrap().face_dir.clone();
    Json(json!({"results": results_from_dir(&dir, limit)}))
}

pub async fn face_gallery(State(s): State<AppState>) -> Json<Value> {
    let g = s.inner.lock().unwrap();
    let Some(v) = crate::load_json(&g.face_gallery) else {
        return Json(json!({"identities": []}));
    };
    let identities: Vec<Value> = v
        .get("identities")
        .and_then(|i| i.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|it| {
                    let id = it.get("id").and_then(|x| x.as_str())?;
                    let n = it
                        .get("photos")
                        .and_then(|p| p.as_array().map(|a| a.len()))
                        .or_else(|| it.get("n_photos").and_then(|p| p.as_u64()).map(|x| x as usize))
                        .unwrap_or(0);
                    Some(json!({
                        "id": id,
                        "name": it.get("name").and_then(|x| x.as_str()).unwrap_or(id),
                        "n_photos": n,
                        "thumb": format!("/face_gallery_thumb/{id}.jpg"),
                    }))
                })
                .collect()
        })
        .unwrap_or_default();
    let mut out = json!({"identities": identities});
    for k in ["match_threshold", "created"] {
        if let Some(x) = v.get(k) {
            out[k] = x.clone();
        }
    }
    Json(out)
}

// ───────────────────────────── MJPEG ─────────────────────────────

async fn mjpeg(cam: i64, quality: u8) -> Response {
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Vec<u8>, std::io::Error>>(8);
    tokio::spawn(async move {
        let mut src = SyntheticSource::new(cam);
        while let Some(frame) = src.next_frame() {
            let chunk = mjpeg_chunk(&encode_jpeg(&frame.image, quality));
            if tx.send(Ok(chunk)).await.is_err() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(45)).await;
        }
    });
    let body = Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(rx));
    Response::builder()
        .header(
            header::CONTENT_TYPE,
            "multipart/x-mixed-replace; boundary=frame",
        )
        .header(header::CACHE_CONTROL, "no-store")
        .body(body)
        .unwrap()
}

pub async fn stream_mjpeg_all() -> Response {
    mjpeg(0, 80).await
}

pub async fn stream_mjpeg_cam(Path(cam): Path<i64>) -> Response {
    mjpeg(cam, 75).await
}

// ───────────────────────────── pages ─────────────────────────────

pub async fn index() -> Redirect {
    Redirect::to("/monitor")
}

fn find_static(name: &str) -> Option<std::path::PathBuf> {
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(d) = std::env::var("IBVAP_STATIC_DIR") {
        candidates.push(std::path::PathBuf::from(d).join(name));
    }
    candidates.push(std::path::PathBuf::from("static").join(name));
    candidates.push(std::path::PathBuf::from(r"F:\IBVAP\static").join(name));
    candidates.push(std::path::PathBuf::from(r"F:\IBVAP app\backend\app\static").join(name));
    candidates.into_iter().find(|p| p.is_file())
}

pub async fn monitor() -> Html<String> {
    match find_static("monitor.html") {
        Some(p) => match std::fs::read_to_string(&p) {
            Ok(t) => Html(t),
            Err(_) => Html(fallback_page("monitor.html exists but could not be read")),
        },
        None => Html(fallback_page("Python static/monitor.html was not found on this machine")),
    }
}

fn fallback_page(why: &str) -> String {
    format!(
        "<!doctype html><meta charset=\"utf-8\"><title>IBVAP-rs</title>\
         <h1>IBVAP-rs server</h1>\
         <p>Built-in fallback dashboard ({why}). The egui client and the Python \
         static dashboard remain the full UIs.</p>\
         <img src=\"/stream\" alt=\"synthetic camera stream\" style=\"max-width:960px;width:100%\">\
         <p>API: <a href=\"/status\">/status</a> · <a href=\"/api/streams\">/api/streams</a> · \
         <a href=\"/api/models\">/api/models</a></p>"
    )
}

pub async fn cam_page(Path(cam): Path<i64>) -> Html<String> {
    if let Some(p) = find_static("camera.html") {
        if let Ok(t) = std::fs::read_to_string(&p) {
            let html = t
                .replace("{{CAM_ID}}", &cam.to_string())
                .replace("__CAM_ID__", &cam.to_string());
            return Html(html);
        }
    }
    Html(format!(
        "<!doctype html><meta charset=\"utf-8\"><title>IBVAP camera {cam}</title>\
         <h1>Camera slot {cam}</h1>\
         <p>Fallback page — the Python camera.html was not found. A phone intake \
         socket is not implemented in ibvap-rs; this shows the synthetic stream.</p>\
         <img src=\"/stream/{cam}\" alt=\"camera {cam} stream\" style=\"max-width:960px;width:100%\">"
    ))
}
