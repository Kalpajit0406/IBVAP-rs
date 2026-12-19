//! File, stream and HTML page routes (snapshots, results, gallery, MJPEG).
use crate::AppState;
use axum::{
    body::Body,
    extract::{Path, Query, State},
    http::{header, StatusCode},
    response::{Html, IntoResponse, Redirect, Response},
    Json,
};
use ibvap_capture::{mjpeg_chunk, FrameSource, SyntheticSource};
use image::{Rgb, RgbImage};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::time::Duration;

fn is_safe_jpg_name(name: &str) -> bool {
    let b = name.as_bytes();
    if b.is_empty() || !b[0].is_ascii_alphanumeric() || !name.ends_with(".jpg") {
        return false;
    }
    b.iter()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-'))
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

pub async fn face_gallery_thumb(State(s): State<AppState>, Path(name): Path<String>) -> Response {
    let root = s.inner.lock().unwrap().face_thumbs.clone();
    if !is_safe_jpg_name(&name) {
        return (StatusCode::NOT_FOUND, "not found").into_response();
    }
    serve_jpeg(root.join(name), true)
}

pub async fn learn_thumb(State(s): State<AppState>, Path(item_id): Path<String>) -> Response {
    let g = s.inner.lock().unwrap();
    // Clients address thumbnails as `/learn/thumb/{id}.jpg` (the Flutter
    // dashboard) or `/learn/thumb/{id}`; the stored file is always `{id}.jpg`.
    let item_id = item_id.strip_suffix(".jpg").unwrap_or(&item_id).to_string();
    let ok = !item_id.is_empty()
        && item_id.len() <= 40
        && item_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
    if !ok {
        // Python route regex is ^[A-Za-z0-9_-]{1,40}$ — non-matches fall through to 404.
        return (StatusCode::NOT_FOUND, "not found").into_response();
    }
    serve_jpeg(
        g.learn_pool.join("thumbs").join(format!("{item_id}.jpg")),
        true,
    )
}

/// Latest `limit` valid JSON rows across per-camera `index.jsonl` files.
fn results_from_dir(dir: &std::path::Path, limit: usize) -> Vec<Value> {
    let mut rows: Vec<Value> = Vec::new();
    let Ok(rd) = std::fs::read_dir(dir) else {
        return rows;
    };
    for e in rd.flatten() {
        let p = e.path().join("index.jsonl");
        let Ok(text) = std::fs::read_to_string(&p) else {
            continue;
        };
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
    let only_cam = q.get("cam_id").and_then(|v| v.trim().parse::<i64>().ok());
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
                        .or_else(|| {
                            it.get("n_photos")
                                .and_then(|p| p.as_u64())
                                .map(|x| x as usize)
                        })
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

async fn mjpeg(state: AppState, cam: Option<i64>, quality: u8) -> Response {
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Vec<u8>, std::io::Error>>(8);
    tokio::spawn(async move {
        let target_cam = cam.unwrap_or(0);
        let mut src = SyntheticSource::new(target_cam);
        let mut last_seq = 0u64;
        loop {
            let live_jpg = if let Some(c) = cam {
                state.runtime.latest_for(c).and_then(|out| {
                    if out.seq != last_seq && !out.jpeg.is_empty() {
                        last_seq = out.seq;
                        Some(out.jpeg)
                    } else {
                        None
                    }
                })
            } else {
                state.runtime.latest_for(0).and_then(|out| {
                    if out.seq != last_seq && !out.jpeg.is_empty() {
                        last_seq = out.seq;
                        Some(out.jpeg)
                    } else {
                        None
                    }
                })
            };
            let chunk = if let Some(jpg) = live_jpg {
                mjpeg_chunk(&jpg)
            } else if !state.runtime.pipeline_active() {
                if let Some(frame) = src.next_frame() {
                    mjpeg_chunk(&ibvap_capture::fast_encode_jpeg(&frame.image, quality))
                } else {
                    break;
                }
            } else {
                tokio::time::sleep(Duration::from_millis(30)).await;
                continue;
            };
            if tx.send(Ok(chunk)).await.is_err() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(40)).await;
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

/// Compose the latest camera JPEGs into one mosaic image according to the
/// saved layout. Returns `(jpeg_bytes, (width, height))`.
pub fn compose_mosaic_jpeg(
    mode: &str,
    mains: &[i64],
    frames: &HashMap<i64, Vec<u8>>,
) -> (Vec<u8>, (u32, u32)) {
    let mut ids: Vec<i64> = frames.keys().copied().collect();
    ids.sort();
    let mv = crate::mosaic_value(mode, mains, &ids);
    let cw = mv["canvas"][0].as_u64().unwrap_or(480).max(1) as u32;
    let ch = mv["canvas"][1].as_u64().unwrap_or(270).max(1) as u32;
    let mut canvas = RgbImage::from_pixel(cw, ch, Rgb([6, 8, 11]));
    if let Some(tiles) = mv["tiles"].as_array() {
        for t in tiles {
            let cam = t["cam_id"].as_i64().unwrap_or(-1);
            let x = t["x"].as_i64().unwrap_or(0).max(0);
            let y = t["y"].as_i64().unwrap_or(0).max(0);
            let w = t["w"].as_u64().unwrap_or(0) as u32;
            let h = t["h"].as_u64().unwrap_or(0) as u32;
            let tw = w.min(cw.saturating_sub(x as u32));
            let th = h.min(ch.saturating_sub(y as u32));
            if tw == 0 || th == 0 {
                continue;
            }
            if let Some(bytes) = frames.get(&cam) {
                if let Ok(img) = image::load_from_memory(bytes) {
                    let resized = image::imageops::resize(
                        &img.to_rgb8(),
                        tw,
                        th,
                        image::imageops::FilterType::Triangle,
                    );
                    image::imageops::overlay(&mut canvas, &resized, x, y);
                    continue;
                }
            }
            let placeholder = RgbImage::from_pixel(tw, th, Rgb([12, 16, 22]));
            image::imageops::overlay(&mut canvas, &placeholder, x, y);
        }
    }
    let jpg = ibvap_capture::fast_encode_jpeg(&canvas, 80);
    (jpg, (cw, ch))
}

pub async fn stream_mosaic(State(s): State<AppState>) -> Response {
    let (mode, mains) = {
        let g = s.inner.lock().unwrap();
        let mode = g.layout["mode"].as_str().unwrap_or("grid").to_string();
        let mains: Vec<i64> = g.layout["mains"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_i64()).collect())
            .unwrap_or_default();
        (mode, mains)
    };
    let snap = s.runtime.latest_snapshot();
    let frames: HashMap<i64, Vec<u8>> = snap
        .into_iter()
        .filter(|(_, out)| !out.jpeg.is_empty())
        .map(|(id, out)| (id, out.jpeg))
        .collect();
    if frames.is_empty() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": "no live frames available for mosaic"})),
        )
            .into_response();
    }
    // Decode/resize/encode off the pipeline and runtime threads.
    let result =
        tokio::task::spawn_blocking(move || compose_mosaic_jpeg(&mode, &mains, &frames)).await;
    match result {
        Ok((jpg, _dims)) => Response::builder()
            .header(header::CONTENT_TYPE, "image/jpeg")
            .header(header::CACHE_CONTROL, "no-store")
            .header(header::CONTENT_LENGTH, jpg.len())
            .body(Body::from(jpg))
            .unwrap(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("mosaic encode failed: {e}"),
        )
            .into_response(),
    }
}

pub async fn stream_mjpeg_all(State(s): State<AppState>) -> Response {
    mjpeg(s, None, 80).await
}

pub async fn stream_mjpeg_cam(State(s): State<AppState>, Path(cam): Path<i64>) -> Response {
    mjpeg(s, Some(cam), 75).await
}

// ───────────────────────────── pages ─────────────────────────────

const EMBEDDED_MONITOR_HTML: &str = include_str!("../assets/monitor.html");
const EMBEDDED_CAMERA_HTML: &str = include_str!("../assets/camera.html");

pub async fn index() -> Redirect {
    Redirect::to("/monitor")
}

fn find_static(override_dir: Option<&std::path::Path>, name: &str) -> Option<std::path::PathBuf> {
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    if let Some(d) = override_dir {
        candidates.push(d.join(name));
    }
    if let Ok(d) = std::env::var("IBVAP_STATIC_DIR") {
        candidates.push(std::path::PathBuf::from(d).join(name));
    }
    candidates.push(std::path::PathBuf::from("static").join(name));
    candidates.into_iter().find(|p| p.is_file())
}

pub async fn monitor(State(s): State<AppState>) -> Html<String> {
    if let Some(p) = find_static(s.static_dir.as_deref(), "monitor.html") {
        if let Ok(t) = std::fs::read_to_string(&p) {
            return Html(t);
        }
    }
    Html(EMBEDDED_MONITOR_HTML.to_string())
}

pub async fn cam_page(State(s): State<AppState>, Path(cam): Path<i64>) -> Html<String> {
    let raw = find_static(s.static_dir.as_deref(), "camera.html")
        .and_then(|p| std::fs::read_to_string(&p).ok())
        .unwrap_or_else(|| EMBEDDED_CAMERA_HTML.to_string());
    let html = raw
        .replace("{{CAM_ID}}", &cam.to_string())
        .replace("__CAM_ID__", &cam.to_string());
    Html(html)
}

#[cfg(test)]
mod mosaic_tests {
    use super::*;

    fn solid_jpeg(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
        let img = RgbImage::from_pixel(w, h, Rgb(rgb));
        ibvap_capture::fast_encode_jpeg(&img, 95)
    }

    #[test]
    fn mosaic_grid_and_focus_dimensions_and_tile_positions() {
        let mut frames = HashMap::new();
        frames.insert(0i64, solid_jpeg(64, 48, [230, 30, 30]));
        frames.insert(1i64, solid_jpeg(64, 48, [30, 60, 230]));

        let (jpg, dims) = compose_mosaic_jpeg("grid", &[], &frames);
        assert_eq!(dims, (960, 270));
        let img = image::load_from_memory(&jpg).unwrap().to_rgb8();
        assert_eq!(img.dimensions(), (960, 270));
        let p0 = img.get_pixel(20, 20);
        let p1 = img.get_pixel(500, 20);
        assert!(p0[0] > 180 && p0[2] < 90, "tile0 red: {p0:?}");
        assert!(p1[2] > 170 && p1[0] < 100, "tile1 blue: {p1:?}");

        // Focus mode: main camera 0 at 480x270, camera 1 in the 240px strip.
        let (fjpg, fdims) = compose_mosaic_jpeg("focus", &[0], &frames);
        assert_eq!(fdims, (720, 270));
        let fimg = image::load_from_memory(&fjpg).unwrap().to_rgb8();
        assert_eq!(fimg.dimensions(), (720, 270));
        let main_px = fimg.get_pixel(100, 100);
        let strip_px = fimg.get_pixel(600, 100);
        assert!(main_px[0] > 180 && main_px[2] < 90, "main red: {main_px:?}");
        assert!(
            strip_px[2] > 170 && strip_px[0] < 100,
            "strip blue: {strip_px:?}"
        );
    }
}
