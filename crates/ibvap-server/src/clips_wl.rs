//! New REST routes for Watchlists, 20s MP4 Incident Clips (with HTTP Range), and System Health.
use crate::{bad, now_s, AppState};
use axum::{
    body::Body,
    extract::{Path, Query, State},
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use ibvap_core::{WatchlistEntry, WatchlistKind};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};

pub async fn get_watchlists(State(s): State<AppState>) -> Json<Value> {
    let wl = s.runtime.watchlists.lock().unwrap();
    Json(json!({ "entries": wl.data.entries }))
}

pub async fn post_watchlist(
    State(s): State<AppState>,
    Json(body): Json<Value>,
) -> (StatusCode, Json<Value>) {
    let kind_str = body.get("kind").and_then(|v| v.as_str()).unwrap_or("");
    let kind = match kind_str {
        "plate_bolo" => WatchlistKind::PlateBolo,
        "plate_whitelist" => WatchlistKind::PlateWhitelist,
        "face_bolo" => WatchlistKind::FaceBolo,
        "face_vip" => WatchlistKind::FaceVip,
        _ => return bad("kind must be plate_bolo|plate_whitelist|face_bolo|face_vip"),
    };
    let value = body.get("value").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
    if value.is_empty() {
        return bad("value is required");
    }
    let id = body
        .get("id")
        .and_then(|v| v.as_str())
        .filter(|x| !x.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("wl_{}", (now_s() * 1000.0) as u64));
    let entry = WatchlistEntry {
        id,
        kind,
        value,
        label: body.get("label").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        severity: body.get("severity").and_then(|v| v.as_str()).unwrap_or("Critical").to_string(),
        enabled: body.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true),
        notes: body.get("notes").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        created_at: now_s(),
    };
    let mut wl = s.runtime.watchlists.lock().unwrap();
    let res = wl.upsert(entry.clone());
    let all = wl.data.clone();
    drop(wl);
    match res {
        Ok(saved) => {
            s.runtime.reload_watchlists(all);
            (StatusCode::ACCEPTED, Json(json!({ "saved": saved })))
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        ),
    }
}

pub async fn delete_watchlist(
    State(s): State<AppState>,
    Path(id): Path<String>,
) -> (StatusCode, Json<Value>) {
    let mut wl = s.runtime.watchlists.lock().unwrap();
    let removed = wl.remove(&id).unwrap_or(false);
    let all = wl.data.clone();
    drop(wl);
    if !removed {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("watchlist entry {id} not found") })),
        );
    }
    s.runtime.reload_watchlists(all);
    (StatusCode::ACCEPTED, Json(json!({ "deleted": id })))
}

pub async fn list_clips(
    State(s): State<AppState>,
    Query(q): Query<HashMap<String, String>>,
) -> Json<Value> {
    let cam_id = q.get("cam_id").and_then(|v| v.parse::<i64>().ok());
    let limit = q.get("limit").and_then(|v| v.parse::<usize>().ok()).unwrap_or(50).clamp(1, 500);
    let clips = s.runtime.clips_recorder_list(cam_id, limit);
    Json(json!({ "count": clips.len(), "clips": clips }))
}

pub async fn serve_clip(
    State(s): State<AppState>,
    Path((cam, name)): Path<(String, String)>,
    headers: HeaderMap,
) -> Response {
    let Ok(cam_id) = cam.parse::<i64>() else {
        return (StatusCode::NOT_FOUND, "not found").into_response();
    };
    let valid_name = !name.is_empty()
        && name.ends_with(".mp4")
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
    if !valid_name {
        return (StatusCode::NOT_FOUND, "not found").into_response();
    }
    let path = s.runtime.clips_dir.join(cam_id.to_string()).join(&name);
    let Ok(mut file) = std::fs::File::open(&path) else {
        return (StatusCode::NOT_FOUND, "not found").into_response();
    };
    let Ok(meta) = file.metadata() else {
        return (StatusCode::INTERNAL_SERVER_ERROR, "io error").into_response();
    };
    let total = meta.len();

    if let Some(range_val) = headers.get(header::RANGE).and_then(|v| v.to_str().ok()) {
        if let Some(spec) = range_val.strip_prefix("bytes=") {
            if let Some((start_s, end_s)) = spec.split_once('-') {
                let start = start_s.parse::<u64>().unwrap_or(0).min(total.saturating_sub(1));
                let end = if end_s.is_empty() {
                    total.saturating_sub(1)
                } else {
                    end_s.parse::<u64>().unwrap_or(total.saturating_sub(1)).min(total.saturating_sub(1))
                };
                if start <= end && total > 0 {
                    let len = (end - start + 1) as usize;
                    let mut buf = vec![0u8; len];
                    if file.seek(SeekFrom::Start(start)).is_ok() && file.read_exact(&mut buf).is_ok() {
                        return Response::builder()
                            .status(StatusCode::PARTIAL_CONTENT)
                            .header(header::CONTENT_TYPE, "video/mp4")
                            .header(header::ACCEPT_RANGES, "bytes")
                            .header(header::CONTENT_RANGE, format!("bytes {start}-{end}/{total}"))
                            .header(header::CONTENT_LENGTH, len)
                            .body(Body::from(buf))
                            .unwrap();
                    }
                }
            }
        }
    }

    let mut buf = Vec::with_capacity(total as usize);
    if file.read_to_end(&mut buf).is_err() {
        return (StatusCode::INTERNAL_SERVER_ERROR, "read error").into_response();
    }
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "video/mp4")
        .header(header::ACCEPT_RANGES, "bytes")
        .header(header::CONTENT_LENGTH, buf.len())
        .body(Body::from(buf))
        .unwrap()
}

pub async fn health(State(s): State<AppState>) -> Json<Value> {
    let m = s.runtime.metrics();
    let (uptime_s, stream_count, unsynced) = {
        let g = s.inner.lock().unwrap();
        let u = g.store.as_ref().and_then(|st| st.unsynced_count().ok()).unwrap_or(0);
        (g.started.elapsed().as_secs_f64(), g.streams.len(), u)
    };
    Json(json!({
        "ok": true,
        "uptime_s": (uptime_s * 10.0).round() / 10.0,
        "pipeline_active": s.runtime.pipeline_active(),
        "streams_configured": stream_count,
        "unsynced_events": unsynced,
        "provider": m.as_ref().map(|x| x.active_provider.clone()).unwrap_or_else(|| "none".into()),
        "tick_ms_ema": m.as_ref().map(|x| x.tick_ms_ema).unwrap_or(0.0),
        "total_frames_in": m.as_ref().map(|x| x.total_frames_in).unwrap_or(0),
        "total_events": m.as_ref().map(|x| x.total_events).unwrap_or(0),
        "cameras": m.map(|x| x.camera_health).unwrap_or_default(),
    }))
}
