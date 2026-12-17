//! JSON API handlers. Contract source: `F:\IBVAP app\backend\app\server.py`.
use crate::{
    atomic_write, bad, mosaic_value, now_s, stem, tmp_sibling, utc_stamp, AppState, Inner,
};
use axum::{
    body::Body,
    extract::{Path, Query, State},
    http::{header, StatusCode},
    response::{IntoResponse, Json, Response},
};
use ibvap_core::{validate_fences, Fence};
use ibvap_logic::{event_payload, EventQuery};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::time::{Duration, Instant};

fn cfg_get<'a>(g: &'a Inner, path: &[&str]) -> Option<&'a Value> {
    g.cfg(path)
}

fn q_i64(q: &HashMap<String, String>, key: &str) -> Option<i64> {
    q.get(key).and_then(|s| s.trim().parse::<i64>().ok())
}
fn q_f64(q: &HashMap<String, String>, key: &str) -> Option<f64> {
    q.get(key).and_then(|s| s.trim().parse::<f64>().ok())
}

// ───────────────────────────── /status ─────────────────────────────

fn to_public_fence(f: &Fence) -> Value {
    let pts: Vec<[f64; 2]> = f
        .points
        .iter()
        .map(|p| [round_n(p[0], 5), round_n(p[1], 5)])
        .collect();
    let mut targets = f.targets.clone();
    targets.sort();
    json!({
        "id": f.id, "cam_id": f.cam_id, "kind": f.kind, "points": pts,
        "direction": f.direction, "targets": targets, "label": f.label, "enabled": f.enabled,
        "severity": f.severity, "loiter_after_s": f.loiter_after_s,
        "armed_from": f.armed_from, "armed_to": f.armed_to, "inbound": f.inbound,
        "follow_window_s": f.follow_window_s,
    })
}

fn round_n(x: f64, digits: i32) -> f64 {
    let m = 10f64.powi(digits);
    (x * m).round() / m
}

/// One `/devices` row per configured stream, mirroring the Python shape.
fn device_rows(g: &Inner) -> Vec<Value> {
    let mut rows = Vec::new();
    for s in &g.streams {
        let cam_id = s.get("id").and_then(|v| v.as_i64()).unwrap_or(0);
        let url = s.get("url").and_then(|v| v.as_str()).unwrap_or("ws");
        let transport = s.get("transport").and_then(|v| v.as_str()).unwrap_or("tcp");
        let decode_fps = s.get("decode_fps").and_then(|v| v.as_f64()).unwrap_or(15.0);
        // No Rust capture worker is attached to configured streams yet, so
        // every row honestly reports offline/not-connected.
        rows.push(json!({
            "cam_id": cam_id,
            "label": s.get("name").and_then(|v| v.as_str()).map(str::to_string).unwrap_or_else(|| format!("CAM-{:02}", cam_id + 1)),
            "kind": media_kind(url),
            "connected": false, "socket_open": false, "connected_at": null,
            "frames_received": 0, "requested": null, "negotiated": null,
            "delivered_fps": 0.0, "latency_ms": null, "resized": false, "normalised_to": null,
            "state": "offline", "infer_count": 0, "gated_count": 0, "gate_skip_pct": 0.0,
            "last_motion": null,
            "transport": transport, "decode_fps": decode_fps,
        }));
    }
    rows
}

pub fn media_kind(url: &str) -> &'static str {
    let u = url.trim().to_lowercase();
    if u.is_empty() || matches!(u.as_str(), "ws" | "phone" | "mobile" | "browser") {
        return "phone";
    }
    if u == "screen" {
        return "screen";
    }
    if u.starts_with("http://") || u.starts_with("https://") {
        let host = u
            .split("://")
            .nth(1)
            .unwrap_or("")
            .split(['/', ':', '?'])
            .next()
            .unwrap_or("");
        let yt = [
            "youtube.com",
            "www.youtube.com",
            "m.youtube.com",
            "music.youtube.com",
            "youtu.be",
            "www.youtu.be",
            "youtube-nocookie.com",
            "www.youtube-nocookie.com",
        ];
        return if yt.contains(&host) { "youtube" } else { "http" };
    }
    if u.starts_with("rtsp://") || u.starts_with("rtsps://") {
        return "rtsp";
    }
    if u.chars().all(|c| c.is_ascii_digit()) {
        return "webcam";
    }
    "file"
}

pub async fn status(State(s): State<AppState>) -> Json<Value> {
    let live_snap = s.runtime.latest_snapshot();
    let metrics = s.runtime.metrics();
    let pipeline_active = s.runtime.pipeline_active();
    let mut g = s.inner.lock().unwrap();
    g.frame_seq += 1;
    let mut rows = device_rows(&g);
    let mut cameras = Map::new();
    let mut live_ids = Vec::new();
    let mut meta_map = Map::new();
    for r in &mut rows {
        let cid_num = r["cam_id"].as_i64().unwrap_or(0);
        let cid = cid_num.to_string();
        let live_out = live_snap.get(&cid_num);
        let phone_st = s.runtime.phone_hub.stats(cid_num);
        let rtsp_st = s.runtime.rtsp_stats_for(cid_num);
        let frames_rx = phone_st.frames_in.max(rtsp_st.as_ref().map(|x| x.frames_decoded).unwrap_or(0));
        let is_live = live_out.is_some() || phone_st.connected || rtsp_st.as_ref().is_some_and(|x| x.frames_decoded > 0);
        if is_live {
            live_ids.push(cid_num);
        }
        r["connected"] = json!(is_live);
        r["socket_open"] = json!(phone_st.connected);
        r["frames_received"] = json!(frames_rx);
        r["state"] = json!(if is_live { "live" } else { "offline" });
        cameras.insert(
            cid.clone(),
            json!({"live": is_live, "socket_open": phone_st.connected, "frames_received": frames_rx}),
        );
        if let Some(lo) = live_out {
            meta_map.insert(cid, serde_json::to_value(lo).unwrap_or(json!({})));
        }
    }
    live_ids.sort();
    let mut geo_fences: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    for f in &g.fences.fences {
        if f.enabled {
            geo_fences
                .entry(f.cam_id.to_string())
                .or_default()
                .push(to_public_fence(f));
        }
    }
    let geo_count: usize = geo_fences.values().map(|v| v.len()).sum();
    let mode = g.layout["mode"].as_str().unwrap_or("grid").to_string();
    let mains: Vec<i64> = g.layout["mains"]
        .as_array()
        .map(|a| a.iter().filter_map(|v| v.as_i64()).collect())
        .unwrap_or_default();
    let mosaic = mosaic_value(&mode, &mains, &live_ids);
    let learning_enabled = g.cfg_bool(&["learning", "enabled"], true);
    let calibration_enabled = g.cfg_bool(&["learning", "calibration", "enabled"], true);
    let last_train = g.last_train.clone();
    let active_model = g.active_model.clone();
    let switching = g.switching;
    let uptime = g.started.elapsed().as_secs_f64();
    let inf_ms = metrics.as_ref().map(|m| m.tick_ms_ema).unwrap_or(0.0);
    let frames_proc = metrics.as_ref().map(|m| m.total_frames_in).unwrap_or(0);
    Json(json!({
        "device": g.cfg_str(&["display", "device"], "ibvap"),
        "engine": "ibvap-rs",
        "pipeline_active": pipeline_active,
        "provider": metrics.as_ref().map(|m| m.active_provider.clone()).unwrap_or_else(|| "none".into()),
        "uptime_s": uptime,
        "active_model": active_model,
        "switching": switching,
        "cameras": cameras,
        "devices": rows,
        "frames_processed": frames_proc,
        "inference_ms": (inf_ms * 100.0).round() / 100.0,
        "fps": if inf_ms > 0.0 { ((1000.0 / inf_ms).min(30.0) * 10.0).round() / 10.0 } else { 0.0 },
        "pipeline": {
            "muxer_tps": 0.0, "worker_bps": 0.0, "snapshots_dropped": 0,
            "mean_batch": 0.0, "last_batch": 0,
            "detector_passes": metrics.as_ref().map(|m| m.total_ticks).unwrap_or(0),
            "frames_inferred": frames_proc, "frames_gated": 0, "frames_rate_skipped": 0,
            "frames_duplicate": 0, "gpu_saving_pct": 0.0
        },
        "buffered_bgr": live_snap.len(),
        "meta": meta_map,
        "anpr": {"enabled": pipeline_active},
        "vehicle_type": {"enabled": pipeline_active},
        "anpr_results": {"enabled": pipeline_active},
        "weapon": {"enabled": pipeline_active},
        "face": {"enabled": pipeline_active},
        "uplink": {"enabled": true},
        "alerts": [],
        "behaviour": {"enabled": pipeline_active},
        "face_results": {"enabled": pipeline_active},
        "input_mode": "all",
        "geofence": {
            "enabled": true, "fences": geo_fences, "active": geo_count,
            "crossings": 0, "dwelling": 0
        },
        "learning": {
            "enabled": learning_enabled,
            "calibration": {"enabled": calibration_enabled},
            "last_train": last_train
        },
        "snapshots": {"enabled": pipeline_active},
        "mosaic": mosaic
    }))
}

pub async fn devices(State(s): State<AppState>) -> Json<Value> {
    let live_snap = s.runtime.latest_snapshot();
    let g = s.inner.lock().unwrap();
    let mut rows = device_rows(&g);
    for r in &mut rows {
        let cid = r["cam_id"].as_i64().unwrap_or(0);
        let st = s.runtime.phone_hub.stats(cid);
        let rtsp = s.runtime.rtsp_stats_for(cid);
        let live = live_snap.contains_key(&cid) || st.connected || rtsp.as_ref().is_some_and(|x| x.frames_decoded > 0);
        r["connected"] = json!(live);
        r["socket_open"] = json!(st.connected);
        r["frames_received"] = json!(st.frames_in.max(rtsp.as_ref().map(|x| x.frames_decoded).unwrap_or(0)));
        r["state"] = json!(if live { "live" } else { "offline" });
    }
    Json(json!({"count": rows.len(), "devices": rows}))
}

pub async fn meta(State(s): State<AppState>, Path(cam): Path<i64>) -> Json<Value> {
    match s.runtime.latest_for(cam) {
        Some(out) => Json(serde_json::to_value(out).unwrap_or_else(|_| json!({}))),
        None => Json(json!({})),
    }
}

// ───────────────────────────── models ─────────────────────────────

fn registry_entries(g: &Inner) -> Map<String, Value> {
    let mut out = Map::new();
    let reg = crate::load_json(&g.registry_path).unwrap_or_else(|| json!([]));
    let entries: Vec<Value> = match reg {
        Value::Array(a) => a,
        Value::Object(o) => o
            .get("models")
            .and_then(|m| m.as_array().cloned())
            .unwrap_or_default(),
        _ => vec![],
    };
    for e in entries {
        let Some(name) = e.get("name").and_then(|v| v.as_str()) else { continue };
        out.insert(
            name.to_string(),
            json!({
                "label": e.get("label").and_then(|v| v.as_str()).unwrap_or(name),
                "ref": true,
                "delta": e.get("delta").cloned().unwrap_or(Value::Null),
                "base_mAP": e.get("base_mAP50_95").cloned().unwrap_or(Value::Null),
                "ft_mAP": e.get("ft_mAP50_95").and_then(|v| v.as_f64())
                    .or_else(|| e.get("mAP50_95").and_then(|v| v.as_f64())).unwrap_or(0.0),
                "kind": e.get("kind").and_then(|v| v.as_str()).unwrap_or("fine-tuned"),
                "dataset": e.get("dataset").and_then(|v| v.as_str()).unwrap_or(""),
                "created": e.get("created").cloned().unwrap_or(Value::Null),
                "weights": e.get("weights").cloned().unwrap_or(Value::Null),
            }),
        );
    }
    out
}

pub async fn models(State(s): State<AppState>) -> Json<Value> {
    let g = s.inner.lock().unwrap();
    let mut profiles = Vec::new();
    if let Some(Value::Object(m)) = cfg_get(&g, &["model_profiles"]) {
        for (name, v) in m {
            profiles.push(json!({
                "name": name,
                "label": v.get("label").and_then(|x| x.as_str()).unwrap_or(name),
            }));
        }
    }
    let registry = Value::Object(registry_entries(&g));
    let weapons = crate::load_json(&g.weapon_registry_path).unwrap_or_else(|| json!([]));
    let mut files = Vec::new();
    let mut seen = HashSet::new();
    for dir in [g.models_dir.clone(), PathBuf::from(".")] {
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            let ext = p.extension().and_then(|x| x.to_str()).unwrap_or("").to_lowercase();
            if !matches!(ext.as_str(), "pt" | "engine" | "onnx") {
                continue;
            }
            let Some(name) = p.file_name().and_then(|x| x.to_str()) else { continue };
            if !seen.insert(name.to_string()) {
                continue;
            }
            let md = e.metadata().ok();
            files.push(json!({
                "name": p.file_stem().and_then(|x| x.to_str()).unwrap_or(name),
                "file": name, "filename": name,
                "size_mb": md.as_ref().map(|m| (m.len() as f64 / 1_048_576.0 * 100.0).round() / 100.0).unwrap_or(0.0),
                "modified": md.as_ref().and_then(|m| m.modified().ok())
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| d.as_secs_f64()).unwrap_or(0.0),
                "type": ext,
                "weights": name,
            }));
        }
    }
    files.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
    Json(json!({
        "active": g.active_model, "switching": g.switching,
        "profiles": profiles, "registry": registry, "weapons": weapons,
        "weapon_active": {"enabled": false}, "anpr_active": {"enabled": false},
        "files": files
    }))
}

pub async fn switch_model(
    State(s): State<AppState>,
    Json(b): Json<Value>,
) -> (StatusCode, Json<Value>) {
    let mut g = s.inner.lock().unwrap();
    if let Some(wref) = b.get("weights_ref").and_then(|v| v.as_str()) {
        let reg = registry_entries(&g);
        let Some(entry) = reg.get(wref) else {
            return bad(format!("Unknown weights_ref '{wref}'"));
        };
        let label = entry["label"].as_str().unwrap_or(wref).to_string();
        g.active_model = label;
        g.switch_target = Some(wref.to_string());
        return (
            StatusCode::ACCEPTED,
            Json(json!({"queued": wref, "note": "no hot-swap inference worker is running in ibvap-rs; recorded target only"})),
        );
    }
    if let Some(weights) = b.get("weights").and_then(|v| v.as_str()) {
        let pose = b
            .get("pose_weights")
            .and_then(|v| v.as_str())
            .unwrap_or("yolo26n-pose.pt");
        let name = b
            .get("label")
            .or_else(|| b.get("name"))
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| stem(weights));
        g.active_model = name.clone();
        g.switch_target = Some(weights.to_string());
        let wpath = if PathBuf::from(weights).is_file() {
            PathBuf::from(weights)
        } else {
            g.models_dir.join(weights)
        };
        if wpath.is_file() {
            s.runtime.swap_detector(wpath, 8);
        }
        return (
            StatusCode::ACCEPTED,
            Json(json!({"queued": name, "weights": weights, "pose_weights": pose})),
        );
    }
    let profile = b
        .get("profile")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_lowercase();
    let mut valid: Vec<String> = Vec::new();
    if let Some(Value::Object(m)) = cfg_get(&g, &["model_profiles"]) {
        valid = m.keys().cloned().collect();
    }
    if !valid.iter().any(|p| p == &profile) {
        return bad(format!(
            "Unknown profile '{profile}'. Valid profiles: [{}]",
            valid.join(", ")
        ));
    }
    g.active_model = profile.clone();
    g.switch_target = Some(profile.clone());
    (
        StatusCode::ACCEPTED,
        Json(json!({"queued": profile, "note": "no hot-swap inference worker is running in ibvap-rs; recorded target only"})),
    )
}

// ───────────────────────────── fences ─────────────────────────────

pub async fn get_fences(
    State(s): State<AppState>,
    Query(q): Query<HashMap<String, String>>,
) -> Json<Value> {
    let g = s.inner.lock().unwrap();
    let cam_filter = q.get("cam_id").and_then(|v| v.trim().parse::<i64>().ok());
    let fences: Vec<Value> = g
        .fences
        .fences
        .iter()
        .filter(|f| cam_filter.map(|c| f.cam_id == c).unwrap_or(true))
        .map(|f| serde_json::to_value(f).unwrap_or(Value::Null))
        .collect();
    Json(json!({"fences": fences}))
}

fn rand_hex6() -> String {
    let mut b = [0u8; 3];
    let _ = getrandom::getrandom(&mut b);
    format!("{:02x}{:02x}{:02x}", b[0], b[1], b[2])
}

pub async fn post_fences(
    State(s): State<AppState>,
    Json(body): Json<Value>,
) -> (StatusCode, Json<Value>) {
    let Some(list) = body.get("fences").filter(|v| v.is_array()) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"errors": ["body must be {\"fences\": [...]}"]})),
        );
    };
    let errs = validate_fences(list);
    if !errs.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({"errors": errs})));
    }
    let mut parsed: Vec<Fence> = Vec::new();
    for raw in list.as_array().unwrap() {
        let mut f: Fence = match serde_json::from_value(raw.clone()) {
            Ok(f) => f,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"errors": [format!("fence: {e}")]})),
                )
            }
        };
        if f.id.trim().is_empty() {
            f.id = format!("f_{}", rand_hex6());
        }
        if f.created_at.is_none() {
            f.created_at = Some(now_s());
        }
        parsed.push(f);
    }
    let mut g = s.inner.lock().unwrap();
    let n = parsed.len();
    // Preserve file-level unknown keys (e.g. "_comment") and update any top-level keys sent in body.
    if let Some(obj) = body.as_object() {
        for (k, v) in obj {
            if k != "fences" {
                g.fences.extra.insert(k.clone(), v.clone());
            }
        }
    }
    g.fences.fences = parsed.clone();
    let text = match serde_json::to_string_pretty(&g.fences) {
        Ok(t) => t,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))),
    };
    if let Err(e) = atomic_write(&g.fences_path, &text) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": format!("could not save fences: {e}")})),
        );
    }
    s.runtime.reload_fences(parsed);
    (StatusCode::ACCEPTED, Json(json!({"saved": n})))
}

pub async fn delete_fence(
    State(s): State<AppState>,
    Path(id): Path<String>,
) -> (StatusCode, Json<Value>) {
    let mut g = s.inner.lock().unwrap();
    g.fences.fences.retain(|f| f.id != id);
    let updated_fences = g.fences.fences.clone();
    let text = serde_json::to_string_pretty(&g.fences).unwrap_or_default();
    if let Err(e) = atomic_write(&g.fences_path, &text) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": format!("could not save fences: {e}")})),
        );
    }
    s.runtime.reload_fences(updated_fences);
    (StatusCode::ACCEPTED, Json(json!({"deleted": id})))
}

// ───────────────────────────── events ─────────────────────────────

fn query_from(g: &Inner, q: &HashMap<String, String>, default_limit: i64) -> EventQuery {
    let since_id = q.get("since_id").cloned().filter(|s| !s.is_empty());
    let s = g.cfg_str(&["site", "site_id"], "");
    let _ = s;
    EventQuery {
        limit: q_i64(q, "limit").unwrap_or(default_limit),
        cam_id: q_i64(q, "cam_id"),
        level: q.get("level").cloned().filter(|s| !s.is_empty()),
        since: q_f64(q, "since"),
        severity: q.get("severity").cloned().filter(|s| !s.is_empty()),
        category: q.get("category").cloned().filter(|s| !s.is_empty()),
        since_id: since_id.clone(),
        until: q_f64(q, "until"),
        ascending: since_id.is_some(),
    }
}

pub async fn events(
    State(s): State<AppState>,
    Query(q): Query<HashMap<String, String>>,
) -> Json<Value> {
    let g = s.inner.lock().unwrap();
    let Some(st) = g.store.as_ref() else {
        return Json(json!({"events": [], "counts": {}, "available": false}));
    };
    let query = query_from(&g, &q, 100);
    let rows = st.query(&query).unwrap_or_default();
    let counts = st
        .counts_by_level(query.since)
        .map(Value::Object)
        .unwrap_or_else(|_| json!({}));
    let next_since_id = if query.since_id.is_some() {
        rows.last()
    } else {
        rows.first()
    }
    .and_then(|r| r.get("event_id").cloned())
    .unwrap_or(Value::Null);
    Json(json!({"events": rows, "counts": counts, "next_since_id": next_since_id}))
}

pub async fn ack_event(
    State(s): State<AppState>,
    Path(id): Path<String>,
    body: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> (StatusCode, Json<Value>) {
    let b = match body {
        Ok(Json(v)) => v,
        Err(_) => return bad("operator is required"),
    };
    let operator = b.get("operator").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
    if operator.is_empty() {
        return bad("operator is required");
    }
    let note = b.get("note").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let g = s.inner.lock().unwrap();
    let Some(st) = g.store.as_ref() else {
        return (StatusCode::NOT_FOUND, Json(json!({"error": "unknown event"})));
    };
    let row = match st.ack(&id, &operator, &note) {
        Ok(Some(r)) => r,
        Ok(None) => return (StatusCode::NOT_FOUND, Json(json!({"error": "unknown event"}))),
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))),
    };
    let already = row
        .get("ack_hash")
        .and_then(|v| v.as_str())
        .map(|s| !s.is_empty())
        .unwrap_or(false);
    if !already {
        let rec = json!({
            "type": "ack",
            "event_id": id,
            "operator": operator,
            "note": note,
            "acked_at": row.get("acked_at").cloned().unwrap_or(Value::Null),
            "cam_id": row.get("cam_id").cloned().unwrap_or(Value::Null),
            "severity": row.get("severity").cloned().unwrap_or(Value::Null),
            "category": row.get("category").cloned().unwrap_or(Value::Null),
            "of_hash": g.chain.tip(),
        });
        if let Ok(h) = g.chain.append(rec) {
            let _ = st.set_ack_hash(&id, &h);
            if let Ok(Some(updated)) = st.ack(&id, &operator, &note) {
                return (StatusCode::OK, Json(json!({"ok": true, "event": updated})));
            }
        }
    }
    (StatusCode::OK, Json(json!({"ok": true, "event": row})))
}

fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

const CSV_COLS: &[&str] = &[
    "event_id", "ts_utc", "site_id", "post_name", "cam_id", "cam_name", "lat", "lon",
    "severity", "category", "score", "persons", "vehicles", "ev_hash", "acked_at",
    "acked_by", "ack_note", "details",
];

fn cell(v: &Value, col: &str) -> String {
    match v.get(col) {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => {
            if col == "details" {
                serde_json::to_string(other).unwrap_or_default()
            } else {
                other.to_string()
            }
        }
    }
}

pub async fn events_export(
    State(s): State<AppState>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let g = s.inner.lock().unwrap();
    let rows = match g.store.as_ref() {
        Some(st) => {
            let mut query = query_from(&g, &q, 1000);
            query.since_id = None;
            query.ascending = true;
            if query.until.is_none() {
                query.until = None;
            }
            st.query(&query).unwrap_or_default()
        }
        None => vec![],
    };
    if q.get("fmt").map(|f| f == "json").unwrap_or(false) {
        return Json(json!({"events": rows, "count": rows.len()})).into_response();
    }
    let mut out = CSV_COLS.join(",");
    out.push('\n');
    for r in &rows {
        let line: Vec<String> = CSV_COLS.iter().map(|c| csv_field(&cell(r, c))).collect();
        out.push_str(&line.join(","));
        out.push('\n');
    }
    let name = format!("ibvap_events_{}.csv", utc_stamp(now_s()));
    Response::builder()
        .header(header::CONTENT_TYPE, "text/csv; charset=utf-8")
        .header(
            header::CONTENT_DISPOSITION,
            format!("attachment; filename=\"{name}\""),
        )
        .body(Body::from(out))
        .unwrap()
}

pub async fn events_stream(
    State(s): State<AppState>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Vec<u8>, std::io::Error>>(64);
    let cam_id = q_i64(&q, "cam_id");
    tokio::spawn(async move {
        let mut cursor: Option<String> = q.get("since_id").cloned().filter(|s| !s.is_empty());
        if tx.send(Ok(b": connected\n\n".to_vec())).await.is_err() {
            return;
        }
        let mut idle = 0u32;
        loop {
            let batch: Vec<Value> = {
                let g = s.inner.lock().unwrap();
                match g.store.as_ref() {
                    Some(st) => {
                        let query = EventQuery {
                            limit: 200,
                            cam_id,
                            since_id: cursor.clone(),
                            ascending: true,
                            ..Default::default()
                        };
                        st.query(&query)
                            .unwrap_or_default()
                            .into_iter()
                            .filter(|r| {
                                cursor.as_ref().map(|c| r["event_id"].as_str() != Some(c.as_str())).unwrap_or(true)
                            })
                            .collect()
                    }
                    None => vec![],
                }
            };
            if batch.is_empty() {
                idle += 1;
                if idle >= 15 {
                    idle = 0;
                    if tx.send(Ok(b": keep-alive\n\n".to_vec())).await.is_err() {
                        break;
                    }
                }
            } else {
                idle = 0;
                for r in batch {
                    let id = r["event_id"].as_str().unwrap_or("").to_string();
                    let ev = r["category"]
                        .as_str()
                        .filter(|c| !c.is_empty())
                        .unwrap_or("event")
                        .to_string();
                    let data = event_payload(&r).to_string();
                    let msg = format!("id: {id}\nevent: {ev}\ndata: {data}\n\n");
                    if tx.send(Ok(msg.into_bytes())).await.is_err() {
                        return;
                    }
                    cursor = Some(id);
                }
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    });
    let body = Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(rx));
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-store")
        .header("X-Accel-Buffering", "no")
        .body(body)
        .unwrap()
}

// ───────────────────────────── evidence ─────────────────────────────

pub async fn evidence_verify(State(s): State<AppState>) -> Json<Value> {
    let g = s.inner.lock().unwrap();
    let t0 = Instant::now();
    let mut v = g.chain.summary();
    let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
    v["checked_at"] = json!((now_s() * 1000.0).round() / 1000.0);
    v["elapsed_ms"] = json!((elapsed * 10.0).round() / 10.0);
    Json(v)
}

pub async fn evidence_recent(
    State(s): State<AppState>,
    Query(q): Query<HashMap<String, String>>,
) -> Json<Value> {
    let limit = q_i64(&q, "limit").unwrap_or(50).clamp(1, 500) as usize;
    let g = s.inner.lock().unwrap();
    Json(json!({"records": g.chain.tail(limit)}))
}

// ───────────────────────────── streams ─────────────────────────────

fn stream_type(url: &str) -> &'static str {
    media_kind(url)
}

fn is_ws(url: &str) -> bool {
    let u = url.trim().to_lowercase();
    u.is_empty() || matches!(u.as_str(), "ws" | "phone" | "mobile" | "browser")
}

fn stream_public(g: &Inner, s: &Value) -> Value {
    let id = s.get("id").and_then(|v| v.as_i64()).unwrap_or(0);
    let raw = s.get("url").and_then(|v| v.as_str()).unwrap_or("ws").to_string();
    let ws = is_ws(&raw);
    let ip = g.cfg_str(&["cctv", "ingest", "lan_ip"], "127.0.0.1");
    let https_port = g.https_port;
    json!({
        "id": id,
        "name": s.get("name").and_then(|v| v.as_str()).unwrap_or(""),
        "url": raw.clone(), // redacted below for non-WS
        "raw_url": raw,
        "type": stream_type(&raw),
        "enabled": s.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true),
        "zone_sensitivity": s.get("zone_sensitivity").and_then(|v| v.as_f64()).unwrap_or(0.6),
        "transport": s.get("transport").and_then(|v| v.as_str()).unwrap_or("tcp"),
        "decode_fps": s.get("decode_fps").and_then(|v| v.as_f64()).unwrap_or(15.0),
        "live": false, "frames_received": 0,
        "phone_url": if ws { Some(format!("https://{ip}:{https_port}/cam/{id}")) } else { None },
    })
    .tap_redact(ws)
}

trait Redact {
    fn tap_redact(self, keep: bool) -> Value;
}
impl Redact for Value {
    fn tap_redact(mut self, keep: bool) -> Value {
        if !keep {
            if let Some(raw) = self["raw_url"].as_str().map(str::to_string) {
                self["url"] = json!(ibvap_capture::redact_url(&raw));
            }
        }
        self
    }
}

pub async fn get_streams(State(s): State<AppState>) -> Json<Value> {
    let g = s.inner.lock().unwrap();
    let rows: Vec<Value> = g.streams.iter().map(|st| stream_public(&g, st)).collect();
    Json(json!({
        "lan_ip": g.cfg_str(&["cctv", "ingest", "lan_ip"], "127.0.0.1"),
        "https_port": g.https_port,
        "lan_phone_intake": g.lan_phone_intake,
        "http_port": g.http_port,
        "streams": rows
    }))
}

fn save_streams(g: &Inner) -> std::io::Result<()> {
    let tmp = tmp_sibling(&g.streams_path);
    if let Some(parent) = g.streams_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&tmp, serde_json::to_string_pretty(&json!({"streams": g.streams})).unwrap_or_default())?;
    std::fs::rename(&tmp, &g.streams_path)
}

fn cam_label(cam_id: i64) -> String {
    format!("CAM-{:02}", cam_id + 1)
}

pub async fn post_streams(
    State(s): State<AppState>,
    Json(mut payload): Json<Value>,
) -> (StatusCode, Json<Value>) {
    if !payload.is_object() {
        return bad("body must be a JSON object");
    }
    let mut g = s.inner.lock().unwrap();
    let cam_id = match payload.get("id").and_then(|v| {
        v.as_i64().or_else(|| v.as_str().and_then(|x| x.trim().parse::<i64>().ok()))
    }) {
        Some(id) => id,
        None => {
            let used: HashSet<i64> = g
                .streams
                .iter()
                .filter_map(|x| x.get("id").and_then(|v| v.as_i64()))
                .collect();
            let mut c = 0i64;
            while used.contains(&c) {
                c += 1;
            }
            c
        }
    };
    payload["id"] = json!(cam_id);
    let defaults = |k: &str, v: Value| -> Value {
        payload.get(k).cloned().unwrap_or(v)
    };
    let entry = json!({
        "id": cam_id,
        "name": defaults("name", json!(cam_label(cam_id))),
        "url": defaults("url", json!("ws")),
        "zone_sensitivity": defaults("zone_sensitivity", json!(0.6)),
        "transport": defaults("transport", json!("tcp")),
        "decode_fps": defaults("decode_fps", json!(15.0)),
        "enabled": defaults("enabled", json!(true)),
    });
    // Merge so unknown keys the client sent survive in streams.json.
    let mut merged = entry;
    if let (Some(dst), Some(src)) = (merged.as_object_mut(), payload.as_object()) {
        for (k, v) in src {
            dst.entry(k.clone()).or_insert_with(|| v.clone());
        }
    }
    g.streams.retain(|x| x.get("id").and_then(|v| v.as_i64()) != Some(cam_id));
    g.streams.push(merged.clone());
    g.streams.sort_by_key(|x| x.get("id").and_then(|v| v.as_i64()).unwrap_or(0));
    if let Err(e) = save_streams(&g) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": format!("could not save streams: {e}")})),
        );
    }
    s.runtime.sync_streams(&g.streams);
    let saved = stream_public(&g, &merged);
    (StatusCode::ACCEPTED, Json(json!({"saved": saved})))
}

pub async fn delete_stream(
    State(s): State<AppState>,
    Path(cam_id): Path<String>,
) -> (StatusCode, Json<Value>) {
    let parsed_id = cam_id.trim().parse::<i64>().ok();
    let mut g = s.inner.lock().unwrap();
    let before = g.streams.len();
    if let Some(id) = parsed_id {
        g.streams.retain(|x| x.get("id").and_then(|v| v.as_i64()) != Some(id));
        if let Some(mains) = g.layout.get_mut("mains").and_then(|m| m.as_array_mut()) {
            mains.retain(|m| m.as_i64() != Some(id));
        }
    }
    let configured = g.streams.len() != before;
    if configured {
        let _ = save_streams(&g);
        s.runtime.sync_streams(&g.streams);
    }
    if !configured {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"error": format!("{cam_id} does not exist")})),
        );
    }
    (StatusCode::ACCEPTED, Json(json!({"deleted": parsed_id, "configured": configured})))
}

fn pullable(url: &str) -> bool {
    matches!(stream_type(url), "rtsp" | "http" | "youtube" | "file" | "webcam" | "screen")
}

pub async fn reconnect(
    State(s): State<AppState>,
    Path(cam_id): Path<String>,
) -> (StatusCode, Json<Value>) {
    let id = cam_id.trim().parse::<i64>().ok();
    let found = {
        let g = s.inner.lock().unwrap();
        id.and_then(|i| {
            g.streams
                .iter()
                .find(|x| x.get("id").and_then(|v| v.as_i64()) == Some(i))
                .cloned()
        })
    };
    let ok = found
        .as_ref()
        .map(|x| pullable(x.get("url").and_then(|v| v.as_str()).unwrap_or("")))
        .unwrap_or(false);
    if !ok {
        return bad(format!("{cam_id} is not a pullable camera"));
    }
    let worker = if let (Some(i), Some(cfg)) = (id, found.as_ref()) {
        s.runtime.restart_stream(i, cfg)
    } else {
        false
    };
    (
        StatusCode::ACCEPTED,
        Json(json!({"reconnecting": cam_id, "worker": worker})),
    )
}

pub async fn streams_probe(
    State(_s): State<AppState>,
    body: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> (StatusCode, Json<Value>) {
    let url = body
        .ok()
        .and_then(|Json(v)| v.get("url").and_then(|u| u.as_str()).map(str::to_string))
        .unwrap_or_default();
    let u = url.trim();
    if u.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": "URL is required"})));
    }
    if is_ws(u) || u.eq_ignore_ascii_case("screen") || u.to_ascii_lowercase().starts_with("monitor:") {
        return (
            StatusCode::OK,
            Json(json!({"ok": true, "note": "Phone / screen slots aren't network streams — nothing to probe. Save the camera and it will appear once connected."})),
        );
    }
    if u.to_ascii_lowercase().starts_with("rtsp://") || u.to_ascii_lowercase().starts_with("rtsps://") {
        let res = ibvap_capture::discover::probe_rtsp_url(u, 4000).await;
        return (StatusCode::OK, serde_json::to_value(res).unwrap_or_else(|_| json!({"ok": false})).into());
    }
    (
        StatusCode::OK,
        Json(json!({"ok": std::path::Path::new(u).is_file() || u.starts_with("http"), "note": "local/http source checked"})),
    )
}

pub async fn streams_discover(State(_s): State<AppState>) -> Json<Value> {
    let devices = tokio::task::spawn_blocking(|| ibvap_capture::discover::discover_onvif(1200))
        .await
        .unwrap_or_default();
    Json(json!({"count": devices.len(), "devices": devices}))
}

pub async fn mobile_info(State(s): State<AppState>) -> Json<Value> {
    let g = s.inner.lock().unwrap();
    let lan_ip = g.cfg_str(&["cctv", "ingest", "lan_ip"], "127.0.0.1");
    let http_port = g.http_port;
    let slots: Vec<Value> = g
        .streams
        .iter()
        .filter(|st| is_ws(st.get("url").and_then(|v| v.as_str()).unwrap_or("ws")))
        .map(|st| {
            let id = st.get("id").and_then(|v| v.as_i64()).unwrap_or(0);
            let pst = s.runtime.phone_hub.stats(id);
            json!({
                "id": id,
                "name": st.get("name").and_then(|v| v.as_str()).unwrap_or(""),
                "url": format!("https://{lan_ip}:{}/cam/{id}", g.https_port),
                "connected": pst.connected,
                "frames_received": pst.frames_in
            })
        })
        .collect();
    let cert_dir = PathBuf::from(g.cfg_str(&["cctv", "ingest", "cert_dir"], "certs"));
    let have_cert = cert_dir.join("cert.pem").exists() && cert_dir.join("key.pem").exists();
    Json(json!({
        "lan_ip": lan_ip, "https_port": g.https_port,
        "lan_phone_intake": g.lan_phone_intake, "http_port": http_port,
        "have_cert": have_cert, "slots": slots
    }))
}

pub async fn layout(
    State(s): State<AppState>,
    Json(b): Json<Value>,
) -> (StatusCode, Json<Value>) {
    let mode = b.get("mode").and_then(|v| v.as_str()).unwrap_or("");
    if !matches!(mode, "grid" | "focus") {
        return bad("mode: grid|focus");
    }
    let mains: Vec<i64> = match b.get("mains") {
        None | Some(Value::Null) => vec![],
        Some(Value::Array(a)) => {
            let mut out = Vec::new();
            for v in a {
                match v.as_i64() {
                    Some(i) => out.push(i),
                    None => return bad("mains: list[int]"),
                }
            }
            out
        }
        Some(_) => return bad("mains: list[int]"),
    };
    let mut g = s.inner.lock().unwrap();
    g.layout = json!({"mode": mode, "mains": mains.into_iter().take(4).collect::<Vec<_>>()});
    (StatusCode::ACCEPTED, Json(json!({"layout": g.layout})))
}

pub async fn shutdown(State(s): State<AppState>) -> (StatusCode, Json<Value>) {
    s.inner.lock().unwrap().shutdown = true;
    tokio::spawn(async {
        tokio::time::sleep(Duration::from_millis(500)).await;
        std::process::exit(0);
    });
    (StatusCode::OK, Json(json!({"status": "shutting_down"})))
}

// ───────────────────────────── learning ─────────────────────────────

fn read_jsonl(path: &std::path::Path) -> Vec<Value> {
    std::fs::read_to_string(path)
        .map(|t| {
            t.lines()
                .filter(|l| !l.trim().is_empty())
                .filter_map(|l| serde_json::from_str::<Value>(l).ok())
                .collect()
        })
        .unwrap_or_default()
}

pub fn pool_items(pool: &std::path::Path) -> Vec<Value> {
    let mut order: Vec<String> = Vec::new();
    let mut by_id: HashMap<String, Value> = HashMap::new();
    for row in read_jsonl(&pool.join("manifest.jsonl")) {
        let Some(id) = row.get("id").and_then(|v| v.as_str()).map(str::to_string) else { continue };
        if !by_id.contains_key(&id) {
            order.push(id.clone());
        }
        let prev = by_id.remove(&id).unwrap_or_else(|| json!({}));
        let mut merged = prev;
        if let (Some(dst), Some(src)) = (merged.as_object_mut(), row.as_object()) {
            for (k, v) in src {
                dst.insert(k.clone(), v.clone());
            }
        }
        by_id.insert(id, merged);
    }
    // Verdict replay: last valid verdict per id wins, corrected boxes applied.
    for row in read_jsonl(&pool.join("verdicts.jsonl")) {
        let Some(id) = row.get("id").and_then(|v| v.as_str()) else { continue };
        let Some(verdict) = row.get("verdict").and_then(|v| v.as_str()) else { continue };
        if !matches!(verdict, "keep" | "drop" | "background") {
            continue;
        }
        if let Some(item) = by_id.get_mut(id) {
            if let Some(o) = item.as_object_mut() {
                o.insert("verdict".into(), json!(verdict));
                if let Some(ts) = row.get("ts") {
                    o.insert("reviewed_at".into(), ts.clone());
                }
                if let Some(boxes) = row.get("boxes").filter(|b| b.is_array()) {
                    o.insert("boxes".into(), boxes.clone());
                    o.insert("corrected_boxes".into(), boxes.clone());
                }
            }
        }
    }
    order.into_iter().filter_map(|id| by_id.remove(&id)).map(|mut it| {
        if it.get("verdict").is_none() {
            it["verdict"] = json!("pending");
        }
        it
    }).collect()
}

pub async fn learn_pool(
    State(s): State<AppState>,
    Query(q): Query<HashMap<String, String>>,
) -> Json<Value> {
    let g = s.inner.lock().unwrap();
    let mut items = pool_items(&g.learn_pool);
    let mut counts = Map::new();
    for k in ["pending", "keep", "drop", "background"] {
        counts.insert(k.to_string(), json!(0));
    }
    for it in &items {
        let v = it["verdict"].as_str().unwrap_or("pending").to_string();
        let n = counts.get(&v).and_then(|x| x.as_i64()).unwrap_or(0);
        counts.insert(v, json!(n + 1));
    }
    if let Some(want) = q.get("status").filter(|w| !w.is_empty()) {
        if want != "all" {
            items.retain(|it| it["verdict"].as_str() == Some(want.as_str()));
        }
    }
    items.sort_by(|a, b| {
        let ta = a["ts"].as_f64().unwrap_or(0.0);
        let tb = b["ts"].as_f64().unwrap_or(0.0);
        tb.partial_cmp(&ta).unwrap_or(std::cmp::Ordering::Equal)
    });
    Json(json!({"items": items, "counts": counts}))
}

fn valid_item_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

pub async fn learn_review(
    State(s): State<AppState>,
    body: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> (StatusCode, Json<Value>) {
    let g = s.inner.lock().unwrap();
    if !g.cfg_bool(&["learning", "enabled"], true) {
        return bad("learning disabled");
    }
    let Ok(Json(b)) = body else {
        return (StatusCode::BAD_REQUEST, Json(json!({"errors": ["body must be a JSON object"]})));
    };
    let Some(obj) = b.as_object() else {
        return (StatusCode::BAD_REQUEST, Json(json!({"errors": ["body must be a JSON object"]})));
    };
    let mut errs: Vec<String> = Vec::new();
    let id = obj.get("id").and_then(|v| v.as_str()).unwrap_or("");
    if !valid_item_id(id) {
        errs.push("id must match ^[A-Za-z0-9_-]+$".into());
    }
    let verdict = obj.get("verdict").and_then(|v| v.as_str()).unwrap_or("");
    if !matches!(verdict, "keep" | "drop" | "background") {
        errs.push("verdict must be keep|drop|background".into());
    }
    let boxes = match obj.get("boxes") {
        None | Some(Value::Null) => Value::Null,
        Some(Value::Array(a)) => {
            let mut ok = true;
            for (i, bx) in a.iter().enumerate() {
                let Some(bo) = bx.as_object() else { ok = false; break };
                let cls_ok = bo.get("cls").map(|c| c.is_i64() || c.is_u64() || c.as_f64().map(|f| f.fract() == 0.0).unwrap_or(false)).unwrap_or(false);
                let xy_ok = bo
                    .get("xywhn")
                    .and_then(|x| x.as_array())
                    .map(|arr| {
                        arr.len() == 4
                            && arr.iter().all(|v| v.as_f64().map(|f| (0.0..=1.0).contains(&f)).unwrap_or(false))
                    })
                    .unwrap_or(false);
                if !(cls_ok && xy_ok) {
                    errs.push(format!("boxes[{i}]: must be {{cls: int, xywhn: [4 numbers in 0..1]}}"));
                    ok = false;
                }
            }
            if ok { Value::Array(a.clone()) } else { Value::Null }
        }
        Some(_) => {
            errs.push("boxes must be null or a list".into());
            Value::Null
        }
    };
    if !errs.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({"errors": errs})));
    }
    let row = json!({"id": id, "verdict": verdict, "boxes": boxes, "ts": now_s()});
    let p = g.learn_pool.join("verdicts.jsonl");
    if let Some(parent) = p.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let res = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&p)
        .and_then(|mut f| {
            use std::io::Write;
            writeln!(f, "{}", row)
        });
    if let Err(e) = res {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": format!("could not write verdict: {e}")})),
        );
    }
    (StatusCode::ACCEPTED, Json(json!({"reviewed": id, "verdict": verdict})))
}

pub async fn learn_calibration(
    State(s): State<AppState>,
    Json(b): Json<Value>,
) -> (StatusCode, Json<Value>) {
    let g = s.inner.lock().unwrap();
    if !g.cfg_bool(&["learning", "calibration", "enabled"], true) {
        return bad("calibration disabled");
    }
    let mut errs: Vec<String> = Vec::new();
    let action = b.get("action").and_then(|v| v.as_str()).unwrap_or("");
    if !matches!(action, "reset" | "freeze" | "unfreeze" | "set") {
        errs.push("action must be reset|freeze|unfreeze|set".into());
    }
    for k in ["person_delta", "vehicle_delta"] {
        if let Some(v) = b.get(k) {
            if v.as_f64().is_none() {
                errs.push(format!("{k} must be a number"));
            }
        }
    }
    if let Some(v) = b.get("cam_id") {
        if !v.is_null() && v.as_i64().is_none() {
            errs.push("cam_id must be an int or null".into());
        }
    }
    if !errs.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({"errors": errs})));
    }
    // No calibration engine is running in ibvap-rs yet; accept + label.
    (
        StatusCode::ACCEPTED,
        Json(json!({"queued": action, "note": "no calibration engine is running in ibvap-rs"})),
    )
}

pub async fn learn_retrain(
    State(s): State<AppState>,
    Json(b): Json<Value>,
) -> (StatusCode, Json<Value>) {
    let mode = b.get("mode").and_then(|v| v.as_str()).unwrap_or("");
    if !matches!(mode, "detector" | "posture" | "anpr" | "thermal" | "weapon") {
        return bad("mode: detector|posture|anpr|thermal|weapon");
    }
    let mut g = s.inner.lock().unwrap();
    if g.last_train.get("state").and_then(|v| v.as_str()) == Some("running") {
        return (
            StatusCode::CONFLICT,
            Json(json!({"error": "a training run is already in progress"})),
        );
    }
    let script_path = g.cfg_str(&["learning", "retrain_script"], "training/retrain.py");
    let script = PathBuf::from(&script_path);
    if !script.exists() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": format!("training script not found: {script_path}")})),
        );
    }
    let flags = vec!["--mode".to_string(), mode.to_string()];
    let python = std::env::var("IBVAP_PYTHON").unwrap_or_else(|_| "python".to_string());
    match std::process::Command::new(&python).arg(&script).args(&flags).spawn() {
        Ok(mut child) => {
            let started = now_s();
            g.last_train = json!({"state": "running", "mode": mode, "started_at": started});
            std::thread::spawn(move || {
                let _ = child.wait();
            });
            (
                StatusCode::ACCEPTED,
                Json(json!({"started": true, "script": script_path, "flags": flags})),
            )
        }
        Err(e) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": format!("could not start training: {e}")})),
        ),
    }
}
