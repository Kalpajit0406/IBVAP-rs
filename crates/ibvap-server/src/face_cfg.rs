//! Live face enrollment (`POST /api/face/enroll`, `DELETE /api/face/gallery/{id}`)
//! and the allowlisted configuration API (`GET/POST /api/config`).
//!
//! Gallery layout matches the Python reference (`training/enroll_faces.py`):
//! `{"model_pack","embedding_dim":512,"metric":"cosine","match_threshold",
//!   "identities":[{"id","name","n_photos","embedding":[512 floats],"source_dir"}]}`
//! with thumbnails at `<face_root>/thumbs/{id}.jpg`.
use crate::{bad, now_s, utc_stamp, AppState};
use axum::{
    extract::{Path, State},
    http::StatusCode,
    Json,
};
use base64::Engine as _;
use ibvap_core::Config;
use ibvap_inference::face::{resolve_face_pack, FaceEmbedder};
use ibvap_inference::Provider;
use serde_json::{json, Map, Value};
use std::path::{Path as FsPath, PathBuf};

/// Sections exposed by `/api/config` (everything else stays file-only).
pub const CONFIG_SECTIONS: &[&str] = &[
    "risk", "geofence", "pose", "weapon", "anpr", "sinks", "clips", "model",
];

const MAX_ENROLL_B64: usize = 16 * 1024 * 1024;

/// `YYYY-MM-DDTHH:MM:SSZ` in UTC for gallery timestamps.
fn iso_utc(ts: f64) -> String {
    let s = utc_stamp(ts);
    // utc_stamp is YYYYMMDD_HHMMSS.
    if s.len() == 15 {
        format!(
            "{}-{}-{}T{}:{}:{}Z",
            &s[0..4],
            &s[4..6],
            &s[6..8],
            &s[9..11],
            &s[11..13],
            &s[13..15]
        )
    } else {
        s
    }
}

/// Atomic file replace that also works on Windows when the target exists.
fn write_replace(path: &FsPath, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    std::fs::write(&tmp, bytes)?;
    if std::fs::rename(&tmp, path).is_err() {
        std::fs::copy(&tmp, path)?;
        let _ = std::fs::remove_file(&tmp);
    }
    Ok(())
}

fn config_from_json(v: &Value) -> Config {
    Config {
        raw: serde_json::to_string(v)
            .ok()
            .and_then(|s| serde_yaml::from_str(&s).ok())
            .unwrap_or(serde_yaml::Value::Null),
    }
}

/// Safe gallery identity / thumbnail key: 1..=64 chars of `[a-zA-Z0-9_-]`.
pub fn valid_identity_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Slugify a display name into an identity id (`"Adrika Das"` -> `"adrika_das"`).
pub fn slugify(name: &str) -> String {
    let mut out = String::new();
    let mut last_us = false;
    for ch in name.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            last_us = false;
        } else if !last_us && !out.is_empty() {
            out.push('_');
            last_us = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    out.chars().take(64).collect()
}

// ───────────────────────────── Face enrollment ─────────────────────────────

fn decode_enroll_image(body: &Value) -> Result<image::RgbImage, String> {
    let raw = body
        .get("image")
        .or_else(|| body.get("image_base64"))
        .or_else(|| body.get("image_b64"))
        .or_else(|| body.get("photo"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| "image (base64 JPEG/PNG, data URL accepted) is required".to_string())?;
    if raw.len() > MAX_ENROLL_B64 {
        return Err("image payload too large (max 16 MB base64)".into());
    }
    let payload = if let Some(rest) = raw.strip_prefix("data:") {
        match rest.split_once(";base64,") {
            Some((_, b64)) => b64,
            None => return Err("data URL must be `data:<mime>;base64,<payload>`".into()),
        }
    } else {
        raw
    };
    let cleaned: String = payload.chars().filter(|c| !c.is_whitespace()).collect();
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(cleaned.as_bytes())
        .map_err(|e| format!("invalid base64 image: {e}"))?;
    ibvap_capture::fast_decode_jpeg(&bytes).map_err(|e| format!("could not decode image: {e}"))
}

pub async fn face_enroll(
    State(s): State<AppState>,
    Json(body): Json<Value>,
) -> (StatusCode, Json<Value>) {
    let frame = match decode_enroll_image(&body) {
        Ok(f) => f,
        Err(e) => return bad(e),
    };
    let name = body
        .get("name")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("")
        .to_string();
    let id = body
        .get("id")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| slugify(&name));
    if !valid_identity_id(&id) {
        return bad("id must be 1-64 chars of letters, digits, '_' or '-' (or provide a name)");
    }
    let name = if name.is_empty() { id.clone() } else { name };

    let (gallery_path, thumbs_dir, models_dir, det, rec, cfg_json, pack) = {
        let g = s.inner.lock().unwrap();
        let face_root = g
            .face_gallery
            .parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| g.models_dir.join("face"));
        let pack = g.cfg_str(&["face", "pack_name"], "ibvap_face");
        let Some((det, rec)) = resolve_face_pack(&face_root, &pack, &g.models_dir) else {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "error": format!(
                        "face models not installed: expected det_10g.onnx and w600k_r50.onnx under {}/models/{pack} (or {}/models/{pack})",
                        face_root.display(), g.models_dir.display()
                    )
                })),
            );
        };
        (
            g.face_gallery.clone(),
            g.face_thumbs.clone(),
            g.models_dir.clone(),
            det,
            rec,
            g.cfg_json.clone(),
            pack,
        )
    };

    // Blocking ONNX inference off the async runtime.
    let embedded = tokio::task::spawn_blocking(move || {
        let cfg = config_from_json(&cfg_json);
        let mut emb = FaceEmbedder::load(&det, &rec, Some(&cfg), Provider::Cpu)?;
        emb.embed_largest(&frame)
    })
    .await;
    let embedded = match embedded {
        Ok(Ok(e)) => e,
        Ok(Err(ibvap_inference::InferError::Io(msg))) => {
            return bad(format!("enrollment failed: {msg}"));
        }
        Ok(Err(e)) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("face embedding failed: {e}") })),
            );
        }
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("enrollment task failed: {e}") })),
            );
        }
    };

    // Thumbnail from the padded face crop (160 px max edge, JPEG).
    let thumb = image::DynamicImage::ImageRgb8(embedded.crop.clone())
        .thumbnail(160, 160)
        .to_rgb8();
    let thumb_jpg = ibvap_capture::fast_encode_jpeg(&thumb, 85);

    // Serialize gallery read-modify-write under the state lock so concurrent
    // enrollments cannot lose identities.
    let (saved, reload_ctx, identity_count) = {
        let g = s.inner.lock().unwrap();
        let mut gal: Value = crate::load_json(&gallery_path).unwrap_or_else(|| {
            json!({
                "created": iso_utc(now_s()),
                "model_pack": pack,
                "embedding_dim": 512,
                "metric": "cosine",
                "match_threshold": 0.38,
                "identities": []
            })
        });
        if !gal.is_object() {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": "existing gallery.json is not a JSON object" })),
            );
        }
        if gal.get("embedding_dim").is_none() {
            gal["embedding_dim"] = json!(embedded.embedding.len());
        }
        if gal.get("model_pack").is_none() {
            gal["model_pack"] = json!(pack);
        }
        if gal.get("metric").is_none() {
            gal["metric"] = json!("cosine");
        }
        let mut identities = gal
            .get("identities")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let emb_json: Vec<Value> = embedded
            .embedding
            .iter()
            .map(|&v| json!(v as f64))
            .collect();
        let existing_idx = identities
            .iter()
            .position(|it| it.get("id").and_then(|x| x.as_str()) == Some(id.as_str()));
        let n_photos = match existing_idx {
            Some(i) => {
                let old = &identities[i];
                let prev = old.get("n_photos").and_then(|v| v.as_u64()).unwrap_or(1);
                let mut entry = json!({
                    "id": id,
                    "name": name,
                    "n_photos": prev + 1,
                    "embedding": emb_json,
                    "source_dir": old
                        .get("source_dir")
                        .and_then(|v| v.as_str())
                        .unwrap_or("live_enroll"),
                    "updated": iso_utc(now_s()),
                });
                if let Some(created) = old.get("created") {
                    entry["created"] = created.clone();
                }
                identities[i] = entry;
                prev + 1
            }
            None => {
                identities.push(json!({
                    "id": id,
                    "name": name,
                    "n_photos": 1,
                    "embedding": emb_json,
                    "source_dir": "live_enroll",
                    "created": iso_utc(now_s()),
                }));
                1
            }
        };
        gal["identities"] = Value::Array(identities.clone());
        let text = match serde_json::to_string_pretty(&gal) {
            Ok(t) => t,
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": format!("gallery serialization failed: {e}") })),
                );
            }
        };
        if let Err(e) = write_replace(&gallery_path, text.as_bytes()) {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("could not write gallery: {e}") })),
            );
        }
        let thumb_path = thumbs_dir.join(format!("{id}.jpg"));
        if let Err(e) = write_replace(&thumb_path, &thumb_jpg) {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("could not write thumbnail: {e}") })),
            );
        }
        let ctx = resolve_face_pack(
            gallery_path.parent().unwrap_or(FsPath::new(".")),
            gal.get("model_pack")
                .and_then(|v| v.as_str())
                .unwrap_or(&pack),
            &models_dir,
        )
        .map(|(d, r)| (d, r, config_from_json(&g.cfg_json)));
        let saved = json!({
            "id": id,
            "name": name,
            "n_photos": n_photos,
            "thumb": format!("/face_gallery_thumb/{id}.jpg"),
            "det_score": (embedded.det_score as f64 * 1000.0).round() / 1000.0,
            "bbox": embedded.bbox.map(|v| (v as f64 * 10.0).round() / 10.0),
            "embedding_dim": embedded.embedding.len(),
        });
        (saved, ctx, identities.len())
    };

    let mut reloaded = false;
    if let Some((det, rec, cfg)) = reload_ctx {
        reloaded = s
            .runtime
            .reload_gallery(det, rec, gallery_path, Some(cfg), Provider::Cpu);
    }
    (
        StatusCode::CREATED,
        Json(json!({
            "ok": true,
            "saved": saved,
            "identities": identity_count,
            "reloaded": reloaded,
        })),
    )
}

pub async fn face_delete(
    State(s): State<AppState>,
    Path(id): Path<String>,
) -> (StatusCode, Json<Value>) {
    if !valid_identity_id(&id) {
        return bad("invalid identity id");
    }
    let (gallery_path, reload_ctx, remaining) = {
        let g = s.inner.lock().unwrap();
        let Some(mut gal) = crate::load_json(&g.face_gallery) else {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({ "error": format!("identity {id} not found") })),
            );
        };
        let Some(arr) = gal.get_mut("identities").and_then(|v| v.as_array_mut()) else {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({ "error": format!("identity {id} not found") })),
            );
        };
        let before = arr.len();
        arr.retain(|it| it.get("id").and_then(|x| x.as_str()) != Some(id.as_str()));
        if arr.len() == before {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({ "error": format!("identity {id} not found") })),
            );
        }
        let remaining = arr.len();
        let text = match serde_json::to_string_pretty(&gal) {
            Ok(t) => t,
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": format!("gallery serialization failed: {e}") })),
                );
            }
        };
        if let Err(e) = write_replace(&g.face_gallery, text.as_bytes()) {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("could not write gallery: {e}") })),
            );
        }
        let thumb = g.face_thumbs.join(format!("{id}.jpg"));
        let _ = std::fs::remove_file(&thumb);
        let pack_default = g.cfg_str(&["face", "pack_name"], "ibvap_face");
        let pack = gal
            .get("model_pack")
            .and_then(|v| v.as_str())
            .unwrap_or(&pack_default)
            .to_string();
        let face_root = g
            .face_gallery
            .parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| g.models_dir.join("face"));
        let ctx = resolve_face_pack(&face_root, &pack, &g.models_dir)
            .map(|(d, r)| (d, r, config_from_json(&g.cfg_json)));
        (g.face_gallery.clone(), ctx, remaining)
    };
    let mut reloaded = false;
    if let Some((det, rec, cfg)) = reload_ctx {
        reloaded = s
            .runtime
            .reload_gallery(det, rec, gallery_path, Some(cfg), Provider::Cpu);
    }
    (
        StatusCode::OK,
        Json(json!({ "deleted": id, "identities": remaining, "reloaded": reloaded })),
    )
}

// ───────────────────────────── Config API ─────────────────────────────

fn check_range(
    section: &str,
    obj: &Map<String, Value>,
    key: &str,
    lo: f64,
    hi: f64,
) -> Result<(), String> {
    let Some(v) = obj.get(key) else { return Ok(()) };
    let Some(x) = v.as_f64() else {
        return Err(format!("{section}.{key} must be a number"));
    };
    if !(lo..=hi).contains(&x) {
        return Err(format!(
            "{section}.{key} must be between {lo} and {hi} (got {x})"
        ));
    }
    Ok(())
}

fn check_bool(section: &str, obj: &Map<String, Value>, key: &str) -> Result<(), String> {
    match obj.get(key) {
        Some(Value::Bool(_)) | None => Ok(()),
        Some(_) => Err(format!("{section}.{key} must be true or false")),
    }
}

fn check_int(
    section: &str,
    obj: &Map<String, Value>,
    key: &str,
    min: i64,
    max: i64,
) -> Result<(), String> {
    let Some(v) = obj.get(key) else { return Ok(()) };
    let Some(n) = v.as_i64() else {
        return Err(format!("{section}.{key} must be an integer"));
    };
    if n < min || n > max {
        return Err(format!(
            "{section}.{key} must be between {min} and {max} (got {n})"
        ));
    }
    Ok(())
}

fn check_str(
    section: &str,
    obj: &Map<String, Value>,
    key: &str,
    non_empty: bool,
) -> Result<(), String> {
    match obj.get(key) {
        None => Ok(()),
        Some(Value::String(s)) if !non_empty || !s.trim().is_empty() => Ok(()),
        Some(Value::String(_)) => Err(format!("{section}.{key} must not be empty")),
        Some(_) => Err(format!("{section}.{key} must be a string")),
    }
}

/// Validate one allowlisted section. Unknown keys inside a section are kept
/// (forward compatibility); known keys are type- and range-checked so a bad
/// value never reaches `config.yaml`.
pub fn validate_section(section: &str, value: &Value) -> Result<(), String> {
    let Some(obj) = value.as_object() else {
        return Err(format!("{section} must be an object"));
    };
    match section {
        "risk" => {
            check_range("risk", obj, "threshold_critical", 0.0, 100.0)?;
            check_range("risk", obj, "threshold_high", 0.0, 100.0)?;
            if let (Some(hi), Some(cr)) = (
                obj.get("threshold_high").and_then(|v| v.as_f64()),
                obj.get("threshold_critical").and_then(|v| v.as_f64()),
            ) {
                if cr <= hi {
                    return Err(
                        "risk.threshold_critical must be greater than risk.threshold_high".into(),
                    );
                }
            }
            if let Some(w) = obj.get("weights") {
                let Some(wo) = w.as_object() else {
                    return Err("risk.weights must be an object".into());
                };
                for (k, v) in wo {
                    let Some(x) = v.as_f64() else {
                        return Err(format!("risk.weights.{k} must be a number"));
                    };
                    if !(0.0..=1.0).contains(&x) {
                        return Err(format!("risk.weights.{k} must be between 0 and 1"));
                    }
                }
            }
        }
        "geofence" => {
            check_bool("geofence", obj, "enabled")?;
            check_str("geofence", obj, "store", true)?;
            check_str("geofence", obj, "eval_on", false)?;
            check_int("geofence", obj, "reentry_cooldown_passes", 0, 10_000)?;
            check_int("geofence", obj, "exit_passes", 0, 10_000)?;
        }
        "pose" => {
            check_bool("pose", obj, "enabled")?;
            check_range("pose", obj, "kp_conf", 0.0, 1.0)?;
            check_int("pose", obj, "max_batch", 1, 256)?;
            check_int("pose", obj, "max_persons", 1, 512)?;
            check_int("pose", obj, "imgsz", 64, 4096)?;
            for k in [
                "lying_ratio",
                "crouch_ratio",
                "aim_band_above",
                "aim_band_below",
                "aim_wrist_sep",
                "aim_wrist_level",
                "aim_center_margin",
                "aim_wrist_above_hip",
            ] {
                check_range("pose", obj, k, 0.0, 5.0)?;
            }
            check_int("pose", obj, "aim_hold_frames", 0, 100)?;
            check_range("pose", obj, "scan_std", 0.0, 1e6)?;
            check_int("pose", obj, "scan_window", 1, 10_000)?;
        }
        "weapon" => {
            check_bool("weapon", obj, "enabled")?;
            check_range("weapon", obj, "min_conf", 0.0, 1.0)?;
            check_int("weapon", obj, "max_batch", 1, 256)?;
            check_int("weapon", obj, "imgsz", 64, 4096)?;
            check_str("weapon", obj, "weights", false)?;
        }
        "anpr" => {
            check_bool("anpr", obj, "enabled")?;
            check_range("anpr", obj, "min_conf", 0.0, 1.0)?;
            check_int("anpr", obj, "max_batch", 1, 256)?;
            check_int("anpr", obj, "imgsz", 64, 4096)?;
            check_range("anpr", obj, "min_plate_conf", 0.0, 1.0)?;
            check_range("anpr", obj, "min_ocr_conf", 0.0, 1.0)?;
        }
        "sinks" => {
            for (k, v) in obj {
                if !(v.is_object() || v.is_boolean() || v.is_array()) {
                    return Err(format!("sinks.{k} must be an object, array or boolean"));
                }
            }
        }
        "clips" => {
            check_bool("clips", obj, "enabled")?;
            check_range("clips", obj, "pre_s", 0.0, 600.0)?;
            check_range("clips", obj, "post_s", 0.0, 600.0)?;
            check_range("clips", obj, "cooldown_s", 0.0, 86_400.0)?;
            check_str("clips", obj, "dir", true)?;
        }
        "model" => {
            check_int("model", obj, "max_batch", 1, 256)?;
            check_range("model", obj, "stream_fps", 1.0, 120.0)?;
            check_range("model", obj, "conf", 0.0, 1.0)?;
            check_range("model", obj, "iou", 0.0, 1.0)?;
            for k in ["weights", "name", "profile"] {
                check_str("model", obj, k, false)?;
            }
        }
        other => return Err(format!("unsupported config section '{other}'")),
    }
    Ok(())
}

/// Extract the allowlisted sections present in `cfg_json`.
fn public_sections(cfg: &Value) -> Map<String, Value> {
    let mut out = Map::new();
    if let Some(obj) = cfg.as_object() {
        for sec in CONFIG_SECTIONS {
            if let Some(v) = obj.get(*sec) {
                out.insert((*sec).to_string(), v.clone());
            }
        }
    }
    out
}

pub async fn get_config(State(s): State<AppState>) -> Json<Value> {
    let g = s.inner.lock().unwrap();
    let sections = public_sections(&g.cfg_json);
    Json(json!({
        "sections": CONFIG_SECTIONS,
        "config": sections,
        "path": g.cfg_path.to_string_lossy(),
        "read_only_keys": ["streams", "security", "cctv", "evidence", "face", "model_profiles"],
    }))
}

pub async fn post_config(
    State(s): State<AppState>,
    Json(body): Json<Value>,
) -> (StatusCode, Json<Value>) {
    let updates = match body.get("config") {
        Some(Value::Object(m)) => m.clone(),
        _ => match body.as_object() {
            Some(m) => m.clone(),
            None => return bad("body must be a JSON object of config sections"),
        },
    };
    if updates.is_empty() {
        return bad("no config sections supplied");
    }
    for (section, value) in &updates {
        if !CONFIG_SECTIONS.contains(&section.as_str()) {
            return bad(format!(
                "section '{section}' is not editable via /api/config (allowed: {})",
                CONFIG_SECTIONS.join(", ")
            ));
        }
        if let Err(e) = validate_section(section, value) {
            return bad(e);
        }
    }

    let mut g = s.inner.lock().unwrap();
    let mut merged = match g.cfg_json.clone() {
        Value::Object(m) => m,
        _ => Map::new(),
    };
    for (section, value) in &updates {
        merged.insert(section.clone(), value.clone());
    }
    let merged_val = Value::Object(merged);
    // Persist the full config (non-editable sections preserved) as YAML.
    let yaml_text = match serde_json::to_string(&merged_val)
        .ok()
        .and_then(|js| serde_yaml::from_str::<serde_yaml::Value>(&js).ok())
        .map(|y| serde_yaml::to_string(&y))
    {
        Some(Ok(t)) => t,
        Some(Err(e)) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("could not serialize config.yaml: {e}") })),
            );
        }
        None => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": "could not convert config to YAML" })),
            );
        }
    };
    let cfg_path = g.cfg_path.clone();
    if cfg_path.exists() {
        let bak = {
            let mut b = cfg_path.as_os_str().to_os_string();
            b.push(".bak");
            PathBuf::from(b)
        };
        if let Err(e) = std::fs::copy(&cfg_path, &bak) {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(
                    json!({ "error": format!("could not write config backup {}: {e}", bak.display()) }),
                ),
            );
        }
    }
    if let Err(e) = write_replace(&cfg_path, yaml_text.as_bytes()) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("could not write {}: {e}", cfg_path.display()) })),
        );
    }
    g.cfg_json = merged_val;
    let sections = public_sections(&g.cfg_json);
    let applied: Vec<String> = updates.keys().cloned().collect();
    (
        StatusCode::OK,
        Json(json!({
            "ok": true,
            "applied": applied,
            "config": sections,
            "path": cfg_path.to_string_lossy(),
            "backup": if cfg_path.exists() { format!("{}.bak", cfg_path.display()) } else { String::new() },
            "note": "Saved to config.yaml; pipeline/pipeline-side values take effect on next server start, API reads apply immediately.",
        })),
    )
}
