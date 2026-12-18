//! IBVAP command-center panels: mosaic monitor, alerts, fences, cameras,
//! models, snapshots/clips, ANPR, faces, evidence and learning/settings.
use crate::client::{ApiClient, ClientSettings};
use crate::live_ws::{decode_jpeg_to_egui, draw_overlays_active, CameraFeed};
use crate::managers::{
    detect_cloudflared_path, qr_matrix, ExposeTarget, ServerManager, TunnelConfig, TunnelKind,
    TunnelManager,
};
use crate::theme;
use eframe::egui::{
    self, Align, Align2, Color32, Layout, Pos2, Rect, RichText, Sense, Stroke, TextureHandle, Vec2,
};
use ibvap_core::Fence;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FenceDraft {
    #[serde(default)]
    pub active: bool,
    #[serde(default)]
    pub cam_id: i64,
    #[serde(default = "d_kind")]
    pub kind: String,
    #[serde(default = "d_label")]
    pub label: String,
    #[serde(default = "d_sev")]
    pub severity: String,
    #[serde(default = "d_dir")]
    pub direction: String,
    #[serde(default)]
    pub inbound: String,
    #[serde(default = "d_targets")]
    pub targets: String,
    #[serde(default)]
    pub armed_from: String,
    #[serde(default)]
    pub armed_to: String,
    #[serde(default = "d_loiter")]
    pub loiter_after_s: f64,
    #[serde(default)]
    pub follow_window_s: f64,
    #[serde(default)]
    pub points: Vec<[f64; 2]>,
}

fn d_kind() -> String {
    "polygon".into()
}
fn d_label() -> String {
    "Zone 1".into()
}
fn d_sev() -> String {
    "Critical".into()
}
fn d_dir() -> String {
    "both".into()
}
fn d_targets() -> String {
    "any".into()
}
fn d_loiter() -> f64 {
    10.0
}

impl Default for FenceDraft {
    fn default() -> Self {
        Self {
            active: false,
            cam_id: 0,
            kind: d_kind(),
            label: d_label(),
            severity: d_sev(),
            direction: d_dir(),
            inbound: String::new(),
            targets: d_targets(),
            armed_from: String::new(),
            armed_to: String::new(),
            loiter_after_s: d_loiter(),
            follow_window_s: 0.0,
            points: Vec::new(),
        }
    }
}

impl FenceDraft {
    pub fn target_list(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .targets
            .split([',', ';', ' '])
            .map(|s| s.trim().to_lowercase())
            .filter(|s| matches!(s.as_str(), "any" | "person" | "vehicle"))
            .collect();
        out.sort();
        out.dedup();
        if out.is_empty() {
            out.push("any".into());
        }
        if out.len() > 1 {
            out.retain(|t| t != "any");
        }
        out
    }

    /// Fence payload sent to `POST /api/fences` with every supported field.
    pub fn to_fence_json(&self) -> Value {
        json!({
            "cam_id": self.cam_id,
            "kind": self.kind,
            "points": self.points,
            "direction": self.direction,
            "inbound": self.inbound,
            "targets": self.target_list(),
            "label": self.label,
            "enabled": true,
            "severity": self.severity,
            "loiter_after_s": self.loiter_after_s,
            "follow_window_s": self.follow_window_s,
            "armed_from": self.armed_from,
            "armed_to": self.armed_to,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ReviewBox {
    pub cls: i64,
    pub xywhn: [f64; 4],
}

impl ReviewBox {
    pub fn valid(&self) -> bool {
        let [x, y, w, h] = self.xywhn;
        self.cls >= 0
            && [x, y, w, h].iter().all(|v| v.is_finite())
            && w > 0.0
            && h > 0.0
            && x >= 0.0
            && y >= 0.0
            && x + w <= 1.0001
            && y + h <= 1.0001
    }
    pub fn clamped(cls: i64, x0: f64, y0: f64, x1: f64, y1: f64) -> Self {
        let ax = x0.min(x1).clamp(0.0, 1.0);
        let ay = y0.min(y1).clamp(0.0, 1.0);
        let bx = x0.max(x1).clamp(0.0, 1.0);
        let by = y0.max(y1).clamp(0.0, 1.0);
        Self {
            cls,
            xywhn: [ax, ay, (bx - ax).max(0.0), (by - ay).max(0.0)],
        }
    }
    pub fn from_value(v: &Value) -> Option<Self> {
        let cls = v
            .get("cls")
            .and_then(|c| c.as_i64().or_else(|| c.as_f64().map(|f| f as i64)))?;
        let arr = v.get("xywhn")?.as_array()?;
        if arr.len() != 4 {
            return None;
        }
        let mut xywhn = [0.0; 4];
        for (i, x) in arr.iter().enumerate() {
            xywhn[i] = x.as_f64()?;
        }
        let b = Self { cls, xywhn };
        if b.valid() {
            Some(b)
        } else {
            None
        }
    }
}

/// One entry in the preview modal's prev/next navigation list.
#[derive(Debug, Clone, Default)]
pub struct PreviewItem {
    /// Image path on the API server ("" when only clip metadata is known).
    pub url: String,
    pub label: String,
    /// Un-annotated variant (`raw_file`), when the row provides one.
    pub raw_url: Option<String>,
    pub event_id: Option<String>,
    pub acked: bool,
    /// Clip row JSON (duration_s / pre_s / post_s / sha256 / file ...).
    pub clip: Option<Value>,
    /// Absolute URL for external playback/open.
    pub play_url: String,
}

/// Camera source presets: name -> (url template, stream kind).
pub fn preset_template(name: &str) -> (&'static str, &'static str) {
    match name {
        "Custom RTSP" => ("rtsp://user:pass@192.168.1.64:554/stream1", "rtsp"),
        "Hikvision ch102" => (
            "rtsp://admin:pass@192.168.1.64:554/Streaming/Channels/102",
            "rtsp",
        ),
        "Dahua/CP Plus" => (
            "rtsp://admin:pass@192.168.1.64:554/cam/realmonitor?channel=1&subtype=1",
            "rtsp",
        ),
        "Axis 640x360" => (
            "rtsp://root:pass@192.168.1.64/axis-media/media.amp?resolution=640x360",
            "rtsp",
        ),
        "Uniview" => (
            "rtsp://admin:pass@192.168.1.64:554/unicast/c1/s1/live",
            "rtsp",
        ),
        "Android IP Webcam" => ("http://192.168.1.50:8080/video", "http"),
        "YouTube URL" => ("https://www.youtube.com/watch?v=", "youtube"),
        "USB Webcam 0" => ("0", "usb"),
        "USB Webcam 1" => ("1", "usb"),
        "Screen Capture" => ("screen", "screen"),
        "Mobile Phone Slot" => ("phone:0", "phone"),
        _ => ("rtsp://", "rtsp"),
    }
}

pub const CAMERA_PRESETS: [&str; 11] = [
    "Custom RTSP",
    "Hikvision ch102",
    "Dahua/CP Plus",
    "Axis 640x360",
    "Uniview",
    "Android IP Webcam",
    "YouTube URL",
    "USB Webcam 0",
    "USB Webcam 1",
    "Screen Capture",
    "Mobile Phone Slot",
];

/// Screen-capture region source URL, e.g. `region:0,0,1280,720`.
pub fn region_url(x: i64, y: i64, w: i64, h: i64) -> String {
    format!("region:{},{},{},{}", x.max(0), y.max(0), w.max(1), h.max(1))
}

/// Standard base64 (with padding), no external crate.
pub fn base64_encode(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [
            chunk[0] as u32,
            *chunk.get(1).unwrap_or(&0) as u32,
            *chunk.get(2).unwrap_or(&0) as u32,
        ];
        let n = (b[0] << 16) | (b[1] << 8) | b[2];
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            T[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            T[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

/// Minimal percent-escaping for a single URL path segment.
pub fn url_escape_segment(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// `POST /api/fences` payload with one fence's `enabled` flag flipped.
/// Pure: operates on already-serialized fence values so unknown fields survive.
pub fn fence_toggle_payload(fences: &[Value], id: &str, enabled: bool) -> Value {
    let list: Vec<Value> = fences
        .iter()
        .map(|f| {
            let mut f = f.clone();
            if f.get("id").and_then(|v| v.as_str()) == Some(id) {
                if let Some(obj) = f.as_object_mut() {
                    obj.insert("enabled".into(), json!(enabled));
                }
            }
            f
        })
        .collect();
    json!({ "fences": list })
}

/// `POST /api/fences` payload replacing fence `edit_id` (or appending when
/// `edit_id` is None / not found) with `edited`.
pub fn fence_upsert_payload(fences: &[Value], edit_id: Option<&str>, edited: Value) -> Value {
    let mut list: Vec<Value> = fences.to_vec();
    let pos = edit_id.and_then(|id| {
        list.iter()
            .position(|f| f.get("id").and_then(|v| v.as_str()) == Some(id))
    });
    match pos {
        Some(i) => list[i] = edited,
        None => list.push(edited),
    }
    json!({ "fences": list })
}

/// One inline model-switcher chip.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelChip {
    pub name: String,
    pub label: String,
    pub active: bool,
    /// Fine-tuned mAP delta vs base, when the registry reports it.
    pub delta: Option<f64>,
    pub is_ref: bool,
    /// Body for `POST /api/switch-model` (same shapes as the Models tab).
    pub body: Value,
}

/// Build switcher chips from a `/api/models` payload: nano/medium/thermal
/// first, then fine-tuned registry refs, then the rest alphabetically.
pub fn model_chips(models: &Value) -> Vec<ModelChip> {
    let active = models.get("active").and_then(|v| v.as_str()).unwrap_or("");
    let Some(profs) = models.get("profiles").and_then(|v| v.as_object()) else {
        return Vec::new();
    };
    let mut chips: Vec<ModelChip> = profs
        .iter()
        .map(|(name, p)| {
            let delta = p.get("delta").and_then(|v| v.as_f64()).or_else(|| {
                let ft = p.get("ft_mAP").and_then(|v| v.as_f64())?;
                let base = p.get("base_mAP").and_then(|v| v.as_f64())?;
                Some(ft - base)
            });
            let configured = p
                .get("configured")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let body = if configured && p.get("weights").map(|w| w.is_string()).unwrap_or(false) {
                json!({ "profile": name })
            } else {
                json!({ "weights_ref": name })
            };
            ModelChip {
                label: p
                    .get("label")
                    .and_then(|v| v.as_str())
                    .unwrap_or(name.as_str())
                    .to_string(),
                active: name == active
                    || p.get("active").and_then(|v| v.as_bool()).unwrap_or(false),
                delta,
                is_ref: p.get("ref").and_then(|v| v.as_bool()).unwrap_or(false) || delta.is_some(),
                body,
                name: name.clone(),
            }
        })
        .collect();
    fn rank(c: &ModelChip) -> (u8, String) {
        let n = c.name.to_lowercase();
        let base = if n.contains("nano") {
            0
        } else if n.contains("medium") {
            1
        } else if n.contains("thermal") {
            2
        } else if c.is_ref {
            3
        } else {
            4
        };
        (base, n)
    }
    chips.sort_by_key(rank);
    chips
}

// Guarded JSON accessors: first present key wins.
fn jstr<'a>(v: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter()
        .find_map(|k| v.get(k).and_then(|x| x.as_str()))
        .filter(|s| !s.is_empty())
}
fn jbool(v: &Value, keys: &[&str]) -> Option<bool> {
    keys.iter().find_map(|k| v.get(k).and_then(|x| x.as_bool()))
}
fn jf64(v: &Value, keys: &[&str]) -> Option<f64> {
    keys.iter().find_map(|k| v.get(k).and_then(|x| x.as_f64()))
}
fn ji64(v: &Value, keys: &[&str]) -> Option<i64> {
    keys.iter().find_map(|k| {
        v.get(k)
            .and_then(|x| x.as_i64().or_else(|| x.as_f64().map(|f| f as i64)))
    })
}

/// Media path for a row file field: absolute/server paths pass through,
/// bare filenames get `{prefix}/{cam}/{file}`.
fn media_path(prefix: &str, cam: i64, file: &str) -> String {
    if file.starts_with('/') || file.contains('/') {
        format!("/{}", file.trim_start_matches('/'))
    } else {
        format!("{prefix}/{cam}/{file}")
    }
}

pub struct UiState {
    pub draft: FenceDraft,
    pub ack_event_id: Option<String>,
    pub ack_operator: String,
    pub ack_note: String,
    pub filter_severity: String,
    pub new_stream_name: String,
    pub new_stream_url: String,
    pub probe_result: String,
    pub discovered: Vec<Value>,
    pub qr_cam_id: Option<i64>,
    pub new_wl_kind: String,
    pub new_wl_value: String,
    pub new_wl_label: String,
    pub new_wl_severity: String,
    pub calib_cam: i64,
    pub calib_p_delta: f64,
    pub calib_v_delta: f64,
    pub retrain_mode: String,
    pub retrain_dry_run: bool,
    pub retrain_epochs: u32,
    pub retrain_batch: u32,
    pub retrain_ocr: bool,
    pub retrain_freeze: u32,
    pub toast: Option<(String, bool)>,
    pub preview_snap_file: Option<String>,
    pub preview_url: String,
    pub preview_label: String,
    pub preview_tex: Option<TextureHandle>,
    pub monitor_tab: usize,
    pub confirm_remove: Option<i64>,
    pub thumb_cache: HashMap<String, Option<TextureHandle>>,
    pub stream_edit_id: Option<i64>,
    pub edit_stream_name: String,
    pub edit_stream_url: String,
    pub snap_cam_filter: String,
    pub snap_reason: String,
    pub clip_cam_filter: String,
    pub clip_reason: String,
    pub review_id: Option<String>,
    pub review_boxes: Vec<ReviewBox>,
    pub review_sel: Option<usize>,
    pub review_add: bool,
    pub review_new_cls: i64,
    pub review_tex: Option<TextureHandle>,
    pub review_tex_id: String,
    pub review_drag_start: Option<Pos2>,
    // Fence editor / live overlays.
    pub selected_fence_id: Option<String>,
    pub editing_fence_id: Option<String>,
    pub active_breaches: HashMap<String, bool>,
    // Throttled caches for data main.rs does not pass to every panel
    // (models for the mosaic chips, status for camera telemetry/sub-cards).
    pub cached_status: Option<Value>,
    pub cached_status_at: Option<Instant>,
    pub cached_models: Option<Value>,
    pub cached_models_at: Option<Instant>,
    // Preview modal.
    pub preview_items: Vec<PreviewItem>,
    pub preview_idx: usize,
    pub preview_zoom: f32,
    pub preview_pan: Vec2,
    pub preview_raw: bool,
    pub preview_pos_s: f64,
    pub preview_api: Option<ApiClient>,
    /// Last clip-frame fetch attempted: (cam/file identity, 0.1s bucket).
    /// Guards against refetching (or re-toasting) every UI frame.
    pub preview_clip_frame_key: Option<(String, i64)>,
    /// Whether that attempted fetch produced the current texture.
    pub preview_clip_frame_ok: bool,
    /// (identity, bucket) pairs already error-toasted this preview session.
    pub preview_clip_frame_err_toasted: HashSet<(String, i64)>,
    /// Cached `GET /api/clips/{cam}/{file}/info` for the current clip item
    /// (fetched only when the clip row itself lacks a duration).
    pub preview_clip_info_key: Option<String>,
    pub preview_clip_info: Option<Value>,
    // Camera add-form.
    pub new_stream_preset: String,
    pub new_stream_kind: String,
    pub new_stream_cam_id: i64,
    pub new_stream_transport: String,
    pub new_stream_zone_sensitivity: f64,
    pub new_stream_decode_fps: u32,
    pub new_stream_enabled: bool,
    pub region_x: i64,
    pub region_y: i64,
    pub region_w: i64,
    pub region_h: i64,
    pub probe_value: Option<Value>,
    // Connect-mobile dialog.
    pub mobile_dialog_cam: Option<i64>,
    pub mobile_tab: usize,
    /// Last public tunnel URL seen in Settings, reused by the phone dialog.
    pub tunnel_public_url: String,
    // Remote access (cloudflared) panel.
    pub tunnel_kind: String,
    pub tunnel_hostname: String,
    pub tunnel_token: String,
    pub tunnel_target: String,
    pub cloudflared_path: String,
    pub cloudflared_detected: bool,
    pub tunnel_logs_open: bool,
    pub confirm_full_console: bool,
    // Retraining.
    pub confirm_retrain: bool,
    pub retrain_anpr_detector: String,
    pub retrain_anpr_ocr: String,
    // Evidence.
    pub evidence_expanded: Vec<String>,
    pub evidence_recent: Option<Value>,
    pub evidence_recent_loaded: bool,
    pub evidence_recent_err: String,
    // Faces.
    pub enroll_id: String,
    pub enroll_name: String,
    pub enroll_image_path: String,
    pub confirm_delete_face: Option<String>,
    // Settings: server paths / lifecycle / pipeline config.
    pub server_config_path: String,
    pub server_models_dir: String,
    pub server_data_dir: String,
    pub server_port: u16,
    pub server_https_port: u16,
    pub server_paths_synced: bool,
    pub confirm_shutdown: bool,
    pub confirm_restart: bool,
    pub config_sections: Vec<(String, String)>,
    pub config_other: Value,
    pub config_loaded: bool,
    pub config_selected: String,
    pub config_error: String,
    pub config_status: String,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            draft: FenceDraft::default(),
            ack_event_id: None,
            ack_operator: "operator".into(),
            ack_note: String::new(),
            filter_severity: "all".into(),
            new_stream_name: String::new(),
            new_stream_url: "rtsp://".into(),
            probe_result: String::new(),
            discovered: Vec::new(),
            qr_cam_id: None,
            new_wl_kind: "plate_bolo".into(),
            new_wl_value: String::new(),
            new_wl_label: String::new(),
            new_wl_severity: "Critical".into(),
            calib_cam: 0,
            calib_p_delta: 0.0,
            calib_v_delta: 0.0,
            retrain_mode: "detector".into(),
            retrain_dry_run: false,
            retrain_epochs: 0,
            retrain_batch: 0,
            retrain_ocr: false,
            retrain_freeze: 0,
            toast: None,
            preview_snap_file: None,
            preview_url: String::new(),
            preview_label: String::new(),
            preview_tex: None,
            monitor_tab: 0,
            confirm_remove: None,
            thumb_cache: HashMap::new(),
            stream_edit_id: None,
            edit_stream_name: String::new(),
            edit_stream_url: String::new(),
            snap_cam_filter: String::new(),
            snap_reason: String::new(),
            clip_cam_filter: String::new(),
            clip_reason: String::new(),
            review_id: None,
            review_boxes: Vec::new(),
            review_sel: None,
            review_add: true,
            review_new_cls: 0,
            review_tex: None,
            review_tex_id: String::new(),
            review_drag_start: None,
            selected_fence_id: None,
            editing_fence_id: None,
            active_breaches: HashMap::new(),
            cached_status: None,
            cached_status_at: None,
            cached_models: None,
            cached_models_at: None,
            preview_items: Vec::new(),
            preview_idx: 0,
            preview_zoom: 1.0,
            preview_pan: Vec2::ZERO,
            preview_raw: false,
            preview_pos_s: 0.0,
            preview_api: None,
            preview_clip_frame_key: None,
            preview_clip_frame_ok: false,
            preview_clip_frame_err_toasted: HashSet::new(),
            preview_clip_info_key: None,
            preview_clip_info: None,
            new_stream_preset: "Custom RTSP".into(),
            new_stream_kind: "rtsp".into(),
            new_stream_cam_id: -1,
            new_stream_transport: "tcp".into(),
            new_stream_zone_sensitivity: 1.0,
            new_stream_decode_fps: 15,
            new_stream_enabled: true,
            region_x: 0,
            region_y: 0,
            region_w: 1280,
            region_h: 720,
            probe_value: None,
            mobile_dialog_cam: None,
            mobile_tab: 0,
            tunnel_public_url: String::new(),
            tunnel_kind: "quick".into(),
            tunnel_hostname: String::new(),
            tunnel_token: String::new(),
            tunnel_target: "phone".into(),
            cloudflared_path: String::new(),
            cloudflared_detected: false,
            tunnel_logs_open: false,
            confirm_full_console: false,
            confirm_retrain: false,
            retrain_anpr_detector: String::new(),
            retrain_anpr_ocr: String::new(),
            evidence_expanded: Vec::new(),
            evidence_recent: None,
            evidence_recent_loaded: false,
            evidence_recent_err: String::new(),
            enroll_id: String::new(),
            enroll_name: String::new(),
            enroll_image_path: String::new(),
            confirm_delete_face: None,
            server_config_path: "config.yaml".into(),
            server_models_dir: "models".into(),
            server_data_dir: "data".into(),
            server_port: 8090,
            server_https_port: 8443,
            server_paths_synced: false,
            confirm_shutdown: false,
            confirm_restart: false,
            config_sections: Vec::new(),
            config_other: json!({}),
            config_loaded: false,
            config_selected: "risk".into(),
            config_error: String::new(),
            config_status: String::new(),
        }
    }
}

fn ok_toast(state: &mut UiState, msg: impl Into<String>) {
    state.toast = Some((msg.into(), false));
}
fn err_toast(state: &mut UiState, msg: impl Into<String>) {
    state.toast = Some((msg.into(), true));
}

/// Refresh the cached `/status` at most every 3s (panels main.rs does not
/// pass status to: Cameras telemetry, Models sub-cards). Blocking call,
/// same as the existing thumbnail/probe fetches; only call when the server
/// is known reachable (streams/models already loaded).
fn refresh_cached_status(api: &ApiClient, state: &mut UiState) {
    let stale = state
        .cached_status_at
        .map(|t| t.elapsed() >= Duration::from_secs(3))
        .unwrap_or(true);
    if stale {
        state.cached_status_at = Some(Instant::now());
        if let Ok(v) = api.get_json("/status") {
            state.cached_status = Some(v);
        }
    }
}

/// Refresh the cached `/api/models` at most every 10s (mosaic model chips).
fn refresh_cached_models(api: &ApiClient, state: &mut UiState) {
    let stale = state
        .cached_models_at
        .map(|t| t.elapsed() >= Duration::from_secs(10))
        .unwrap_or(true);
    if stale {
        state.cached_models_at = Some(Instant::now());
        if let Ok(v) = api.get_json("/api/models") {
            state.cached_models = Some(v);
        }
    }
}

/// Flatten `status["geofence"]["active"]` ({cam_id: {fence_id: bool}},
/// tolerating a flat {fence_id: bool} or [fence_id] shape) into the
/// fence-id keyed map `draw_overlays_active` expects.
pub fn set_active_breaches(state: &mut UiState, status: &Value) {
    let mut map: HashMap<String, bool> = HashMap::new();
    if let Some(active) = status.get("geofence").and_then(|g| g.get("active")) {
        match active {
            Value::Object(per_cam) => {
                for (k, v) in per_cam {
                    match v {
                        Value::Object(per_fence) => {
                            for (fid, on) in per_fence {
                                map.insert(fid.clone(), on.as_bool().unwrap_or(false));
                            }
                        }
                        Value::Bool(on) => {
                            map.insert(k.clone(), *on);
                        }
                        _ => {}
                    }
                }
            }
            Value::Array(ids) => {
                for id in ids {
                    if let Some(s) = id.as_str() {
                        map.insert(s.to_string(), true);
                    }
                }
            }
            _ => {}
        }
    }
    state.active_breaches = map;
}

pub fn render_qr(ui: &mut egui::Ui, url: &str, max_px: f32) {
    let Some(mat) = qr_matrix(url) else {
        ui.label("Invalid QR data");
        return;
    };
    let n = mat.len() as f32;
    let mod_px = (max_px / n).max(2.0);
    let total = mod_px * n;
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(total + 16.0), Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, egui::CornerRadius::same(3), Color32::WHITE);
    let ox = rect.left() + 8.0;
    let oy = rect.top() + 8.0;
    for (r, row) in mat.iter().enumerate() {
        for (c, &dark) in row.iter().enumerate() {
            if dark {
                let cr = Rect::from_min_size(
                    Pos2::new(ox + c as f32 * mod_px, oy + r as f32 * mod_px),
                    Vec2::splat(mod_px),
                );
                p.rect_filled(cr, 0.0, Color32::BLACK);
            }
        }
    }
}

/// Load a JPEG once and cache it; failed downloads store a placeholder `None`.
fn thumb(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    api: &ApiClient,
    state: &mut UiState,
    url: &str,
    size: Vec2,
) -> egui::Response {
    if !state.thumb_cache.contains_key(url) {
        let tex = api
            .get_bytes(url)
            .ok()
            .and_then(|b| decode_jpeg_to_egui(&b))
            .map(|img| ctx.load_texture(format!("thumb:{url}"), img, egui::TextureOptions::LINEAR));
        state.thumb_cache.insert(url.to_string(), tex);
    }
    match state.thumb_cache.get(url).and_then(|t| t.as_ref()) {
        Some(tex) => {
            let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
            ui.painter().image(
                tex.id(),
                rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
            resp
        }
        None => {
            let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
            let p = ui.painter();
            p.rect_filled(rect, egui::CornerRadius::same(2), theme::SURFACE);
            p.rect_stroke(
                rect,
                egui::CornerRadius::same(2),
                Stroke::new(1.0_f32, theme::BORDER),
                egui::StrokeKind::Inside,
            );
            p.text(
                rect.center(),
                Align2::CENTER_CENTER,
                "NO IMG",
                egui::FontId::proportional(9.5),
                theme::MUTED,
            );
            resp
        }
    }
}

/// Percent-decode one URL path segment (`%20` -> space); invalid escapes
/// pass through untouched. Inverse of `url_escape_segment`, so a file name
/// lifted out of an already-encoded URL is not double-encoded on rebuild.
fn percent_decode_segment(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = |b: u8| match b {
                b'0'..=b'9' => Some(b - b'0'),
                b'a'..=b'f' => Some(b - b'a' + 10),
                b'A'..=b'F' => Some(b - b'A' + 10),
                _ => None,
            };
            if let (Some(hi), Some(lo)) = (hex(bytes[i + 1]), hex(bytes[i + 2])) {
                out.push(hi * 16 + lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Bare file name from a clip row field that may be a name, a server path,
/// a Windows path, or a URL (query/fragment stripped, segment decoded).
fn clip_file_basename(raw: &str) -> Option<String> {
    let no_query = raw.split(['?', '#']).next().unwrap_or("").trim();
    let base = no_query.rsplit(['/', '\\']).next().unwrap_or("").trim();
    if base.is_empty() || base == "." || base == ".." {
        return None;
    }
    Some(percent_decode_segment(base))
}

/// `(cam_id, file)` parsed out of a `.../clips/{cam}/{file}` URL/path,
/// e.g. the `play_url` built for clip rows. `None` for other shapes.
fn parse_clips_url(url: &str) -> Option<(String, String)> {
    let path = url.split(['?', '#']).next().unwrap_or("");
    let segs: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
    let pos = segs.iter().position(|s| *s == "clips")?;
    let cam = percent_decode_segment(segs.get(pos + 1)?);
    let file = clip_file_basename(segs.get(pos + 2)?)?;
    if cam.trim().is_empty() {
        return None;
    }
    Some((cam.trim().to_string(), file))
}

/// Identify a preview clip for the backend frame/info endpoints:
/// `GET /api/clips/{cam_id}/{file}/frame?t=..&q=85` and `.../info`.
///
/// Canonical clip rows (see `show_clips_snaps`) carry numeric `cam_id` and
/// `file` in the clip JSON, with `label == file` and
/// `play_url == {base}/clips/{cam}/{file}`. Derivation is defensive, in
/// order: clip `cam_id`/`camera_id`/`cam`/`camera` (number or numeric
/// string, nested `camera.id` tolerated) and clip
/// `file`/`filename`/`clip_file`/`name`/`path`/`abs_path`/`url`/
/// `play_url`/`href` (basename taken; candidates with an extension win
/// over extension-less labels); then `play_url`/`url` `/clips/...` parse;
/// then the item label as the file name. `raw_file` is deliberately not
/// used: frames come from the main clip file.
pub fn clip_cam_file(item: &PreviewItem) -> Option<(String, String)> {
    let clip = item.clip.as_ref()?;
    let mut cam: Option<String> = ji64(clip, &["cam_id", "camera_id", "cam", "camera"])
        .map(|c| c.to_string())
        .or_else(|| jstr(clip, &["cam_id", "camera_id"]).map(|s| s.trim().to_string()))
        .or_else(|| {
            clip.get("camera")
                .and_then(|c| ji64(c, &["id", "cam_id"]).map(|n| n.to_string()))
        })
        .filter(|s| !s.is_empty());
    let mut file: Option<String> = None;
    let mut fallback_file: Option<String> = None;
    for key in [
        "file",
        "filename",
        "clip_file",
        "name",
        "path",
        "abs_path",
        "url",
        "play_url",
        "href",
    ] {
        if let Some(raw) = jstr(clip, &[key]) {
            if let Some(base) = clip_file_basename(raw) {
                if base.rsplit_once('.').is_some_and(|(stem, ext)| {
                    !stem.is_empty() && !ext.is_empty() && ext.len() <= 5
                }) {
                    file = Some(base);
                    break;
                }
                fallback_file.get_or_insert(base);
            }
        }
    }
    let mut file = file.or(fallback_file);
    if cam.is_none() || file.is_none() {
        for url in [&item.play_url, &item.url] {
            if let Some((c, f)) = parse_clips_url(url) {
                cam.get_or_insert(c);
                file.get_or_insert(f);
                break;
            }
        }
    }
    if file.is_none() {
        file = clip_file_basename(&item.label);
    }
    match (cam, file) {
        (Some(cam), Some(file)) if !cam.is_empty() && !file.is_empty() => Some((cam, file)),
        _ => None,
    }
}

/// 0.1s scrubber bucket for a position (server snaps frames the same way).
pub fn clip_frame_bucket(pos_s: f64) -> i64 {
    if !pos_s.is_finite() || pos_s <= 0.0 {
        0
    } else {
        (pos_s * 10.0 + 1e-9).floor() as i64
    }
}

/// Bucket for `pos_s` capped to the last in-range step when the duration
/// is known: a frame at exactly `t == duration_s` need not exist (the
/// backend only guarantees clamping at `t >= 0`).
pub fn clip_frame_bucket_capped(pos_s: f64, duration_s: f64) -> i64 {
    let bucket = clip_frame_bucket(pos_s);
    if duration_s.is_finite() && duration_s > 0.0 {
        let last = ((duration_s * 10.0 - 1e-9).ceil() as i64 - 1).max(0);
        bucket.min(last)
    } else {
        bucket
    }
}

/// Frame endpoint path for `t` (clamped to its 0.1s bucket, `q=85`).
pub fn clip_frame_path(cam: &str, file: &str, pos_s: f64) -> String {
    let t = clip_frame_bucket(pos_s) as f64 / 10.0;
    format!(
        "/api/clips/{}/{}/frame?t={t:.1}&q=85",
        url_escape_segment(cam),
        url_escape_segment(file)
    )
}

/// Info endpoint path (`{width,height,duration_s,...,codec}`).
pub fn clip_info_path(cam: &str, file: &str) -> String {
    format!(
        "/api/clips/{}/{}/info",
        url_escape_segment(cam),
        url_escape_segment(file)
    )
}

/// Effective clip duration: row value first, `/info` value as fallback.
fn clip_duration_s(clip: &Value, info: Option<&Value>) -> f64 {
    jf64(clip, &["duration_s", "duration"])
        .filter(|d| *d > 0.0)
        .or_else(|| info.and_then(|i| jf64(i, &["duration_s", "duration"])))
        .unwrap_or(0.0)
}

/// Fetch the clip frame at `state.preview_pos_s` into the preview texture
/// when the (item, 0.1s bucket) changed since the last attempt. Returns
/// true when the current texture is that frame. On error the previous
/// texture (still or earlier frame) is kept, the failure is toasted once
/// per (item, bucket), and the attempt is remembered so a dead endpoint
/// is not hammered every UI frame; scrubbing to another bucket retries.
fn ensure_clip_frame(ctx: &egui::Context, api: &ApiClient, state: &mut UiState) -> bool {
    let Some(item) = state.preview_items.get(state.preview_idx).cloned() else {
        return false;
    };
    let Some((cam, file)) = clip_cam_file(&item) else {
        return false;
    };
    let duration = item
        .clip
        .as_ref()
        .map(|c| clip_duration_s(c, state.preview_clip_info.as_ref()))
        .unwrap_or(0.0);
    let bucket = clip_frame_bucket_capped(state.preview_pos_s, duration);
    let key = (format!("{cam}/{file}"), bucket);
    if state.preview_clip_frame_key.as_ref() == Some(&key) {
        return state.preview_clip_frame_ok;
    }
    state.preview_clip_frame_key = Some(key.clone());
    let path = clip_frame_path(&cam, &file, bucket as f64 / 10.0);
    match api
        .get_bytes(&path)
        .and_then(|b| decode_jpeg_to_egui(&b).ok_or_else(|| "could not decode JPEG".to_string()))
    {
        Ok(img) => {
            state.preview_tex =
                Some(ctx.load_texture("snapshot_preview", img, egui::TextureOptions::LINEAR));
            state.preview_url = path;
            state.preview_clip_frame_ok = true;
            true
        }
        Err(e) => {
            state.preview_clip_frame_ok = false;
            if state.preview_clip_frame_err_toasted.insert(key) {
                err_toast(
                    state,
                    format!(
                        "clip frame at {:.1}s failed: {e} — Play external still available",
                        bucket as f64 / 10.0
                    ),
                );
            }
            false
        }
    }
}

fn load_preview_texture(ctx: &egui::Context, api: &ApiClient, state: &mut UiState) {
    let Some(item) = state.preview_items.get(state.preview_idx).cloned() else {
        state.preview_tex = None;
        return;
    };
    let url = if state.preview_raw {
        item.raw_url.clone().unwrap_or_else(|| item.url.clone())
    } else {
        item.url.clone()
    };
    state.preview_url = url.clone();
    state.preview_label = item.label.clone();
    state.preview_snap_file = Some(item.label.clone());
    // Clips: the scrubber frame replaces the still (Annotated/Raw remains
    // a snapshot toggle). If the row lacks a duration, fetch `/info` once
    // per item so the scrubber still gets a range. A failed frame fetch
    // falls through to the still below, when the row provided one.
    if let Some(clip) = &item.clip {
        if let Some((cam, file)) = clip_cam_file(&item) {
            let identity = format!("{cam}/{file}");
            if clip_duration_s(clip, None) <= 0.0
                && state.preview_clip_info_key.as_deref() != Some(identity.as_str())
            {
                state.preview_clip_info_key = Some(identity);
                state.preview_clip_info = api.get_json(&clip_info_path(&cam, &file)).ok();
            }
            if ensure_clip_frame(ctx, api, state) {
                return;
            }
            if url.is_empty() {
                // No still to fall back to; keep any previous frame.
                if !state.preview_clip_frame_ok {
                    state.preview_tex = None;
                }
                return;
            }
        }
    }
    if url.is_empty() {
        state.preview_tex = None;
        return;
    }
    match api
        .get_bytes(&url)
        .and_then(|b| decode_jpeg_to_egui(&b).ok_or_else(|| "could not decode JPEG".to_string()))
    {
        Ok(img) => {
            state.preview_tex =
                Some(ctx.load_texture("snapshot_preview", img, egui::TextureOptions::LINEAR));
        }
        Err(e) => {
            state.preview_tex = None;
            // Clip-only previews legitimately have no still; only warn when
            // an image was actually expected.
            if item.clip.is_none() {
                err_toast(state, format!("snapshot preview failed: {e}"));
            }
        }
    }
}

pub fn open_preview(
    ctx: &egui::Context,
    api: &ApiClient,
    state: &mut UiState,
    url: &str,
    label: &str,
) {
    open_preview_list(
        ctx,
        api,
        state,
        vec![PreviewItem {
            url: url.to_string(),
            label: label.to_string(),
            play_url: format!("{}{}", api.base, url),
            ..Default::default()
        }],
        0,
    );
}

/// Open the preview modal on `items[idx]`, with prev/next over the whole
/// (already filtered) list the caller built.
pub fn open_preview_list(
    ctx: &egui::Context,
    api: &ApiClient,
    state: &mut UiState,
    items: Vec<PreviewItem>,
    idx: usize,
) {
    if items.is_empty() {
        return;
    }
    state.preview_idx = idx.min(items.len() - 1);
    state.preview_items = items;
    state.preview_api = Some(api.clone());
    state.preview_zoom = 1.0;
    state.preview_pan = Vec2::ZERO;
    state.preview_raw = false;
    state.preview_pos_s = 0.0;
    // New preview session: forget attempted frames / info / error toasts
    // so the first item always fetches its frame at t=0.
    state.preview_clip_frame_key = None;
    state.preview_clip_frame_ok = false;
    state.preview_clip_frame_err_toasted.clear();
    state.preview_clip_info_key = None;
    state.preview_clip_info = None;
    load_preview_texture(ctx, api, state);
}

pub fn show_preview_modal(ctx: &egui::Context, state: &mut UiState) {
    if state.preview_snap_file.is_none() || state.preview_items.is_empty() {
        return;
    }
    let mut open = true;
    let mut close = false;
    let item = state
        .preview_items
        .get(state.preview_idx)
        .cloned()
        .unwrap_or_default();
    let total = state.preview_items.len();
    egui::Window::new(format!("Preview — {}", item.label))
        .id(egui::Id::new("snapshot_preview_modal"))
        .open(&mut open)
        .collapsible(false)
        .resizable(true)
        .default_width(820.0)
        .frame(
            egui::Frame::new()
                .fill(theme::SURFACE)
                .stroke(Stroke::new(1.0_f32, theme::BORDER_STRONG))
                .corner_radius(egui::CornerRadius::same(3))
                .inner_margin(egui::Margin::same(12)),
        )
        .show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(state.preview_idx > 0, egui::Button::new("◀ Prev"))
                    .clicked()
                {
                    state.preview_idx -= 1;
                    state.preview_raw = false;
                    state.preview_pos_s = 0.0;
                    state.preview_zoom = 1.0;
                    state.preview_pan = Vec2::ZERO;
                    // Force a frame fetch for the new item even if it is
                    // the same clip/bucket as before (texture was replaced);
                    // error-toast suppression is kept for the session.
                    state.preview_clip_frame_key = None;
                    state.preview_clip_frame_ok = false;
                    state.preview_clip_info_key = None;
                    state.preview_clip_info = None;
                    if let Some(api) = state.preview_api.clone() {
                        load_preview_texture(ctx, &api, state);
                    }
                }
                theme::small_mono(ui, format!("{} / {}", state.preview_idx + 1, total));
                if ui
                    .add_enabled(
                        state.preview_idx + 1 < total,
                        egui::Button::new("Next ▶"),
                    )
                    .clicked()
                {
                    state.preview_idx += 1;
                    state.preview_raw = false;
                    state.preview_pos_s = 0.0;
                    state.preview_zoom = 1.0;
                    state.preview_pan = Vec2::ZERO;
                    // Force a frame fetch for the new item even if it is
                    // the same clip/bucket as before (texture was replaced);
                    // error-toast suppression is kept for the session.
                    state.preview_clip_frame_key = None;
                    state.preview_clip_frame_ok = false;
                    state.preview_clip_info_key = None;
                    state.preview_clip_info = None;
                    if let Some(api) = state.preview_api.clone() {
                        load_preview_texture(ctx, &api, state);
                    }
                }
                ui.separator();
                let has_raw = item.raw_url.is_some();
                if ui
                    .selectable_label(!state.preview_raw, "Annotated")
                    .clicked()
                    && state.preview_raw
                {
                    state.preview_raw = false;
                    if let Some(api) = state.preview_api.clone() {
                        load_preview_texture(ctx, &api, state);
                    }
                }
                if ui
                    .add_enabled(
                        has_raw,
                        egui::Button::selectable(state.preview_raw, "Raw"),
                    )
                    .clicked()
                    && !state.preview_raw
                {
                    state.preview_raw = true;
                    if let Some(api) = state.preview_api.clone() {
                        load_preview_texture(ctx, &api, state);
                    }
                }
                if !has_raw {
                    theme::small_mono(ui, "(no raw_file)");
                }
                ui.separator();
                if ui.small_button("−").clicked() {
                    state.preview_zoom = (state.preview_zoom / 1.25).clamp(1.0, 6.0);
                }
                theme::small_mono(ui, format!("{:.0}%", state.preview_zoom * 100.0));
                if ui.small_button("+").clicked() {
                    state.preview_zoom = (state.preview_zoom * 1.25).clamp(1.0, 6.0);
                }
                if ui.small_button("Reset 1:1").clicked() {
                    state.preview_zoom = 1.0;
                    state.preview_pan = Vec2::ZERO;
                }
                ui.separator();
                if let Some(eid) = &item.event_id {
                    if item.acked {
                        theme::status_badge(ui, "ACKED", theme::GREEN);
                    } else if ui.button("ACK").clicked() {
                        match state.preview_api.clone() {
                            Some(api) => match api.post_json(
                                &format!("/api/events/{eid}/ack"),
                                &json!({
                                    "operator": state.ack_operator,
                                    "note": state.ack_note
                                }),
                            ) {
                                Ok(_) => {
                                    if let Some(it) =
                                        state.preview_items.get_mut(state.preview_idx)
                                    {
                                        it.acked = true;
                                    }
                                    ok_toast(state, "Event acknowledged");
                                }
                                Err(e) => err_toast(state, e),
                            },
                            None => err_toast(state, "preview opened without API client"),
                        }
                    }
                }
                if ui.small_button("Copy URL").clicked() {
                    ui.ctx().copy_text(item.play_url.clone());
                    ok_toast(state, "URL copied");
                }
            });

            // Pan/zoom image stage (wheel = zoom 1-6x, drag = pan).
            let stage = Vec2::new(ui.available_width().max(320.0), 470.0);
            let (rect, resp) = ui.allocate_exact_size(stage, Sense::click_and_drag());
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, egui::CornerRadius::same(3), theme::BG);
            if resp.hovered() {
                let dy = ui.input(|i| i.smooth_scroll_delta.y);
                if dy != 0.0 {
                    state.preview_zoom =
                        (state.preview_zoom * (1.0 + dy * 0.002)).clamp(1.0, 6.0);
                }
            }
            if resp.dragged() && state.preview_zoom > 1.0 {
                let d = resp.drag_delta();
                state.preview_pan -= Vec2::new(
                    d.x / (rect.width() * state.preview_zoom),
                    d.y / (rect.height() * state.preview_zoom),
                );
            }
            let uv_w = 1.0 / state.preview_zoom;
            state.preview_pan.x = state.preview_pan.x.clamp(0.0, 1.0 - uv_w);
            state.preview_pan.y = state.preview_pan.y.clamp(0.0, 1.0 - uv_w);
            if let Some(tex) = &state.preview_tex {
                let uv = Rect::from_min_size(state.preview_pan.to_pos2(), Vec2::splat(uv_w));
                let mut p = painter.clone();
                p.set_clip_rect(rect);
                p.image(tex.id(), rect, uv, Color32::WHITE);
            } else {
                painter.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    if item.clip.is_some() {
                        "CLIP — NO FRAME LOADED"
                    } else {
                        "NO IMAGE LOADED"
                    },
                    egui::FontId::proportional(12.0),
                    theme::MUTED,
                );
            }
            painter.rect_stroke(
                rect,
                egui::CornerRadius::same(3),
                Stroke::new(1.0_f32, theme::BORDER),
                egui::StrokeKind::Inside,
            );
            theme::small_mono(ui, &state.preview_url);

            if let Some(clip) = &item.clip {
                let dur = clip_duration_s(clip, state.preview_clip_info.as_ref());
                ui.horizontal_wrapped(|ui| {
                    theme::status_badge(ui, &format!("{dur:.1}s"), theme::CYAN);
                    if let Some(pre) = jf64(clip, &["pre_s", "pre_roll_s"]) {
                        theme::status_badge(ui, &format!("pre {pre:.1}s"), theme::MUTED);
                    }
                    if let Some(post) = jf64(clip, &["post_s", "post_roll_s"]) {
                        theme::status_badge(ui, &format!("post {post:.1}s"), theme::MUTED);
                    }
                    if let Some(sha) = jstr(clip, &["sha256"]) {
                        theme::small_mono(
                            ui,
                            format!("sha256 {}…", &sha[..sha.len().min(16)]),
                        );
                        if ui.small_button("Copy sha256").clicked() {
                            ui.ctx().copy_text(sha.to_string());
                        }
                    }
                });
                if let Some(info) = &state.preview_clip_info {
                    let mut parts: Vec<String> = Vec::new();
                    if let (Some(w), Some(h)) = (ji64(info, &["width"]), ji64(info, &["height"])) {
                        parts.push(format!("{w}x{h}"));
                    }
                    if let Some(fps) = jf64(info, &["fps"]).filter(|f| *f > 0.0) {
                        parts.push(format!("{fps:.0} fps"));
                    }
                    if let Some(codec) = jstr(info, &["codec"]) {
                        parts.push(codec.to_string());
                    }
                    if !parts.is_empty() {
                        theme::small_mono(ui, parts.join(" · "));
                    }
                }
                if dur > 0.0 {
                    ui.horizontal(|ui| {
                        if ui.small_button("-10s").clicked() {
                            state.preview_pos_s = (state.preview_pos_s - 10.0).max(0.0);
                            if let Some(api) = state.preview_api.clone() {
                                ensure_clip_frame(ctx, &api, state);
                            }
                        }
                        let slider = ui.add(
                            egui::Slider::new(&mut state.preview_pos_s, 0.0..=dur)
                                .show_value(false),
                        );
                        // Bucket check inside ensure_clip_frame limits
                        // fetches to one per 0.1s step while dragging.
                        if slider.changed() {
                            if let Some(api) = state.preview_api.clone() {
                                ensure_clip_frame(ctx, &api, state);
                            }
                        }
                        if ui.small_button("+10s").clicked() {
                            state.preview_pos_s = (state.preview_pos_s + 10.0).min(dur);
                            if let Some(api) = state.preview_api.clone() {
                                ensure_clip_frame(ctx, &api, state);
                            }
                        }
                        theme::small_mono(
                            ui,
                            format!("{:.1} / {:.1}s", state.preview_pos_s, dur),
                        );
                    });
                }
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Play external").clicked() && !item.play_url.is_empty() {
                        let _ = std::process::Command::new("cmd")
                            .args(["/c", "start", "", &item.play_url])
                            .spawn();
                    }
                    theme::small_mono(
                        ui,
                        if clip_cam_file(&item).is_some() {
                            "inline scrubbing: drag the timeline to fetch frames (0.1s steps)"
                        } else {
                            "inline scrubbing unavailable: clip row has no cam/file — external play only"
                        },
                    );
                });
            }
            if ui.button("Close").clicked() {
                close = true;
            }
        });
    if !open || close {
        state.preview_snap_file = None;
        state.preview_tex = None;
        state.preview_items.clear();
        state.preview_idx = 0;
        state.preview_clip_frame_key = None;
        state.preview_clip_frame_ok = false;
        state.preview_clip_frame_err_toasted.clear();
        state.preview_clip_info_key = None;
        state.preview_clip_info = None;
    }
}

fn apply_layout(api: &ApiClient, state: &mut UiState, mode: &str, mains: &[i64]) -> bool {
    let mains: Vec<i64> = mains.iter().copied().take(4).collect();
    match api.post_json("/api/layout", &json!({ "mode": mode, "mains": mains })) {
        Ok(_) => true,
        Err(e) => {
            err_toast(state, e);
            false
        }
    }
}

fn toggle_pin(api: &ApiClient, state: &mut UiState, mode: &str, mains: &[i64], cam: i64) -> bool {
    let mut next: Vec<i64> = mains.to_vec();
    if let Some(pos) = next.iter().position(|c| *c == cam) {
        next.remove(pos);
    } else if next.len() >= 4 {
        err_toast(state, "at most 4 main cameras can be pinned");
        return false;
    } else {
        next.push(cam);
    }
    apply_layout(api, state, mode, &next)
}

fn focus_cam(api: &ApiClient, state: &mut UiState, mains: &[i64], cam: i64) -> bool {
    let mut next: Vec<i64> = mains.to_vec();
    if !next.contains(&cam) {
        if next.len() >= 4 {
            next.remove(0);
        }
        next.push(cam);
    }
    apply_layout(api, state, "focus", &next)
}

/// `POST /api/learn/retrain` body from the retrain form state.
fn retrain_body(state: &UiState) -> Value {
    let mut body = serde_json::Map::new();
    body.insert("mode".into(), json!(state.retrain_mode));
    if state.retrain_dry_run {
        body.insert("dry_run".into(), json!(true));
    }
    if state.retrain_epochs > 0 {
        body.insert("epochs".into(), json!(state.retrain_epochs));
    }
    if state.retrain_batch > 0 {
        body.insert("batch".into(), json!(state.retrain_batch));
    }
    if state.retrain_freeze > 0 {
        body.insert("freeze".into(), json!(state.retrain_freeze));
    }
    if state.retrain_mode == "anpr" {
        body.insert(
            "target".into(),
            json!(if state.retrain_ocr { "ocr" } else { "detector" }),
        );
        if !state.retrain_anpr_detector.trim().is_empty() {
            body.insert("detector".into(), json!(state.retrain_anpr_detector.trim()));
        }
        if !state.retrain_anpr_ocr.trim().is_empty() {
            body.insert("ocr".into(), json!(state.retrain_anpr_ocr.trim()));
        }
    }
    Value::Object(body)
}

fn retrain_controls(
    ui: &mut egui::Ui,
    api: &ApiClient,
    state: &mut UiState,
    compact: bool,
) -> bool {
    let mut refresh = false;
    ui.horizontal_wrapped(|ui| {
        egui::ComboBox::from_id_salt("retrain_mode_shared")
            .selected_text(&state.retrain_mode)
            .show_ui(ui, |ui| {
                for m in ["detector", "posture", "anpr", "thermal", "weapon"] {
                    ui.selectable_value(&mut state.retrain_mode, m.into(), m);
                }
            });
        ui.checkbox(&mut state.retrain_dry_run, "dry run");
        if !compact {
            ui.label("epochs");
            ui.add(egui::DragValue::new(&mut state.retrain_epochs).range(0..=500));
            ui.label("batch");
            ui.add(egui::DragValue::new(&mut state.retrain_batch).range(0..=256));
            ui.label("freeze");
            ui.add(egui::DragValue::new(&mut state.retrain_freeze).range(0..=64));
        }
        if state.retrain_mode == "anpr" {
            ui.checkbox(&mut state.retrain_ocr, "--ocr");
        }
        if ui.button("Start Retrain").clicked() {
            state.confirm_retrain = true;
        }
    });
    if !compact && state.retrain_mode == "anpr" {
        ui.horizontal_wrapped(|ui| {
            theme::field_label(ui, "anpr detector");
            ui.add(
                egui::TextEdit::singleline(&mut state.retrain_anpr_detector)
                    .hint_text("weights / profile (optional)")
                    .desired_width(170.0),
            );
            theme::field_label(ui, "anpr ocr");
            ui.add(
                egui::TextEdit::singleline(&mut state.retrain_anpr_ocr)
                    .hint_text("ocr weights / profile (optional)")
                    .desired_width(170.0),
            );
        });
    }
    if state.confirm_retrain {
        let mut open = true;
        egui::Window::new("Confirm Retraining")
            .id(egui::Id::new("confirm_retrain_modal"))
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .frame(
                egui::Frame::new()
                    .fill(theme::SURFACE)
                    .stroke(Stroke::new(1.0_f32, theme::AMBER))
                    .corner_radius(egui::CornerRadius::same(3))
                    .inner_margin(egui::Margin::same(12)),
            )
            .show(ui.ctx(), |ui| {
                ui.label(format!(
                    "Start {} retraining{}? This can load the GPU for a long time.",
                    state.retrain_mode,
                    if state.retrain_dry_run {
                        " (dry run)"
                    } else {
                        ""
                    }
                ));
                theme::small_mono(ui, retrain_body(state).to_string());
                ui.horizontal(|ui| {
                    if ui.button("Start Training").clicked() {
                        match api.post_json("/api/learn/retrain", &retrain_body(state)) {
                            Ok(v) => {
                                ok_toast(
                                    state,
                                    format!(
                                        "Retrain started: {}",
                                        v.get("script").and_then(|s| s.as_str()).unwrap_or("?")
                                    ),
                                );
                                refresh = true;
                            }
                            Err(e) => err_toast(state, e),
                        }
                        state.confirm_retrain = false;
                    }
                    if ui.button("Cancel").clicked() {
                        state.confirm_retrain = false;
                    }
                });
            });
        if !open {
            state.confirm_retrain = false;
        }
    }
    refresh
}

fn show_train_status(ui: &mut egui::Ui, status: Option<&Value>) {
    let Some(last) = status.and_then(|s| s.pointer("/learning/last_train")) else {
        theme::small_mono(ui, "no training runs yet");
        return;
    };
    let state_str = last["state"].as_str().unwrap_or("idle");
    ui.horizontal(|ui| {
        if state_str == "running" {
            ui.add(egui::Spinner::new().size(12.0));
        }
        let (badge, col): (String, Color32) = match state_str {
            "running" => ("RUNNING".into(), theme::AMBER),
            "done" => ("DONE".into(), theme::GREEN),
            "failed" => ("FAILED".into(), theme::RED),
            other => (other.to_uppercase(), theme::MUTED),
        };
        theme::status_badge(ui, &badge, col);
        ui.label(format!(
            "mode={} script={}",
            last["mode"].as_str().unwrap_or("-"),
            last["script"].as_str().unwrap_or("-")
        ));
    });
    if !last["result"].is_null() {
        theme::small_mono(
            ui,
            format!(
                "result: {}",
                serde_json::to_string(&last["result"]).unwrap_or_default()
            ),
        );
    }
    if let Some(lines) = last["log_tail"].as_array() {
        if !lines.is_empty() {
            egui::ScrollArea::vertical()
                .id_salt("train_log_tail")
                .max_height(150.0)
                .show(ui, |ui| {
                    for l in lines {
                        theme::small_mono(ui, l.as_str().unwrap_or(""));
                    }
                });
        }
    }
}

fn calibration_controls(ui: &mut egui::Ui, api: &ApiClient, state: &mut UiState) -> bool {
    let mut refresh = false;
    ui.horizontal_wrapped(|ui| {
        ui.label("Cam");
        ui.add(egui::DragValue::new(&mut state.calib_cam).range(0..=63));
        if ui.button("Reset").clicked() {
            match api.post_json(
                "/api/learn/calibration",
                &json!({"action": "reset", "cam_id": state.calib_cam}),
            ) {
                Ok(_) => refresh = true,
                Err(e) => err_toast(state, e),
            }
        }
        if ui.button("Freeze").clicked() {
            match api.post_json(
                "/api/learn/calibration",
                &json!({"action": "freeze", "cam_id": state.calib_cam}),
            ) {
                Ok(_) => refresh = true,
                Err(e) => err_toast(state, e),
            }
        }
        if ui.button("Unfreeze").clicked() {
            match api.post_json(
                "/api/learn/calibration",
                &json!({"action": "unfreeze", "cam_id": state.calib_cam}),
            ) {
                Ok(_) => refresh = true,
                Err(e) => err_toast(state, e),
            }
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.label("Person");
        ui.add(
            egui::DragValue::new(&mut state.calib_p_delta)
                .speed(0.01)
                .range(-0.15..=0.30),
        );
        ui.label("Vehicle");
        ui.add(
            egui::DragValue::new(&mut state.calib_v_delta)
                .speed(0.01)
                .range(-0.15..=0.30),
        );
        if ui.button("Set Delta").clicked() {
            match api.post_json(
                "/api/learn/calibration",
                &json!({
                    "action": "set",
                    "cam_id": state.calib_cam,
                    "person_delta": state.calib_p_delta,
                    "vehicle_delta": state.calib_v_delta
                }),
            ) {
                Ok(_) => refresh = true,
                Err(e) => err_toast(state, e),
            }
        }
    });
    refresh
}

#[allow(clippy::too_many_arguments)]
fn draw_camera_tile(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    cam_id: i64,
    feed: Option<&CameraFeed>,
    fences: &[Fence],
    settings: &ClientSettings,
    state: &mut UiState,
    api: &ApiClient,
    textures: &mut HashMap<i64, TextureHandle>,
    tile_size: Vec2,
    layout_mode: &str,
    mains: &[i64],
) -> bool {
    let mut refresh = false;
    let risk_lvl = feed
        .and_then(|f| f.meta.as_ref())
        .map(|m| m.risk.level.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("Normal");
    let risk_col = theme::severity_color(risk_lvl);
    let fps = feed.map(|f| f.fps_ema).unwrap_or(0.0);
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(format!("CAM-{:02}", cam_id + 1))
                .strong()
                .color(theme::TEXT),
        );
        theme::status_badge(ui, risk_lvl, risk_col);
        theme::small_mono(ui, format!("{fps:.1} FPS"));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui.small_button("Remove").clicked() {
                state.confirm_remove = Some(cam_id);
            }
            if ui.small_button("Focus").clicked() {
                refresh |= focus_cam(api, state, mains, cam_id);
            }
            if ui.small_button("Reconnect").clicked() {
                match api.post_json(&format!("/api/reconnect/{cam_id}"), &json!({})) {
                    Ok(_) => {
                        ok_toast(
                            state,
                            format!("Reconnect requested for CAM-{:02}", cam_id + 1),
                        );
                        refresh = true;
                    }
                    Err(e) => err_toast(state, e),
                }
            }
            let pinned = mains.contains(&cam_id);
            if ui
                .small_button(if pinned { "Unpin" } else { "Pin" })
                .clicked()
            {
                refresh |= toggle_pin(api, state, layout_mode, mains, cam_id);
            }
        });
    });
    let (rect, resp) = ui.allocate_exact_size(tile_size, Sense::click());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, egui::CornerRadius::same(3), theme::SURFACE);
    painter.rect_stroke(
        rect,
        egui::CornerRadius::same(3),
        Stroke::new(1.0_f32, theme::BORDER),
        egui::StrokeKind::Inside,
    );
    if let Some(img) = feed.and_then(|f| f.image.as_ref()) {
        let tex = textures.entry(cam_id).or_insert_with(|| {
            ctx.load_texture(
                format!("cam_{cam_id}"),
                img.clone(),
                egui::TextureOptions::LINEAR,
            )
        });
        tex.set(img.clone(), egui::TextureOptions::LINEAR);
        painter.image(
            tex.id(),
            rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );
    } else {
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            "NO LIVE FRAME",
            egui::FontId::proportional(12.0),
            theme::MUTED,
        );
    }
    let cam_fences: Vec<Fence> = fences
        .iter()
        .filter(|f| f.cam_id == cam_id)
        .cloned()
        .collect();
    draw_overlays_active(
        &painter,
        rect,
        feed.and_then(|f| f.meta.as_ref()),
        &cam_fences,
        settings.show_fences,
        settings.show_trails,
        settings.show_skeletons,
        &state.active_breaches,
    );
    if state.draft.active && state.draft.cam_id == cam_id {
        painter.rect_stroke(
            rect,
            egui::CornerRadius::same(3),
            Stroke::new(1.5_f32, theme::AMBER),
            egui::StrokeKind::Inside,
        );
        let draft_pts: Vec<Pos2> = state
            .draft
            .points
            .iter()
            .map(|p| {
                Pos2::new(
                    rect.left() + p[0] as f32 * rect.width(),
                    rect.top() + p[1] as f32 * rect.height(),
                )
            })
            .collect();
        // Snap-to-close: hovering near the first polygon vertex previews
        // the closing segment snapped onto it.
        let hover = resp.hover_pos();
        let snap = match (hover, draft_pts.first()) {
            (Some(h), Some(&first))
                if state.draft.kind == "polygon"
                    && draft_pts.len() >= 3
                    && h.distance(first) <= 14.0 =>
            {
                Some(first)
            }
            _ => None,
        };
        if resp.clicked() {
            if snap.is_some() {
                ok_toast(state, "Polygon closed — Save Fence to store it");
            } else if let Some(pos) = resp.interact_pointer_pos() {
                let nx = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0) as f64;
                let ny = ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0) as f64;
                state.draft.points.push([
                    (nx * 10000.0).round() / 10000.0,
                    (ny * 10000.0).round() / 10000.0,
                ]);
            }
        }
        if draft_pts.len() >= 2 {
            painter.line(draft_pts.clone(), Stroke::new(2.0_f32, theme::PLATE));
        }
        // Preview segment from the last vertex to the cursor (or the
        // snapped first vertex, which closes the polygon).
        if let (Some(&last), Some(h)) = (draft_pts.last(), hover) {
            let target = snap.unwrap_or(h);
            let col = if snap.is_some() {
                theme::GREEN
            } else {
                theme::PLATE.gamma_multiply(0.55)
            };
            painter.line_segment([last, target], Stroke::new(1.6_f32, col));
            if snap.is_some() {
                painter.circle_stroke(target, 8.0, Stroke::new(2.0_f32, theme::GREEN));
            }
        }
        for (i, dp) in draft_pts.iter().enumerate() {
            painter.circle_filled(
                *dp,
                if i == 0 { 5.0 } else { 4.0 },
                if i == 0 { theme::GREEN } else { theme::PLATE },
            );
        }
    }
    ui.add_space(4.0);
    refresh
}

fn fence_values(fences: &[Fence]) -> Vec<Value> {
    fences
        .iter()
        .filter_map(|f| serde_json::to_value(f).ok())
        .collect()
}

fn post_fences(api: &ApiClient, state: &mut UiState, payload: &Value, msg: &str) -> bool {
    match api.post_json("/api/fences", payload) {
        Ok(_) => {
            ok_toast(state, msg.to_string());
            true
        }
        Err(e) => {
            err_toast(state, e);
            false
        }
    }
}

fn save_fences(api: &ApiClient, fences: &[Fence], state: &mut UiState) -> bool {
    let mut edited = state.draft.to_fence_json();
    if let Some(id) = &state.editing_fence_id {
        if let Some(obj) = edited.as_object_mut() {
            obj.insert("id".into(), json!(id));
        }
    }
    let payload = fence_upsert_payload(
        &fence_values(fences),
        state.editing_fence_id.as_deref(),
        edited,
    );
    let was_edit = state.editing_fence_id.is_some();
    if post_fences(
        api,
        state,
        &payload,
        if was_edit {
            "Fence updated"
        } else {
            "Fence saved"
        },
    ) {
        state.draft.points.clear();
        state.draft.active = false;
        state.editing_fence_id = None;
        true
    } else {
        false
    }
}

/// Load an existing fence into the draft form for inspection/editing.
/// Reads through JSON so fields this client does not model still display.
fn load_fence_into_draft(state: &mut UiState, f: &Fence) {
    let v = serde_json::to_value(f).unwrap_or_else(|_| json!({}));
    let d = &mut state.draft;
    d.cam_id = ji64(&v, &["cam_id"]).unwrap_or(f.cam_id);
    d.kind = jstr(&v, &["kind"]).unwrap_or("polygon").to_string();
    d.label = jstr(&v, &["label"]).unwrap_or("Zone").to_string();
    d.severity = jstr(&v, &["severity"]).unwrap_or("Critical").to_string();
    d.direction = jstr(&v, &["direction"]).unwrap_or("both").to_string();
    d.inbound = jstr(&v, &["inbound"]).unwrap_or("").to_string();
    d.targets = v
        .get("targets")
        .and_then(|t| t.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str())
                .collect::<Vec<_>>()
                .join(",")
        })
        .unwrap_or_else(|| "any".into());
    d.armed_from = jstr(&v, &["armed_from"]).unwrap_or("").to_string();
    d.armed_to = jstr(&v, &["armed_to"]).unwrap_or("").to_string();
    d.loiter_after_s = jf64(&v, &["loiter_after_s"]).unwrap_or(10.0);
    d.follow_window_s = jf64(&v, &["follow_window_s"]).unwrap_or(0.0);
    d.points = v
        .get("points")
        .and_then(|p| p.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|pt| {
                    let c = pt.as_array()?;
                    Some([c.first()?.as_f64()?, c.get(1)?.as_f64()?])
                })
                .collect()
        })
        .unwrap_or_default();
    d.active = false;
    state.editing_fence_id = Some(f.id.clone());
    state.selected_fence_id = Some(f.id.clone());
}

#[allow(clippy::too_many_arguments)]
pub fn show_monitor(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    feeds: &HashMap<i64, CameraFeed>,
    textures: &mut HashMap<i64, TextureHandle>,
    fences: &[Fence],
    settings: &mut ClientSettings,
    state: &mut UiState,
    api: &ApiClient,
    status: Option<&Value>,
    events: Option<&Value>,
    learn_pool: Option<&Value>,
) -> bool {
    let mut refresh_needed = false;
    if let Some(st) = status {
        set_active_breaches(state, st);
    }
    if let Some(cid) = state.confirm_remove {
        theme::card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!(
                        "Remove CAM-{:02}? This deletes its stream configuration.",
                        cid + 1
                    ))
                    .color(theme::AMBER),
                );
                if ui.button("Confirm Remove").clicked() {
                    match api.delete_json(&format!("/api/streams/{cid}")) {
                        Ok(_) => {
                            ok_toast(state, format!("Removed CAM-{:02}", cid + 1));
                            state.confirm_remove = None;
                            refresh_needed = true;
                        }
                        Err(e) => err_toast(state, e),
                    }
                }
                if ui.button("Cancel").clicked() {
                    state.confirm_remove = None;
                }
            });
        });
    }

    let mosaic = status.and_then(|s| s.get("mosaic"));
    let layout_mode = mosaic
        .and_then(|m| m["mode"].as_str())
        .unwrap_or("grid")
        .to_string();
    let mains: Vec<i64> = mosaic
        .and_then(|m| m["mains"].as_array())
        .map(|a| a.iter().filter_map(|v| v.as_i64()).collect())
        .unwrap_or_default();

    // Right sidebar: Alerts, Fences, Quick Learning.
    egui::SidePanel::right("monitor_sidebar")
        .resizable(true)
        .default_width(325.0)
        .min_width(280.0)
        .frame(
            egui::Frame::new()
                .fill(theme::SURFACE)
                .stroke(Stroke::new(1.0_f32, theme::BORDER))
                .inner_margin(egui::Margin::same(8)),
        )
        .show_inside(ui, |ui| {
            ui.horizontal(|ui| {
                for (idx, label) in ["Alerts", "Fences", "Learning"].iter().enumerate() {
                    if ui
                        .selectable_label(state.monitor_tab == idx, *label)
                        .clicked()
                    {
                        state.monitor_tab = idx;
                    }
                }
            });
            ui.separator();
            egui::ScrollArea::vertical()
                .id_salt("monitor_side_scroll")
                .show(ui, |ui| match state.monitor_tab {
                    0 => {
                        theme::section_header(ui, "Recent Alerts");
                        if let Some(rows) = events.and_then(|v| v["events"].as_array()) {
                            let unacked = rows
                                .iter()
                                .filter(|r| {
                                    r["acked_by"].as_str().map(|s| s.is_empty()).unwrap_or(true)
                                })
                                .count();
                            theme::small_mono(ui, format!("{unacked} unacknowledged"));
                            for r in rows.iter().take(14) {
                                let sev = r["severity"].as_str().unwrap_or("Normal");
                                let id = r["event_id"].as_str().unwrap_or("");
                                let acked = r["acked_by"]
                                    .as_str()
                                    .map(|s| !s.is_empty())
                                    .unwrap_or(false);
                                theme::card(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        theme::status_badge(ui, sev, theme::severity_color(sev));
                                        ui.label(
                                            RichText::new(
                                                r["category"].as_str().unwrap_or("event"),
                                            )
                                            .strong()
                                            .color(theme::TEXT),
                                        );
                                        ui.with_layout(
                                            Layout::right_to_left(Align::Center),
                                            |ui| {
                                                theme::small_mono(
                                                    ui,
                                                    format!("cam {}", r["cam_id"]),
                                                );
                                            },
                                        );
                                    });
                                    ui.horizontal(|ui| {
                                        if let Some(op) = r["acked_by"].as_str() {
                                            if !op.is_empty() {
                                                theme::small_mono(ui, format!("ACK {op}"));
                                            }
                                        }
                                        if !acked && ui.small_button("Ack").clicked() {
                                            match api.post_json(
                                                &format!("/api/events/{id}/ack"),
                                                &json!({
                                                    "operator": state.ack_operator,
                                                    "note": state.ack_note
                                                }),
                                            ) {
                                                Ok(_) => {
                                                    ok_toast(state, "Event acknowledged");
                                                    refresh_needed = true;
                                                }
                                                Err(e) => err_toast(state, e),
                                            }
                                        }
                                    });
                                });
                            }
                        } else {
                            theme::empty_state(ui, "No alerts yet");
                        }
                    }
                    1 => {
                        theme::section_header(ui, "Virtual Fences");
                        ui.horizontal_wrapped(|ui| {
                            let label = if state.draft.active {
                                "Drawing: ON"
                            } else {
                                "Draw on tile"
                            };
                            if ui.selectable_label(state.draft.active, label).clicked() {
                                state.draft.active = !state.draft.active;
                                if !state.draft.active {
                                    state.draft.points.clear();
                                }
                            }
                            ui.label("Cam");
                            ui.add(egui::DragValue::new(&mut state.draft.cam_id).range(0..=63));
                            egui::ComboBox::from_id_salt("fence_kind")
                                .selected_text(&state.draft.kind)
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut state.draft.kind,
                                        "polygon".into(),
                                        "polygon",
                                    );
                                    ui.selectable_value(
                                        &mut state.draft.kind,
                                        "line".into(),
                                        "line",
                                    );
                                });
                        });
                        ui.horizontal_wrapped(|ui| {
                            theme::field_label(ui, "label");
                            ui.add(
                                egui::TextEdit::singleline(&mut state.draft.label)
                                    .desired_width(110.0),
                            );
                            egui::ComboBox::from_id_salt("fence_sev")
                                .selected_text(&state.draft.severity)
                                .show_ui(ui, |ui| {
                                    for s in ["Info", "Low", "Medium", "High", "Critical"] {
                                        ui.selectable_value(&mut state.draft.severity, s.into(), s);
                                    }
                                });
                        });
                        ui.horizontal_wrapped(|ui| {
                            theme::field_label(ui, "direction");
                            egui::ComboBox::from_id_salt("fence_dir")
                                .selected_text(&state.draft.direction)
                                .show_ui(ui, |ui| {
                                    for d in ["a2b", "b2a", "both"] {
                                        ui.selectable_value(
                                            &mut state.draft.direction,
                                            d.into(),
                                            d,
                                        );
                                    }
                                });
                            theme::field_label(ui, "inbound");
                            egui::ComboBox::from_id_salt("fence_inbound")
                                .selected_text(if state.draft.inbound.is_empty() {
                                    "(unset)"
                                } else {
                                    &state.draft.inbound
                                })
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut state.draft.inbound,
                                        String::new(),
                                        "(unset)",
                                    );
                                    for d in ["a2b", "b2a"] {
                                        ui.selectable_value(&mut state.draft.inbound, d.into(), d);
                                    }
                                });
                        });
                        ui.horizontal_wrapped(|ui| {
                            theme::field_label(ui, "targets");
                            ui.add(
                                egui::TextEdit::singleline(&mut state.draft.targets)
                                    .hint_text("any | person,vehicle")
                                    .desired_width(140.0),
                            );
                        });
                        ui.horizontal_wrapped(|ui| {
                            theme::field_label(ui, "loiter s");
                            ui.add(
                                egui::DragValue::new(&mut state.draft.loiter_after_s)
                                    .range(0.0..=86400.0),
                            );
                            theme::field_label(ui, "follow s");
                            ui.add(
                                egui::DragValue::new(&mut state.draft.follow_window_s)
                                    .range(0.0..=600.0),
                            );
                        });
                        ui.horizontal_wrapped(|ui| {
                            theme::field_label(ui, "armed from");
                            ui.add(
                                egui::TextEdit::singleline(&mut state.draft.armed_from)
                                    .hint_text("HH:MM")
                                    .desired_width(56.0),
                            );
                            theme::field_label(ui, "to");
                            ui.add(
                                egui::TextEdit::singleline(&mut state.draft.armed_to)
                                    .hint_text("HH:MM")
                                    .desired_width(56.0),
                            );
                        });
                        if let Some(eid) = &state.editing_fence_id {
                            theme::status_badge(
                                ui,
                                &format!("EDITING {eid}"),
                                theme::AMBER,
                            );
                        }
                        ui.horizontal_wrapped(|ui| {
                            theme::small_mono(
                                ui,
                                format!("{} points", state.draft.points.len()),
                            );
                            if ui
                                .add_enabled(
                                    !state.draft.points.is_empty(),
                                    egui::Button::new("Undo Last Point").small(),
                                )
                                .clicked()
                            {
                                state.draft.points.pop();
                            }
                            if ui.small_button("Clear points").clicked() {
                                state.draft.points.clear();
                            }
                            if ui.small_button("Cancel Draft").clicked() {
                                state.draft.points.clear();
                                state.draft.active = false;
                                state.editing_fence_id = None;
                            }
                            let min_pts = if state.draft.kind == "line" { 2 } else { 3 };
                            if ui
                                .add_enabled(
                                    state.draft.points.len() >= min_pts,
                                    egui::Button::new("Save Fence"),
                                )
                                .clicked()
                            {
                                refresh_needed |= save_fences(api, fences, state);
                            }
                        });
                        ui.separator();
                        theme::field_label(ui, "configured fences");
                        if fences.is_empty() {
                            theme::empty_state(ui, "No fences configured");
                        }
                        for f in fences {
                            let selected = state.selected_fence_id.as_deref() == Some(f.id.as_str());
                            theme::card(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(format!("[CAM-{:02}] {}", f.cam_id + 1, f.label))
                                            .strong()
                                            .color(theme::TEXT),
                                    );
                                    theme::status_badge(
                                        ui,
                                        &f.severity,
                                        theme::severity_color(&f.severity),
                                    );
                                    if state.active_breaches.get(&f.id).copied().unwrap_or(false) {
                                        theme::status_badge(ui, "BREACH", theme::RED);
                                    }
                                    if !f.enabled {
                                        theme::status_badge(ui, "DISABLED", theme::MUTED);
                                    }
                                    ui.with_layout(
                                        Layout::right_to_left(Align::Center),
                                        |ui| {
                                            if ui.small_button("Delete").clicked() {
                                                match api
                                                    .delete_json(&format!("/api/fences/{}", f.id))
                                                {
                                                    Ok(_) => {
                                                        ok_toast(state, "Fence deleted");
                                                        if state.editing_fence_id.as_deref()
                                                            == Some(f.id.as_str())
                                                        {
                                                            state.editing_fence_id = None;
                                                        }
                                                        refresh_needed = true;
                                                    }
                                                    Err(e) => err_toast(state, e),
                                                }
                                            }
                                            if ui.small_button("Edit").clicked() {
                                                load_fence_into_draft(state, f);
                                                ok_toast(
                                                    state,
                                                    "Fence loaded into editor — Save Fence writes it back",
                                                );
                                            }
                                            if ui
                                                .selectable_label(selected, "Inspect")
                                                .clicked()
                                            {
                                                state.selected_fence_id = if selected {
                                                    None
                                                } else {
                                                    Some(f.id.clone())
                                                };
                                            }
                                        },
                                    );
                                });
                                ui.horizontal_wrapped(|ui| {
                                    let mut enabled = f.enabled;
                                    if ui.checkbox(&mut enabled, "enabled").changed() {
                                        let payload = fence_toggle_payload(
                                            &fence_values(fences),
                                            &f.id,
                                            enabled,
                                        );
                                        refresh_needed |= post_fences(
                                            api,
                                            state,
                                            &payload,
                                            if enabled {
                                                "Fence enabled"
                                            } else {
                                                "Fence disabled"
                                            },
                                        );
                                    }
                                    theme::small_mono(
                                        ui,
                                        format!(
                                            "{} | {} | {} targets | {} pts",
                                            f.kind,
                                            f.direction,
                                            f.targets.join("+"),
                                            f.points.len()
                                        ),
                                    );
                                });
                                if selected {
                                    let pretty = serde_json::to_value(f)
                                        .ok()
                                        .and_then(|v| serde_json::to_string_pretty(&v).ok())
                                        .unwrap_or_default();
                                    egui::ScrollArea::vertical()
                                        .id_salt(format!("fence_inspect_{}", f.id))
                                        .max_height(170.0)
                                        .show(ui, |ui| {
                                            ui.label(
                                                RichText::new(pretty)
                                                    .monospace()
                                                    .size(10.5)
                                                    .color(theme::MUTED),
                                            );
                                        });
                                }
                            });
                        }
                    }
                    _ => {
                        theme::section_header(ui, "Quick Learning");
                        refresh_needed |= calibration_controls(ui, api, state);
                        ui.separator();
                        refresh_needed |= retrain_controls(ui, api, state, true);
                        ui.separator();
                        show_train_status(ui, status);
                        if let Some(pool) = learn_pool {
                            ui.separator();
                            let n = pool["items"].as_array().map(|a| a.len()).unwrap_or(0);
                            let pending = pool["counts"]["pending"].as_u64().unwrap_or(0);
                            theme::small_mono(
                                ui,
                                format!("Review pool: {n} items ({pending} pending)"),
                            );
                            if let Some(st) = status {
                                let kept = st
                                    .pointer("/learning/harvester/kept")
                                    .and_then(|v| v.as_u64())
                                    .unwrap_or(0);
                                let pend = st
                                    .pointer("/learning/harvester/pending")
                                    .and_then(|v| v.as_u64())
                                    .unwrap_or(0);
                                theme::small_mono(
                                    ui,
                                    format!("Harvester kept={kept} pending={pend}"),
                                );
                            }
                            theme::small_mono(ui, "Open Settings for box review.");
                        }
                    }
                });
        });

    // Stage header.
    ui.horizontal_wrapped(|ui| {
        theme::section_header(ui, "Live Mosaic");
        if ui.selectable_label(layout_mode == "grid", "Grid").clicked() {
            refresh_needed |= apply_layout(api, state, "grid", &mains);
        }
        if ui
            .selectable_label(layout_mode == "focus", "Focus")
            .clicked()
        {
            refresh_needed |= apply_layout(api, state, "focus", &mains);
        }
        theme::small_mono(ui, format!("pinned {}/4", mains.len()));
        ui.separator();
        ui.checkbox(&mut settings.show_fences, "Fences");
        ui.checkbox(&mut settings.show_trails, "Trails");
        ui.checkbox(&mut settings.show_skeletons, "Skeletons");
        if ui
            .selectable_label(state.draft.active, "Draw Fence")
            .clicked()
        {
            state.draft.active = !state.draft.active;
            if !state.draft.active {
                state.draft.points.clear();
            }
            if state.draft.active {
                state.monitor_tab = 1;
            }
        }
    });
    // Inline model switcher chips above the mosaic.
    if status.is_some() {
        refresh_cached_models(api, state);
    }
    let chips: Vec<ModelChip> = match &state.cached_models {
        Some(m) => model_chips(m),
        None => {
            let active = status
                .and_then(|s| s.get("active_model"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            ["nano", "medium", "thermal"]
                .iter()
                .map(|n| ModelChip {
                    name: n.to_string(),
                    label: n.to_string(),
                    active: active.to_lowercase().contains(n),
                    delta: None,
                    is_ref: false,
                    body: json!({ "profile": n }),
                })
                .collect()
        }
    };
    if !chips.is_empty() {
        ui.horizontal_wrapped(|ui| {
            theme::field_label(ui, "model");
            for chip in &chips {
                let mut text = chip.label.clone();
                if let Some(d) = chip.delta {
                    text.push_str(&format!(" ({d:+.3} mAP)"));
                }
                if chip.active {
                    theme::status_badge(ui, &format!("● {text}"), theme::GREEN);
                } else if ui.selectable_label(false, text).clicked() {
                    match api.post_json("/api/switch-model", &chip.body) {
                        Ok(_) => {
                            ok_toast(state, format!("Switching model to {}", chip.name));
                            state.cached_models_at = None;
                            refresh_needed = true;
                        }
                        Err(e) => err_toast(state, e),
                    }
                }
            }
        });
    }
    if state.draft.active {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new(format!(
                    "Fence drawing active for CAM-{:02} — click target tile to add vertices ({} pts).",
                    state.draft.cam_id + 1,
                    state.draft.points.len()
                ))
                .color(theme::AMBER)
                .size(11.5),
            );
            if ui
                .add_enabled(
                    !state.draft.points.is_empty(),
                    egui::Button::new("Undo Last Point").small(),
                )
                .clicked()
            {
                state.draft.points.pop();
            }
            if ui.small_button("Cancel Draft").clicked() {
                state.draft.points.clear();
                state.draft.active = false;
                state.editing_fence_id = None;
            }
        });
    }
    ui.separator();
    if feeds.is_empty() {
        theme::empty_state(
            ui,
            "Waiting for live frames on /ws/live — configure streams in Cameras or start the server.",
        );
        return refresh_needed;
    }
    let mut cam_ids: Vec<i64> = feeds.keys().copied().collect();
    cam_ids.sort();
    let avail = ui.available_size();
    egui::ScrollArea::vertical()
        .id_salt("mosaic_stage_scroll")
        .show(ui, |ui| {
            if layout_mode == "focus" && !mains.is_empty() {
                let main_ids: Vec<i64> = mains
                    .iter()
                    .copied()
                    .filter(|c| feeds.contains_key(c))
                    .collect();
                let rest_ids: Vec<i64> = cam_ids
                    .iter()
                    .copied()
                    .filter(|c| !main_ids.contains(c))
                    .collect();
                let strip_w = if rest_ids.is_empty() { 0.0 } else { 190.0 };
                let main_w = (ui.available_width() - strip_w - 12.0).max(260.0);
                let mcols = if main_ids.len() <= 1 { 1 } else { 2 };
                ui.horizontal_top(|ui| {
                    ui.vertical(|ui| {
                        ui.set_max_width(main_w);
                        egui::Grid::new("focus_mains_grid")
                            .spacing([6.0, 6.0])
                            .show(ui, |ui| {
                                for (i, cid) in main_ids.iter().enumerate() {
                                    let tw = (main_w - if mcols == 2 { 6.0 } else { 0.0 })
                                        / mcols as f32;
                                    let th = (tw * 9.0 / 16.0).max(150.0);
                                    let feed = feeds.get(cid);
                                    let cell_w = ui.available_width().min(tw);
                                    refresh_needed |= draw_camera_tile(
                                        ui,
                                        ctx,
                                        *cid,
                                        feed,
                                        fences,
                                        settings,
                                        state,
                                        api,
                                        textures,
                                        Vec2::new(cell_w, cell_w * 9.0 / 16.0),
                                        &layout_mode,
                                        &mains,
                                    );
                                    let _ = th;
                                    if (i + 1) % mcols == 0 {
                                        ui.end_row();
                                    }
                                }
                            });
                    });
                    if !rest_ids.is_empty() {
                        ui.vertical(|ui| {
                            ui.set_width(strip_w.min(ui.available_width()).max(130.0));
                            for cid in &rest_ids {
                                let feed = feeds.get(cid);
                                let sw = ui.available_width().min(strip_w.max(130.0));
                                refresh_needed |= draw_camera_tile(
                                    ui,
                                    ctx,
                                    *cid,
                                    feed,
                                    fences,
                                    settings,
                                    state,
                                    api,
                                    textures,
                                    Vec2::new(sw, sw * 9.0 / 16.0),
                                    &layout_mode,
                                    &mains,
                                );
                            }
                        });
                    }
                });
            } else {
                let cols = if cam_ids.len() <= 1 {
                    1
                } else if cam_ids.len() <= 4 {
                    2
                } else if cam_ids.len() <= 9 {
                    3
                } else {
                    4
                };
                let tile_w =
                    ((avail.x - 16.0 - (cols as f32 - 1.0) * 6.0) / cols as f32).max(180.0);
                let tile_h = (tile_w * 9.0 / 16.0).max(120.0);
                egui::Grid::new("live_mosaic_grid")
                    .spacing([6.0, 6.0])
                    .show(ui, |ui| {
                        for (idx, cam_id) in cam_ids.iter().enumerate() {
                            let feed = feeds.get(cam_id);
                            refresh_needed |= draw_camera_tile(
                                ui,
                                ctx,
                                *cam_id,
                                feed,
                                fences,
                                settings,
                                state,
                                api,
                                textures,
                                Vec2::new(tile_w, tile_h),
                                &layout_mode,
                                &mains,
                            );
                            if (idx + 1) % cols == 0 {
                                ui.end_row();
                            }
                        }
                    });
            }
        });
    refresh_needed
}

pub fn show_overview(ui: &mut egui::Ui, status: &Value, health: Option<&Value>) {
    egui::ScrollArea::vertical()
        .id_salt("overview_scroll")
        .show(ui, |ui| {
            theme::section_header(ui, "Pipeline Health");
            let inf = status["inference_ms"].as_f64().unwrap_or(0.0);
            let fps = status["fps"].as_f64().unwrap_or(0.0);
            let frames = status["frames_processed"].as_u64().unwrap_or(0);
            let uptime = status["uptime_s"].as_f64().unwrap_or(0.0);
            ui.horizontal_wrapped(|ui| {
                let cards: Vec<(&str, String)> = vec![
                    (
                        "Engine",
                        status["engine"].as_str().unwrap_or("ibvap-rs").into(),
                    ),
                    (
                        "Provider",
                        status["provider"].as_str().unwrap_or("none").into(),
                    ),
                    (
                        "Active Model",
                        status["active_model"].as_str().unwrap_or("?").into(),
                    ),
                    ("Inference EMA", format!("{inf:.2} ms")),
                    ("FPS", format!("{fps:.1}")),
                    ("Frames In", frames.to_string()),
                    ("Uptime", format!("{uptime:.0} s")),
                    (
                        "Unsynced Events",
                        health
                            .and_then(|h| h["unsynced_events"].as_i64())
                            .unwrap_or(0)
                            .to_string(),
                    ),
                ];
                for (k, v) in cards {
                    theme::card(ui, |ui| {
                        ui.set_min_width(132.0);
                        theme::field_label(ui, k);
                        ui.label(RichText::new(v).monospace().size(14.0).color(theme::TEXT));
                    });
                }
            });

            ui.add_space(6.0);
            let p = &status["pipeline"];
            theme::section_header(ui, "Detector Pipeline");
            theme::card(ui, |ui| {
                let items: Vec<(&str, String)> = vec![
                    ("detector passes", p["detector_passes"].to_string()),
                    ("mean batch", p["mean_batch"].to_string()),
                    ("last batch", p["last_batch"].to_string()),
                    ("frames inferred", p["frames_inferred"].to_string()),
                    ("frames gated", p["frames_gated"].to_string()),
                    ("rate skipped", p["frames_rate_skipped"].to_string()),
                    ("gpu saving", format!("{} %", p["gpu_saving_pct"])),
                    ("last infer ms", p["last_infer_ms"].to_string()),
                    ("muxer tps", p["muxer_tps"].to_string()),
                ];
                ui.horizontal_wrapped(|ui| {
                    for (k, v) in items {
                        ui.vertical(|ui| {
                            theme::field_label(ui, k);
                            theme::mono(ui, v);
                        });
                        ui.add_space(10.0);
                    }
                });
            });

            ui.add_space(6.0);
            theme::section_header(ui, "Subsystems");
            ui.horizontal_wrapped(|ui| {
                for (key, label) in [
                    ("anpr", "ANPR"),
                    ("vehicle_type", "Vehicle Type"),
                    ("weapon", "Weapon"),
                    ("face", "Face"),
                    ("behaviour", "Behaviour"),
                    ("uplink", "Uplink"),
                    ("snapshots", "Snapshots"),
                ] {
                    let enabled = status[key]["enabled"].as_bool().unwrap_or(false);
                    let loaded = status[key]["loaded"].as_bool().unwrap_or(false);
                    theme::card(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(label).strong().color(theme::TEXT));
                            if loaded {
                                theme::status_badge(ui, "LOADED", theme::CYAN);
                            }
                            theme::status_badge(
                                ui,
                                if enabled { "ON" } else { "OFF" },
                                if enabled { theme::GREEN } else { theme::MUTED },
                            );
                        });
                    });
                }
            });

            ui.add_space(6.0);
            theme::section_header(ui, "Geofence & Learning");
            theme::card(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    for (k, v) in [
                        ("active fences", status["geofence"]["active"].to_string()),
                        ("crossings", status["geofence"]["crossings"].to_string()),
                        ("dwelling", status["geofence"]["dwelling"].to_string()),
                        (
                            "harvested",
                            status["learning"]["harvester"]["harvested"].to_string(),
                        ),
                        ("kept", status["learning"]["harvester"]["kept"].to_string()),
                        (
                            "pending",
                            status["learning"]["harvester"]["pending"].to_string(),
                        ),
                        ("anpr confirmed", status["anpr"]["confirmed"].to_string()),
                    ] {
                        ui.vertical(|ui| {
                            theme::field_label(ui, k);
                            theme::mono(ui, v);
                        });
                        ui.add_space(12.0);
                    }
                });
            });

            ui.add_space(6.0);
            theme::section_header(ui, "Devices");
            theme::card(ui, |ui| {
                if let Some(devs) = status["devices"].as_array() {
                    egui::Grid::new("overview_dev_grid")
                        .striped(true)
                        .spacing([14.0, 4.0])
                        .show(ui, |ui| {
                            for h in [
                                "CAM", "NAME", "KIND", "STATE", "FPS", "RX", "INFER", "GATED",
                                "SKIP %",
                            ] {
                                theme::field_label(ui, h);
                            }
                            ui.end_row();
                            for d in devs {
                                theme::mono(ui, format!("{:02}", d["cam_id"]));
                                ui.label(d["label"].as_str().unwrap_or("?"));
                                theme::small_mono(ui, d["kind"].as_str().unwrap_or("?"));
                                let live = d["connected"].as_bool().unwrap_or(false);
                                theme::status_badge(
                                    ui,
                                    d["state"].as_str().unwrap_or("offline"),
                                    if live { theme::GREEN } else { theme::MUTED },
                                );
                                theme::mono(
                                    ui,
                                    format!("{:.1}", d["delivered_fps"].as_f64().unwrap_or(0.0)),
                                );
                                theme::mono(ui, d["frames_received"].to_string());
                                theme::mono(ui, d["infer_count"].to_string());
                                theme::mono(ui, d["gated_count"].to_string());
                                theme::mono(
                                    ui,
                                    format!("{:.1}", d["gate_skip_pct"].as_f64().unwrap_or(0.0)),
                                );
                                ui.end_row();
                            }
                        });
                } else {
                    theme::empty_state(ui, "No devices reported");
                }
            });
        });
}

fn stream_delete_or_toast(api: &ApiClient, state: &mut UiState, cid: i64) -> bool {
    match api.delete_json(&format!("/api/streams/{cid}")) {
        Ok(_) => {
            ok_toast(state, format!("Stream {cid} deleted"));
            true
        }
        Err(e) => {
            err_toast(state, e);
            false
        }
    }
}

/// ConnectMobileDialog: phone-as-camera pairing (cert readiness, intake
/// warnings, LAN vs public URL tabs, QR, phone socket status).
fn show_connect_mobile_dialog(
    ctx: &egui::Context,
    mobile_info: Option<&Value>,
    state: &mut UiState,
) {
    let Some(qcid) = state.mobile_dialog_cam else {
        return;
    };
    let info = mobile_info.cloned().unwrap_or_else(|| json!({}));
    let lan_ip = jstr(&info, &["lan_ip", "ip", "host"]).unwrap_or("127.0.0.1");
    let https_port = ji64(&info, &["https_port"]).unwrap_or(8443);
    let lan_url = jstr(&info, &["lan_url", "phone_url", "url"])
        .map(str::to_string)
        .unwrap_or_else(|| format!("https://{lan_ip}:{https_port}/cam/{qcid}"));
    let public_base = jstr(&info, &["public_url", "tunnel_url"])
        .map(str::to_string)
        .filter(|u| !u.is_empty())
        .unwrap_or_else(|| state.tunnel_public_url.clone());
    let public_url = if public_base.is_empty() {
        String::new()
    } else if public_base.contains("/cam/") {
        public_base.clone()
    } else {
        format!("{}/cam/{qcid}", public_base.trim_end_matches('/'))
    };
    let have_cert = jbool(
        &info,
        &["have_cert", "has_cert", "cert_present", "tls_cert"],
    );
    let intake = info.get("lan_phone_intake").cloned();
    let socket_txt = jstr(
        &info,
        &["phone_socket_status", "socket_status", "phone_status"],
    )
    .map(str::to_string);
    let socket_connected =
        jbool(&info, &["phone_connected", "socket_connected"]).unwrap_or_else(|| {
            ["connected_cams", "phones", "connected_phones"]
                .iter()
                .find_map(|k| info.get(k).and_then(|v| v.as_array()))
                .map(|a| {
                    a.iter().any(|x| {
                        x.as_i64() == Some(qcid) || ji64(x, &["cam_id", "id"]) == Some(qcid)
                    })
                })
                .unwrap_or(false)
        });

    let mut open = true;
    egui::Window::new(format!("Connect Mobile — Slot {qcid}"))
        .id(egui::Id::new("connect_mobile_dialog"))
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .frame(
            egui::Frame::new()
                .fill(theme::SURFACE)
                .stroke(Stroke::new(1.0_f32, theme::BORDER_STRONG))
                .corner_radius(egui::CornerRadius::same(3))
                .inner_margin(egui::Margin::same(12)),
        )
        .show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                match have_cert {
                    Some(true) => theme::status_badge(ui, "TLS CERT READY", theme::GREEN),
                    Some(false) => theme::status_badge(ui, "NO TLS CERT", theme::RED),
                    None => theme::status_badge(ui, "CERT UNKNOWN", theme::AMBER),
                };
                theme::status_badge(
                    ui,
                    if socket_connected {
                        "PHONE SOCKET CONNECTED"
                    } else {
                        "PHONE SOCKET WAITING"
                    },
                    if socket_connected {
                        theme::GREEN
                    } else {
                        theme::AMBER
                    },
                );
                if let Some(t) = &socket_txt {
                    theme::small_mono(ui, t);
                }
            });
            if have_cert == Some(false) {
                ui.label(
                    RichText::new(
                        "No TLS certificate on the server — phone browsers will refuse camera access over plain HTTP. Generate/install a cert, then reopen this dialog.",
                    )
                    .color(theme::AMBER)
                    .size(11.5),
                );
            }
            match &intake {
                Some(Value::Bool(false)) => {
                    ui.label(
                        RichText::new(
                            "lan_phone_intake is disabled in server config — LAN phone streams will be rejected until it is enabled.",
                        )
                        .color(theme::AMBER)
                        .size(11.5),
                    );
                }
                Some(Value::String(msg)) if !msg.is_empty() => {
                    ui.label(RichText::new(msg).color(theme::AMBER).size(11.5));
                }
                Some(Value::Bool(true)) => {
                    theme::small_mono(ui, "lan_phone_intake enabled");
                }
                _ => {}
            }
            ui.horizontal(|ui| {
                if ui.selectable_label(state.mobile_tab == 0, "LAN URL").clicked() {
                    state.mobile_tab = 0;
                }
                if ui
                    .selectable_label(state.mobile_tab == 1, "Public URL")
                    .clicked()
                {
                    state.mobile_tab = 1;
                }
            });
            let url = if state.mobile_tab == 0 {
                lan_url.clone()
            } else {
                public_url.clone()
            };
            if url.is_empty() {
                theme::empty_state(
                    ui,
                    "No public tunnel URL yet — start Remote Access in Settings, then reopen.",
                );
            } else {
                theme::small_mono(ui, &url);
                ui.horizontal(|ui| {
                    if ui.button("Copy URL").clicked() {
                        ui.ctx().copy_text(url.clone());
                        ok_toast(state, "Phone URL copied");
                    }
                    theme::small_mono(ui, "scan with the phone, allow camera access");
                });
                render_qr(ui, &url, 200.0);
            }
            if ui.button("Close").clicked() {
                state.mobile_dialog_cam = None;
            }
        });
    if !open {
        state.mobile_dialog_cam = None;
    }
}

pub fn show_cameras(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    api: &ApiClient,
    streams: Option<&Value>,
    mobile_info: Option<&Value>,
    state: &mut UiState,
) -> bool {
    let mut refresh = false;
    // Live telemetry comes from status["devices"], which main.rs does not
    // pass here; use the throttled cache once streams are loading.
    if streams.is_some() {
        refresh_cached_status(api, state);
    }
    let devices: Vec<Value> = state
        .cached_status
        .as_ref()
        .and_then(|s| s.get("devices"))
        .and_then(|d| d.as_array())
        .cloned()
        .unwrap_or_default();
    egui::ScrollArea::vertical()
        .id_salt("cameras_scroll")
        .show(ui, |ui| {
            theme::section_header(ui, "Camera Streams");
            if let Some(cid) = state.confirm_remove {
                theme::card(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "Delete stream #{cid}? This deletes its configuration."
                            ))
                            .color(theme::AMBER),
                        );
                        if ui.button("Confirm Delete").clicked() {
                            refresh |= stream_delete_or_toast(api, state, cid);
                            state.confirm_remove = None;
                        }
                        if ui.button("Cancel").clicked() {
                            state.confirm_remove = None;
                        }
                    });
                });
            }
            theme::card(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    theme::field_label(ui, "preset");
                    egui::ComboBox::from_id_salt("camera_preset")
                        .selected_text(&state.new_stream_preset)
                        .show_ui(ui, |ui| {
                            for name in CAMERA_PRESETS {
                                if ui
                                    .selectable_value(
                                        &mut state.new_stream_preset,
                                        name.into(),
                                        name,
                                    )
                                    .clicked()
                                {
                                    let (url, kind) = preset_template(name);
                                    state.new_stream_url = url.to_string();
                                    state.new_stream_kind = kind.to_string();
                                    if name == "Mobile Phone Slot" {
                                        state.mobile_dialog_cam =
                                            Some(state.new_stream_cam_id.max(0));
                                    }
                                }
                            }
                        });
                    theme::field_label(ui, "name");
                    ui.add(
                        egui::TextEdit::singleline(&mut state.new_stream_name)
                            .hint_text("Camera name")
                            .desired_width(120.0),
                    );
                    theme::field_label(ui, "url");
                    ui.add(
                        egui::TextEdit::singleline(&mut state.new_stream_url)
                            .hint_text("rtsp://... | ws | screen | region:x,y,w,h | 0")
                            .desired_width(300.0),
                    );
                });
                ui.horizontal_wrapped(|ui| {
                    theme::field_label(ui, "cam_id");
                    ui.add(
                        egui::DragValue::new(&mut state.new_stream_cam_id).range(-1..=63),
                    );
                    theme::small_mono(ui, "(-1 = auto)");
                    theme::field_label(ui, "transport");
                    egui::ComboBox::from_id_salt("stream_transport")
                        .selected_text(&state.new_stream_transport)
                        .show_ui(ui, |ui| {
                            for t in ["tcp", "udp"] {
                                ui.selectable_value(
                                    &mut state.new_stream_transport,
                                    t.into(),
                                    t,
                                );
                            }
                        });
                    theme::field_label(ui, "zone sensitivity");
                    ui.add(
                        egui::DragValue::new(&mut state.new_stream_zone_sensitivity)
                            .speed(0.05)
                            .range(0.1..=1.0),
                    );
                    theme::field_label(ui, "decode fps");
                    ui.add(
                        egui::DragValue::new(&mut state.new_stream_decode_fps)
                            .range(1..=30),
                    );
                    ui.checkbox(&mut state.new_stream_enabled, "enabled");
                });
                if state.new_stream_preset == "Screen Capture"
                    || state.new_stream_url.starts_with("region:")
                    || state.new_stream_url == "screen"
                {
                    ui.horizontal_wrapped(|ui| {
                        theme::field_label(ui, "region x,y,w,h");
                        ui.add(egui::DragValue::new(&mut state.region_x).range(0..=7680));
                        ui.add(egui::DragValue::new(&mut state.region_y).range(0..=4320));
                        ui.add(egui::DragValue::new(&mut state.region_w).range(1..=7680));
                        ui.add(egui::DragValue::new(&mut state.region_h).range(1..=4320));
                        if ui.small_button("Use region").clicked() {
                            state.new_stream_url = region_url(
                                state.region_x,
                                state.region_y,
                                state.region_w,
                                state.region_h,
                            );
                            state.new_stream_kind = "screen".into();
                        }
                        theme::small_mono(
                            ui,
                            region_url(
                                state.region_x,
                                state.region_y,
                                state.region_w,
                                state.region_h,
                            ),
                        );
                    });
                }
                if state.new_stream_preset == "YouTube URL"
                    || state.new_stream_url.contains("youtube.")
                    || state.new_stream_url.contains("youtu.be")
                {
                    ui.label(
                        RichText::new(
                            "YouTube sources are resolved server-side (yt-dlp) and can stall or rate-limit; expect higher latency than RTSP and no PTZ.",
                        )
                        .color(theme::AMBER)
                        .size(11.5),
                    );
                }
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Probe").clicked() {
                        if state.new_stream_url.trim().is_empty() {
                            err_toast(state, "URL is required");
                        } else {
                            match api.post_json(
                                "/api/streams/probe",
                                &json!({ "url": state.new_stream_url }),
                            ) {
                                Ok(v) => {
                                    state.probe_result = if v
                                        .get("ok")
                                        .and_then(|x| x.as_bool())
                                        .unwrap_or(false)
                                    {
                                        format!(
                                            "OK codec={} {}x{} fps={:.1} latency={:.0}ms",
                                            jstr(&v, &["codec"]).unwrap_or("-"),
                                            ji64(&v, &["width"]).unwrap_or(0),
                                            ji64(&v, &["height"]).unwrap_or(0),
                                            jf64(&v, &["fps"]).unwrap_or(0.0),
                                            jf64(&v, &["latency_ms"]).unwrap_or(0.0)
                                        )
                                    } else {
                                        format!(
                                            "FAILED: {}",
                                            jstr(&v, &["error", "note", "message"])
                                                .unwrap_or("probe failed")
                                        )
                                    };
                                    state.probe_value = Some(v);
                                }
                                Err(e) => {
                                    state.probe_result = e;
                                    state.probe_value = None;
                                }
                            }
                        }
                    }
                    if ui.button("Add Stream").clicked() {
                        if state.new_stream_url.trim().is_empty() {
                            err_toast(state, "URL is required");
                        } else {
                            let mut body = json!({
                                "name": state.new_stream_name,
                                "url": state.new_stream_url,
                                "type": state.new_stream_kind,
                                "kind": state.new_stream_kind,
                                "transport": state.new_stream_transport,
                                "zone_sensitivity": state.new_stream_zone_sensitivity,
                                "decode_fps": state.new_stream_decode_fps,
                                "enabled": state.new_stream_enabled,
                            });
                            if state.new_stream_cam_id >= 0 {
                                if let Some(obj) = body.as_object_mut() {
                                    obj.insert("cam_id".into(), json!(state.new_stream_cam_id));
                                }
                            }
                            match api.post_json("/api/streams", &body) {
                                Ok(_) => {
                                    state.new_stream_name.clear();
                                    ok_toast(state, "Stream added");
                                    refresh = true;
                                }
                                Err(e) => err_toast(state, e),
                            }
                        }
                    }
                    if ui.button("ONVIF Discover").clicked() {
                        match api.post_json("/api/streams/discover", &json!({})) {
                            Ok(v) => {
                                state.discovered = v
                                    .get("devices")
                                    .and_then(|d| d.as_array())
                                    .cloned()
                                    .unwrap_or_default();
                                ok_toast(
                                    state,
                                    format!("ONVIF found {} devices", state.discovered.len()),
                                );
                            }
                            Err(e) => err_toast(state, e),
                        }
                    }
                    if ui.button("Connect Phone").clicked() {
                        state.mobile_dialog_cam = Some(state.new_stream_cam_id.max(0));
                    }
                });
                if let Some(v) = &state.probe_value {
                    ui.horizontal_wrapped(|ui| {
                        let ok = v.get("ok").and_then(|x| x.as_bool()).unwrap_or(false);
                        theme::status_badge(
                            ui,
                            if ok { "PROBE OK" } else { "PROBE FAILED" },
                            if ok { theme::GREEN } else { theme::RED },
                        );
                        if let (Some(w), Some(h)) = (ji64(v, &["width"]), ji64(v, &["height"])) {
                            theme::status_badge(ui, &format!("{w}x{h}"), theme::CYAN);
                        }
                        if let Some(fps) = jf64(v, &["fps"]) {
                            theme::status_badge(ui, &format!("{fps:.1} FPS"), theme::CYAN);
                        }
                        if let Some(ms) = jf64(v, &["latency_ms", "latency"]) {
                            theme::status_badge(ui, &format!("{ms:.0} ms"), theme::CYAN);
                        }
                        if let Some(codec) = jstr(v, &["codec"]) {
                            theme::small_mono(ui, codec);
                        }
                        if let Some(note) = jstr(v, &["note", "message", "error"]) {
                            theme::small_mono(ui, note);
                        }
                    });
                } else if !state.probe_result.is_empty() {
                    theme::small_mono(ui, &state.probe_result);
                }
                for d in &state.discovered {
                    let rtsp = d.get("suggested_rtsp").and_then(|x| x.as_str()).unwrap_or("");
                    if !rtsp.is_empty() && ui.button(format!("Use {rtsp}")).clicked() {
                        state.new_stream_url = rtsp.to_string();
                        state.new_stream_kind = "rtsp".into();
                    }
                }
            });

            ui.add_space(6.0);
            if let Some(arr) = streams
                .and_then(|v| v.get("streams"))
                .and_then(|v| v.as_array())
            {
                if arr.is_empty() {
                    theme::empty_state(ui, "No camera streams configured");
                }
                for s in arr {
                    let cid = ji64(s, &["id", "cam_id"]).unwrap_or(0);
                    let name = jstr(s, &["name", "label"]).unwrap_or("");
                    let stype = jstr(s, &["type", "kind"]).unwrap_or("");
                    let dev = devices
                        .iter()
                        .find(|d| ji64(d, &["cam_id", "id"]) == Some(cid));
                    theme::card(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            theme::status_badge(ui, &format!("#{cid}"), theme::CYAN);
                            ui.label(RichText::new(name).strong().color(theme::TEXT));
                            theme::small_mono(ui, format!("[{stype}]"));
                            theme::small_mono(ui, jstr(s, &["url"]).unwrap_or(""));
                            if stype == "phone" && ui.small_button("Connect / QR").clicked() {
                                state.mobile_dialog_cam = Some(cid);
                                state.qr_cam_id = Some(cid);
                            }
                            if ui.small_button("Edit").clicked() {
                                state.stream_edit_id = Some(cid);
                                state.edit_stream_name = name.to_string();
                                state.edit_stream_url =
                                    jstr(s, &["raw_url", "url"]).unwrap_or("").to_string();
                            }
                            if ui.small_button("Reconnect").clicked() {
                                match api.post_json(&format!("/api/reconnect/{cid}"), &json!({})) {
                                    Ok(_) => {
                                        ok_toast(state, format!("Reconnect requested for {name}"));
                                        refresh = true;
                                    }
                                    Err(e) => err_toast(state, e),
                                }
                            }
                            if ui.small_button("Delete").clicked() {
                                state.confirm_remove = Some(cid);
                            }
                        });
                        // Live telemetry + configured knobs.
                        ui.horizontal_wrapped(|ui| {
                            match dev {
                                Some(d) => {
                                    let connected =
                                        jbool(d, &["connected"]).unwrap_or(false);
                                    theme::status_badge(
                                        ui,
                                        if connected { "CONNECTED" } else { "OFFLINE" },
                                        if connected {
                                            theme::GREEN
                                        } else {
                                            theme::RED
                                        },
                                    );
                                    if let Some(st) = jstr(d, &["state"]) {
                                        theme::small_mono(ui, st);
                                    }
                                    theme::small_mono(
                                        ui,
                                        format!(
                                            "{:.1} fps",
                                            jf64(d, &["delivered_fps", "fps"]).unwrap_or(0.0)
                                        ),
                                    );
                                    if let Some(ms) =
                                        jf64(d, &["latency_ms", "infer_ms", "last_infer_ms"])
                                    {
                                        theme::small_mono(ui, format!("{ms:.0} ms"));
                                    }
                                    let infer = jf64(d, &["infer_count"]).unwrap_or(0.0);
                                    let gated = jf64(d, &["gated_count"]).unwrap_or(0.0);
                                    if infer + gated > 0.0 {
                                        theme::small_mono(
                                            ui,
                                            format!(
                                                "infer {:.0}% / gated {:.0}%",
                                                100.0 * infer / (infer + gated),
                                                100.0 * gated / (infer + gated)
                                            ),
                                        );
                                    } else if let Some(pct) = jf64(d, &["gate_skip_pct"]) {
                                        theme::small_mono(ui, format!("gated {pct:.1}%"));
                                    }
                                }
                                None => {
                                    theme::status_badge(ui, "NO TELEMETRY", theme::MUTED);
                                }
                            }
                            if let Some(t) = jstr(s, &["transport"]) {
                                theme::small_mono(ui, format!("transport={t}"));
                            }
                            if let Some(f) = ji64(s, &["decode_fps"]) {
                                theme::small_mono(ui, format!("decode_fps={f}"));
                            }
                            if let Some(z) = jf64(s, &["zone_sensitivity"]) {
                                theme::small_mono(ui, format!("zone_sens={z:.2}"));
                            }
                            let mut enabled = jbool(s, &["enabled"]).unwrap_or(true);
                            if ui.checkbox(&mut enabled, "enabled").changed() {
                                match api.post_json(
                                    &format!("/api/streams/{cid}"),
                                    &json!({
                                        "name": name,
                                        "url": jstr(s, &["raw_url", "url"]).unwrap_or(""),
                                        "enabled": enabled
                                    }),
                                ) {
                                    Ok(_) => {
                                        ok_toast(
                                            state,
                                            format!(
                                                "Stream {cid} {}",
                                                if enabled { "enabled" } else { "disabled" }
                                            ),
                                        );
                                        refresh = true;
                                    }
                                    Err(e) => err_toast(state, e),
                                }
                            }
                        });
                        if state.stream_edit_id == Some(cid) {
                            ui.horizontal_wrapped(|ui| {
                                theme::field_label(ui, "name");
                                ui.add(
                                    egui::TextEdit::singleline(&mut state.edit_stream_name)
                                        .desired_width(140.0),
                                );
                                theme::field_label(ui, "url");
                                ui.add(
                                    egui::TextEdit::singleline(&mut state.edit_stream_url)
                                        .desired_width(280.0),
                                );
                                if ui.button("Save").clicked() {
                                    if state.edit_stream_url.trim().is_empty() {
                                        err_toast(state, "URL is required");
                                    } else {
                                        match api.post_json(
                                            &format!("/api/streams/{cid}"),
                                            &json!({
                                                "name": state.edit_stream_name,
                                                "url": state.edit_stream_url
                                            }),
                                        ) {
                                            Ok(_) => {
                                                ok_toast(state, "Stream updated");
                                                state.stream_edit_id = None;
                                                refresh = true;
                                            }
                                            Err(e) => err_toast(state, e),
                                        }
                                    }
                                }
                                if ui.button("Cancel").clicked() {
                                    state.stream_edit_id = None;
                                }
                            });
                        }
                    });
                }
            } else {
                theme::empty_state(ui, "Loading streams...");
            }
        });
    show_connect_mobile_dialog(ctx, mobile_info, state);
    refresh
}

fn find_registry_entry<'a>(models: &'a Value, keywords: &[&str]) -> Option<&'a Value> {
    let reg = models.get("registry")?;
    match reg {
        Value::Object(map) => map
            .iter()
            .find(|(k, _)| {
                let kl = k.to_lowercase();
                keywords.iter().any(|w| kl.contains(w))
            })
            .map(|(_, v)| v),
        Value::Array(arr) => arr.iter().find(|e| {
            let hay = format!(
                "{} {} {}",
                jstr(e, &["name"]).unwrap_or(""),
                jstr(e, &["kind", "type", "task"]).unwrap_or(""),
                jstr(e, &["profile"]).unwrap_or("")
            )
            .to_lowercase();
            keywords.iter().any(|w| hay.contains(w))
        }),
        _ => None,
    }
}

/// Per-class metric rows from any of the usual shapes:
/// {per_class|class_metrics|metrics: {cls: {precision, recall, mAP, f1}}}
/// or [{class|name, precision, ...}]. Empty when the backend reports none.
fn per_class_rows(v: &Value) -> Vec<(String, Value)> {
    for key in ["per_class", "class_metrics", "metrics", "classes"] {
        match v.get(key) {
            Some(Value::Object(map)) => {
                let rows: Vec<(String, Value)> =
                    map.iter().map(|(k, x)| (k.clone(), x.clone())).collect();
                if rows.iter().any(|(_, x)| x.is_object()) {
                    return rows;
                }
            }
            Some(Value::Array(arr)) => {
                let rows: Vec<(String, Value)> = arr
                    .iter()
                    .filter(|x| x.is_object())
                    .map(|x| {
                        (
                            jstr(x, &["class", "name", "label"])
                                .unwrap_or("?")
                                .to_string(),
                            x.clone(),
                        )
                    })
                    .collect();
                if !rows.is_empty() {
                    return rows;
                }
            }
            _ => {}
        }
    }
    Vec::new()
}

/// Weapon / ANPR / Posture sub-card: active model, registry entry and
/// per-class metrics when present, graceful "no data" otherwise.
fn model_subcard(
    ui: &mut egui::Ui,
    title: &str,
    active: Option<&Value>,
    registry: Option<&Value>,
    status_section: Option<&Value>,
) {
    theme::card(ui, |ui| {
        ui.set_min_width(300.0);
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(title).strong().color(theme::TEXT));
            let enabled = active
                .and_then(|a| jbool(a, &["enabled"]))
                .or_else(|| status_section.and_then(|a| jbool(a, &["enabled"])));
            let loaded = active
                .and_then(|a| jbool(a, &["loaded"]))
                .or_else(|| status_section.and_then(|a| jbool(a, &["loaded"])));
            match (enabled, loaded) {
                (Some(true), Some(true)) => theme::status_badge(ui, "ON", theme::GREEN),
                (_, Some(true)) => theme::status_badge(ui, "LOADED", theme::CYAN),
                (Some(true), _) => theme::status_badge(ui, "ENABLED", theme::AMBER),
                (Some(false), _) => theme::status_badge(ui, "OFF", theme::MUTED),
                _ => theme::status_badge(ui, "NO DATA", theme::MUTED),
            };
        });
        let active_name = active.and_then(|a| match a {
            Value::String(s) => Some(s.clone()),
            _ => jstr(a, &["name", "model", "weights", "profile", "active"]).map(str::to_string),
        });
        match &active_name {
            Some(n) => theme::small_mono(ui, format!("active: {n}")),
            None => theme::small_mono(ui, "active: no data"),
        };
        match registry {
            Some(r) => {
                let name = jstr(r, &["name", "profile", "weights", "version"])
                    .unwrap_or("(registry entry)");
                theme::small_mono(ui, format!("registry: {name}"));
                if let Some(d) = jf64(r, &["delta"])
                    .or_else(|| Some(jf64(r, &["ft_mAP"])? - jf64(r, &["base_mAP"])?))
                {
                    theme::status_badge(
                        ui,
                        &format!("{d:+.3} mAP"),
                        if d >= 0.0 { theme::GREEN } else { theme::RED },
                    );
                }
            }
            None => {
                theme::small_mono(ui, "registry: no data");
            }
        }
        let mut rows: Vec<(String, Value)> = Vec::new();
        for src in [active, registry, status_section].into_iter().flatten() {
            rows = per_class_rows(src);
            if !rows.is_empty() {
                break;
            }
        }
        if rows.is_empty() {
            theme::small_mono(ui, "per-class metrics: no data");
        } else {
            egui::Grid::new(format!("subcard_metrics_{title}"))
                .striped(true)
                .spacing([10.0, 3.0])
                .show(ui, |ui| {
                    for h in ["CLASS", "P", "R", "mAP", "F1"] {
                        theme::field_label(ui, h);
                    }
                    ui.end_row();
                    for (cls, m) in &rows {
                        theme::mono(ui, cls.clone());
                        for keys in [
                            &["precision", "p"][..],
                            &["recall", "r"][..],
                            &["mAP", "map", "map50", "mAP50"][..],
                            &["f1", "f1_score"][..],
                        ] {
                            theme::mono(
                                ui,
                                jf64(m, keys)
                                    .map(|x| format!("{x:.3}"))
                                    .unwrap_or_else(|| "-".into()),
                            );
                        }
                        ui.end_row();
                    }
                });
        }
    });
}

pub fn show_models(
    ui: &mut egui::Ui,
    api: &ApiClient,
    models: Option<&Value>,
    state: &mut UiState,
) -> bool {
    let mut refresh = false;
    if models.is_some() {
        refresh_cached_status(api, state);
    }
    let status = state.cached_status.clone();
    egui::ScrollArea::vertical()
        .id_salt("models_scroll")
        .show(ui, |ui| {
            theme::section_header(ui, "Model Profiles & Registry");
            let Some(m) = models else {
                theme::empty_state(ui, "Loading models...");
                return;
            };
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format!("Active: {}", m["active"].as_str().unwrap_or("?")))
                        .strong()
                        .color(theme::TEXT),
                );
                if m["switching"].as_bool().unwrap_or(false) {
                    ui.add(egui::Spinner::new().size(14.0));
                    theme::status_badge(ui, "SWITCHING", theme::AMBER);
                    if let Some(t) = m["switch_target"].as_str() {
                        theme::small_mono(ui, format!("→ {t}"));
                    }
                }
                if let Some(e) = m["switch_error"].as_str().filter(|s| !s.is_empty()) {
                    theme::status_badge(ui, "SWITCH FAILED", theme::RED);
                    ui.label(RichText::new(e).color(theme::RED).size(11.5));
                }
                for (key, label) in [
                    ("anpr_active", "ANPR"),
                    ("weapon_active", "Weapon"),
                    ("face_active", "Face"),
                    ("vehicle_type_active", "Vehicle"),
                ] {
                    let enabled = m[key]["enabled"].as_bool().unwrap_or(false);
                    let loaded = m[key]["loaded"].as_bool().unwrap_or(false);
                    if enabled || loaded {
                        theme::status_badge(
                            ui,
                            &format!(
                                "{} {}",
                                label,
                                if enabled && loaded {
                                    "ON"
                                } else if loaded {
                                    "LOADED"
                                } else {
                                    "OFF"
                                }
                            ),
                            if enabled && loaded {
                                theme::GREEN
                            } else {
                                theme::MUTED
                            },
                        );
                    }
                }
            });
            ui.add_space(4.0);
            if let Some(profs) = m["profiles"].as_object() {
                for (name, p) in profs {
                    theme::card(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(p["label"].as_str().unwrap_or(name.as_str()))
                                    .strong()
                                    .color(theme::TEXT),
                            );
                            theme::small_mono(ui, name);
                            if p["ref"].as_bool().unwrap_or(false) {
                                theme::status_badge(ui, "REGISTRY", theme::CYAN);
                            }
                            let delta = p["delta"]
                                .as_f64()
                                .or_else(|| Some(p["ft_mAP"].as_f64()? - p["base_mAP"].as_f64()?));
                            if let Some(d) = delta {
                                let col = if d >= 0.0 { theme::GREEN } else { theme::RED };
                                theme::status_badge(ui, &format!("{:+.3} mAP", d), col);
                            }
                            if let Some(w) = p["weights"].as_str() {
                                theme::small_mono(ui, w);
                            }
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.button("Activate").clicked() {
                                    let configured = p["configured"].as_bool().unwrap_or(false);
                                    let body = if configured && p["weights"].is_string() {
                                        json!({ "profile": name })
                                    } else {
                                        json!({ "weights_ref": name })
                                    };
                                    match api.post_json("/api/switch-model", &body) {
                                        Ok(_) => {
                                            ok_toast(state, format!("Switching model to {name}"));
                                            refresh = true;
                                        }
                                        Err(e) => err_toast(state, e),
                                    }
                                }
                            });
                        });
                    });
                }
            }

            ui.add_space(6.0);
            theme::section_header(ui, "Specialist Models");
            ui.horizontal_wrapped(|ui| {
                model_subcard(
                    ui,
                    "Weapon",
                    m.get("weapon_active"),
                    find_registry_entry(m, &["weapon"]),
                    status.as_ref().and_then(|s| s.get("weapon")),
                );
                model_subcard(
                    ui,
                    "ANPR",
                    m.get("anpr_active"),
                    find_registry_entry(m, &["anpr", "plate"]),
                    status.as_ref().and_then(|s| s.get("anpr")),
                );
                model_subcard(
                    ui,
                    "Posture",
                    m.get("posture_active").or_else(|| m.get("pose_active")),
                    find_registry_entry(m, &["posture", "pose"]),
                    status.as_ref().and_then(|s| {
                        s.get("posture")
                            .or_else(|| s.get("pose"))
                            .or_else(|| s.get("behaviour"))
                    }),
                );
            });

            ui.add_space(6.0);
            theme::section_header(ui, "Offline Retraining");
            theme::card(ui, |ui| {
                refresh |= retrain_controls(ui, api, state, false);
                ui.add_space(4.0);
                show_train_status(ui, status.as_ref());
            });

            ui.add_space(6.0);
            theme::section_header(ui, "Weights Files");
            if let Some(files) = m["files"].as_array() {
                if files.is_empty() {
                    theme::empty_state(ui, "No weight files found in models directory");
                }
                for f in files {
                    let fname = f["filename"].as_str().unwrap_or("?");
                    let size_mb = f["size_mb"].as_f64().unwrap_or(0.0);
                    theme::card(ui, |ui| {
                        ui.horizontal(|ui| {
                            theme::mono(ui, fname);
                            theme::small_mono(ui, format!("{:.1} MB", size_mb));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.button("Activate").clicked() {
                                    match api.post_json(
                                        "/api/switch-model",
                                        &json!({ "weights": fname }),
                                    ) {
                                        Ok(_) => {
                                            ok_toast(
                                                state,
                                                format!("Switching weights to {fname}"),
                                            );
                                            refresh = true;
                                        }
                                        Err(e) => err_toast(state, e),
                                    }
                                }
                            });
                        });
                    });
                }
            }
        });
    refresh
}

fn matches_filters(cam_filter: &str, reason_filter: &str, row: &Value) -> bool {
    let cf = cam_filter.trim();
    if !cf.is_empty() {
        match cf.parse::<i64>() {
            Ok(id) if row["cam_id"].as_i64() == Some(id) => {}
            _ => return false,
        }
    }
    let rf = reason_filter.trim().to_lowercase();
    if !rf.is_empty() {
        let reason = row["reason"].as_str().unwrap_or("").to_lowercase();
        if !reason.contains(&rf) {
            return false;
        }
    }
    true
}

fn reveal_local_file(path: Option<&str>, state: &mut UiState) {
    if let Some(p) = path.filter(|s| !s.trim().is_empty()) {
        let pb = std::path::PathBuf::from(p);
        if pb.is_file() {
            let _ = std::process::Command::new("explorer")
                .arg(format!("/select,{}", pb.display()))
                .spawn();
            return;
        }
        if pb.is_dir() {
            let _ = std::process::Command::new("explorer").arg(pb).spawn();
            return;
        }
        err_toast(state, format!("local path not found: {p}"));
        return;
    }
    err_toast(
        state,
        "folder reveal unavailable: server did not return a local path",
    );
}

pub fn show_clips_snaps(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    api: &ApiClient,
    snapshots: Option<&Value>,
    clips: Option<&Value>,
    evidence: Option<&Value>,
    state: &mut UiState,
) -> bool {
    theme::section_header(ui, "Clips & Snapshots");
    ui.horizontal_wrapped(|ui| {
        if let Some(ev) = evidence {
            let ok = ev["ok"].as_bool().unwrap_or(false);
            theme::status_badge(
                ui,
                &format!(
                    "SHA-256 CHAIN {} ({} records)",
                    if ok { "VERIFIED" } else { "TAMPERED" },
                    ev["records"].as_i64().unwrap_or(0)
                ),
                if ok { theme::GREEN } else { theme::RED },
            );
        } else {
            theme::status_badge(ui, "CHAIN UNKNOWN", theme::MUTED);
        }
    });
    ui.add_space(4.0);
    ui.columns(2, |cols| {
        theme::section_header(&mut cols[0], "Incident Clips");
        cols[0].horizontal_wrapped(|ui| {
            theme::field_label(ui, "cam");
            ui.add(
                egui::TextEdit::singleline(&mut state.clip_cam_filter)
                    .hint_text("all")
                    .desired_width(42.0),
            );
            theme::field_label(ui, "reason");
            ui.add(
                egui::TextEdit::singleline(&mut state.clip_reason)
                    .hint_text("filter")
                    .desired_width(100.0),
            );
            if ui.small_button("Clear").clicked() {
                state.clip_cam_filter.clear();
                state.clip_reason.clear();
            }
        });
        if let Some(arr) = clips.and_then(|v| v["clips"].as_array()) {
            let filtered: Vec<&Value> = arr
                .iter()
                .filter(|c| matches_filters(&state.clip_cam_filter, &state.clip_reason, c))
                .collect();
            theme::small_mono(
                &mut cols[0],
                format!("{} / {} clips", filtered.len(), arr.len()),
            );
            let clip_items: Vec<PreviewItem> = filtered
                .iter()
                .map(|c| {
                    let cam = ji64(c, &["cam_id"]).unwrap_or(0);
                    let file = jstr(c, &["file"]).unwrap_or("");
                    PreviewItem {
                        url: jstr(c, &["thumb", "poster", "snap", "snapshot"])
                            .map(|f| media_path("/snap", cam, f))
                            .unwrap_or_default(),
                        label: file.to_string(),
                        raw_url: jstr(c, &["raw_file"]).map(|f| media_path("/clips", cam, f)),
                        event_id: jstr(c, &["event_id", "id"]).map(str::to_string),
                        acked: jstr(c, &["acked_by"]).is_some(),
                        clip: Some((*c).clone()),
                        play_url: format!("{}/clips/{cam}/{file}", api.base),
                    }
                })
                .collect();
            egui::ScrollArea::vertical()
                .id_salt("clips_scroll")
                .max_height(620.0)
                .show(&mut cols[0], |ui| {
                    for (idx, c) in filtered.iter().enumerate() {
                        let c = *c;
                        let file = c["file"].as_str().unwrap_or("");
                        let reason = c["reason"].as_str().unwrap_or("");
                        let sev = c["severity"].as_str().unwrap_or("");
                        let dur = c["duration_s"].as_f64().unwrap_or(0.0);
                        let cam = c["cam_id"].as_i64().unwrap_or(0);
                        theme::card(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                theme::status_badge(ui, sev, theme::severity_color(sev));
                                ui.label(RichText::new(reason).strong().color(theme::TEXT));
                                theme::small_mono(ui, format!("CAM-{:02} {dur:.1}s", cam + 1));
                            });
                            ui.horizontal_wrapped(|ui| {
                                let url = format!("{}/clips/{cam}/{file}", api.base);
                                if ui.small_button("Preview").clicked() {
                                    open_preview_list(ctx, api, state, clip_items.clone(), idx);
                                }
                                if ui.small_button("Quick Open").clicked() {
                                    let _ = std::process::Command::new("cmd")
                                        .args(["/c", "start", "", &url])
                                        .spawn();
                                }
                                if ui.small_button("Folder").clicked() {
                                    let local =
                                        c["path"].as_str().or_else(|| c["abs_path"].as_str());
                                    reveal_local_file(local, state);
                                }
                            });
                            theme::small_mono(ui, file);
                            if let Some(sha) = c["sha256"].as_str() {
                                theme::small_mono(
                                    ui,
                                    format!("sha256 {}…", &sha[..sha.len().min(16)]),
                                );
                            }
                        });
                    }
                });
        } else {
            cols[0].label("Loading clips...");
        }

        theme::section_header(&mut cols[1], "Snapshots");
        cols[1].horizontal_wrapped(|ui| {
            theme::field_label(ui, "cam");
            ui.add(
                egui::TextEdit::singleline(&mut state.snap_cam_filter)
                    .hint_text("all")
                    .desired_width(42.0),
            );
            theme::field_label(ui, "reason");
            ui.add(
                egui::TextEdit::singleline(&mut state.snap_reason)
                    .hint_text("filter")
                    .desired_width(100.0),
            );
            if ui.small_button("Clear").clicked() {
                state.snap_cam_filter.clear();
                state.snap_reason.clear();
            }
        });
        if let Some(arr) = snapshots.and_then(|v| v["snapshots"].as_array()) {
            let filtered: Vec<&Value> = arr
                .iter()
                .filter(|s| matches_filters(&state.snap_cam_filter, &state.snap_reason, s))
                .collect();
            theme::small_mono(
                &mut cols[1],
                format!("{} / {} snapshots", filtered.len(), arr.len()),
            );
            let snap_items: Vec<PreviewItem> = filtered
                .iter()
                .map(|s| {
                    let cam = ji64(s, &["cam_id"]).unwrap_or(0);
                    let file = jstr(s, &["file"]).unwrap_or("");
                    PreviewItem {
                        url: format!("/snap/{cam}/{file}"),
                        label: file.to_string(),
                        raw_url: jstr(s, &["raw_file"]).map(|f| media_path("/snap", cam, f)),
                        event_id: jstr(s, &["event_id", "id"]).map(str::to_string),
                        acked: jstr(s, &["acked_by"]).is_some(),
                        clip: None,
                        play_url: format!("{}/snap/{cam}/{file}", api.base),
                    }
                })
                .collect();
            egui::ScrollArea::vertical()
                .id_salt("snaps_scroll")
                .max_height(620.0)
                .show(&mut cols[1], |ui| {
                    for (idx, s) in filtered.iter().enumerate() {
                        let s = *s;
                        let file = s["file"].as_str().unwrap_or("");
                        let reason = s["reason"].as_str().unwrap_or("");
                        let cam = s["cam_id"].as_i64().unwrap_or(0);
                        let sev = s["severity"].as_str().unwrap_or("Normal");
                        theme::card(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                theme::status_badge(ui, sev, theme::severity_color(sev));
                                ui.label(RichText::new(reason).strong().color(theme::TEXT));
                                theme::small_mono(ui, format!("CAM-{:02}", cam + 1));
                            });
                            ui.horizontal_wrapped(|ui| {
                                if ui.small_button("Preview").clicked() && !file.is_empty() {
                                    open_preview_list(ctx, api, state, snap_items.clone(), idx);
                                }
                                if ui.small_button("Quick Open").clicked() && !file.is_empty() {
                                    let url = format!("{}/snap/{cam}/{file}", api.base);
                                    let _ = std::process::Command::new("cmd")
                                        .args(["/c", "start", "", &url])
                                        .spawn();
                                }
                                if ui.small_button("Folder").clicked() {
                                    let local =
                                        s["path"].as_str().or_else(|| s["abs_path"].as_str());
                                    reveal_local_file(local, state);
                                }
                            });
                            theme::small_mono(ui, file);
                        });
                    }
                });
        } else {
            cols[1].label("Loading snapshots...");
        }
    });
    false
}

fn watchlist_editor(
    ui: &mut egui::Ui,
    api: &ApiClient,
    watchlists: Option<&Value>,
    state: &mut UiState,
    kinds: &[&str],
) -> bool {
    let mut refresh = false;
    theme::card(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            egui::ComboBox::from_id_salt(format!("wl_kind_{}", kinds.join("_")))
                .selected_text(&state.new_wl_kind)
                .show_ui(ui, |ui| {
                    for k in kinds {
                        ui.selectable_value(&mut state.new_wl_kind, (*k).into(), *k);
                    }
                });
            ui.add(
                egui::TextEdit::singleline(&mut state.new_wl_value)
                    .hint_text("Plate / ID")
                    .desired_width(110.0),
            );
            ui.add(
                egui::TextEdit::singleline(&mut state.new_wl_label)
                    .hint_text("Label")
                    .desired_width(110.0),
            );
            egui::ComboBox::from_id_salt(format!("wl_sev_{}", kinds.join("_")))
                .selected_text(&state.new_wl_severity)
                .show_ui(ui, |ui| {
                    for s in ["Info", "Low", "Medium", "High", "Critical"] {
                        ui.selectable_value(&mut state.new_wl_severity, s.into(), s);
                    }
                });
            if ui.button("Add").clicked() {
                if state.new_wl_value.trim().is_empty() {
                    err_toast(state, "watchlist value is required");
                } else {
                    match api.post_json(
                        "/api/watchlists",
                        &json!({
                            "kind": state.new_wl_kind,
                            "value": state.new_wl_value.trim(),
                            "label": state.new_wl_label,
                            "severity": state.new_wl_severity,
                        }),
                    ) {
                        Ok(_) => {
                            state.new_wl_value.clear();
                            state.new_wl_label.clear();
                            ok_toast(state, "Watchlist entry added");
                            refresh = true;
                        }
                        Err(e) => err_toast(state, e),
                    }
                }
            }
        });
        let entries: Vec<&Value> = watchlists
            .and_then(|v| v["entries"].as_array())
            .map(|a| {
                a.iter()
                    .filter(|e| {
                        let k = e["kind"].as_str().unwrap_or("");
                        if kinds.iter().any(|x| x.starts_with("plate")) {
                            k.starts_with("plate")
                        } else {
                            k.starts_with("face")
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();
        if entries.is_empty() {
            theme::small_mono(ui, "No watchlist entries for this category");
        }
        for e in entries {
            let id = e["id"].as_str().unwrap_or("");
            ui.horizontal_wrapped(|ui| {
                let k = e["kind"].as_str().unwrap_or("");
                theme::status_badge(
                    ui,
                    k,
                    if k.contains("bolo") {
                        theme::RED
                    } else {
                        theme::GREEN
                    },
                );
                theme::mono(ui, e["value"].as_str().unwrap_or(""));
                ui.label(e["label"].as_str().unwrap_or(""));
                theme::status_badge(
                    ui,
                    e["severity"].as_str().unwrap_or("Critical"),
                    theme::severity_color(e["severity"].as_str().unwrap_or("Critical")),
                );
                if ui.small_button("Remove").clicked() {
                    match api.delete_json(&format!("/api/watchlists/{id}")) {
                        Ok(_) => {
                            ok_toast(state, "Watchlist entry removed");
                            refresh = true;
                        }
                        Err(err) => err_toast(state, err),
                    }
                }
            });
        }
    });
    refresh
}

pub fn show_anpr(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    api: &ApiClient,
    anpr: Option<&Value>,
    watchlists: Option<&Value>,
    state: &mut UiState,
) -> bool {
    let mut refresh = false;
    egui::ScrollArea::vertical()
        .id_salt("anpr_scroll")
        .show(ui, |ui| {
            theme::section_header(ui, "Plate Watchlists & BOLO");
            refresh |= watchlist_editor(
                ui,
                api,
                watchlists,
                state,
                &["plate_bolo", "plate_whitelist"],
            );
            ui.add_space(6.0);
            theme::section_header(ui, "Recent ANPR Reads");
            if let Some(arr) = anpr.and_then(|v| v["results"].as_array()) {
                if arr.is_empty() {
                    theme::empty_state(ui, "No plate reads yet");
                }
                for r in arr.iter().take(60) {
                    let cam = r["cam_id"].as_i64().unwrap_or(0);
                    let plate = r["plate"].as_str().unwrap_or("-");
                    let file = r["file"]
                        .as_str()
                        .or_else(|| r["snap"].as_str())
                        .unwrap_or("");
                    let conf = r["plate_conf"].as_f64().unwrap_or(0.0) * 100.0;
                    let vt = r["vehicle_type"].as_str().unwrap_or("-");
                    theme::card(ui, |ui| {
                        ui.horizontal(|ui| {
                            if !file.is_empty() {
                                let url = format!("/anpr_snap/{cam}/{file}");
                                let resp = thumb(ui, ctx, api, state, &url, Vec2::new(96.0, 54.0));
                                if resp.clicked() {
                                    open_preview(ctx, api, state, &url, file);
                                }
                            }
                            ui.vertical(|ui| {
                                ui.horizontal(|ui| {
                                    theme::status_badge(ui, plate, theme::PLATE);
                                    theme::small_mono(ui, format!("{conf:.0}%"));
                                    theme::small_mono(ui, format!("CAM-{:02}", cam + 1));
                                });
                                theme::small_mono(
                                    ui,
                                    format!(
                                        "vehicle={} color={} confidence={:.2}",
                                        vt,
                                        r["vehicle_color"].as_str().unwrap_or("-"),
                                        r["confidence"].as_f64().unwrap_or(0.0)
                                    ),
                                );
                                if let Some(ts) = r["ts"].as_f64() {
                                    theme::small_mono(ui, format!("ts {ts:.0}"));
                                }
                            });
                        });
                    });
                }
            } else {
                theme::empty_state(ui, "Loading ANPR results...");
            }
        });
    refresh
}

pub fn show_faces(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    api: &ApiClient,
    faces: Option<&Value>,
    gallery: Option<&Value>,
    watchlists: Option<&Value>,
    state: &mut UiState,
) -> bool {
    let mut refresh = false;
    egui::ScrollArea::vertical()
        .id_salt("faces_scroll")
        .show(ui, |ui| {
            theme::section_header(ui, "Face Watchlists & VIP");
            refresh |= watchlist_editor(
                ui,
                api,
                watchlists,
                state,
                &["face_bolo", "face_vip"],
            );
            ui.add_space(6.0);
            theme::section_header(ui, "Enroll Identity");
            theme::card(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    theme::field_label(ui, "id");
                    ui.add(
                        egui::TextEdit::singleline(&mut state.enroll_id)
                            .hint_text("e.g. vip_001")
                            .desired_width(110.0),
                    );
                    theme::field_label(ui, "name");
                    ui.add(
                        egui::TextEdit::singleline(&mut state.enroll_name)
                            .hint_text("Display name")
                            .desired_width(140.0),
                    );
                    theme::field_label(ui, "image path");
                    ui.add(
                        egui::TextEdit::singleline(&mut state.enroll_image_path)
                            .hint_text(r"C:\photos\person.jpg")
                            .desired_width(240.0),
                    );
                    if ui.button("Enroll").clicked() {
                        let id = state.enroll_id.trim().to_string();
                        let name = state.enroll_name.trim().to_string();
                        let path = state.enroll_image_path.trim().to_string();
                        if id.is_empty() || name.is_empty() || path.is_empty() {
                            err_toast(state, "enroll needs id, name and image path");
                        } else {
                            match std::fs::read(&path) {
                                Ok(bytes) => {
                                    let body = json!({
                                        "id": id,
                                        "name": name,
                                        "image_base64": base64_encode(&bytes),
                                    });
                                    match api.post_json("/api/face/enroll", &body) {
                                        Ok(_) => {
                                            ok_toast(state, format!("Enrolled {name} ({id})"));
                                            state.enroll_id.clear();
                                            state.enroll_name.clear();
                                            state.enroll_image_path.clear();
                                            refresh = true;
                                        }
                                        Err(e) => err_toast(state, e),
                                    }
                                }
                                Err(e) => {
                                    err_toast(state, format!("cannot read image {path}: {e}"))
                                }
                            }
                        }
                    }
                });
                theme::small_mono(ui, "image is read locally and sent base64-encoded");
            });
            ui.add_space(6.0);
            theme::section_header(ui, "Gallery Identities");
            if let Some(del_id) = state.confirm_delete_face.clone() {
                theme::card(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "Delete gallery identity {del_id}? Its enrolled photos/embeddings are removed."
                            ))
                            .color(theme::AMBER),
                        );
                        if ui.button("Confirm Delete").clicked() {
                            match api.delete_json(&format!(
                                "/api/face/gallery/{}",
                                url_escape_segment(&del_id)
                            )) {
                                Ok(_) => {
                                    ok_toast(state, format!("Deleted gallery identity {del_id}"));
                                    state.confirm_delete_face = None;
                                    refresh = true;
                                }
                                Err(e) => err_toast(state, e),
                            }
                        }
                        if ui.button("Cancel").clicked() {
                            state.confirm_delete_face = None;
                        }
                    });
                });
            }
            if let Some(arr) = gallery
                .and_then(|v| v.get("identities"))
                .and_then(|v| v.as_array())
            {
                if arr.is_empty() {
                    theme::empty_state(ui, "No gallery identities enrolled");
                }
                ui.horizontal_wrapped(|ui| {
                    for id in arr {
                        let ident = jstr(id, &["id"]).unwrap_or("");
                        let name = jstr(id, &["name"]).unwrap_or(ident);
                        let url = jstr(id, &["thumb"])
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("/face_gallery_thumb/{ident}.jpg"));
                        theme::card(ui, |ui| {
                            let resp = thumb(ui, ctx, api, state, &url, Vec2::new(88.0, 88.0));
                            if resp.clicked() {
                                open_preview(ctx, api, state, &url, name);
                            }
                            ui.label(RichText::new(name).strong().color(theme::TEXT));
                            theme::small_mono(
                                ui,
                                format!("{} photos", ji64(id, &["n_photos"]).unwrap_or(0)),
                            );
                            if !ident.is_empty() && ui.small_button("Delete").clicked() {
                                state.confirm_delete_face = Some(ident.to_string());
                            }
                        });
                    }
                });
            } else {
                theme::empty_state(ui, "Loading face gallery...");
            }
            ui.add_space(6.0);
            theme::section_header(ui, "Recent Face Captures");
            if let Some(arr) = faces
                .and_then(|v| v.get("results"))
                .and_then(|v| v.as_array())
            {
                if arr.is_empty() {
                    theme::empty_state(ui, "No face captures yet");
                }
                for r in arr.iter().take(60) {
                    let cam = ji64(r, &["cam_id"]).unwrap_or(0);
                    let file = jstr(r, &["file", "snap"]).unwrap_or("");
                    let face_file = jstr(r, &["face_file", "face_crop", "crop_file"]);
                    let person_file = jstr(r, &["person_file", "person_crop", "body_file"]);
                    let matched = jstr(r, &["matched_name", "name"]).unwrap_or("unknown");
                    let sim = jf64(r, &["similarity", "sim", "score"]).unwrap_or(0.0);
                    let votes = ji64(r, &["votes", "vote_count"]);
                    let votes_of = ji64(r, &["votes_of", "of", "total_votes", "n_votes"]);
                    theme::card(ui, |ui| {
                        ui.horizontal(|ui| {
                            // Paired face + person crops when the backend
                            // provides them, else the single capture.
                            if face_file.is_some() || person_file.is_some() {
                                if let Some(ff) = face_file {
                                    let url = media_path("/face_snap", cam, ff);
                                    ui.vertical(|ui| {
                                        theme::field_label(ui, "face");
                                        let resp = thumb(
                                            ui,
                                            ctx,
                                            api,
                                            state,
                                            &url,
                                            Vec2::new(72.0, 72.0),
                                        );
                                        if resp.clicked() {
                                            open_preview(ctx, api, state, &url, ff);
                                        }
                                    });
                                }
                                if let Some(pf) = person_file {
                                    let url = media_path("/snap", cam, pf);
                                    ui.vertical(|ui| {
                                        theme::field_label(ui, "person");
                                        let resp = thumb(
                                            ui,
                                            ctx,
                                            api,
                                            state,
                                            &url,
                                            Vec2::new(72.0, 96.0),
                                        );
                                        if resp.clicked() {
                                            open_preview(ctx, api, state, &url, pf);
                                        }
                                    });
                                }
                            } else if !file.is_empty() {
                                let url = format!("/face_snap/{cam}/{file}");
                                let resp =
                                    thumb(ui, ctx, api, state, &url, Vec2::new(72.0, 72.0));
                                if resp.clicked() {
                                    open_preview(ctx, api, state, &url, file);
                                }
                            }
                            ui.vertical(|ui| {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(
                                        RichText::new(matched).strong().color(theme::TEXT),
                                    );
                                    theme::status_badge(
                                        ui,
                                        &format!("sim {sim:.2}"),
                                        if sim >= 0.5 {
                                            theme::GREEN
                                        } else {
                                            theme::MUTED
                                        },
                                    );
                                    if let (Some(v), Some(of)) = (votes, votes_of) {
                                        theme::status_badge(
                                            ui,
                                            &format!("votes {v}/{of}"),
                                            theme::CYAN,
                                        );
                                    } else if let Some(v) = votes {
                                        theme::status_badge(
                                            ui,
                                            &format!("votes {v}"),
                                            theme::CYAN,
                                        );
                                    }
                                    if jbool(r, &["watchlist_hit"]).unwrap_or(false) {
                                        theme::status_badge(ui, "BOLO HIT", theme::RED);
                                    }
                                });
                                ui.add(
                                    egui::ProgressBar::new(sim.clamp(0.0, 1.0) as f32)
                                        .desired_width(180.0)
                                        .text(format!("similarity {:.0}%", sim * 100.0)),
                                );
                                theme::small_mono(ui, format!("CAM-{:02}", cam + 1));
                            });
                        });
                    });
                }
            } else {
                theme::empty_state(ui, "Loading face results...");
            }
        });
    refresh
}

pub fn show_events_evidence(
    ui: &mut egui::Ui,
    api: &ApiClient,
    events: Option<&Value>,
    evidence: Option<&Value>,
    state: &mut UiState,
) -> bool {
    let mut refresh = false;
    if !state.evidence_recent_loaded {
        state.evidence_recent_loaded = true;
        match api.get_json("/api/evidence/recent") {
            Ok(v) => {
                state.evidence_recent = Some(v);
                state.evidence_recent_err.clear();
            }
            Err(e) => state.evidence_recent_err = e,
        }
    }
    let rows: Vec<Value> = events
        .and_then(|v| v.get("events"))
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let filtered: Vec<Value> = rows
        .iter()
        .filter(|r| {
            state.filter_severity == "all"
                || jstr(r, &["severity"]).unwrap_or("Normal") == state.filter_severity
        })
        .cloned()
        .collect();
    let unacked_ids: Vec<String> = filtered
        .iter()
        .filter(|r| jstr(r, &["acked_by"]).is_none())
        .filter_map(|r| jstr(r, &["event_id", "id"]).map(str::to_string))
        .collect();

    theme::section_header(ui, "Events & Tamper-Evident Chain");
    ui.horizontal_wrapped(|ui| {
        if let Some(ev) = evidence {
            let ok = jbool(ev, &["ok", "verified"]).unwrap_or(false);
            theme::status_badge(
                ui,
                &format!(
                    "CHAIN {} ({} records)",
                    if ok { "VERIFIED" } else { "TAMPERED" },
                    ji64(ev, &["records", "count"]).unwrap_or(0)
                ),
                if ok { theme::GREEN } else { theme::RED },
            );
            if let Some(ms) = jf64(ev, &["elapsed_ms"]) {
                theme::small_mono(ui, format!("verify {ms:.1} ms"));
            }
        }
        if ui.button("Export CSV").clicked() {
            let url = format!("{}/api/events/export", api.base);
            let _ = std::process::Command::new("cmd")
                .args(["/c", "start", "", &url])
                .spawn();
        }
        theme::field_label(ui, "severity");
        egui::ComboBox::from_id_salt("ev_sev_filter")
            .selected_text(&state.filter_severity)
            .show_ui(ui, |ui| {
                for s in ["all", "Critical", "High", "Medium", "Normal"] {
                    ui.selectable_value(&mut state.filter_severity, s.into(), s);
                }
            });
        if ui
            .add_enabled(
                !unacked_ids.is_empty(),
                egui::Button::new(format!("Ack All Filtered ({})", unacked_ids.len())),
            )
            .clicked()
        {
            let mut done = 0usize;
            let mut failed = 0usize;
            for eid in &unacked_ids {
                match api.post_json(
                    &format!("/api/events/{eid}/ack"),
                    &json!({ "operator": state.ack_operator, "note": state.ack_note }),
                ) {
                    Ok(_) => done += 1,
                    Err(_) => failed += 1,
                }
            }
            if failed == 0 {
                ok_toast(state, format!("Acknowledged {done} events"));
            } else {
                err_toast(state, format!("Acked {done}, {failed} failed"));
            }
            refresh = true;
        }
        theme::small_mono(ui, format!("{} / {} events", filtered.len(), rows.len()));
    });

    if let Some(eid) = state.ack_event_id.clone() {
        theme::card(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format!("ACK Event {eid}"))
                        .strong()
                        .color(theme::TEXT),
                );
                theme::field_label(ui, "operator");
                ui.add(egui::TextEdit::singleline(&mut state.ack_operator).desired_width(100.0));
                theme::field_label(ui, "note");
                ui.add(egui::TextEdit::singleline(&mut state.ack_note).desired_width(180.0));
                if ui.button("Submit").clicked() {
                    match api.post_json(
                        &format!("/api/events/{eid}/ack"),
                        &json!({ "operator": state.ack_operator, "note": state.ack_note }),
                    ) {
                        Ok(_) => {
                            state.ack_event_id = None;
                            state.ack_note.clear();
                            ok_toast(state, "Event acknowledged");
                            refresh = true;
                        }
                        Err(e) => err_toast(state, e),
                    }
                }
                if ui.button("Cancel").clicked() {
                    state.ack_event_id = None;
                }
            });
        });
    }

    ui.add_space(4.0);
    if events.is_none() {
        theme::empty_state(ui, "Loading events...");
    } else if filtered.is_empty() {
        theme::empty_state(ui, "No events match the filter");
    } else {
        egui::ScrollArea::vertical()
            .id_salt("evidence_rows_scroll")
            .max_height(430.0)
            .show(ui, |ui| {
                for (i, r) in filtered.iter().enumerate() {
                    let sev = jstr(r, &["severity"]).unwrap_or("Normal");
                    let id = jstr(r, &["event_id", "id"]).unwrap_or("");
                    let key = if id.is_empty() {
                        format!("row{i}")
                    } else {
                        id.to_string()
                    };
                    let expanded = state.evidence_expanded.contains(&key);
                    theme::card(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            theme::small_mono(
                                ui,
                                format!("{:.0}", jf64(r, &["ts", "timestamp"]).unwrap_or(0.0)),
                            );
                            theme::status_badge(ui, sev, theme::severity_color(sev));
                            ui.label(
                                RichText::new(jstr(r, &["category", "event"]).unwrap_or("event"))
                                    .strong()
                                    .color(theme::TEXT),
                            );
                            theme::small_mono(
                                ui,
                                format!("cam {}", ji64(r, &["cam_id"]).unwrap_or(0)),
                            );
                            theme::small_mono(
                                ui,
                                format!("score {:.2}", jf64(r, &["score"]).unwrap_or(0.0)),
                            );
                            match jstr(r, &["acked_by"]) {
                                Some(op) => {
                                    theme::small_mono(ui, format!("ACK {op} ✓"));
                                }
                                None => {
                                    if !id.is_empty() && ui.small_button("Ack").clicked() {
                                        state.ack_event_id = Some(id.to_string());
                                    }
                                }
                            }
                            if ui.selectable_label(expanded, "JSON").clicked() {
                                if expanded {
                                    state.evidence_expanded.retain(|k| k != &key);
                                } else {
                                    state.evidence_expanded.push(key.clone());
                                }
                            }
                        });
                        if expanded {
                            let pretty = serde_json::to_string_pretty(r).unwrap_or_default();
                            egui::ScrollArea::vertical()
                                .id_salt(format!("evidence_json_{key}"))
                                .max_height(200.0)
                                .show(ui, |ui| {
                                    ui.label(
                                        RichText::new(pretty)
                                            .monospace()
                                            .size(10.5)
                                            .color(theme::MUTED),
                                    );
                                });
                        }
                    });
                }
            });
    }

    ui.add_space(6.0);
    theme::section_header(ui, "Recent Hash Chain");
    ui.horizontal_wrapped(|ui| {
        if ui.small_button("Refresh Chain").clicked() {
            match api.get_json("/api/evidence/recent") {
                Ok(v) => {
                    state.evidence_recent = Some(v);
                    state.evidence_recent_err.clear();
                }
                Err(e) => state.evidence_recent_err = e,
            }
        }
        if let Some(recent) = &state.evidence_recent {
            if let Some(ok) = jbool(recent, &["ok", "verified", "valid"]) {
                theme::status_badge(
                    ui,
                    if ok { "CHAIN VERIFIED" } else { "CHAIN BROKEN" },
                    if ok { theme::GREEN } else { theme::RED },
                );
            }
            if let Some(n) = ji64(recent, &["records", "count", "total"]) {
                theme::small_mono(ui, format!("{n} records"));
            }
        }
        if !state.evidence_recent_err.is_empty() {
            ui.label(
                RichText::new(format!(
                    "recent chain unavailable: {}",
                    state.evidence_recent_err
                ))
                .color(theme::AMBER)
                .size(11.5),
            );
        }
    });
    let chain_rows: Vec<Value> = state
        .evidence_recent
        .as_ref()
        .and_then(|v| match v {
            Value::Array(a) => Some(a.clone()),
            _ => ["records", "entries", "chain", "recent", "items"]
                .iter()
                .find_map(|k| v.get(k).and_then(|x| x.as_array()).cloned()),
        })
        .unwrap_or_default();
    if chain_rows.is_empty() {
        if state.evidence_recent.is_some() {
            theme::empty_state(ui, "No hash-chain records returned");
        }
    } else {
        theme::card(ui, |ui| {
            egui::ScrollArea::vertical()
                .id_salt("hash_chain_scroll")
                .max_height(260.0)
                .show(ui, |ui| {
                    egui::Grid::new("hash_chain_table")
                        .striped(true)
                        .spacing([12.0, 4.0])
                        .show(ui, |ui| {
                            for h in ["TIMESTAMP", "PREV_HASH", "HASH", "EVENT"] {
                                theme::field_label(ui, h);
                            }
                            ui.end_row();
                            for rec in &chain_rows {
                                let ts = jstr(rec, &["timestamp", "time", "ts"])
                                    .map(str::to_string)
                                    .or_else(|| {
                                        jf64(rec, &["ts", "timestamp"]).map(|t| format!("{t:.0}"))
                                    })
                                    .unwrap_or_else(|| "-".into());
                                theme::small_mono(ui, ts);
                                for key in ["prev_hash", "hash"] {
                                    let h = jstr(rec, &[key]).unwrap_or("-");
                                    theme::small_mono(ui, format!("{}…", &h[..h.len().min(12)]));
                                }
                                let event = jstr(rec, &["event", "category", "type", "kind"])
                                    .map(str::to_string)
                                    .or_else(|| {
                                        rec.get("event").map(|e| {
                                            jstr(e, &["category", "type", "event_id"])
                                                .map(str::to_string)
                                                .unwrap_or_else(|| {
                                                    e.to_string().chars().take(48).collect()
                                                })
                                        })
                                    })
                                    .unwrap_or_else(|| "-".into());
                                ui.label(event);
                                ui.end_row();
                            }
                        });
                });
        });
    }
    refresh
}

fn draw_review_canvas(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    api: &ApiClient,
    state: &mut UiState,
    item_id: &str,
) -> bool {
    let mut refresh = false;
    if state.review_tex_id != item_id {
        state.review_tex_id = item_id.to_string();
        let url = format!("/learn/thumb/{item_id}.jpg");
        state.review_tex = api
            .get_bytes(&url)
            .ok()
            .and_then(|b| decode_jpeg_to_egui(&b))
            .map(|img| {
                ctx.load_texture(
                    format!("review_thumb_{item_id}"),
                    img,
                    egui::TextureOptions::LINEAR,
                )
            });
    }
    // Load boxes for the selected item (only once when selection changes).
    let canvas_size = Vec2::new(520.0, 292.5);
    let (rect, resp) = ui.allocate_exact_size(canvas_size, Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, egui::CornerRadius::same(3), theme::BG);
    if let Some(tex) = &state.review_tex {
        painter.image(
            tex.id(),
            rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );
    } else {
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            "NO THUMBNAIL",
            egui::FontId::proportional(12.0),
            theme::MUTED,
        );
    }
    painter.rect_stroke(
        rect,
        egui::CornerRadius::same(3),
        Stroke::new(1.0_f32, theme::BORDER_STRONG),
        egui::StrokeKind::Inside,
    );
    let ptr_to_norm = |p: Pos2| -> [f64; 2] {
        [
            ((p.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0) as f64,
            ((p.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0) as f64,
        ]
    };
    let norm_to_pos = |nx: f64, ny: f64| -> Pos2 {
        Pos2::new(
            rect.left() + nx as f32 * rect.width(),
            rect.top() + ny as f32 * rect.height(),
        )
    };
    if resp.drag_started() {
        state.review_drag_start = resp.interact_pointer_pos();
    }
    let mut clicked_box: Option<usize> = None;
    if resp.clicked() {
        if let Some(pos) = resp.interact_pointer_pos() {
            let n = ptr_to_norm(pos);
            for (i, b) in state.review_boxes.iter().enumerate().rev() {
                let [x, y, w, h] = b.xywhn;
                if n[0] >= x && n[0] <= x + w && n[1] >= y && n[1] <= y + h {
                    clicked_box = Some(i);
                    break;
                }
            }
        }
    }
    if let Some(i) = clicked_box {
        state.review_sel = Some(i);
    }
    if resp.drag_stopped() {
        if let (Some(start), Some(end)) =
            (state.review_drag_start.take(), resp.interact_pointer_pos())
        {
            let a = ptr_to_norm(start);
            let b = ptr_to_norm(end);
            let nx0 = a[0].min(b[0]);
            let ny0 = a[1].min(b[1]);
            let nx1 = a[0].max(b[0]);
            let ny1 = a[1].max(b[1]);
            if (nx1 - nx0) > 0.01 && (ny1 - ny0) > 0.01 && state.review_add {
                let bx = ReviewBox::clamped(state.review_new_cls, nx0, ny0, nx1, ny1);
                if bx.valid() {
                    state.review_boxes.push(bx);
                    state.review_sel = Some(state.review_boxes.len() - 1);
                } else {
                    err_toast(state, "box outside image bounds");
                }
            } else if state.review_boxes.is_empty() {
                // A tiny drag behaves like a select-only click.
            }
        }
    }
    if let Some(start) = state.review_drag_start {
        if let Some(now) = resp.interact_pointer_pos() {
            let a = ptr_to_norm(start);
            let b = ptr_to_norm(now);
            let r = Rect::from_two_pos(norm_to_pos(a[0], a[1]), norm_to_pos(b[0], b[1]));
            painter.rect_stroke(
                r,
                egui::CornerRadius::same(1),
                Stroke::new(1.5_f32, theme::AMBER),
                egui::StrokeKind::Inside,
            );
        }
    }
    for (i, b) in state.review_boxes.iter().enumerate() {
        let [x, y, w, h] = b.xywhn;
        let r = Rect::from_two_pos(norm_to_pos(x, y), norm_to_pos(x + w, y + h));
        let col = if state.review_sel == Some(i) {
            theme::GREEN
        } else {
            theme::CYAN
        };
        painter.rect_stroke(
            r,
            egui::CornerRadius::same(1),
            Stroke::new(
                if state.review_sel == Some(i) {
                    2.4_f32
                } else {
                    1.5_f32
                },
                col,
            ),
            egui::StrokeKind::Inside,
        );
        painter.text(
            r.left_top(),
            Align2::LEFT_BOTTOM,
            format!("cls {}", b.cls),
            egui::FontId::monospace(10.5),
            col,
        );
    }
    refresh |= resp.changed();
    refresh
}

fn load_review_item(state: &mut UiState, it: &Value) {
    let id = it["id"].as_str().unwrap_or("").to_string();
    if state.review_id.as_deref() == Some(id.as_str()) {
        return;
    }
    state.review_id = Some(id);
    state.review_sel = None;
    state.review_drag_start = None;
    let raw_boxes = it
        .get("corrected_boxes")
        .and_then(|b| b.as_array())
        .or_else(|| it.get("boxes").and_then(|b| b.as_array()));
    state.review_boxes = raw_boxes
        .map(|arr| arr.iter().filter_map(ReviewBox::from_value).collect())
        .unwrap_or_default();
    state.review_tex = None;
    state.review_tex_id.clear();
}

/// TunnelConfig from the remote-access form state (single construction
/// site for the managers contract).
fn build_tunnel_config(state: &UiState) -> TunnelConfig {
    TunnelConfig {
        kind: if state.tunnel_kind == "named" {
            TunnelKind::Named
        } else {
            TunnelKind::Quick
        },
        hostname: state.tunnel_hostname.trim().to_string(),
        token: state.tunnel_token.trim().to_string(),
        target: if state.tunnel_target == "full" {
            ExposeTarget::FullConsole
        } else {
            ExposeTarget::PhoneOnly
        },
        cloudflared_path: state.cloudflared_path.trim().to_string(),
    }
}

/// True when status/settings explicitly report `require_token: false`.
fn require_token_disabled(status: Option<&Value>) -> bool {
    let Some(st) = status else { return false };
    [
        "/require_token",
        "/auth/require_token",
        "/security/require_token",
        "/settings/require_token",
        "/server/require_token",
    ]
    .iter()
    .any(|ptr| st.pointer(ptr).and_then(|v| v.as_bool()) == Some(false))
}

fn start_tunnel(state: &mut UiState, tunnel_mgr: &mut TunnelManager) {
    let cfg = build_tunnel_config(state);
    match cfg.validate() {
        Ok(()) => {
            tunnel_mgr.start_with(&cfg);
            ok_toast(state, format!("Tunnel starting → {}", cfg.local_url()));
        }
        Err(e) => err_toast(state, e),
    }
}

/// Remote access (cloudflared) panel: quick/named tunnel, phone-only vs
/// full-console exposure, logs and public URL.
fn remote_access_panel(
    ui: &mut egui::Ui,
    settings: &ClientSettings,
    tunnel_mgr: &mut TunnelManager,
    state: &mut UiState,
    status: Option<&Value>,
) {
    if !state.cloudflared_detected {
        state.cloudflared_detected = true;
        if state.cloudflared_path.trim().is_empty() {
            if let Some(p) = detect_cloudflared_path() {
                state.cloudflared_path = p.display().to_string();
            }
        }
    }
    let running = tunnel_mgr.is_running();
    let tunnel_state = tunnel_mgr
        .state
        .lock()
        .map(|g| g.clone())
        .unwrap_or_else(|_| "unknown".into());
    let public_url = tunnel_mgr.public_url.lock().ok().and_then(|g| g.clone());
    if let Some(u) = &public_url {
        state.tunnel_public_url = u.clone();
    } else if !running {
        state.tunnel_public_url.clear();
    }
    let cfg = build_tunnel_config(state);

    theme::card(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new("Cloudflared Tunnel")
                    .strong()
                    .color(theme::TEXT),
            );
            let col = if tunnel_state.starts_with("running") {
                theme::GREEN
            } else if tunnel_state.starts_with("error") {
                theme::RED
            } else if running {
                theme::AMBER
            } else {
                theme::MUTED
            };
            theme::status_badge(ui, &tunnel_state.to_uppercase(), col);
            if running && public_url.is_none() {
                ui.add(egui::Spinner::new().size(13.0));
                theme::small_mono(ui, "verifying public URL…");
            }
        });
        ui.horizontal_wrapped(|ui| {
            theme::field_label(ui, "kind");
            if ui
                .selectable_label(state.tunnel_kind == "quick", "Quick tunnel")
                .clicked()
            {
                state.tunnel_kind = "quick".into();
            }
            if ui
                .selectable_label(state.tunnel_kind == "named", "Named tunnel")
                .clicked()
            {
                state.tunnel_kind = "named".into();
            }
            theme::field_label(ui, "expose");
            if ui
                .selectable_label(state.tunnel_target == "phone", "Phone only")
                .clicked()
            {
                state.tunnel_target = "phone".into();
            }
            if ui
                .selectable_label(state.tunnel_target == "full", "Full console")
                .clicked()
            {
                state.tunnel_target = "full".into();
            }
            theme::small_mono(ui, format!("local origin: {}", cfg.local_url()));
        });
        if state.tunnel_kind == "named" {
            ui.horizontal_wrapped(|ui| {
                theme::field_label(ui, "hostname");
                ui.add(
                    egui::TextEdit::singleline(&mut state.tunnel_hostname)
                        .hint_text("console.example.com")
                        .desired_width(220.0),
                );
                theme::field_label(ui, "token");
                ui.add(
                    egui::TextEdit::singleline(&mut state.tunnel_token)
                        .password(true)
                        .hint_text("connector token")
                        .desired_width(240.0),
                );
            });
        }
        ui.horizontal_wrapped(|ui| {
            theme::field_label(ui, "cloudflared path");
            ui.add(
                egui::TextEdit::singleline(&mut state.cloudflared_path)
                    .hint_text("auto-detect when empty")
                    .desired_width(320.0),
            );
            if ui.small_button("Detect").clicked() {
                match detect_cloudflared_path() {
                    Some(p) => {
                        state.cloudflared_path = p.display().to_string();
                        ok_toast(state, "cloudflared detected");
                    }
                    None => err_toast(state, "cloudflared not found on this machine"),
                }
            }
        });
        if state.tunnel_target == "full" {
            ui.label(
                RichText::new(
                    "Full console exposure publishes the entire IBVAP console (all cameras, events and settings) to the internet.",
                )
                .color(theme::AMBER)
                .size(11.5),
            );
            if require_token_disabled(status) {
                ui.label(
                    RichText::new(
                        "WARNING: server reports require_token=false — anyone with the tunnel URL can use the console without a token.",
                    )
                    .color(theme::RED)
                    .size(11.5),
                );
            } else if settings.api_token.trim().is_empty() {
                ui.label(
                    RichText::new(
                        "WARNING: no API token configured in client settings; make sure the server requires one before exposing the full console.",
                    )
                    .color(theme::AMBER)
                    .size(11.5),
                );
            }
        }
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(!running, egui::Button::new("Start Tunnel"))
                .clicked()
            {
                if state.tunnel_target == "full" {
                    state.confirm_full_console = true;
                } else {
                    start_tunnel(state, tunnel_mgr);
                }
            }
            if ui
                .add_enabled(running, egui::Button::new("Stop Tunnel"))
                .clicked()
            {
                tunnel_mgr.stop();
                state.tunnel_public_url.clear();
                ok_toast(state, "Tunnel stopped");
            }
            if ui
                .selectable_label(state.tunnel_logs_open, "Tunnel logs")
                .clicked()
            {
                state.tunnel_logs_open = !state.tunnel_logs_open;
            }
        });
        if let Some(url) = &public_url {
            ui.horizontal_wrapped(|ui| {
                theme::small_mono(ui, url);
                if ui.small_button("Copy URL").clicked() {
                    ui.ctx().copy_text(url.clone());
                    ok_toast(state, "Public URL copied");
                }
            });
            render_qr(ui, url, 140.0);
        }
        if state.tunnel_logs_open {
            let lines: Vec<String> = tunnel_mgr
                .logs
                .lock()
                .map(|g| g.iter().cloned().collect())
                .unwrap_or_default();
            ui.horizontal(|ui| {
                theme::small_mono(ui, format!("{} log lines", lines.len()));
                if ui.small_button("Copy logs").clicked() {
                    ui.ctx().copy_text(lines.join("\n"));
                    ok_toast(state, "Tunnel logs copied");
                }
            });
            egui::ScrollArea::vertical()
                .id_salt("tunnel_logs_scroll")
                .stick_to_bottom(true)
                .max_height(220.0)
                .show(ui, |ui| {
                    if lines.is_empty() {
                        theme::empty_state(ui, "No cloudflared output yet");
                    }
                    for line in &lines {
                        ui.label(RichText::new(line).monospace().size(11.0).color(
                            if line.starts_with("[err]") {
                                theme::RED
                            } else {
                                theme::TEXT
                            },
                        ));
                    }
                });
        }
    });

    if state.confirm_full_console {
        let mut open = true;
        egui::Window::new("Expose Full Console?")
            .id(egui::Id::new("confirm_full_console_modal"))
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .frame(
                egui::Frame::new()
                    .fill(theme::SURFACE)
                    .stroke(Stroke::new(1.0_f32, theme::RED))
                    .corner_radius(egui::CornerRadius::same(3))
                    .inner_margin(egui::Margin::same(12)),
            )
            .show(ui.ctx(), |ui| {
                ui.label(
                    "This publishes the full IBVAP console to the internet via cloudflared. Anyone who obtains the URL reaches the login/token gate of the whole system.",
                );
                if require_token_disabled(status) {
                    ui.label(
                        RichText::new(
                            "Server require_token is OFF — there is no token gate. Strongly consider enabling it first.",
                        )
                        .color(theme::RED),
                    );
                }
                ui.horizontal(|ui| {
                    if ui.button("Expose Full Console").clicked() {
                        state.confirm_full_console = false;
                        start_tunnel(state, tunnel_mgr);
                    }
                    if ui.button("Cancel").clicked() {
                        state.confirm_full_console = false;
                    }
                });
            });
        if !open {
            state.confirm_full_console = false;
        }
    }
}

const CONFIG_SECTIONS: [&str; 8] = [
    "risk", "geofence", "pose", "weapon", "anpr", "sinks", "clips", "model",
];

fn load_pipeline_config(api: &ApiClient, state: &mut UiState) {
    state.config_loaded = true;
    match api.get_json("/api/config") {
        Ok(v) => {
            let root = v
                .get("config")
                .filter(|c| c.is_object())
                .cloned()
                .unwrap_or(v);
            let mut other = root.clone();
            state.config_sections = CONFIG_SECTIONS
                .iter()
                .map(|name| {
                    let val = root.get(name).cloned().unwrap_or_else(|| json!({}));
                    if let Some(obj) = other.as_object_mut() {
                        obj.remove(*name);
                    }
                    (
                        name.to_string(),
                        serde_json::to_string_pretty(&val).unwrap_or_else(|_| "{}".into()),
                    )
                })
                .collect();
            state.config_other = other;
            state.config_error.clear();
            state.config_status = "config loaded from /api/config".into();
        }
        Err(e) => {
            state.config_error = format!("GET /api/config failed: {e}");
            if state.config_sections.is_empty() {
                state.config_sections = CONFIG_SECTIONS
                    .iter()
                    .map(|n| (n.to_string(), "{}".into()))
                    .collect();
            }
        }
    }
}

/// Pipeline config editor: per-section JSON text areas over GET/POST
/// /api/config, with parse validation before anything is sent.
fn pipeline_config_editor(ui: &mut egui::Ui, api: &ApiClient, state: &mut UiState) -> bool {
    let mut refresh = false;
    if !state.config_loaded {
        load_pipeline_config(api, state);
    }
    theme::card(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            for name in CONFIG_SECTIONS {
                if ui
                    .selectable_label(state.config_selected == name, name)
                    .clicked()
                {
                    state.config_selected = name.to_string();
                }
            }
            if ui.small_button("Reload").clicked() {
                load_pipeline_config(api, state);
            }
        });
        if let Some((_, text)) = state
            .config_sections
            .iter_mut()
            .find(|(n, _)| n == &state.config_selected)
        {
            ui.add(
                egui::TextEdit::multiline(text)
                    .code_editor()
                    .desired_rows(16)
                    .desired_width(f32::INFINITY),
            );
        }
        ui.horizontal_wrapped(|ui| {
            if ui.button("Validate").clicked() {
                let mut errors: Vec<String> = Vec::new();
                for (name, text) in &state.config_sections {
                    if let Err(e) = serde_json::from_str::<Value>(text) {
                        errors.push(format!("{name}: {e}"));
                    }
                }
                if errors.is_empty() {
                    state.config_error.clear();
                    state.config_status = "all sections are valid JSON".into();
                } else {
                    state.config_error = errors.join("; ");
                }
            }
            if ui.button("Save Config").clicked() {
                let mut merged = state.config_other.clone();
                let mut errors: Vec<String> = Vec::new();
                for (name, text) in &state.config_sections {
                    match serde_json::from_str::<Value>(text) {
                        Ok(val) => {
                            if let Some(obj) = merged.as_object_mut() {
                                obj.insert(name.clone(), val);
                            }
                        }
                        Err(e) => errors.push(format!("{name}: {e}")),
                    }
                }
                if !errors.is_empty() {
                    state.config_error = format!("invalid JSON — {}", errors.join("; "));
                } else {
                    match api.post_json("/api/config", &merged) {
                        Ok(_) => {
                            state.config_error.clear();
                            state.config_status = "config saved via POST /api/config".into();
                            ok_toast(state, "Pipeline config saved");
                            refresh = true;
                        }
                        Err(e) => state.config_error = format!("POST /api/config failed: {e}"),
                    }
                }
            }
            if !state.config_status.is_empty() {
                theme::small_mono(ui, &state.config_status);
            }
        });
        if !state.config_error.is_empty() {
            ui.label(
                RichText::new(&state.config_error)
                    .color(theme::RED)
                    .size(11.5),
            );
        }
    });
    refresh
}

#[allow(clippy::too_many_arguments)]
pub fn show_settings(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    api: &ApiClient,
    status: Option<&Value>,
    learn_pool: Option<&Value>,
    settings: &mut ClientSettings,
    server_mgr: &mut ServerManager,
    tunnel_mgr: &mut TunnelManager,
    state: &mut UiState,
) -> bool {
    let mut refresh = false;
    egui::ScrollArea::vertical()
        .id_salt("settings_scroll")
        .show(ui, |ui| {
            theme::section_header(ui, "Adaptive Calibration");
            theme::card(ui, |ui| {
                refresh |= calibration_controls(ui, api, state);
                if let Some(cal) = status.and_then(|s| s.pointer("/learning/calibration")) {
                    let enabled = cal["enabled"].as_bool().unwrap_or(false);
                    ui.horizontal(|ui| {
                        theme::status_badge(
                            ui,
                            if enabled {
                                "CALIBRATION ON"
                            } else {
                                "CALIBRATION OFF"
                            },
                            if enabled { theme::GREEN } else { theme::MUTED },
                        );
                        let compact = serde_json::to_string(cal.get("snapshot").unwrap_or(cal))
                            .unwrap_or_default();
                        theme::small_mono(ui, compact.chars().take(160).collect::<String>());
                    });
                }
            });

            ui.add_space(6.0);
            theme::section_header(ui, "Offline Retraining");
            theme::card(ui, |ui| {
                refresh |= retrain_controls(ui, api, state, false);
                ui.add_space(4.0);
                show_train_status(ui, status);
            });

            ui.add_space(6.0);
            theme::section_header(ui, "Learning Review Pool & Box Review");
            let items: Vec<Value> = learn_pool
                .and_then(|v| v["items"].as_array())
                .cloned()
                .unwrap_or_default();
            ui.columns(2, |cols| {
                cols[0].horizontal_wrapped(|ui| {
                    if let Some(pool) = learn_pool {
                        for k in ["pending", "keep", "drop", "background"] {
                            theme::status_badge(
                                ui,
                                &format!("{} {}", k, pool["counts"][k]),
                                match k {
                                    "keep" => theme::GREEN,
                                    "drop" => theme::RED,
                                    "background" => theme::CYAN,
                                    _ => theme::MUTED,
                                },
                            );
                        }
                    }
                });
                egui::ScrollArea::vertical()
                    .id_salt("review_item_list")
                    .max_height(430.0)
                    .show(&mut cols[0], |ui| {
                        if items.is_empty() {
                            theme::empty_state(ui, "No harvested review items");
                        }
                        for it in items.iter().take(80) {
                            let id = it["id"].as_str().unwrap_or("");
                            let verdict = it["verdict"].as_str().unwrap_or("pending");
                            let sel = state.review_id.as_deref() == Some(id);
                            let url = format!("/learn/thumb/{id}.jpg");
                            let resp = thumb(ui, ctx, api, state, &url, Vec2::new(64.0, 40.0));
                            let clicked = resp.clicked();
                            ui.horizontal(|ui| {
                                if clicked {
                                    load_review_item(state, it);
                                }
                                ui.vertical(|ui| {
                                    ui.horizontal(|ui| {
                                        if ui.selectable_label(sel, id).clicked() {
                                            load_review_item(state, it);
                                        }
                                        theme::status_badge(
                                            ui,
                                            verdict,
                                            match verdict {
                                                "keep" => theme::GREEN,
                                                "drop" => theme::RED,
                                                "background" => theme::CYAN,
                                                _ => theme::MUTED,
                                            },
                                        );
                                    });
                                    theme::small_mono(
                                        ui,
                                        format!(
                                            "cam {} boxes {}",
                                            it["cam_id"],
                                            it["boxes"].as_array().map(|a| a.len()).unwrap_or(0)
                                        ),
                                    );
                                });
                            });
                        }
                    });

                if let Some(id) = state.review_id.clone() {
                    cols[1].horizontal_wrapped(|ui| {
                        ui.checkbox(&mut state.review_add, "Add box by drag");
                        ui.label("cls");
                        ui.add(egui::DragValue::new(&mut state.review_new_cls).range(0..=99));
                        if ui.button("Delete selected").clicked() {
                            if let Some(i) = state.review_sel.take() {
                                if i < state.review_boxes.len() {
                                    state.review_boxes.remove(i);
                                }
                            }
                        }
                    });
                    cols[1].add_space(2.0);
                    draw_review_canvas(&mut cols[1], ctx, api, state, &id);
                    cols[1].horizontal_wrapped(|ui| {
                        let invalid = state.review_boxes.iter().any(|b| !b.valid());
                        theme::small_mono(
                            ui,
                            format!(
                                "{} boxes{}",
                                state.review_boxes.len(),
                                if invalid { " — INVALID" } else { "" }
                            ),
                        );
                    });
                    cols[1].horizontal_wrapped(|ui| {
                        for verdict in ["keep", "drop", "background"] {
                            if ui.button(format!("Save {verdict}")).clicked() {
                                if state.review_boxes.iter().any(|b| !b.valid()) {
                                    err_toast(
                                        state,
                                        "box review: every box must be within 0..1 bounds",
                                    );
                                } else {
                                    let boxes: Vec<Value> = state
                                        .review_boxes
                                        .iter()
                                        .map(|b| json!({"cls": b.cls, "xywhn": b.xywhn}))
                                        .collect();
                                    match api.post_json(
                                        "/api/learn/review",
                                        &json!({
                                            "id": id,
                                            "verdict": verdict,
                                            "boxes": boxes
                                        }),
                                    ) {
                                        Ok(_) => {
                                            ok_toast(state, format!("Saved {verdict} for {id}"));
                                            refresh = true;
                                        }
                                        Err(e) => err_toast(state, e),
                                    }
                                }
                            }
                        }
                    });
                } else {
                    cols[1].label(
                        RichText::new("Select a review item to edit its boxes.")
                            .color(theme::MUTED),
                    );
                }
            });

            ui.add_space(8.0);
            theme::section_header(ui, "Client Settings & Local Server");
            if !state.server_paths_synced {
                state.server_paths_synced = true;
                if let Some(st) = status {
                    let srv = st.get("server").unwrap_or(st);
                    if let Some(v) = jstr(srv, &["config_path", "config"]) {
                        state.server_config_path = v.to_string();
                    }
                    if let Some(v) = jstr(srv, &["models_dir"]) {
                        state.server_models_dir = v.to_string();
                    }
                    if let Some(v) = jstr(srv, &["data_dir"]) {
                        state.server_data_dir = v.to_string();
                    }
                    if let Some(v) = ji64(srv, &["port"]) {
                        state.server_port = v.clamp(1, 65535) as u16;
                    }
                    if let Some(v) = ji64(srv, &["https_port"]) {
                        state.server_https_port = v.clamp(1, 65535) as u16;
                    }
                }
            }
            ui.columns(2, |cols| {
                theme::card(&mut cols[0], |ui| {
                    theme::field_label(ui, "server url");
                    ui.add(egui::TextEdit::singleline(&mut settings.server_url).desired_width(260.0));
                    theme::field_label(ui, "api token");
                    ui.add(
                        egui::TextEdit::singleline(&mut settings.api_token)
                            .password(true)
                            .desired_width(260.0),
                    );
                    ui.horizontal(|ui| {
                        theme::field_label(ui, "poll secs");
                        ui.add(
                            egui::DragValue::new(&mut settings.poll_secs)
                                .speed(0.1)
                                .range(0.2..=10.0),
                        );
                    });
                    ui.checkbox(&mut settings.sound_alarm, "Audio alarm on High/Critical");
                    ui.checkbox(&mut settings.show_fences, "Show fences");
                    ui.checkbox(&mut settings.show_trails, "Show trails");
                    ui.checkbox(&mut settings.show_skeletons, "Show skeletons");
                    if ui.button("Save Client Settings").clicked() {
                        match settings.save() {
                            Ok(()) => ok_toast(
                                state,
                                "Settings saved — reconnecting with new server settings",
                            ),
                            Err(e) => err_toast(state, e),
                        }
                    }
                });
                theme::card(&mut cols[1], |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Local Server").strong().color(theme::TEXT));
                        theme::status_badge(ui, &server_mgr.status, theme::CYAN);
                    });
                    theme::field_label(ui, "config path");
                    ui.add(
                        egui::TextEdit::singleline(&mut state.server_config_path)
                            .desired_width(260.0),
                    );
                    theme::field_label(ui, "models dir");
                    ui.add(
                        egui::TextEdit::singleline(&mut state.server_models_dir)
                            .desired_width(260.0),
                    );
                    theme::field_label(ui, "data dir");
                    ui.add(
                        egui::TextEdit::singleline(&mut state.server_data_dir)
                            .desired_width(260.0),
                    );
                    ui.horizontal_wrapped(|ui| {
                        theme::field_label(ui, "port");
                        ui.add(egui::DragValue::new(&mut state.server_port).range(1..=65535));
                        theme::field_label(ui, "https port");
                        ui.add(
                            egui::DragValue::new(&mut state.server_https_port).range(1..=65535),
                        );
                    });
                    ui.horizontal_wrapped(|ui| {
                        if ui.small_button("Start").clicked() {
                            server_mgr.start_with_paths(
                                state.server_port,
                                state.server_https_port,
                                &state.server_config_path,
                                &state.server_models_dir,
                                &state.server_data_dir,
                            );
                        }
                        if ui.small_button("Restart").clicked() {
                            state.confirm_restart = true;
                        }
                        if ui.small_button("Stop").clicked() {
                            server_mgr.stop();
                        }
                        if ui.small_button("Shutdown server").clicked() {
                            state.confirm_shutdown = true;
                        }
                    });
                    if state.confirm_restart {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new("Restart the local server now?")
                                    .color(theme::AMBER),
                            );
                            if ui.button("Confirm Restart").clicked() {
                                server_mgr.restart_with_paths(
                                    state.server_port,
                                    state.server_https_port,
                                    &state.server_config_path,
                                    &state.server_models_dir,
                                    &state.server_data_dir,
                                );
                                state.confirm_restart = false;
                                ok_toast(state, "Server restarting");
                                refresh = true;
                            }
                            if ui.button("Cancel").clicked() {
                                state.confirm_restart = false;
                            }
                        });
                    }
                    if state.confirm_shutdown {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(
                                    "Shut down the IBVAP server? Cameras and detection stop until it is started again.",
                                )
                                .color(theme::RED),
                            );
                            if ui.button("Confirm Shutdown").clicked() {
                                match api.post_json("/api/shutdown", &json!({})) {
                                    Ok(_) => {
                                        ok_toast(state, "Server shutdown requested");
                                        refresh = true;
                                    }
                                    Err(e) => err_toast(state, e),
                                }
                                state.confirm_shutdown = false;
                            }
                            if ui.button("Cancel").clicked() {
                                state.confirm_shutdown = false;
                            }
                        });
                    }
                });
            });

            ui.add_space(8.0);
            theme::section_header(ui, "Remote Access");
            remote_access_panel(ui, settings, tunnel_mgr, state, status);

            ui.add_space(8.0);
            theme::section_header(ui, "Pipeline Config");
            refresh |= pipeline_config_editor(ui, api, state);
        });
    refresh
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fence_draft_json_roundtrip_keeps_every_field() {
        let d = FenceDraft {
            cam_id: 3,
            kind: "line".into(),
            label: "Gate line".into(),
            severity: "High".into(),
            direction: "a2b".into(),
            inbound: "b2a".into(),
            targets: "person, vehicle".into(),
            armed_from: "08:00".into(),
            armed_to: "18:00".into(),
            loiter_after_s: 12.5,
            follow_window_s: 30.0,
            points: vec![[0.1, 0.2], [0.9, 0.8]],
            ..Default::default()
        };
        let j = serde_json::to_string(&d).unwrap();
        let back: FenceDraft = serde_json::from_str(&j).unwrap();
        assert_eq!(d, back);
        let payload = d.to_fence_json();
        assert_eq!(payload["direction"], "a2b");
        assert_eq!(payload["inbound"], "b2a");
        assert_eq!(payload["targets"], json!(["person", "vehicle"]));
        assert_eq!(payload["loiter_after_s"], 12.5);
        assert_eq!(payload["follow_window_s"], 30.0);
        assert_eq!(payload["armed_from"], "08:00");
        assert_eq!(payload["armed_to"], "18:00");
        // Server-side validator accepts the draft payload.
        let errs = ibvap_core::validate_fences(&json!([payload]));
        assert!(errs.is_empty(), "unexpected validator errors: {errs:?}");
    }

    #[test]
    fn review_box_bounds_are_checked() {
        let good = ReviewBox {
            cls: 0,
            xywhn: [0.1, 0.2, 0.5, 0.6],
        };
        assert!(good.valid());
        let out = ReviewBox {
            cls: 0,
            xywhn: [0.8, 0.2, 0.5, 0.6],
        };
        assert!(!out.valid());
        let zero = ReviewBox {
            cls: 1,
            xywhn: [0.2, 0.2, 0.0, 0.4],
        };
        assert!(!zero.valid());
        let clamped = ReviewBox::clamped(2, 1.2, -0.2, 0.4, 0.7);
        assert!(clamped.valid());
    }
    #[test]
    fn camera_presets_cover_all_eleven_templates() {
        assert_eq!(CAMERA_PRESETS.len(), 11);
        for name in CAMERA_PRESETS {
            let (url, kind) = preset_template(name);
            assert!(!url.is_empty(), "{name} has empty url");
            assert!(!kind.is_empty(), "{name} has empty kind");
        }
        assert!(preset_template("Hikvision ch102")
            .0
            .contains("Channels/102"));
        assert!(preset_template("Dahua/CP Plus").0.contains("realmonitor"));
        assert!(preset_template("Axis 640x360").0.contains("640x360"));
        assert_eq!(preset_template("USB Webcam 0"), ("0", "usb"));
        assert_eq!(preset_template("USB Webcam 1"), ("1", "usb"));
        assert_eq!(preset_template("Screen Capture").1, "screen");
        assert_eq!(preset_template("Mobile Phone Slot").1, "phone");
        assert_eq!(region_url(10, 20, 1280, 720), "region:10,20,1280,720");
        assert_eq!(region_url(-5, -1, 0, 0), "region:0,0,1,1");
    }

    #[test]
    fn base64_encoder_matches_rfc4648_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foob"), "Zm9vYg==");
        assert_eq!(base64_encode(b"fooba"), "Zm9vYmE=");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
        assert_eq!(base64_encode(&[0xff, 0x00, 0xfe]), "/wD+");
        assert_eq!(url_escape_segment("vip 1/x"), "vip%201%2Fx");
    }

    #[test]
    fn fence_toggle_and_upsert_payloads() {
        let fences = vec![
            json!({"id": "a", "enabled": true, "custom": 1}),
            json!({"id": "b", "enabled": true}),
        ];
        let payload = fence_toggle_payload(&fences, "a", false);
        assert_eq!(payload["fences"][0]["enabled"], false);
        assert_eq!(payload["fences"][0]["custom"], 1);
        assert_eq!(payload["fences"][1]["enabled"], true);

        let edited = json!({"id": "b", "enabled": true, "label": "New"});
        let payload = fence_upsert_payload(&fences, Some("b"), edited);
        assert_eq!(payload["fences"].as_array().unwrap().len(), 2);
        assert_eq!(payload["fences"][1]["label"], "New");

        let payload = fence_upsert_payload(&fences, None, json!({"label": "C"}));
        assert_eq!(payload["fences"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn model_chips_order_and_delta() {
        let models = json!({
            "active": "medium",
            "profiles": {
                "thermal": {"label": "Thermal", "configured": true, "weights": "t.pt"},
                "ft_gate": {"label": "Gate FT", "ref": true, "ft_mAP": 0.62, "base_mAP": 0.55},
                "nano": {"label": "Nano", "configured": true, "weights": "n.pt"},
                "medium": {"label": "Medium", "configured": true, "weights": "m.pt"},
                "other": {"label": "Other"}
            }
        });
        let chips = model_chips(&models);
        let names: Vec<&str> = chips.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["nano", "medium", "thermal", "ft_gate", "other"]);
        assert!(chips[1].active);
        assert_eq!(chips[0].body, json!({"profile": "nano"}));
        assert_eq!(chips[3].body, json!({"weights_ref": "ft_gate"}));
        let d = chips[3].delta.unwrap();
        assert!((d - 0.07).abs() < 1e-9, "delta {d}");
        assert!(model_chips(&json!({})).is_empty());
    }

    #[test]
    fn active_breaches_flatten_per_camera_map() {
        let mut state = UiState::default();
        set_active_breaches(
            &mut state,
            &json!({"geofence": {"active": {"0": {"f1": true, "f2": false}, "1": {"f3": true}}}}),
        );
        assert_eq!(state.active_breaches.get("f1"), Some(&true));
        assert_eq!(state.active_breaches.get("f2"), Some(&false));
        assert_eq!(state.active_breaches.get("f3"), Some(&true));
        set_active_breaches(&mut state, &json!({}));
        assert!(state.active_breaches.is_empty());
    }

    #[test]
    fn retrain_body_includes_specialist_fields() {
        let state = UiState {
            retrain_mode: "anpr".into(),
            retrain_dry_run: true,
            retrain_epochs: 50,
            retrain_batch: 16,
            retrain_ocr: true,
            retrain_anpr_detector: "plate.pt".into(),
            retrain_anpr_ocr: "ocr.pt".into(),
            ..Default::default()
        };
        let body = retrain_body(&state);
        assert_eq!(body["mode"], "anpr");
        assert_eq!(body["dry_run"], true);
        assert_eq!(body["epochs"], 50);
        assert_eq!(body["batch"], 16);
        assert_eq!(body["target"], "ocr");
        assert_eq!(body["detector"], "plate.pt");
        assert_eq!(body["ocr"], "ocr.pt");
    }

    fn clip_item(clip: Value, label: &str, play_url: &str) -> PreviewItem {
        PreviewItem {
            label: label.into(),
            clip: Some(clip),
            play_url: play_url.into(),
            ..Default::default()
        }
    }

    #[test]
    fn clip_cam_file_from_canonical_row() {
        // Shape built in show_clips_snaps: numeric cam_id, file, label=file.
        let item = clip_item(
            json!({"cam_id": 2, "file": "gate_20261218.mp4", "duration_s": 30.0}),
            "gate_20261218.mp4",
            "http://127.0.0.1:8090/clips/2/gate_20261218.mp4",
        );
        assert_eq!(
            clip_cam_file(&item),
            Some(("2".into(), "gate_20261218.mp4".into()))
        );
    }

    #[test]
    fn clip_cam_file_defensive_fallbacks() {
        // String cam id + Windows path; extension-bearing path beats the
        // extension-less display name that precedes it in field order
        // only via `name` — here `file` is absent entirely.
        let item = clip_item(
            json!({"cam_id": "3", "name": "Gate incident",
                   "path": "F:\\data\\clips\\3\\gate clip.mp4"}),
            "Gate incident",
            "",
        );
        assert_eq!(
            clip_cam_file(&item),
            Some(("3".into(), "gate clip.mp4".into()))
        );
        // Nothing usable in the JSON: parse cam/file out of play_url,
        // percent-decoding so the rebuilt path is not double-encoded.
        let item = clip_item(
            json!({"duration_s": 12.0}),
            "",
            "http://127.0.0.1:8090/clips/1/my%20clip.mp4?dl=1",
        );
        assert_eq!(
            clip_cam_file(&item),
            Some(("1".into(), "my clip.mp4".into()))
        );
        // Cam in JSON, file only in the label.
        let item = clip_item(json!({"camera_id": 0}), "only_label.mkv", "");
        assert_eq!(
            clip_cam_file(&item),
            Some(("0".into(), "only_label.mkv".into()))
        );
        // No clip / no identity at all.
        assert_eq!(clip_cam_file(&PreviewItem::default()), None);
        assert_eq!(clip_cam_file(&clip_item(json!({}), "", "")), None);
        // raw_file alone is not an identity (frames use the main file).
        let item = clip_item(json!({"cam_id": 1, "raw_file": "raw.mp4"}), "", "");
        assert_eq!(clip_cam_file(&item), None);
    }

    #[test]
    fn clip_frame_path_and_bucket_logic() {
        assert_eq!(clip_frame_bucket(0.0), 0);
        assert_eq!(clip_frame_bucket(-3.0), 0);
        assert_eq!(clip_frame_bucket(f64::NAN), 0);
        assert_eq!(clip_frame_bucket(0.09), 0);
        assert_eq!(clip_frame_bucket(0.1), 1);
        assert_eq!(clip_frame_bucket(1.24), 12);
        assert_eq!(clip_frame_bucket(1.29), 12);
        assert_eq!(clip_frame_bucket(1.3), 13);
        // Capped to the last in-range bucket at/past the duration.
        assert_eq!(clip_frame_bucket_capped(30.0, 30.0), 299);
        assert_eq!(clip_frame_bucket_capped(99.0, 30.04), 300);
        assert_eq!(clip_frame_bucket_capped(5.0, 30.0), 50);
        assert_eq!(clip_frame_bucket_capped(5.0, 0.0), 50);
        assert_eq!(
            clip_frame_path("2", "gate.mp4", 0.0),
            "/api/clips/2/gate.mp4/frame?t=0.0&q=85"
        );
        // t is snapped down to the 0.1s bucket; segments are encoded.
        assert_eq!(
            clip_frame_path("2", "my clip #1.mp4", 12.37),
            "/api/clips/2/my%20clip%20%231.mp4/frame?t=12.3&q=85"
        );
        assert_eq!(
            clip_frame_path("2", "gate.mp4", -5.0),
            "/api/clips/2/gate.mp4/frame?t=0.0&q=85"
        );
        assert_eq!(
            clip_info_path("2", "my clip.mp4"),
            "/api/clips/2/my%20clip.mp4/info"
        );
        // Duration: row wins, info fills in, else 0.
        let info = json!({"duration_s": 42.5});
        assert_eq!(
            clip_duration_s(&json!({"duration_s": 30.0}), Some(&info)),
            30.0
        );
        assert_eq!(clip_duration_s(&json!({}), Some(&info)), 42.5);
        assert_eq!(clip_duration_s(&json!({}), None), 0.0);
    }
}
