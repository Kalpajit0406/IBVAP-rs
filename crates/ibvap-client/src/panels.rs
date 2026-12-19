//! IBVAP command-center panels: mosaic monitor, alerts, fences, cameras,
//! models, snapshots/clips, ANPR, faces, evidence and learning/settings.
use crate::client::{ApiClient, ClientSettings};
use crate::icons::{self, Icon};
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
    // Server result rows carry `file` as `{cam_id}/{name}.jpg`, while the
    // media routes are `{prefix}/{cam_id}/{name}`; an absolute path is
    // already complete.
    if file.starts_with('/') {
        file.to_string()
    } else if file.contains('/') {
        format!("{prefix}/{}", file.trim_start_matches('/'))
    } else {
        format!("{prefix}/{cam}/{file}")
    }
}

pub struct UiState {
    pub draft: FenceDraft,
    pub ack_operator: String,
    pub ack_note: String,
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
    pub confirm_remove: Option<i64>,
    /// Monitor sidebar: show only non-informational alerts.
    pub monitor_alarms_only: bool,
    /// Monitor per-camera action menu: (camera id, screen anchor).
    pub cam_menu: Option<(i64, Pos2)>,
    pub cam_menu_just_opened: bool,
    /// Monitor Streams picker popup anchor.
    pub streams_menu: Option<Pos2>,
    pub streams_menu_just_opened: bool,
    /// Fence camera whose "Clear cam" confirmation is open.
    pub confirm_clear_fences_cam: Option<i64>,
    pub thumb_cache: HashMap<String, Option<TextureHandle>>,
    pub stream_edit_id: Option<i64>,
    pub edit_stream_name: String,
    pub edit_stream_url: String,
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
    pub ev_level: Option<String>,
    pub ev_cam: Option<i64>,
    pub ev_verify: Option<Value>,
    pub ev_verify_err: String,
    pub evidence_recent: Option<Value>,
    pub evidence_recent_loaded: bool,
    pub evidence_recent_err: String,
    // Faces.
    pub enroll_id: String,
    pub enroll_name: String,
    pub enroll_image_path: String,
    pub confirm_delete_face: Option<String>,
    // Chip filters for the ANPR / Faces / Snapshots result grids.
    pub anpr_cam: Option<i64>,
    pub anpr_type: Option<String>,
    pub face_cam: Option<i64>,
    pub face_filter: Option<bool>,
    pub snap_cam: Option<i64>,
    pub snap_reason_sel: Option<String>,
    // Settings: server paths / lifecycle / pipeline config.
    pub server_config_path: String,
    pub server_models_dir: String,
    pub server_data_dir: String,
    pub server_port: u16,
    pub server_https_port: u16,
    pub server_paths_synced: bool,
    pub show_token: bool,
    pub open_console: bool,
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
            ack_operator: "operator".into(),
            ack_note: String::new(),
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
            confirm_remove: None,
            monitor_alarms_only: false,
            cam_menu: None,
            cam_menu_just_opened: false,
            streams_menu: None,
            streams_menu_just_opened: false,
            confirm_clear_fences_cam: None,
            thumb_cache: HashMap::new(),
            stream_edit_id: None,
            edit_stream_name: String::new(),
            edit_stream_url: String::new(),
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
            ev_level: None,
            ev_cam: None,
            ev_verify: None,
            ev_verify_err: String::new(),
            evidence_recent: None,
            evidence_recent_loaded: false,
            evidence_recent_err: String::new(),
            enroll_id: String::new(),
            enroll_name: String::new(),
            enroll_image_path: String::new(),
            confirm_delete_face: None,
            anpr_cam: None,
            anpr_type: None,
            face_cam: None,
            face_filter: None,
            snap_cam: None,
            snap_reason_sel: None,
            server_config_path: "config.yaml".into(),
            server_models_dir: "models".into(),
            server_data_dir: "data".into(),
            server_port: 8090,
            server_https_port: 8443,
            server_paths_synced: false,
            show_token: false,
            open_console: false,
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

/// Result-grid geometry shared by the ANPR / Faces / Snapshots panels: a
/// responsive grid of tiles with `max_w` cross-axis extent and the reference
/// 16:11 aspect ratio, `gap` spacing. Calls `add_tile(ui, index, tile_w,
/// tile_h)` for each item inside a top-down cell of exactly that size.
fn result_grid(
    ui: &mut egui::Ui,
    count: usize,
    max_w: f32,
    gap: f32,
    add_tile: &mut dyn FnMut(&mut egui::Ui, usize, f32, f32),
) {
    if count == 0 {
        return;
    }
    let avail = ui.available_width().max(160.0);
    let cols = (((avail + gap) / (max_w + gap)).floor() as usize).max(1);
    let tw = ((avail - gap * (cols as f32 - 1.0)) / cols as f32).max(120.0);
    let th = (tw * 11.0 / 16.0).max(84.0);
    let mut i = 0;
    while i < count {
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for j in 0..cols {
                let idx = i + j;
                if idx >= count {
                    break;
                }
                ui.allocate_ui_with_layout(
                    egui::vec2(tw, th),
                    Layout::top_down(Align::Min),
                    |ui| {
                        ui.set_width(tw);
                        ui.set_min_height(th);
                        add_tile(ui, idx, tw, th);
                    },
                );
            }
        });
        ui.add_space(gap);
        i += cols;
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
    refresh |= retrain_confirm_window(ui.ctx(), api, state);
    refresh
}

/// Amber confirmation window for `POST /api/learn/retrain`; shared by the
/// retrain forms and the Monitor sidebar's Build set / Retrain buttons.
fn retrain_confirm_window(ctx: &egui::Context, api: &ApiClient, state: &mut UiState) -> bool {
    let mut refresh = false;
    if !state.confirm_retrain {
        return false;
    }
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
        .show(ctx, |ui| {
            let what = if state.retrain_dry_run {
                format!(
                    "Build the {} training set (dry run)? Nothing is trained.",
                    state.retrain_mode
                )
            } else {
                format!(
                    "Start {} retraining? This can load the GPU for a long time.",
                    state.retrain_mode
                )
            };
            ui.label(what);
            theme::small_mono(ui, retrain_body(state).to_string());
            ui.horizontal(|ui| {
                if ui.button("Run").clicked() {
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
                        Err(e) => err_toast(state, format!("Retrain failed: {e}")),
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
    // The tile being drawn on needs drag events too, so a tripwire can be
    // drawn in one press-move-release motion (see the draft block below).
    let drawing_here = state.draft.active && state.draft.cam_id == cam_id;
    let (rect, resp) = ui.allocate_exact_size(
        tile_size,
        if drawing_here {
            Sense::click_and_drag()
        } else {
            Sense::click()
        },
    );
    if resp.secondary_clicked() {
        if let Some(pos) = resp.interact_pointer_pos() {
            state.streams_menu = None;
            state.cam_menu = Some((cam_id, pos));
            state.cam_menu_just_opened = true;
        }
    }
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
    if drawing_here {
        painter.rect_stroke(
            rect,
            egui::CornerRadius::same(3),
            Stroke::new(1.5_f32, theme::AMBER),
            egui::StrokeKind::Inside,
        );
        let is_line = state.draft.kind == "line";
        // Tile rect -> normalised [0,1] fence coordinates (4-dp, like the
        // reference) and back. The overlay painter uses the same rect, so a
        // vertex always lands exactly under the cursor.
        let norm = |pos: Pos2| -> [f64; 2] {
            let nx = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0) as f64;
            let ny = ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0) as f64;
            [
                (nx * 10000.0).round() / 10000.0,
                (ny * 10000.0).round() / 10000.0,
            ]
        };
        let to_pos = |p: &[f64; 2]| -> Pos2 {
            Pos2::new(
                rect.left() + p[0] as f32 * rect.width(),
                rect.top() + p[1] as f32 * rect.height(),
            )
        };

        // Place a vertex on PRESS, mirroring the reference client's tap-down
        // handling. The old click-only path (`resp.clicked()`) never fired
        // once the press moved more than a few px or was held a little, so
        // press-drag-release — the natural gesture for "draw a line" — and
        // slow taps silently placed nothing at all.
        //
        // Read the press from this frame's pointer BUTTON EVENTS rather than
        // `pointer.primary_pressed()`: that flag is only true when the button
        // is still down at the end of the frame, so an ordinary quick click
        // (press and release landing in the same frame) was missed entirely.
        // Events are queued since the previous frame, so a press within the
        // tile is seen no matter how fast the click is.
        let press = ui.input(|i| {
            i.events.iter().rev().find_map(|e| match e {
                egui::Event::PointerButton {
                    pos,
                    pressed: true,
                    button: egui::PointerButton::Primary,
                    ..
                } if rect.contains(*pos) => Some(*pos),
                _ => None,
            })
        });
        if let Some(pos) = press {
            // Snap-to-close: pressing near the first vertex of a polygon
            // with >= 3 points closes it instead of adding a duplicate.
            let first = state.draft.points.first().map(to_pos);
            if !is_line
                && state.draft.points.len() >= 3
                && first.map(|f| f.distance(pos) <= 14.0).unwrap_or(false)
            {
                ok_toast(state, "Polygon closed — Save Fence to store it");
            } else if !is_line || state.draft.points.len() < 2 {
                // A tripwire is two points; further presses are ignored.
                state.draft.points.push(norm(pos));
            }
        }
        // Tripwire drag: the press above placed point A; releasing after a
        // drag places B, so a line can be drawn in one motion. A plain tap
        // still places one vertex at a time (tap A, tap B), like the
        // reference. Polygons only take the press vertex (a drag is not a
        // rectangle gesture in the reference either).
        if is_line
            && resp.drag_stopped_by(egui::PointerButton::Primary)
            && state.draft.points.len() == 1
        {
            if let Some(rel) = ui.input(|i| i.pointer.latest_pos()) {
                let pos = Pos2::new(
                    rel.x.clamp(rect.left(), rect.right()),
                    rel.y.clamp(rect.top(), rect.bottom()),
                );
                let a = to_pos(&state.draft.points[0]);
                if pos.distance(a) >= 10.0 {
                    state.draft.points.push(norm(pos));
                }
            }
        }

        let draft_pts: Vec<Pos2> = state.draft.points.iter().map(&to_pos).collect();
        // Follow the pointer both while hovering and while dragging (the
        // preview segment from the last vertex to the cursor).
        let hover = resp.interact_pointer_pos().or_else(|| resp.hover_pos());
        let snap = match (hover, draft_pts.first()) {
            (Some(h), Some(&first))
                if !is_line && draft_pts.len() >= 3 && h.distance(first) <= 14.0 =>
            {
                Some(first)
            }
            _ => None,
        };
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
    d.active = true;
    state.editing_fence_id = Some(f.id.clone());
    state.selected_fence_id = Some(f.id.clone());
}

// ── Monitor / Overview presentation helpers ───────────────────────────────

/// Local `HH:MM:SS` for a Unix timestamp (`--:--:--` when absent).
fn hms(ts: f64) -> String {
    let secs = ts as i64;
    if secs > 0 {
        crate::format_clock(secs, crate::local_offset_secs()).0
    } else {
        "--:--:--".to_string()
    }
}

/// Alert row title: category mapped to the reference's short operator label.
fn alert_title(ev: &Value) -> String {
    let category = ev["category"].as_str().unwrap_or("").to_ascii_lowercase();
    let severity = ev["severity"].as_str().unwrap_or("Normal");
    match category.as_str() {
        "intrusion" | "breach" => "BREACH".into(),
        "close_following" => "CLOSE FOLLOWING".into(),
        "weapon" | "weapon_seen" => "WEAPON".into(),
        "posture" | "aim" => "AIM POSTURE".into(),
        "criminal" | "criminal_match" => "CRIMINAL SPOTTED".into(),
        "plate" | "plate_bolo" | "anpr" => "PLATE".into(),
        "risk" => {
            let lvl = ev["details"]["level"]
                .as_str()
                .filter(|s| !s.is_empty())
                .unwrap_or(severity);
            lvl.to_uppercase()
        }
        "" => severity.to_uppercase(),
        other => other.replace('_', " ").to_uppercase(),
    }
}

/// One-line readable detail for an alert row, lifted from `details`.
fn alert_detail(ev: &Value) -> String {
    let d = &ev["details"];
    let mut parts: Vec<String> = Vec::new();
    for (key, label) in [
        ("detail", ""),
        ("fence_label", "fence"),
        ("label", "label"),
        ("plate", "plate"),
        ("name", "name"),
        ("class_name", "class"),
        ("cls_name", "class"),
        ("zone", "zone"),
        ("kind", "kind"),
        ("type", "type"),
        ("event", "event"),
        ("direction", "dir"),
    ] {
        if let Some(s) = d
            .get(key)
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if label.is_empty() {
                parts.push(s.to_string());
            } else {
                parts.push(format!("{label} {s}"));
            }
        }
        if parts.len() >= 3 {
            break;
        }
    }
    if let Some(x) = d["elapsed_s"].as_f64() {
        if x > 0.0 {
            parts.push(format!("{x:.1}s"));
        }
    }
    if parts.is_empty() {
        format!("score {:.2}", ev["score"].as_f64().unwrap_or(0.0))
    } else {
        parts.join(" \u{00B7} ")
    }
}

fn alert_icon(category: &str) -> Icon {
    match category.to_ascii_lowercase().as_str() {
        "intrusion" | "breach" | "close_following" => Icon::Fence,
        "weapon" | "weapon_seen" | "posture" | "aim" => Icon::Target,
        "plate" | "plate_bolo" | "anpr" => Icon::Car,
        "criminal" | "criminal_match" | "face" => Icon::Face,
        "risk" => Icon::Warn,
        _ => Icon::Bell,
    }
}

fn setting_num(x: f64) -> String {
    if (x - x.round()).abs() < 1e-9 {
        format!("{}", x.round() as i64)
    } else {
        format!("{x}")
    }
}

/// Non-default fence behaviour summary shown in the fence list row.
fn fence_settings_summary(f: &Fence) -> String {
    let mut parts: Vec<String> = Vec::new();
    if f.severity != "Critical" {
        parts.push(f.severity.clone());
    }
    if f.loiter_after_s > 0.0 {
        parts.push(format!("loiter {}s", setting_num(f.loiter_after_s)));
    }
    if !f.armed_from.is_empty() {
        parts.push(format!("armed {}\u{2013}{}", f.armed_from, f.armed_to));
    }
    match f.inbound.as_str() {
        "a2b" => parts.push("inbound A\u{2192}B".into()),
        "b2a" => parts.push("inbound B\u{2192}A".into()),
        _ => {}
    }
    if f.follow_window_s > 0.0 {
        parts.push(format!("follow {}s", setting_num(f.follow_window_s)));
    }
    parts.join(" \u{00B7} ")
}

/// `CAM-xx` plus the device label when it adds information.
fn cam_display_name(status: Option<&Value>, id: i64) -> String {
    if let Some(devs) = status
        .and_then(|s| s.get("devices"))
        .and_then(|d| d.as_array())
    {
        for d in devs {
            let did = d["cam_id"].as_i64().or_else(|| d["id"].as_i64());
            if did == Some(id) {
                let n = d["label"]
                    .as_str()
                    .or_else(|| d["name"].as_str())
                    .unwrap_or("")
                    .trim();
                if !n.is_empty() && n != crate::cam_label(id) && n != format!("CAM-{id:02}") {
                    return format!("{} \u{00B7} {n}", crate::cam_label(id));
                }
            }
        }
    }
    crate::cam_label(id)
}

/// Whether `/status` reports an active breach on `cam` (per-camera map shape
/// or the `meta[cam].breach` flag; the server has shipped both).
fn status_cam_breaching(status: &Value, cam: i64) -> bool {
    let key = cam.to_string();
    if let Some(v) = status
        .get("geofence")
        .and_then(|g| g.get("active"))
        .and_then(|a| a.get(&key))
    {
        match v {
            Value::Object(m) => {
                if m.values().any(|x| x.as_bool() == Some(true)) {
                    return true;
                }
            }
            Value::Bool(true) => return true,
            _ => {}
        }
    }
    status
        .get("meta")
        .and_then(|m| m.get(&key))
        .and_then(|m| m.get("breach"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

/// Reference `LearningSection._trainMsg`.
fn train_message(lt: &Value) -> String {
    let st = lt["state"].as_str().unwrap_or("idle");
    match st {
        "running" => {
            let tail = lt["log_tail"]
                .as_array()
                .and_then(|a| a.last())
                .and_then(|v| v.as_str())
                .unwrap_or("");
            format!(
                "training ({})\u{2026}  {tail}",
                lt["mode"].as_str().unwrap_or("-")
            )
        }
        "done" => {
            if let Some(delta) = lt["delta"].as_f64() {
                let d = delta * 100.0;
                let name = lt["name"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .or_else(|| lt["mode"].as_str())
                    .unwrap_or("?");
                format!(
                    "last: {name}  \u{0394} {}{:.1} mAP \u{2014} switch from Overview",
                    if d >= 0.0 { "+" } else { "" },
                    d
                )
            } else {
                format!("last: {} done", lt["mode"].as_str().unwrap_or("-"))
            }
        }
        "failed" => format!(
            "last: {} failed ({})",
            lt["mode"].as_str().unwrap_or("-"),
            lt["reason"]
                .as_str()
                .or_else(|| lt["error"].as_str())
                .unwrap_or("?")
        ),
        _ => String::new(),
    }
}

/// Popup menu row used by the Monitor camera and Streams menus: 16px glyph,
/// 10px gap, 13px label, full-width click target with a light hover tint.
fn monitor_menu_row(
    ui: &mut egui::Ui,
    icon: Icon,
    icon_color: Color32,
    label: &str,
    text_color: Color32,
) -> egui::Response {
    let row = egui::Frame::new()
        .fill(Color32::TRANSPARENT)
        .corner_radius(egui::CornerRadius::same(theme::RADIUS))
        .inner_margin(egui::Margin {
            left: 8,
            right: 8,
            top: 4,
            bottom: 4,
        })
        .show(ui, |ui| {
            let w = ui.available_width();
            ui.set_min_width(w);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                icons::icon(ui, icon, 16.0, icon_color);
                ui.label(RichText::new(label).size(13.0).color(text_color));
            });
        })
        .response;
    let resp = row
        .interact(Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    if resp.hovered() {
        ui.painter().rect_filled(
            resp.rect,
            egui::CornerRadius::same(theme::RADIUS),
            theme::tint(Color32::WHITE, 0.05),
        );
    }
    resp
}

/// Compact per-camera condition chip for the Monitor layout bar.
#[allow(clippy::too_many_arguments)]
fn cam_readout_chip(
    ui: &mut egui::Ui,
    cam_id: i64,
    level: &str,
    weapon: bool,
    breach: bool,
    persons: i64,
    vehicles: i64,
) -> egui::Response {
    let c = if weapon || breach || level == "Critical" {
        theme::RED
    } else if level == "High" {
        theme::AMBER
    } else {
        theme::GREEN
    };
    let tip = format!(
        "{} \u{00B7} {}{}{} \u{00B7} P:{persons} V:{vehicles}\nClick for camera actions",
        crate::cam_label(cam_id),
        level.to_uppercase(),
        if weapon { " \u{00B7} WEAPON" } else { "" },
        if breach { " \u{00B7} BREACH" } else { "" },
    );
    let resp = egui::Frame::new()
        .fill(theme::tint(c, if c == theme::GREEN { 0.08 } else { 0.20 }))
        .stroke(Stroke::new(1.0_f32, theme::tint(c, 0.70)))
        .corner_radius(egui::CornerRadius::same(theme::RADIUS))
        .inner_margin(egui::Margin {
            left: 6,
            right: 6,
            top: 3,
            bottom: 3,
        })
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 0.0;
                ui.label(theme::data_bold(format!("{:02}", cam_id + 1), 10.5, c));
                if weapon {
                    ui.add_space(3.0);
                    icons::icon(ui, Icon::Target, 11.0, c);
                }
                if breach {
                    ui.add_space(3.0);
                    icons::icon(ui, Icon::Fence, 11.0, c);
                }
            });
        })
        .response;
    resp.interact(Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text(tip)
}

// ── Monitor / Overview ────────────────────────────────────────────────────

/// `HH:MM` (24-hour) validation for fence arming times.
fn hhmm_ok(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() != 5 || b[2] != b':' {
        return false;
    }
    if !(b[0].is_ascii_digit()
        && b[1].is_ascii_digit()
        && b[3].is_ascii_digit()
        && b[4].is_ascii_digit())
    {
        return false;
    }
    let hh = (b[0] - b'0') * 10 + (b[1] - b'0');
    let mm = (b[3] - b'0') * 10 + (b[4] - b'0');
    hh <= 23 && mm <= 59
}

/// Reference `FenceEditor.settingsError`: arming times must be set as a pair,
/// each 24-hour `HH:MM`.
fn fence_settings_error(d: &FenceDraft) -> Option<String> {
    let from = d.armed_from.trim();
    let to = d.armed_to.trim();
    if from.is_empty() != to.is_empty() {
        return Some("Set both arming times, or neither".into());
    }
    if !from.is_empty() && (!hhmm_ok(from) || !hhmm_ok(to)) {
        return Some("Arming times must be 24-hour HH:MM".into());
    }
    None
}

/// Reference `FenceEditor._resetSettings`: back to the default fence settings.
fn fence_reset_settings(state: &mut UiState) {
    let d = &mut state.draft;
    d.label = String::new();
    d.severity = "Critical".into();
    d.loiter_after_s = 0.0;
    d.follow_window_s = 0.0;
    d.armed_from = String::new();
    d.armed_to = String::new();
    d.inbound = String::new();
}

/// Seconds since midnight (UTC) parsed out of an ISO-8601 timestamp string.
fn hms_from_iso(s: &str) -> Option<i64> {
    let t = s.get(11..19)?;
    let b = t.as_bytes();
    if b.len() != 8 || b[2] != b':' || b[5] != b':' {
        return None;
    }
    if !(b[0].is_ascii_digit()
        && b[1].is_ascii_digit()
        && b[3].is_ascii_digit()
        && b[4].is_ascii_digit()
        && b[6].is_ascii_digit()
        && b[7].is_ascii_digit())
    {
        return None;
    }
    let hh: i64 = t[0..2].parse().ok()?;
    let mm: i64 = t[3..5].parse().ok()?;
    let ss: i64 = t[6..8].parse().ok()?;
    Some(hh * 3600 + mm * 60 + ss)
}

/// Event time as Unix seconds (`ts`, else the clock part of `ts_utc`).
fn event_time_secs(ev: &Value) -> f64 {
    if let Some(t) = ev.get("ts").and_then(|v| v.as_f64()) {
        if t > 0.0 {
            return t;
        }
    }
    ev.get("ts_utc")
        .and_then(|v| v.as_str())
        .and_then(hms_from_iso)
        .map(|s| s as f64)
        .unwrap_or(0.0)
}

/// `acked_at` as Unix seconds (or UTC seconds-of-day when only ISO is known).
fn event_acked_at_secs(ev: &Value) -> Option<f64> {
    let v = ev.get("acked_at")?;
    if v.is_null() {
        return None;
    }
    if let Some(t) = v.as_f64() {
        return if t > 0.0 { Some(t) } else { None };
    }
    let s = v.as_str()?;
    if s.trim().is_empty() {
        return None;
    }
    Some(hms_from_iso(s).map(|x| x as f64).unwrap_or(0.0))
}

fn event_acknowledged(ev: &Value) -> bool {
    ev.get("acked_by")
        .and_then(|v| v.as_str())
        .map(|s| !s.is_empty())
        .unwrap_or(false)
}

fn event_pending(ev: &Value) -> bool {
    !event_acknowledged(ev)
}

/// Row accent colour for the Monitor alert log (reference `AlertKind` hues).
fn alert_color(ev: &Value) -> Color32 {
    let cat = ev["category"].as_str().unwrap_or("").to_ascii_lowercase();
    let critical = ev["severity"]
        .as_str()
        .map(|s| s.eq_ignore_ascii_case("critical"))
        .unwrap_or(false);
    match cat.as_str() {
        "intrusion" | "breach" | "weapon" | "weapon_seen" => theme::RED,
        "posture" | "aim" => theme::AMBER,
        "plate" | "anpr" | "plate_bolo" => theme::PLATE,
        "face" | "criminal" | "criminal_match" => {
            if critical {
                theme::RED
            } else {
                theme::CYAN
            }
        }
        "risk" => {
            if critical {
                theme::RED
            } else {
                theme::AMBER
            }
        }
        _ => theme::CYAN,
    }
}

/// Acknowledge every unacknowledged event (`POST /api/events/{id}/ack`).
fn ack_pending_rows(api: &ApiClient, state: &mut UiState, events: Option<&Value>) -> bool {
    let rows: Vec<Value> = events
        .and_then(|v| v.get("events"))
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter(|r| event_pending(r)).cloned().collect())
        .unwrap_or_default();
    let mut any = false;
    let mut first_err: Option<String> = None;
    for r in &rows {
        let Some(id) = r
            .get("event_id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        match api.post_json(
            &format!("/api/events/{id}/ack"),
            &json!({ "operator": state.ack_operator, "note": state.ack_note }),
        ) {
            Ok(_) => any = true,
            Err(e) => {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
    }
    match first_err {
        Some(e) => err_toast(state, e),
        None if any => ok_toast(state, "Event acknowledged"),
        None => {}
    }
    any
}

/// Small filled red `ACK` pill on a pending alert row.
fn alert_ack_pill(ui: &mut egui::Ui) -> egui::Response {
    let resp = egui::Frame::new()
        .fill(theme::RED)
        .corner_radius(egui::CornerRadius::same(theme::RADIUS))
        .inner_margin(egui::Margin {
            left: 6,
            right: 6,
            top: 1,
            bottom: 1,
        })
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            ui.label(
                RichText::new(theme::tracked("Ack"))
                    .family(theme::bold_family())
                    .size(9.0)
                    .color(Color32::WHITE),
            );
        })
        .response;
    resp.interact(Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// `ALL` / `ALARMS` filter pill on the alert-log bar.
fn alert_filter_toggle(ui: &mut egui::Ui, label: &str, on: bool) -> egui::Response {
    let text = RichText::new(theme::tracked(label))
        .family(theme::bold_family())
        .size(9.5)
        .color(if on { theme::GREEN } else { theme::MUTED });
    let btn = egui::Button::new(text)
        .fill(if on {
            theme::tint(theme::GREEN, 0.16)
        } else {
            Color32::TRANSPARENT
        })
        .stroke(if on {
            Stroke::new(1.0_f32, theme::GREEN)
        } else {
            Stroke::new(1.0_f32, theme::BORDER)
        })
        .corner_radius(egui::CornerRadius::same(theme::RADIUS));
    ui.add(btn).on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Full-width 30px outlined sidebar button (`OutlinedButton` with expand).
fn side_outline_button(
    ui: &mut egui::Ui,
    label: &str,
    enabled: bool,
    accent: bool,
) -> egui::Response {
    let w = ui.available_width();
    let (stroke_c, text_c) = if !enabled {
        (theme::BORDER, theme::MUTED)
    } else if accent {
        (theme::AMBER, theme::AMBER)
    } else {
        (theme::BORDER, theme::TEXT)
    };
    let (rect, resp) = ui.allocate_exact_size(
        egui::vec2(w, 30.0),
        if enabled {
            Sense::click()
        } else {
            Sense::hover()
        },
    );
    let hovered = enabled && resp.hovered();
    let p = ui.painter();
    p.rect_filled(
        rect,
        egui::CornerRadius::same(theme::RADIUS),
        if accent && enabled {
            theme::tint(theme::AMBER, 0.12)
        } else if hovered {
            theme::tint(Color32::WHITE, 0.05)
        } else {
            Color32::TRANSPARENT
        },
    );
    p.rect_stroke(
        rect,
        egui::CornerRadius::same(theme::RADIUS),
        Stroke::new(1.0_f32, stroke_c),
        egui::StrokeKind::Inside,
    );
    p.text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        egui::FontId::new(11.0, theme::bold_family()),
        text_c,
    );
    if enabled {
        resp.on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        resp
    }
}

/// Equal-width segmented `Zone` / `Line` pill in the fence form.
fn fence_kind_pill(
    ui: &mut egui::Ui,
    label: &str,
    on: bool,
    enabled: bool,
    width: f32,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(
        egui::vec2(width, 30.0),
        if enabled {
            Sense::click()
        } else {
            Sense::hover()
        },
    );
    let p = ui.painter();
    let fill = if on {
        theme::GREEN
    } else if enabled && resp.hovered() {
        theme::RAISED
    } else {
        theme::SURFACE_ALT
    };
    p.rect(
        rect,
        egui::CornerRadius::same(theme::RADIUS),
        fill,
        Stroke::new(1.0_f32, theme::BORDER),
        egui::StrokeKind::Inside,
    );
    p.text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        egui::FontId::new(11.0, theme::bold_family()),
        if on { Color32::BLACK } else { theme::MUTED },
    );
    if enabled {
        resp.on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        resp
    }
}

/// Tiny keep / drop / background review button under a learning candidate.
fn review_mini_button(ui: &mut egui::Ui, label: &str, color: Color32) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(29.0, 20.0), Sense::click());
    let p = ui.painter();
    p.rect_filled(
        rect,
        egui::CornerRadius::same(theme::RADIUS),
        if resp.hovered() {
            theme::tint(color, 0.22)
        } else {
            Color32::TRANSPARENT
        },
    );
    p.rect_stroke(
        rect,
        egui::CornerRadius::same(theme::RADIUS),
        Stroke::new(1.0_f32, theme::BORDER),
        egui::StrokeKind::Inside,
    );
    p.text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        egui::FontId::new(9.0, theme::bold_family()),
        color,
    );
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Model switcher chip used over the mosaic and on the Overview panel.
fn model_chip_button(ui: &mut egui::Ui, chip: &ModelChip, switching: bool) -> egui::Response {
    let (fill, stroke, fg) = if chip.active {
        let c = if switching {
            theme::AMBER
        } else {
            theme::GREEN
        };
        (c, Stroke::NONE, Color32::BLACK)
    } else {
        (
            Color32::TRANSPARENT,
            Stroke::new(1.0_f32, theme::BORDER),
            theme::MUTED,
        )
    };
    let resp = egui::Frame::new()
        .fill(fill)
        .stroke(stroke)
        .corner_radius(egui::CornerRadius::same(theme::RADIUS))
        .inner_margin(egui::Margin {
            left: 10,
            right: 10,
            top: 4,
            bottom: 4,
        })
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                ui.label(
                    RichText::new(&chip.label)
                        .family(theme::bold_family())
                        .size(11.0)
                        .color(fg),
                );
                if let Some(d) = chip.delta {
                    let sign = if d >= 0.0 { "+" } else { "" };
                    egui::Frame::new()
                        .fill(Color32::from_rgba_unmultiplied(0x22, 0xC5, 0x5E, 0x33))
                        .corner_radius(egui::CornerRadius::same(theme::RADIUS))
                        .inner_margin(egui::Margin {
                            left: 5,
                            right: 5,
                            top: 1,
                            bottom: 1,
                        })
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.x = 0.0;
                            ui.label(
                                RichText::new(format!("{sign}{:.1} mAP", d * 100.0))
                                    .family(theme::bold_family())
                                    .size(8.0)
                                    .color(theme::GREEN),
                            );
                        });
                }
            });
        })
        .response;
    let resp = resp
        .interact(Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    if !chip.active && resp.hovered() {
        ui.painter().rect_filled(
            resp.rect,
            egui::CornerRadius::same(theme::RADIUS),
            theme::tint(Color32::WHITE, 0.06),
        );
    }
    resp
}

/// Text action in the draw bar (`UNDO PT` / `SAVE` / `CANCEL`).
fn draw_bar_action(
    ui: &mut egui::Ui,
    label: &str,
    enabled: bool,
    color: Color32,
) -> egui::Response {
    let text = RichText::new(theme::tracked(label))
        .family(theme::bold_family())
        .size(10.0)
        .color(if enabled { color } else { theme::FAINT });
    if enabled {
        ui.add(egui::Label::new(text).sense(Sense::click()))
            .on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        ui.add(egui::Label::new(text))
    }
}

/// Single-line truncated, letter-spaced alert title galley.
fn alert_title_job(text: String, max_w: f32, color: Color32) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::simple_singleline(
        text,
        egui::FontId::new(10.0, theme::bold_family()),
        color,
    );
    job.wrap = egui::text::TextWrapping::truncate_at_width(max_w);
    job
}

/// Up to two lines of alert detail, elided with an ellipsis.
fn alert_detail_job(text: String, max_w: f32) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::simple(
        text,
        egui::FontId::new(11.0, egui::FontFamily::Proportional),
        theme::MUTED,
        max_w,
    );
    job.wrap = egui::text::TextWrapping {
        max_width: max_w,
        max_rows: 2,
        break_anywhere: true,
        overflow_character: Some('\u{2026}'),
    };
    job
}

fn fallback_model_chips(status: Option<&Value>) -> Vec<ModelChip> {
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
    error: Option<&str>,
) -> bool {
    let mut refresh_needed = false;
    if let Some(st) = status {
        set_active_breaches(state, st);
    }

    // Inline "Remove stream?" confirmation (reference confirmAction dialog).
    if let Some(cid) = state.confirm_remove {
        theme::card(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format!(
                        "Remove {}? This deletes its stream configuration.",
                        crate::cam_label(cid)
                    ))
                    .color(theme::AMBER)
                    .size(12.0),
                );
                if theme::outline_button(ui, "Confirm Remove").clicked() {
                    match api.delete_json(&format!("/api/streams/{cid}")) {
                        Ok(_) => {
                            ok_toast(state, format!("{} removed.", crate::cam_label(cid)));
                            state.confirm_remove = None;
                            refresh_needed = true;
                        }
                        Err(e) => err_toast(
                            state,
                            format!("Could not remove {}: {e}", crate::cam_label(cid)),
                        ),
                    }
                }
                if theme::link_button(ui, "Cancel", theme::MUTED).clicked() {
                    state.confirm_remove = None;
                }
            });
        });
        ui.add_space(6.0);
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
    let mut cam_ids: Vec<i64> = status
        .and_then(|s| s.pointer("/mosaic/ids"))
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_i64()).collect())
        .unwrap_or_default();
    if cam_ids.is_empty() {
        cam_ids = feeds.keys().copied().collect();
        cam_ids.sort_unstable();
    }

    // Right sidebar: Alert log, Virtual fences, Continuous learning.
    let side = egui::SidePanel::right("monitor_sidebar")
        .exact_width(344.0)
        .resizable(false)
        .frame(
            egui::Frame::new()
                .fill(theme::SURFACE)
                .inner_margin(egui::Margin::ZERO),
        )
        .show_inside(ui, |ui| {
            egui::ScrollArea::vertical()
                .id_salt("monitor_side_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    theme::section_header(ui, "Alert log");
                    theme::divider(ui);
                    refresh_needed |= monitor_alerts(ui, ctx, api, state, events);
                    theme::divider(ui);
                    theme::section_header(ui, "Virtual fences");
                    theme::divider(ui);
                    refresh_needed |= monitor_fences(ui, api, state, fences, &cam_ids, status);
                    theme::divider(ui);
                    theme::section_header(ui, "Continuous learning");
                    theme::divider(ui);
                    refresh_needed |= monitor_learning(ui, ctx, api, state, status, learn_pool);
                });
        });
    let side_rect = side.response.rect;
    ui.painter().vline(
        side_rect.left(),
        side_rect.y_range(),
        Stroke::new(1.0_f32, theme::BORDER),
    );

    let Some(status) = status else {
        refresh_needed |= crate::offline_card(ui, error);
        return refresh_needed;
    };

    refresh_needed |= monitor_layout_bar(
        ui,
        api,
        state,
        feeds,
        status,
        &cam_ids,
        &layout_mode,
        &mains,
    );
    ui.add_space(6.0);
    refresh_needed |= monitor_toolbar(ui, api, state, settings, status, &mains);
    refresh_needed |= monitor_stage(
        ui,
        ctx,
        api,
        state,
        feeds,
        textures,
        fences,
        settings,
        &cam_ids,
        &layout_mode,
        &mains,
    );
    if state.draft.active {
        refresh_needed |= monitor_draw_bar(ui, api, state, fences);
    }
    refresh_needed |= monitor_popups(
        ctx,
        api,
        state,
        Some(status),
        &cam_ids,
        &layout_mode,
        &mains,
    );
    refresh_needed
}

/// Alert-log section: ALL/ALARMS filter bar, ACK ALL, and the fixed-height
/// scrolling list of event rows.
fn monitor_alerts(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    api: &ApiClient,
    state: &mut UiState,
    events: Option<&Value>,
) -> bool {
    let mut refresh = false;
    let all: Vec<Value> = events
        .and_then(|v| v.get("events"))
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let pending_n = all.iter().filter(|e| event_pending(e)).count();

    egui::Frame::new()
        .fill(theme::SURFACE_ALT)
        .inner_margin(egui::Margin {
            left: 12,
            right: 8,
            top: 6,
            bottom: 6,
        })
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                if alert_filter_toggle(ui, "All", !state.monitor_alarms_only).clicked() {
                    state.monitor_alarms_only = false;
                }
                if alert_filter_toggle(ui, "Alarms", state.monitor_alarms_only).clicked() {
                    state.monitor_alarms_only = true;
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if pending_n > 0
                        && theme::link_button(ui, &format!("Ack all ({pending_n})"), theme::RED)
                            .clicked()
                    {
                        refresh |= ack_pending_rows(api, state, events);
                    }
                });
            });
        });

    let rows: Vec<Value> = all
        .iter()
        .filter(|e| {
            !state.monitor_alarms_only
                || !e["severity"]
                    .as_str()
                    .map(|s| s.eq_ignore_ascii_case("info"))
                    .unwrap_or(false)
        })
        .take(14)
        .cloned()
        .collect();

    let avail_w = ui.available_width();
    ui.allocate_ui_with_layout(
        egui::vec2(avail_w, 280.0),
        Layout::top_down(Align::Min),
        |ui| {
            egui::ScrollArea::vertical()
                .id_salt("monitor_alerts_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    if rows.is_empty() {
                        ui.add_space(30.0);
                        ui.vertical_centered(|ui| {
                            ui.label(
                                RichText::new(if state.monitor_alarms_only {
                                    "No alarms."
                                } else {
                                    "No alerts yet."
                                })
                                .size(12.0)
                                .color(theme::MUTED),
                            );
                        });
                    }
                    for (i, ev) in rows.iter().enumerate() {
                        if i > 0 {
                            theme::divider(ui);
                        }
                        let pending = event_pending(ev);
                        let acked = event_acknowledged(ev);
                        let col = alert_color(ev);
                        let sev = ev["severity"].as_str().unwrap_or("");
                        let bar_col = if sev.is_empty()
                            || sev.eq_ignore_ascii_case("info")
                            || sev.eq_ignore_ascii_case("normal")
                        {
                            Color32::TRANSPARENT
                        } else {
                            col
                        };
                        let icon_col = if sev.is_empty() { theme::MUTED } else { col };
                        let ev_id = ev["event_id"].as_str().unwrap_or("").to_string();
                        let acked_at = event_acked_at_secs(ev);
                        let cam = ev["cam_id"].as_i64().unwrap_or(0);
                        let title = alert_title(ev);
                        let detail = alert_detail(ev);
                        let time = hms(event_time_secs(ev));
                        let snap = crate::snapshot_url_for_event(ev);
                        let cat = ev["category"].as_str().unwrap_or("").to_string();
                        let fill = if pending {
                            theme::tint(theme::RED, 0.10)
                        } else {
                            Color32::TRANSPARENT
                        };
                        let row = egui::Frame::new()
                            .fill(fill)
                            .inner_margin(egui::Margin {
                                left: 10,
                                right: 10,
                                top: 7,
                                bottom: 7,
                            })
                            .show(ui, |ui| {
                                let inner_w = ui.available_width();
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 0.0;
                                    icons::icon(ui, alert_icon(&cat), 13.0, icon_col);
                                    ui.add_space(6.0);
                                    let cam_txt = crate::cam_label(cam);
                                    let cam_w = ui
                                        .painter()
                                        .layout_no_wrap(
                                            cam_txt.clone(),
                                            egui::FontId::new(11.0, theme::mono_bold_family()),
                                            theme::TEXT,
                                        )
                                        .size()
                                        .x;
                                    ui.label(
                                        RichText::new(cam_txt)
                                            .family(theme::mono_bold_family())
                                            .size(11.0)
                                            .color(theme::TEXT),
                                    );
                                    ui.add_space(7.0);
                                    let right_w = 50.0 + 6.0 + if pending { 42.0 } else { 22.0 };
                                    let title_max =
                                        (inner_w - 13.0 - 6.0 - cam_w - 7.0 - right_w).max(24.0);
                                    let (t_rect, _) = ui.allocate_exact_size(
                                        egui::vec2(title_max, 16.0),
                                        Sense::hover(),
                                    );
                                    let galley = ui.painter().layout_job(alert_title_job(
                                        theme::tracked(&title),
                                        title_max,
                                        col,
                                    ));
                                    let ty = t_rect.center().y - galley.size().y * 0.5;
                                    ui.painter()
                                        .galley(egui::pos2(t_rect.left(), ty), galley, col);
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.spacing_mut().item_spacing.x = 0.0;
                                        ui.add_space(8.0);
                                        if pending {
                                            if alert_ack_pill(ui).clicked() {
                                                match api.post_json(
                                                    &format!("/api/events/{ev_id}/ack"),
                                                    &json!({
                                                        "operator": state.ack_operator,
                                                        "note": state.ack_note
                                                    }),
                                                ) {
                                                    Ok(_) => {
                                                        ok_toast(state, "Event acknowledged");
                                                        refresh = true;
                                                    }
                                                    Err(e) => err_toast(state, e),
                                                }
                                            }
                                            ui.add_space(6.0);
                                        } else if acked {
                                            let ic =
                                                icons::icon(ui, Icon::Check, 12.0, theme::FAINT);
                                            if let Some(t) = acked_at {
                                                ic.on_hover_text(format!(
                                                    "Acknowledged {}",
                                                    hms(t)
                                                ));
                                            }
                                            ui.add_space(6.0);
                                        }
                                        ui.label(theme::data(time, 10.0, theme::MUTED));
                                    });
                                });
                                if !detail.is_empty() {
                                    ui.add_space(2.0);
                                    let dw = (inner_w - 19.0).max(40.0);
                                    let galley =
                                        ui.painter().layout_job(alert_detail_job(detail, dw));
                                    let h = galley.size().y;
                                    let (drect, _) = ui.allocate_exact_size(
                                        egui::vec2(inner_w, h),
                                        Sense::hover(),
                                    );
                                    ui.painter().galley(
                                        egui::pos2(drect.left() + 19.0, drect.top()),
                                        galley,
                                        theme::MUTED,
                                    );
                                }
                                if let Some(url) = snap.as_deref() {
                                    ui.add_space(6.0);
                                    ui.horizontal(|ui| {
                                        ui.add_space(19.0);
                                        let r = thumb(
                                            ui,
                                            ctx,
                                            api,
                                            state,
                                            url,
                                            egui::vec2(156.0, 88.0),
                                        );
                                        if r.clicked() {
                                            open_preview(
                                                ctx,
                                                api,
                                                state,
                                                url,
                                                url.rsplit('/').next().unwrap_or("snapshot"),
                                            );
                                        }
                                    });
                                }
                            })
                            .response;
                        if bar_col != Color32::TRANSPARENT {
                            let r = egui::Rect::from_min_size(
                                row.rect.min,
                                egui::vec2(3.0, row.rect.height()),
                            );
                            ui.painter().rect_filled(r, 0.0, bar_col);
                        }
                    }
                });
        },
    );
    refresh
}

/// Streams picker, per-camera action menu and their outside-click / Escape
/// dismissal (mirrors the header backend menu pattern).
fn monitor_popups(
    ctx: &egui::Context,
    api: &ApiClient,
    state: &mut UiState,
    status: Option<&Value>,
    cam_ids: &[i64],
    layout_mode: &str,
    mains: &[i64],
) -> bool {
    let mut refresh = false;
    let screen = ctx.screen_rect();

    // ── Streams picker ────────────────────────────────────────────────
    if let Some(pos) = state.streams_menu {
        let just_opened = state.streams_menu_just_opened;
        state.streams_menu_just_opened = false;
        let p = egui::pos2(
            pos.x.clamp(8.0, (screen.right() - 232.0).max(8.0)),
            pos.y.min((screen.bottom() - 340.0).max(8.0)),
        );
        let area = egui::Area::new(egui::Id::new("monitor_streams_menu"))
            .order(egui::Order::Foreground)
            .fixed_pos(p)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(Color32::from_rgb(0x1E, 0x29, 0x3B))
                    .stroke(Stroke::new(1.0_f32, theme::BORDER))
                    .corner_radius(egui::CornerRadius::same(theme::RADIUS))
                    .inner_margin(egui::Margin::same(4))
                    .show(ui, |ui| {
                        ui.set_min_width(214.0);
                        ui.spacing_mut().item_spacing.y = 2.0;
                        ui.label(
                            RichText::new(theme::tracked("Choose a camera"))
                                .family(theme::bold_family())
                                .size(10.0)
                                .color(theme::MUTED),
                        );
                        ui.add_space(2.0);
                        for &id in cam_ids {
                            let name = cam_display_name(status, id);
                            if monitor_menu_row(ui, Icon::Camera, theme::MUTED, &name, theme::TEXT)
                                .clicked()
                            {
                                state.streams_menu = None;
                                state.cam_menu = Some((id, p));
                                state.cam_menu_just_opened = true;
                            }
                        }
                    });
            });
        if state.streams_menu.is_some() {
            let pointer = ctx.input(|i| i.pointer.interact_pos());
            let over = pointer
                .map(|q| area.response.rect.contains(q))
                .unwrap_or(false);
            let pressed = ctx.input(|i| i.pointer.any_pressed());
            let escaped = ctx.input(|i| i.key_pressed(egui::Key::Escape));
            if escaped || (!just_opened && pressed && !over) {
                state.streams_menu = None;
            }
        }
    }

    // ── Per-camera action menu ─────────────────────────────────────────
    if let Some((id, pos)) = state.cam_menu {
        if !cam_ids.contains(&id) {
            state.cam_menu = None;
        } else {
            let just_opened = state.cam_menu_just_opened;
            state.cam_menu_just_opened = false;
            let p = egui::pos2(
                pos.x.clamp(8.0, (screen.right() - 232.0).max(8.0)),
                pos.y.min((screen.bottom() - 240.0).max(8.0)),
            );
            let mut action: Option<&'static str> = None;
            let area = egui::Area::new(egui::Id::new("monitor_cam_menu"))
                .order(egui::Order::Foreground)
                .fixed_pos(p)
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(Color32::from_rgb(0x1E, 0x29, 0x3B))
                        .stroke(Stroke::new(1.0_f32, theme::BORDER))
                        .corner_radius(egui::CornerRadius::same(theme::RADIUS))
                        .inner_margin(egui::Margin::same(4))
                        .show(ui, |ui| {
                            ui.set_min_width(214.0);
                            ui.spacing_mut().item_spacing.y = 2.0;
                            let head = cam_display_name(status, id);
                            ui.label(
                                RichText::new(theme::tracked(&head))
                                    .family(theme::bold_family())
                                    .size(10.0)
                                    .color(theme::MUTED),
                            );
                            ui.add_space(2.0);
                            if layout_mode == "focus" {
                                let pin_label = if mains.contains(&id) {
                                    "Remove from mains"
                                } else {
                                    "Show as main"
                                };
                                if monitor_menu_row(
                                    ui,
                                    Icon::Target,
                                    theme::MUTED,
                                    pin_label,
                                    theme::TEXT,
                                )
                                .clicked()
                                {
                                    action = Some("pin");
                                }
                                if monitor_menu_row(
                                    ui,
                                    Icon::Sync,
                                    theme::MUTED,
                                    "Reconnect",
                                    theme::TEXT,
                                )
                                .clicked()
                                {
                                    action = Some("reconnect");
                                }
                                ui.add_space(2.0);
                                theme::divider(ui);
                                ui.add_space(2.0);
                            }
                            if monitor_menu_row(
                                ui,
                                Icon::Trash,
                                theme::RED,
                                "Remove stream\u{2026}",
                                theme::RED,
                            )
                            .clicked()
                            {
                                action = Some("remove");
                            }
                        });
                });
            match action {
                Some("pin") => {
                    refresh |= toggle_pin(api, state, "focus", mains, id);
                    state.cam_menu = None;
                }
                Some("reconnect") => {
                    match api.post_json(&format!("/api/reconnect/{id}"), &json!({})) {
                        Ok(_) => {
                            ok_toast(
                                state,
                                format!("{} reconnect requested.", crate::cam_label(id)),
                            );
                            refresh = true;
                        }
                        Err(e) => err_toast(state, format!("Reconnect failed: {e}")),
                    }
                    state.cam_menu = None;
                }
                Some("remove") => {
                    state.confirm_remove = Some(id);
                    state.cam_menu = None;
                }
                _ => {
                    let pointer = ctx.input(|i| i.pointer.interact_pos());
                    let over = pointer
                        .map(|q| area.response.rect.contains(q))
                        .unwrap_or(false);
                    let pressed = ctx.input(|i| i.pointer.any_pressed());
                    let escaped = ctx.input(|i| i.key_pressed(egui::Key::Escape));
                    if escaped || (!just_opened && pressed && !over) {
                        state.cam_menu = None;
                    }
                }
            }
        }
    }
    refresh
}

/// Full-width single-line text field at 12px proportional.
fn full_text_edit(ui: &mut egui::Ui, value: &mut String, hint: &str) -> egui::Response {
    let w = ui.available_width();
    ui.allocate_ui_with_layout(
        egui::vec2(w, 24.0),
        Layout::left_to_right(Align::Center),
        |ui| {
            ui.add(
                egui::TextEdit::singleline(value)
                    .font(egui::FontId::new(12.0, egui::FontFamily::Proportional))
                    .hint_text(hint)
                    .desired_width(w),
            )
        },
    )
    .inner
}

fn target_label(t: &str) -> String {
    match t.trim().to_ascii_lowercase().as_str() {
        "" | "any" => "Any target".into(),
        "person" => "Person only".into(),
        "vehicle" => "Vehicle only".into(),
        other => other.to_string(),
    }
}

/// 30px outlined button placed in an equal-width split row.
fn side_button_in_row(
    ui: &mut egui::Ui,
    w: f32,
    label: &str,
    enabled: bool,
    accent: bool,
) -> egui::Response {
    ui.allocate_ui_with_layout(
        egui::vec2(w, 30.0),
        Layout::left_to_right(Align::Center),
        |ui| side_outline_button(ui, label, enabled, accent),
    )
    .inner
}

fn push_job_section(
    job: &mut egui::text::LayoutJob,
    text: &str,
    font: egui::FontId,
    color: Color32,
) {
    let start = job.text.len();
    job.text.push_str(text);
    let end = job.text.len();
    job.sections.push(egui::text::LayoutSection {
        leading_space: 0.0,
        byte_range: start..end,
        format: egui::text::TextFormat::simple(font, color),
    });
}

/// One-line rich label for a fence list row: `CAM-xx · label  zone  summary`.
fn fence_row_job(f: &Fence, summary: &str, max_w: f32) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::default();
    push_job_section(
        &mut job,
        &format!("{} ", crate::cam_label(f.cam_id)),
        egui::FontId::new(11.0, theme::mono_bold_family()),
        Color32::from_rgb(0x94, 0xA3, 0xB8),
    );
    let label = f.label.trim();
    if !label.is_empty() {
        push_job_section(
            &mut job,
            &format!("\u{00B7} {label} "),
            egui::FontId::new(11.0, egui::FontFamily::Proportional),
            theme::TEXT,
        );
    }
    let kind_txt = if f.kind == "line" {
        if f.points.len() > 2 {
            format!("line \u{00B7} {} seg", f.points.len() - 1)
        } else {
            "line".to_string()
        }
    } else {
        "zone".to_string()
    };
    push_job_section(
        &mut job,
        &kind_txt,
        egui::FontId::new(9.0, theme::bold_family()),
        theme::CYAN,
    );
    if !summary.is_empty() {
        push_job_section(
            &mut job,
            &format!("  {summary}"),
            egui::FontId::new(9.0, egui::FontFamily::Proportional),
            theme::MUTED,
        );
    }
    job.wrap = egui::text::TextWrapping::truncate_at_width(max_w);
    job
}

/// Virtual-fences sidebar section: draw/edit form, save / clear controls and
/// the configured-fence list.
fn monitor_fences(
    ui: &mut egui::Ui,
    api: &ApiClient,
    state: &mut UiState,
    fences: &[Fence],
    cam_ids: &[i64],
    status: Option<&Value>,
) -> bool {
    let _ = status;
    let mut refresh = false;
    let mut cams: Vec<i64> = cam_ids.to_vec();
    if cams.is_empty() {
        cams.push(state.draft.cam_id);
    }
    if !cams.contains(&state.draft.cam_id) {
        state.draft.cam_id = cams[0];
    }

    egui::Frame::new()
        .inner_margin(egui::Margin {
            left: 12,
            right: 12,
            top: 10,
            bottom: 12,
        })
        .show(ui, |ui| {
            // ── camera picker ─────────────────────────────────────────
            let cam_txt = crate::cam_label(state.draft.cam_id);
            ui.add_enabled_ui(!state.draft.active, |ui| {
                egui::ComboBox::from_id_salt("fence_cam")
                    .width(ui.available_width())
                    .selected_text(&cam_txt)
                    .show_ui(ui, |ui| {
                        for &c in &cams {
                            ui.selectable_value(
                                &mut state.draft.cam_id,
                                c,
                                crate::cam_label(c),
                            );
                        }
                    });
            });

            // ── zone / line kind pills ────────────────────────────────
            ui.add_space(8.0);
            let enabled_form = !state.draft.active;
            let half = ((ui.available_width() - 4.0) / 2.0).max(40.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let is_line = state.draft.kind == "line";
                if fence_kind_pill(ui, "Zone", !is_line, enabled_form, half).clicked()
                    && enabled_form
                {
                    state.draft.kind = "polygon".into();
                }
                if fence_kind_pill(ui, "Line", is_line, enabled_form, half).clicked()
                    && enabled_form
                {
                    state.draft.kind = "line".into();
                }
            });

            // ── targets ───────────────────────────────────────────────
            ui.add_space(8.0);
            theme::field_label(ui, "Targets");
            ui.add_space(3.0);
            let targets_txt = target_label(&state.draft.targets);
            egui::ComboBox::from_id_salt("fence_targets")
                .width(ui.available_width())
                .selected_text(targets_txt)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut state.draft.targets, "any".into(), "Any target");
                    ui.selectable_value(
                        &mut state.draft.targets,
                        "person".into(),
                        "Person only",
                    );
                    ui.selectable_value(
                        &mut state.draft.targets,
                        "vehicle".into(),
                        "Vehicle only",
                    );
                });

            // ── line-only direction ───────────────────────────────────
            let is_line = state.draft.kind == "line";
            if is_line {
                ui.add_space(8.0);
                theme::field_label(ui, "Direction");
                ui.add_space(3.0);
                let dir_txt = match state.draft.direction.as_str() {
                    "a2b" => "Cross A \u{2192} B",
                    "b2a" => "Cross B \u{2192} A",
                    _ => "Cross either way",
                };
                egui::ComboBox::from_id_salt("fence_dir2")
                    .width(ui.available_width())
                    .selected_text(dir_txt)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut state.draft.direction,
                            "both".into(),
                            "Cross either way",
                        );
                        ui.selectable_value(
                            &mut state.draft.direction,
                            "a2b".into(),
                            "Cross A \u{2192} B",
                        );
                        ui.selectable_value(
                            &mut state.draft.direction,
                            "b2a".into(),
                            "Cross B \u{2192} A",
                        );
                    });
            }

            // ── label + severity ──────────────────────────────────────
            ui.add_space(8.0);
            theme::field_label(ui, "Label");
            ui.add_space(3.0);
            full_text_edit(ui, &mut state.draft.label, "label (optional)");
            ui.add_space(8.0);
            const SEVS: [&str; 5] = ["Info", "Low", "Medium", "High", "Critical"];
            if let Some(c) = SEVS
                .iter()
                .find(|s| s.eq_ignore_ascii_case(state.draft.severity.trim()))
            {
                state.draft.severity = (*c).to_string();
            } else {
                state.draft.severity = "Critical".into();
            }
            theme::field_label(ui, "Severity");
            ui.add_space(3.0);
            let sev_txt = format!("{} alert", state.draft.severity);
            egui::ComboBox::from_id_salt("fence_sev2")
                .width(ui.available_width())
                .selected_text(sev_txt)
                .show_ui(ui, |ui| {
                    for s in SEVS {
                        ui.selectable_value(
                            &mut state.draft.severity,
                            s.to_string(),
                            format!("{s} alert"),
                        );
                    }
                });

            // ── loiter (zone) / inbound + follow (line) ───────────────
            if is_line {
                ui.add_space(8.0);
                theme::field_label(ui, "Inbound");
                ui.add_space(3.0);
                let inb_txt = match state.draft.inbound.as_str() {
                    "a2b" => "Inbound = A \u{2192} B",
                    "b2a" => "Inbound = B \u{2192} A",
                    _ => "Inbound: not set",
                };
                egui::ComboBox::from_id_salt("fence_inbound2")
                    .width(ui.available_width())
                    .selected_text(inb_txt)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut state.draft.inbound,
                            String::new(),
                            "Inbound: not set",
                        );
                        ui.selectable_value(
                            &mut state.draft.inbound,
                            "a2b".into(),
                            "Inbound = A \u{2192} B",
                        );
                        ui.selectable_value(
                            &mut state.draft.inbound,
                            "b2a".into(),
                            "Inbound = B \u{2192} A",
                        );
                    });
                ui.add_space(8.0);
                theme::field_label(ui, "Flag close-following within (seconds)");
                ui.add_space(3.0);
                ui.add(
                    egui::DragValue::new(&mut state.draft.follow_window_s)
                        .range(0.0..=600.0)
                        .speed(0.5),
                );
                ui.add_space(3.0);
                ui.label(
                    RichText::new(
                        "Flags a second crosser right behind the first. It reports a pattern, \
                         not a verdict \u{2014} expect it to fire where people legitimately pass in pairs.",
                    )
                    .size(9.0)
                    .color(theme::MUTED),
                );
            } else {
                ui.add_space(8.0);
                theme::field_label(ui, "Loiter alert after (seconds)");
                ui.add_space(3.0);
                ui.add(
                    egui::DragValue::new(&mut state.draft.loiter_after_s)
                        .range(0.0..=86400.0)
                        .speed(1.0),
                );
            }

            // ── arming window ─────────────────────────────────────────
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                let gap = 6.0;
                let half = ((ui.available_width() - gap) / 2.0).max(40.0);
                ui.spacing_mut().item_spacing.x = gap;
                ui.vertical(|ui| {
                    ui.set_width(half);
                    theme::field_label(ui, "Armed from");
                    ui.add_space(3.0);
                    ui.allocate_ui_with_layout(
                        egui::vec2(half, 24.0),
                        Layout::left_to_right(Align::Center),
                        |ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut state.draft.armed_from)
                                    .font(egui::FontId::new(12.0, egui::FontFamily::Proportional))
                                    .hint_text("HH:MM")
                                    .desired_width(half)
                                    .char_limit(5),
                            );
                        },
                    );
                });
                ui.vertical(|ui| {
                    ui.set_width(half);
                    theme::field_label(ui, "Armed to");
                    ui.add_space(3.0);
                    ui.allocate_ui_with_layout(
                        egui::vec2(half, 24.0),
                        Layout::left_to_right(Align::Center),
                        |ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut state.draft.armed_to)
                                    .font(egui::FontId::new(12.0, egui::FontFamily::Proportional))
                                    .hint_text("HH:MM")
                                    .desired_width(half)
                                    .char_limit(5),
                            );
                        },
                    );
                });
            });
            ui.add_space(3.0);
            ui.label(
                RichText::new("Leave both blank to keep the fence armed always.")
                    .size(9.0)
                    .color(theme::MUTED),
            );
            if let Some(err) = fence_settings_error(&state.draft) {
                ui.add_space(3.0);
                ui.label(RichText::new(err).size(10.0).color(theme::RED));
            }

            // ── draw / clear row ──────────────────────────────────────
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                let half = ((ui.available_width() - 5.0) / 2.0).max(40.0);
                let active_now = state.draft.active;
                let draw_label = if active_now { "Drawing\u{2026}" } else { "Draw" };
                if !active_now && side_button_in_row(ui, half, draw_label, true, false).clicked()
                {
                    state.draft.active = true;
                    state.editing_fence_id = None;
                    state.draft.points.clear();
                }
                if active_now {
                    side_button_in_row(ui, half, draw_label, false, true);
                } else if side_button_in_row(ui, half, "Clear cam", true, false).clicked() {
                    state.confirm_clear_fences_cam = Some(state.draft.cam_id);
                }
            });

            // ── clear-cam confirmation ────────────────────────────────
            if let Some(cam) = state.confirm_clear_fences_cam {
                let any_on_cam = fences.iter().any(|f| f.cam_id == cam);
                if !any_on_cam {
                    state.confirm_clear_fences_cam = None;
                } else {
                    ui.add_space(8.0);
                    theme::card(ui, |ui| {
                        ui.label(
                            RichText::new(theme::tracked("Clear fences"))
                                .family(theme::bold_family())
                                .size(10.0)
                                .color(theme::TEXT),
                        );
                        ui.add_space(2.0);
                        ui.label(
                            RichText::new(format!(
                                "Remove all fences on {}?",
                                crate::cam_label(cam)
                            ))
                            .size(11.5)
                            .color(theme::TEXT),
                        );
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 14.0;
                            if theme::link_button(ui, "Cancel", theme::MUTED).clicked() {
                                state.confirm_clear_fences_cam = None;
                            }
                            if theme::link_button(ui, "Clear", theme::RED).clicked() {
                                let kept: Vec<Value> = fence_values(fences)
                                    .into_iter()
                                    .filter(|v| {
                                        v.get("cam_id").and_then(|c| c.as_i64()) != Some(cam)
                                    })
                                    .collect();
                                if post_fences(
                                    api,
                                    state,
                                    &json!({ "fences": kept }),
                                    "Fences cleared",
                                ) {
                                    refresh = true;
                                }
                                let removed: Vec<String> = fences
                                    .iter()
                                    .filter(|f| f.cam_id == cam)
                                    .map(|f| f.id.clone())
                                    .collect();
                                if let Some(e) = &state.editing_fence_id {
                                    if removed.contains(e) {
                                        state.editing_fence_id = None;
                                    }
                                }
                                if let Some(s) = &state.selected_fence_id {
                                    if removed.contains(s) {
                                        state.selected_fence_id = None;
                                    }
                                }
                                state.confirm_clear_fences_cam = None;
                            }
                        });
                    });
                }
            }

            // ── save / cancel row while armed ─────────────────────────
            if state.draft.active {
                ui.add_space(6.0);
                let need = if is_line { 2 } else { 3 };
                let can_save = state.draft.points.len() >= need
                    && fence_settings_error(&state.draft).is_none();
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    let half = ((ui.available_width() - 5.0) / 2.0).max(40.0);
                    let save_label = if state.editing_fence_id.is_some() {
                        "Save edit"
                    } else {
                        "Save"
                    };
                    if side_button_in_row(
                        ui,
                        half,
                        save_label,
                        can_save,
                        state.editing_fence_id.is_some(),
                    )
                    .clicked()
                        && can_save
                    {
                        refresh |= save_fences(api, fences, state);
                    }
                    if side_button_in_row(ui, half, "Cancel", true, false).clicked() {
                        state.draft.points.clear();
                        state.draft.active = false;
                        state.editing_fence_id = None;
                        state.selected_fence_id = None;
                        fence_reset_settings(state);
                    }
                });
            }
            if let Some(eid) = &state.editing_fence_id {
                ui.add_space(6.0);
                theme::status_badge(ui, &format!("EDITING {eid}"), theme::AMBER);
            }

            // ── configured fence list ─────────────────────────────────
            ui.add_space(10.0);
            if fences.is_empty() {
                ui.add_space(10.0);
                ui.label(
                    RichText::new("No fences yet.")
                        .size(11.0)
                        .color(theme::MUTED),
                );
                ui.add_space(10.0);
            }
            for f in fences {
                let breaching = state.active_breaches.get(&f.id).copied().unwrap_or(false);
                let row_fill = if breaching {
                    Color32::from_rgba_unmultiplied(0xEF, 0x44, 0x44, 0x22)
                } else {
                    Color32::TRANSPARENT
                };
                let selected = state.selected_fence_id.as_deref() == Some(f.id.as_str());
                let summary = fence_settings_summary(f);
                egui::Frame::new()
                    .fill(row_fill)
                    .inner_margin(egui::Margin {
                        left: 0,
                        right: 0,
                        top: 4,
                        bottom: 4,
                    })
                    .show(ui, |ui| {
                        let inner_w = ui.available_width();
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 0.0;
                            let mut enabled = f.enabled;
                            if ui.add(egui::Checkbox::without_text(&mut enabled)).changed() {
                                let payload =
                                    fence_toggle_payload(&fence_values(fences), &f.id, enabled);
                                if post_fences(
                                    api,
                                    state,
                                    &payload,
                                    if enabled {
                                        "Fence enabled"
                                    } else {
                                        "Fence disabled"
                                    },
                                ) {
                                    refresh = true;
                                }
                            }
                            ui.add_space(2.0);
                            let right_w = 26.0 + 6.0 + 52.0;
                            let label_w = (inner_w - 26.0 - 2.0 - right_w).max(40.0);
                            let job = fence_row_job(f, &summary, label_w);
                            let (lrect, lresp) = ui.allocate_exact_size(
                                egui::vec2(label_w, 18.0),
                                if state.draft.active {
                                    Sense::hover()
                                } else {
                                    Sense::click()
                                },
                            );
                            let galley = ui.painter().layout_job(job);
                            let ly = lrect.center().y - galley.size().y * 0.5;
                            ui.painter()
                                .galley(egui::pos2(lrect.left(), ly), galley, theme::TEXT);
                            let lresp = if state.draft.active {
                                lresp
                            } else {
                                lresp
                                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                                    .on_hover_text("Load into editor")
                            };
                            if !state.draft.active && lresp.clicked() {
                                load_fence_into_draft(state, f);
                                ok_toast(
                                    state,
                                    "Fence loaded into editor \u{2014} Save Fence writes it back",
                                );
                            }
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.spacing_mut().item_spacing.x = 0.0;
                                if theme::icon_button(
                                    ui,
                                    Icon::Close,
                                    14.0,
                                    theme::MUTED,
                                    "Delete",
                                )
                                .clicked()
                                {
                                    match api.delete_json(&format!("/api/fences/{}", f.id)) {
                                        Ok(_) => {
                                            ok_toast(state, "Fence deleted");
                                            if state.editing_fence_id.as_deref()
                                                == Some(f.id.as_str())
                                            {
                                                state.editing_fence_id = None;
                                            }
                                            if state.selected_fence_id.as_deref()
                                                == Some(f.id.as_str())
                                            {
                                                state.selected_fence_id = None;
                                            }
                                            refresh = true;
                                        }
                                        Err(e) => err_toast(state, e),
                                    }
                                }
                                ui.add_space(4.0);
                                if theme::link_button(
                                    ui,
                                    if selected { "Hide" } else { "Inspect" },
                                    theme::MUTED,
                                )
                                .clicked()
                                {
                                    state.selected_fence_id = if selected {
                                        None
                                    } else {
                                        Some(f.id.clone())
                                    };
                                }
                            });
                        });
                    });
                theme::divider(ui);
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
                                    .family(egui::FontFamily::Monospace)
                                    .size(10.5)
                                    .color(theme::MUTED),
                            );
                        });
                    theme::divider(ui);
                }
            }
        });
    refresh
}

/// `POST /api/learn/review` for one candidate; errors are toasted, not
/// optimistically removed (the next poll drops it once the server agrees).
fn review_candidate(api: &ApiClient, state: &mut UiState, id: &str, verdict: &str) -> bool {
    match api.post_json(
        "/api/learn/review",
        &json!({ "id": id, "verdict": verdict }),
    ) {
        Ok(_) => true,
        Err(e) => {
            err_toast(state, format!("Review not saved: {e}"));
            false
        }
    }
}

/// Continuous-learning sidebar section: harvester stats, candidate strip with
/// keep / drop / background review, retrain triggers, calibration and status.
fn monitor_learning(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    api: &ApiClient,
    state: &mut UiState,
    status: Option<&Value>,
    learn_pool: Option<&Value>,
) -> bool {
    let mut refresh = false;
    if status
        .and_then(|s| s.pointer("/learning/enabled"))
        .and_then(|v| v.as_bool())
        == Some(false)
    {
        ui.add_space(12.0);
        ui.horizontal(|ui| {
            ui.add_space(16.0);
            ui.label(
                RichText::new("Continuous learning is disabled on the server.")
                    .size(11.0)
                    .color(theme::MUTED),
            );
        });
        ui.add_space(12.0);
        return false;
    }
    egui::Frame::new()
        .inner_margin(egui::Margin {
            left: 14,
            right: 12,
            top: 8,
            bottom: 12,
        })
        .show(ui, |ui| {
            let harv = status.and_then(|s| s.pointer("/learning/harvester"));
            let last = status.and_then(|s| s.pointer("/learning/last_train")).filter(|v| v.is_object());
            let running = last
                .and_then(|l| l.get("state"))
                .and_then(|v| v.as_str())
                == Some("running");
            let counts = learn_pool.and_then(|p| p.get("counts"));
            let harvested = harv
                .and_then(|h| h.get("harvested"))
                .and_then(|v| v.as_u64())
                .or_else(|| {
                    counts
                        .and_then(|c| c.get("pending"))
                        .and_then(|v| v.as_u64())
                })
                .unwrap_or(0);
            let pending = counts
                .and_then(|c| c.get("pending"))
                .and_then(|v| v.as_u64())
                .or_else(|| {
                    harv.and_then(|h| h.get("pending"))
                        .and_then(|v| v.as_u64())
                })
                .unwrap_or(0);
            let kept = harv
                .and_then(|h| h.get("kept"))
                .and_then(|v| v.as_u64())
                .or_else(|| {
                    counts
                        .and_then(|c| c.get("keep"))
                        .and_then(|v| v.as_u64())
                })
                .unwrap_or(0);
            let dropped = counts
                .and_then(|c| c.get("drop"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let mut stats = format!(
                "harvested {harvested} \u{00B7} pending {pending} \u{00B7} kept {kept} \u{00B7} dropped {dropped}"
            );
            if let Some(rate) = status
                .and_then(|s| s.pointer("/learning/rate_per_min"))
                .and_then(|v| v.as_f64())
            {
                stats.push_str(&format!(" \u{00B7} {rate:.0}/min"));
            }
            ui.label(
                RichText::new(stats)
                    .family(egui::FontFamily::Monospace)
                    .size(10.5)
                    .color(theme::MUTED),
            );

            // ── candidate strip ───────────────────────────────────────
            ui.add_space(8.0);
            let candidates: Vec<Value> = learn_pool
                .and_then(|p| p.get("items"))
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter(|it| {
                            let v = it
                                .get("verdict")
                                .and_then(|x| x.as_str())
                                .unwrap_or("pending");
                            v.is_empty() || v == "pending"
                        })
                        .take(20)
                        .cloned()
                        .collect()
                })
                .unwrap_or_default();
            if learn_pool.is_none() {
                ui.label(
                    RichText::new("loading candidates\u{2026}")
                        .size(11.0)
                        .color(theme::MUTED),
                );
            } else if candidates.is_empty() {
                ui.label(
                    RichText::new("No candidates to review.")
                        .size(11.0)
                        .color(theme::MUTED),
                );
            } else {
                let avail_w = ui.available_width();
                ui.allocate_ui_with_layout(
                    egui::vec2(avail_w, 92.0),
                    Layout::left_to_right(Align::Center),
                    |ui| {
                        egui::ScrollArea::horizontal()
                            .id_salt("learn_strip")
                            .scroll_bar_visibility(
                                egui::containers::scroll_area::ScrollBarVisibility::AlwaysHidden,
                            )
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 6.0;
                                    for it in &candidates {
                                        let id = it
                                            .get("id")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("")
                                            .to_string();
                                        if id.is_empty() {
                                            continue;
                                        }
                                        let url = format!("/learn/thumb/{id}.jpg");
                                        ui.vertical(|ui| {
                                            ui.spacing_mut().item_spacing.y = 2.0;
                                            let r = thumb(
                                                ui,
                                                ctx,
                                                api,
                                                state,
                                                &url,
                                                egui::vec2(92.0, 58.0),
                                            );
                                            if r.clicked() {
                                                open_preview(ctx, api, state, &url, &id);
                                            }
                                            ui.horizontal(|ui| {
                                                ui.spacing_mut().item_spacing.x = 2.5;
                                                if review_mini_button(ui, "K", theme::GREEN)
                                                    .clicked()
                                                {
                                                    refresh |= review_candidate(
                                                        api, state, &id, "keep",
                                                    );
                                                }
                                                if review_mini_button(ui, "D", theme::RED)
                                                    .clicked()
                                                {
                                                    refresh |= review_candidate(
                                                        api, state, &id, "drop",
                                                    );
                                                }
                                                if review_mini_button(ui, "B", theme::CYAN)
                                                    .clicked()
                                                {
                                                    refresh |= review_candidate(
                                                        api,
                                                        state,
                                                        &id,
                                                        "background",
                                                    );
                                                }
                                            });
                                        });
                                    }
                                });
                            });
                    },
                );
            }

            // ── build set / retrain ───────────────────────────────────
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                let half = ((ui.available_width() - 5.0) / 2.0).max(40.0);
                if side_button_in_row(ui, half, "Build set (dry-run)", !running, false).clicked()
                    && !running
                {
                    state.retrain_mode = "detector".into();
                    state.retrain_dry_run = true;
                    state.confirm_retrain = true;
                }
                if side_button_in_row(ui, half, "Retrain", !running, false).clicked() && !running {
                    state.retrain_mode = "detector".into();
                    state.retrain_dry_run = false;
                    state.confirm_retrain = true;
                }
            });
            if let Some(lt) = last {
                let msg = train_message(lt);
                if !msg.is_empty() {
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(msg)
                            .family(egui::FontFamily::Monospace)
                            .size(10.0)
                            .color(theme::MUTED),
                    );
                }
            }

        });
    refresh |= retrain_confirm_window(ctx, api, state);
    refresh
}

/// Per-camera condition readout: prefers the live WebSocket meta, falls back
/// to the `/status.meta[cam]` JSON snapshot.
fn cam_condition(
    status: &Value,
    feeds: &HashMap<i64, CameraFeed>,
    id: i64,
) -> (String, bool, bool, i64, i64) {
    let breach = status_cam_breaching(status, id);
    if let Some(meta) = feeds.get(&id).and_then(|f| f.meta.as_ref()) {
        let level = if meta.risk.level.is_empty() {
            "Normal".to_string()
        } else {
            meta.risk.level.clone()
        };
        let weapon = !meta.weapons.is_empty() || meta.risk.weapon;
        let persons = meta.detections.iter().filter(|d| d.class_id == 0).count() as i64;
        let vehicles = meta
            .detections
            .iter()
            .filter(|d| matches!(d.class_id, 2 | 3 | 5 | 7))
            .count() as i64;
        return (level, weapon, breach, persons, vehicles);
    }
    if let Some(m) = status.get("meta").and_then(|mm| mm.get(id.to_string())) {
        let level = m
            .pointer("/risk/level")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .or_else(|| m.get("level").and_then(|v| v.as_str()))
            .unwrap_or("Normal")
            .to_string();
        let weapon = m
            .pointer("/risk/weapon")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
            || m.pointer("/risk/armed")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
            || m.get("weapons")
                .and_then(|v| v.as_array())
                .map(|a| !a.is_empty())
                .unwrap_or(false)
            || m.get("weapon").and_then(|v| v.as_bool()).unwrap_or(false)
            || m.get("armed").and_then(|v| v.as_bool()).unwrap_or(false);
        let persons = m.get("persons").and_then(|v| v.as_i64()).unwrap_or(0);
        let vehicles = m.get("vehicles").and_then(|v| v.as_i64()).unwrap_or(0);
        return (level, weapon, breach, persons, vehicles);
    }
    ("Normal".into(), false, breach, 0, 0)
}

/// Bordered `Streams` button at the end of the Monitor layout bar.
fn streams_button(ui: &mut egui::Ui) -> egui::Response {
    let resp = egui::Frame::new()
        .fill(Color32::TRANSPARENT)
        .stroke(Stroke::new(1.0_f32, theme::BORDER))
        .corner_radius(egui::CornerRadius::same(theme::RADIUS))
        .inner_margin(egui::Margin {
            left: 10,
            right: 10,
            top: 3,
            bottom: 3,
        })
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                icons::icon(ui, Icon::Camera, 15.0, theme::MUTED);
                ui.label(RichText::new("Streams").size(11.0).color(theme::MUTED));
            });
        })
        .response;
    let resp = resp
        .interact(Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text("Stream actions (or right-click a camera tile)");
    if resp.hovered() {
        ui.painter().rect_filled(
            resp.rect,
            egui::CornerRadius::same(theme::RADIUS),
            theme::tint(Color32::WHITE, 0.06),
        );
    }
    resp
}

/// 42px layout bar above the mosaic: LAYOUT label, Grid/Focus, mains strip
/// (focus mode), Streams button and per-camera condition readouts.
#[allow(clippy::too_many_arguments)]
fn monitor_layout_bar(
    ui: &mut egui::Ui,
    api: &ApiClient,
    state: &mut UiState,
    feeds: &HashMap<i64, CameraFeed>,
    status: &Value,
    cam_ids: &[i64],
    layout_mode: &str,
    mains: &[i64],
) -> bool {
    let mut refresh = false;
    let w = ui.available_width();
    let frame = egui::Frame::new()
        .fill(theme::SURFACE)
        .inner_margin(egui::Margin::ZERO)
        .show(ui, |ui| {
            ui.set_width(w);
            ui.allocate_ui_with_layout(
                egui::vec2(w, 42.0),
                Layout::left_to_right(Align::Center),
                |ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;
                    ui.add_space(10.0);
                    ui.label(
                        RichText::new(theme::tracked("Layout"))
                            .family(theme::bold_family())
                            .size(9.0)
                            .color(theme::FAINT),
                    );
                    ui.add_space(8.0);
                    if theme::seg(ui, "Grid", layout_mode == "grid", theme::GREEN).clicked() {
                        refresh |= apply_layout(api, state, "grid", &[]);
                    }
                    ui.add_space(4.0);
                    let focus_mains: Vec<i64> = if mains.is_empty() {
                        cam_ids.iter().copied().take(4).collect()
                    } else {
                        mains.to_vec()
                    };
                    if theme::seg(ui, "Focus", layout_mode == "focus", theme::GREEN).clicked() {
                        refresh |= apply_layout(api, state, "focus", &focus_mains);
                    }
                    if layout_mode == "focus" {
                        ui.add_space(10.0);
                        ui.label(RichText::new("mains").size(10.0).color(theme::MUTED));
                        ui.add_space(6.0);
                        let strip_w = (ui.available_width() - 160.0).clamp(0.0, 230.0);
                        let m = mains.to_vec();
                        ui.allocate_ui_with_layout(
                            egui::vec2(strip_w, 26.0),
                            Layout::left_to_right(Align::Center),
                            |ui| {
                                egui::ScrollArea::horizontal()
                                    .id_salt("mains_strip")
                                    .scroll_bar_visibility(
                                        egui::containers::scroll_area::ScrollBarVisibility::AlwaysHidden,
                                    )
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 4.0;
                                            for &id in cam_ids {
                                                if theme::seg(
                                                    ui,
                                                    &crate::cam_label(id),
                                                    m.contains(&id),
                                                    theme::CYAN,
                                                )
                                                .clicked()
                                                {
                                                    refresh |=
                                                        toggle_pin(api, state, "focus", &m, id);
                                                }
                                            }
                                        });
                                    });
                            },
                        );
                    }
                    // Right group: Streams button then condition chips.
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 0.0;
                        if !cam_ids.is_empty() {
                            let btn = streams_button(ui);
                            if btn.clicked() {
                                state.cam_menu = None;
                                state.streams_menu = Some(btn.rect.right_bottom());
                                state.streams_menu_just_opened = true;
                            }
                            let mut budget = ui.available_width() - 8.0;
                            for &id in cam_ids.iter().take(12).rev() {
                                if budget < 44.0 {
                                    break;
                                }
                                ui.add_space(4.0);
                                let (level, weapon, breach, persons, vehicles) =
                                    cam_condition(status, feeds, id);
                                let resp = cam_readout_chip(
                                    ui, id, &level, weapon, breach, persons, vehicles,
                                );
                                budget -= 46.0;
                                if resp.clicked() || resp.secondary_clicked() {
                                    let pos = resp
                                        .interact_pointer_pos()
                                        .unwrap_or(resp.rect.left_bottom());
                                    state.streams_menu = None;
                                    state.cam_menu = Some((id, pos));
                                    state.cam_menu_just_opened = true;
                                }
                            }
                        }
                    });
                },
            );
        });
    let r = frame.response.rect;
    ui.painter()
        .hline(r.x_range(), r.bottom(), Stroke::new(1.0_f32, theme::BORDER));
    refresh
}

/// Slim toolbar under the layout bar: overlay/layer toggles, Draw Fence and
/// the inline model switcher chips.
fn monitor_toolbar(
    ui: &mut egui::Ui,
    api: &ApiClient,
    state: &mut UiState,
    settings: &mut ClientSettings,
    status: &Value,
    mains: &[i64],
) -> bool {
    let mut refresh = false;
    egui::Frame::new()
        .fill(theme::BG)
        .inner_margin(egui::Margin {
            left: 12,
            right: 12,
            top: 0,
            bottom: 6,
        })
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                ui.checkbox(&mut settings.show_fences, "Fences");
                ui.checkbox(&mut settings.show_trails, "Trails");
                ui.checkbox(&mut settings.show_skeletons, "Skeletons");
                if theme::seg(ui, "Draw Fence", state.draft.active, theme::AMBER).clicked() {
                    state.draft.active = !state.draft.active;
                    if !state.draft.active {
                        state.draft.points.clear();
                        state.editing_fence_id = None;
                    }
                }
                ui.label(
                    RichText::new(format!("pinned {}/4", mains.len()))
                        .family(egui::FontFamily::Monospace)
                        .size(10.5)
                        .color(theme::MUTED),
                );
            });
            ui.add_space(2.0);
            refresh_cached_models(api, state);
            let mut chips = match &state.cached_models {
                Some(m) => model_chips(m),
                None => Vec::new(),
            };
            if chips.is_empty() {
                chips = fallback_model_chips(Some(status));
            }
            let switching = state
                .cached_models
                .as_ref()
                .and_then(|m| m.get("switching"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
                || status
                    .get("switching")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
            if !chips.is_empty() {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    ui.label(
                        RichText::new(theme::tracked("Model"))
                            .family(theme::bold_family())
                            .size(9.0)
                            .color(theme::MUTED),
                    );
                    for chip in &chips {
                        if model_chip_button(ui, chip, switching).clicked() && !chip.active {
                            match api.post_json("/api/switch-model", &chip.body) {
                                Ok(_) => {
                                    state.cached_models_at = None;
                                    refresh = true;
                                }
                                Err(e) => err_toast(state, format!("Switch failed: {e}")),
                            }
                        }
                    }
                });
            }
        });
    refresh
}

/// Mosaic stage: dark canvas with the per-tile focus/grid layout.
#[allow(clippy::too_many_arguments)]
fn monitor_stage(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    api: &ApiClient,
    state: &mut UiState,
    feeds: &HashMap<i64, CameraFeed>,
    textures: &mut HashMap<i64, TextureHandle>,
    fences: &[Fence],
    settings: &mut ClientSettings,
    cam_ids: &[i64],
    layout_mode: &str,
    mains: &[i64],
) -> bool {
    let mut refresh_needed = false;
    let bar_h = if state.draft.active { 46.0 } else { 0.0 };
    let stage_w = ui.available_width();
    let stage_h = (ui.available_height() - bar_h).max(120.0);
    let tiles_present = cam_ids.iter().any(|c| feeds.contains_key(c));
    ui.allocate_ui_with_layout(
        egui::vec2(stage_w, stage_h),
        Layout::top_down(Align::Min),
        |ui| {
            egui::Frame::new()
                .fill(theme::STAGE_BG)
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    if feeds.is_empty() || !tiles_present {
                        ui.vertical_centered(|ui| {
                            ui.add_space((ui.available_height() * 0.5 - 70.0).max(24.0));
                            icons::icon(ui, Icon::CameraOff, 34.0, theme::MUTED);
                            ui.add_space(12.0);
                            ui.label(
                                RichText::new("No cameras streaming yet.")
                                    .size(13.0)
                                    .color(theme::MUTED),
                            );
                            ui.add_space(6.0);
                            ui.label(
                                RichText::new(
                                    "Start the IBVAP server, then a phone or replay feed.",
                                )
                                .size(11.0)
                                .color(theme::MUTED),
                            );
                        });
                        return;
                    }
                    egui::ScrollArea::vertical()
                        .id_salt("mosaic_stage_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            let gap = 6.0_f32;
                            let header_h = 24.0_f32;
                            let avail_w = ui.available_width();
                            let focus_ids: Vec<i64> = mains
                                .iter()
                                .copied()
                                .filter(|c| feeds.contains_key(c))
                                .collect();
                            if layout_mode == "focus" && !focus_ids.is_empty() {
                                let main_ids = focus_ids;
                                let rest_ids: Vec<i64> = cam_ids
                                    .iter()
                                    .copied()
                                    .filter(|c| feeds.contains_key(c) && !main_ids.contains(c))
                                    .collect();
                                let strip_w = if rest_ids.is_empty() { 0.0 } else { 190.0 };
                                let main_w = (avail_w - strip_w - 12.0).max(260.0);
                                let mcols = if main_ids.len() <= 1 { 1 } else { 2 };
                                let cw = ((main_w - gap * (mcols as f32 - 1.0)) / mcols as f32)
                                    .max(120.0);
                                let ch = cw * 9.0 / 16.0 + header_h;
                                ui.horizontal_top(|ui| {
                                    ui.spacing_mut().item_spacing.x = gap;
                                    ui.vertical(|ui| {
                                        ui.set_width(main_w);
                                        ui.set_max_width(main_w);
                                        ui.spacing_mut().item_spacing.y = gap;
                                        for row in main_ids.chunks(mcols) {
                                            ui.horizontal_top(|ui| {
                                                ui.spacing_mut().item_spacing.x = gap;
                                                for cid in row {
                                                    let feed = feeds.get(cid);
                                                    ui.allocate_ui_with_layout(
                                                        egui::vec2(cw, ch),
                                                        Layout::top_down(Align::Min),
                                                        |ui| {
                                                            ui.set_width(cw);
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
                                                                Vec2::new(cw, cw * 9.0 / 16.0),
                                                                layout_mode,
                                                                mains,
                                                            );
                                                        },
                                                    );
                                                }
                                            });
                                        }
                                    });
                                    if !rest_ids.is_empty() {
                                        ui.vertical(|ui| {
                                            ui.set_width(strip_w);
                                            ui.set_max_width(strip_w);
                                            for cid in &rest_ids {
                                                let feed = feeds.get(cid);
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
                                                    Vec2::new(strip_w, strip_w * 9.0 / 16.0),
                                                    layout_mode,
                                                    mains,
                                                );
                                            }
                                        });
                                    }
                                });
                            } else {
                                let tile_ids: Vec<i64> = cam_ids
                                    .iter()
                                    .copied()
                                    .filter(|c| feeds.contains_key(c))
                                    .collect();
                                let cols = if tile_ids.len() <= 1 {
                                    1
                                } else if tile_ids.len() <= 4 {
                                    2
                                } else if tile_ids.len() <= 9 {
                                    3
                                } else {
                                    4
                                };
                                let cw = ((avail_w - gap * (cols as f32 - 1.0)) / cols as f32)
                                    .max(180.0);
                                let th = (cw * 9.0 / 16.0).max(120.0);
                                let ch = th + header_h;
                                for row in tile_ids.chunks(cols) {
                                    ui.horizontal_top(|ui| {
                                        ui.spacing_mut().item_spacing.x = gap;
                                        for cam_id in row {
                                            let feed = feeds.get(cam_id);
                                            ui.allocate_ui_with_layout(
                                                egui::vec2(cw, ch),
                                                Layout::top_down(Align::Min),
                                                |ui| {
                                                    ui.set_width(cw);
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
                                                        Vec2::new(cw, th),
                                                        layout_mode,
                                                        mains,
                                                    );
                                                },
                                            );
                                        }
                                    });
                                    ui.add_space(gap);
                                }
                            }
                        });
                });
        },
    );
    refresh_needed
}

/// Draw-mode bar under the stage: what is being drawn and the
/// UNDO PT / SAVE / CANCEL actions.
fn monitor_draw_bar(
    ui: &mut egui::Ui,
    api: &ApiClient,
    state: &mut UiState,
    fences: &[Fence],
) -> bool {
    let mut refresh = false;
    egui::Frame::new()
        .fill(theme::DRAW_BAR)
        .inner_margin(egui::Margin {
            left: 12,
            right: 12,
            top: 5,
            bottom: 5,
        })
        .show(ui, |ui| {
            let w = ui.available_width();
            ui.allocate_ui_with_layout(
                egui::vec2(w, 34.0),
                Layout::left_to_right(Align::Center),
                |ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;
                    icons::icon(ui, Icon::Edit, 16.0, theme::AMBER);
                    ui.add_space(8.0);
                    let is_line = state.draft.kind == "line";
                    let kind = if is_line { "line" } else { "zone" };
                    let need = if is_line { 2 } else { 3 };
                    let n = state.draft.points.len();
                    let verb = if state.editing_fence_id.is_some() {
                        "Editing"
                    } else {
                        "Drawing"
                    };
                    let mut msg = format!(
                        "{verb} {kind} on {} \u{00B7} {n} pt{}",
                        crate::cam_label(state.draft.cam_id),
                        if n == 1 { "" } else { "s" }
                    );
                    if n < need {
                        msg.push_str(&format!("  ({} more needed)", need - n));
                    }
                    ui.label(RichText::new(msg).size(12.0).color(theme::TEXT));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 0.0;
                        if draw_bar_action(ui, "Cancel", true, theme::MUTED).clicked() {
                            state.draft.points.clear();
                            state.draft.active = false;
                            state.editing_fence_id = None;
                            state.selected_fence_id = None;
                            fence_reset_settings(state);
                        }
                        ui.add_space(14.0);
                        let can_save = n >= need && fence_settings_error(&state.draft).is_none();
                        if draw_bar_action(ui, "Save", can_save, theme::GREEN).clicked() && can_save
                        {
                            refresh |= save_fences(api, fences, state);
                        }
                        ui.add_space(14.0);
                        if draw_bar_action(ui, "Undo pt", n > 0, theme::AMBER).clicked() && n > 0 {
                            state.draft.points.pop();
                        }
                    });
                },
            );
        });
    refresh
}

/// Overview destination: Model switcher, Pipeline tiles, Cameras list and
/// Subsystem flags. Returns `true` when a poll refresh should be triggered.
pub fn show_overview(
    ui: &mut egui::Ui,
    api: &ApiClient,
    status: &Value,
    state: &mut UiState,
    health: Option<&Value>,
) -> bool {
    let mut refresh = false;
    egui::ScrollArea::vertical()
        .id_salt("overview_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            // ── Model ─────────────────────────────────────────────────
            refresh_cached_models(api, state);
            let models = state.cached_models.clone().unwrap_or(Value::Null);
            let active_fallback = models
                .get("active")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .or_else(|| status.get("active_model").and_then(|v| v.as_str()))
                .unwrap_or("")
                .to_string();
            let switching = models
                .get("switching")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
                || status
                    .get("switching")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
            let mut chips = model_chips(&models);
            if !chips.iter().any(|c| c.active) && !active_fallback.is_empty() {
                let want = active_fallback.to_lowercase();
                for c in chips.iter_mut() {
                    if c.name == active_fallback || want.contains(&c.name.to_lowercase()) {
                        c.active = true;
                    }
                }
            }
            theme::panel(ui, "Model", None, |ui| {
                if chips.is_empty() {
                    ui.label(
                        RichText::new("models: \u{2014}")
                            .size(11.0)
                            .color(theme::MUTED),
                    );
                } else {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        ui.label(
                            RichText::new(theme::tracked("Model"))
                                .family(theme::bold_family())
                                .size(9.0)
                                .color(theme::MUTED),
                        );
                        for chip in &chips {
                            if model_chip_button(ui, chip, switching).clicked() && !chip.active {
                                match api.post_json("/api/switch-model", &chip.body) {
                                    Ok(_) => {
                                        state.cached_models_at = None;
                                        refresh = true;
                                    }
                                    Err(e) => err_toast(state, format!("Switch failed: {e}")),
                                }
                            }
                        }
                    });
                }
            });
            ui.add_space(12.0);

            // ── Pipeline ──────────────────────────────────────────────
            theme::panel(ui, "Pipeline", None, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(28.0, 18.0);
                    let provider = status["provider"].as_str().unwrap_or("none");
                    let pl = provider.to_ascii_lowercase();
                    let on_gpu = !pl.is_empty() && pl != "none" && pl != "cpu";
                    let device = status["device"].as_str().unwrap_or("ibvap").to_uppercase();
                    theme::stat_tile(
                        ui,
                        "device",
                        if on_gpu { "CUDA" } else { device.as_str() },
                        Some(if on_gpu {
                            theme::GREEN
                        } else {
                            theme::AMBER
                        }),
                    );
                    let model = status["active_model"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .unwrap_or("?");
                    theme::stat_tile(
                        ui,
                        "model",
                        model,
                        Some(if switching {
                            theme::AMBER
                        } else {
                            theme::TEXT
                        }),
                    );
                    theme::stat_tile(
                        ui,
                        "fps in",
                        &format!("{:.0}", status["fps"].as_f64().unwrap_or(0.0)),
                        None,
                    );
                    theme::stat_tile(
                        ui,
                        "batch",
                        &format!(
                            "{:.1}",
                            status
                                .pointer("/pipeline/mean_batch")
                                .and_then(|v| v.as_f64())
                                .unwrap_or(0.0)
                        ),
                        None,
                    );
                    theme::stat_tile(
                        ui,
                        "ms / frame",
                        &format!("{:.1}", status["inference_ms"].as_f64().unwrap_or(0.0)),
                        None,
                    );
                    theme::stat_tile(
                        ui,
                        "gpu saved",
                        &format!(
                            "{:.0}%",
                            status
                                .pointer("/pipeline/gpu_saving_pct")
                                .and_then(|v| v.as_f64())
                                .unwrap_or(0.0)
                        ),
                        Some(theme::AMBER),
                    );
                    theme::stat_tile(
                        ui,
                        "mux tps",
                        &format!(
                            "{:.1}",
                            status
                                .pointer("/pipeline/muxer_tps")
                                .and_then(|v| v.as_f64())
                                .unwrap_or(0.0)
                        ),
                        None,
                    );
                    theme::stat_tile(
                        ui,
                        "dropped",
                        &format!(
                            "{}",
                            status
                                .pointer("/pipeline/snapshots_dropped")
                                .and_then(|v| v.as_u64())
                                .unwrap_or(0)
                        ),
                        None,
                    );
                    theme::stat_tile(
                        ui,
                        "frames",
                        &format!("{}", status["frames_processed"].as_u64().unwrap_or(0)),
                        None,
                    );
                    theme::stat_tile(
                        ui,
                        "input",
                        status["input_mode"].as_str().unwrap_or("\u{2014}"),
                        None,
                    );
                });
            });
            ui.add_space(12.0);

            // ── Cameras ───────────────────────────────────────────────
            let devices: Vec<Value> = status
                .get("devices")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();
            let live_n = devices
                .iter()
                .filter(|d| d["state"].as_str() == Some("live"))
                .count();
            theme::panel(
                ui,
                &format!("Cameras  ({live_n}/{} live)", devices.len()),
                None,
                |ui| {
                    if devices.is_empty() {
                        ui.label(
                            RichText::new("No cameras connected.")
                                .size(12.0)
                                .color(theme::MUTED),
                        );
                    }
                    for d in &devices {
                        let cam_id = d["cam_id"]
                            .as_i64()
                            .or_else(|| d["id"].as_i64())
                            .unwrap_or(0);
                        let st = d["state"].as_str().unwrap_or("offline");
                        let dot = if st == "live" {
                            theme::GREEN
                        } else if st == "idle" {
                            theme::AMBER
                        } else {
                            theme::RED
                        };
                        let label = d["label"]
                            .as_str()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| crate::cam_label(cam_id));
                        let breaching = status_cam_breaching(status, cam_id);
                        let delivered = d["delivered_fps"].as_f64().unwrap_or(0.0);
                        let gate = d["gate_skip_pct"].as_f64().unwrap_or(0.0);
                        egui::Frame::new()
                            .inner_margin(egui::Margin {
                                left: 0,
                                right: 0,
                                top: 5,
                                bottom: 5,
                            })
                            .show(ui, |ui| {
                                let w = ui.available_width();
                                ui.allocate_ui_with_layout(
                                    egui::vec2(w, 24.0),
                                    Layout::left_to_right(Align::Center),
                                    |ui| {
                                        ui.spacing_mut().item_spacing.x = 0.0;
                                        let (drect, _) = ui.allocate_exact_size(
                                            egui::vec2(8.0, 8.0),
                                            Sense::hover(),
                                        );
                                        ui.painter().circle_filled(drect.center(), 4.0, dot);
                                        ui.add_space(8.0);
                                        ui.label(
                                            RichText::new(label)
                                                .family(theme::bold_family())
                                                .size(12.0)
                                                .color(theme::TEXT),
                                        );
                                        ui.add_space(8.0);
                                        ui.label(
                                            RichText::new(crate::cam_label(cam_id))
                                                .family(egui::FontFamily::Monospace)
                                                .size(11.0)
                                                .color(theme::MUTED),
                                        );
                                        if breaching {
                                            ui.add_space(8.0);
                                            ui.label(
                                                RichText::new(theme::tracked("Breach"))
                                                    .family(theme::bold_family())
                                                    .size(9.0)
                                                    .color(theme::RED),
                                            );
                                        }
                                        ui.with_layout(
                                            Layout::right_to_left(Align::Center),
                                            |ui| {
                                                ui.spacing_mut().item_spacing.x = 0.0;
                                                if theme::icon_button(
                                                    ui,
                                                    Icon::Sync,
                                                    15.0,
                                                    theme::MUTED,
                                                    "Reconnect (RTSP)",
                                                )
                                                .clicked()
                                                {
                                                    match api.post_json(
                                                        &format!("/api/reconnect/{cam_id}"),
                                                        &json!({}),
                                                    ) {
                                                        Ok(_) => {
                                                            ok_toast(
                                                                state,
                                                                format!(
                                                                    "CAM-{cam_id} reconnect requested"
                                                                ),
                                                            );
                                                            refresh = true;
                                                        }
                                                        Err(e) => err_toast(
                                                            state,
                                                            format!("Reconnect failed: {e}"),
                                                        ),
                                                    }
                                                }
                                                ui.add_space(6.0);
                                                ui.label(
                                                    RichText::new(theme::tracked(st))
                                                        .family(theme::bold_family())
                                                        .size(9.0)
                                                        .color(dot),
                                                );
                                                ui.add_space(8.0);
                                                ui.label(
                                                    RichText::new(format!(
                                                        "{delivered:.0} fps \u{00B7} gate {gate:.0}%"
                                                    ))
                                                    .family(egui::FontFamily::Monospace)
                                                    .size(11.0)
                                                    .color(theme::MUTED),
                                                );
                                            },
                                        );
                                    },
                                );
                            });
                        if !std::ptr::eq(d, devices.last().unwrap()) {
                            theme::divider(ui);
                        }
                    }
                },
            );
            ui.add_space(12.0);

            // ── Subsystems ────────────────────────────────────────────
            theme::panel(ui, "Subsystems", None, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(28.0, 18.0);
                    let fence_count: usize = match status.pointer("/geofence/fences") {
                        Some(Value::Object(m)) => m
                            .values()
                            .map(|v| v.as_array().map(|a| a.len()).unwrap_or(0))
                            .sum(),
                        Some(Value::Array(a)) => a
                            .iter()
                            .map(|v| v.as_array().map(|x| x.len()).unwrap_or(1))
                            .sum(),
                        _ => 0,
                    };
                    theme::stat_tile(ui, "fences", &format!("{fence_count}"), None);
                    let written = status
                        .pointer("/snapshots/written")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    theme::stat_tile(ui, "snapshots", &format!("{written}"), None);
                    let on_off = |key: &str| -> (&'static str, Option<Color32>) {
                        if status
                            .get(key)
                            .and_then(|v| v.get("enabled"))
                            .and_then(|v| v.as_bool())
                            == Some(true)
                        {
                            ("on", Some(theme::GREEN))
                        } else {
                            ("off", Some(theme::MUTED))
                        }
                    };
                    for key in ["anpr", "weapon", "geofence", "learning"] {
                        let (val, col) = on_off(key);
                        theme::stat_tile(ui, key, val, col);
                    }
                });
                let mut extras: Vec<String> = Vec::new();
                if let Some(v) = health
                    .and_then(|h| h.get("unsynced_events"))
                    .and_then(|v| v.as_u64())
                {
                    extras.push(format!("unsynced events {v}"));
                }
                if let Some(v) = status
                    .pointer("/geofence/crossings")
                    .and_then(|v| v.as_u64())
                {
                    extras.push(format!("crossings {v}"));
                }
                if let Some(v) = status
                    .pointer("/geofence/dwelling")
                    .and_then(|v| v.as_u64())
                {
                    extras.push(format!("dwelling {v}"));
                }
                if let Some(v) = status.pointer("/anpr/confirmed").and_then(|v| v.as_u64()) {
                    extras.push(format!("anpr confirmed {v}"));
                }
                if let Some(v) = status
                    .pointer("/learning/harvester/harvested")
                    .and_then(|v| v.as_u64())
                {
                    extras.push(format!("harvested {v}"));
                }
                if let Some(v) = status
                    .pointer("/learning/harvester/kept")
                    .and_then(|v| v.as_u64())
                {
                    extras.push(format!("kept {v}"));
                }
                if let Some(v) = status
                    .pointer("/learning/harvester/pending")
                    .and_then(|v| v.as_u64())
                {
                    extras.push(format!("pending {v}"));
                }
                if let Some(v) = status
                    .pointer("/pipeline/frames_inferred")
                    .and_then(|v| v.as_u64())
                {
                    extras.push(format!("frames inferred {v}"));
                }
                if let Some(v) = status
                    .pointer("/pipeline/frames_gated")
                    .and_then(|v| v.as_u64())
                {
                    extras.push(format!("gated {v}"));
                }
                if let Some(v) = status
                    .pointer("/pipeline/frames_rate_skipped")
                    .and_then(|v| v.as_u64())
                {
                    extras.push(format!("rate-skipped {v}"));
                }
                if !extras.is_empty() {
                    ui.add_space(10.0);
                    ui.label(
                        RichText::new(extras.join(" \u{00B7} "))
                            .size(11.0)
                            .color(theme::MUTED),
                    );
                }
            });
        });
    refresh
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
            theme::panel(ui, "Camera Streams & Ingestion Management", None, |ui| {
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
    let Some(m) = models else {
        theme::empty_state(ui, "Loading models...");
        return false;
    };
    let status = state.cached_status.clone();
    egui::ScrollArea::vertical()
        .id_salt("models_scroll")
        .show(ui, |ui| {
            theme::panel(ui, "Active Surveillance Model", None, |ui| {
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
                                let delta = p["delta"].as_f64().or_else(|| {
                                    Some(p["ft_mAP"].as_f64()? - p["base_mAP"].as_f64()?)
                                });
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
                                                ok_toast(
                                                    state,
                                                    format!("Switching model to {name}"),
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

                ui.add_space(6.0);
            });
            ui.add_space(12.0);

            // ── Continually learned & thermal models (registry) ────────
            let reg: Vec<(String, Value)> = m["registry"]
                .as_object()
                .map(|o| o.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
                .unwrap_or_default();
            theme::panel(
                ui,
                &format!("Continually Learned & Thermal Models ({})", reg.len()),
                None,
                |ui| {
                    if reg.is_empty() {
                        ui.label(
                            RichText::new("No custom fine-tuned models registered yet.")
                                .size(12.0)
                                .color(theme::MUTED),
                        );
                    }
                    let active_name = m["active"].as_str().unwrap_or("");
                    for (name, item) in &reg {
                        let label = item["label"].as_str().unwrap_or(name.as_str());
                        let is_active =
                            name == active_name || item["weights"].as_str() == Some(active_name);
                        let base = item["base_mAP"].as_f64();
                        let ft = item["ft_mAP"].as_f64();
                        let delta = item["delta"].as_f64().or_else(|| Some(ft? - base?));
                        theme::card(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.vertical(|ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(RichText::new(label).strong().size(13.0).color(
                                            if is_active { theme::GREEN } else { theme::TEXT },
                                        ));
                                        if let Some(d) = delta {
                                            theme::status_badge(
                                                ui,
                                                &format!(
                                                    "{}{:.1} mAP",
                                                    if d >= 0.0 { "+" } else { "" },
                                                    d * 100.0
                                                ),
                                                if d >= 0.0 { theme::GREEN } else { theme::RED },
                                            );
                                        }
                                    });
                                    ui.label(
                                        RichText::new(format!(
                                            "Dataset: {}  •  Base: {} → Fine-Tuned: {}",
                                            item["dataset"].as_str().unwrap_or("Custom Harvest"),
                                            base.map(|v| format!("{:.1}%", v * 100.0))
                                                .unwrap_or_else(|| "-".into()),
                                            ft.map(|v| format!("{:.1}%", v * 100.0))
                                                .unwrap_or_else(|| "-".into()),
                                        ))
                                        .size(11.0)
                                        .color(theme::MUTED),
                                    );
                                });
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let text = RichText::new(if is_active {
                                        "Active"
                                    } else {
                                        "Hot-Swap"
                                    })
                                    .size(11.0)
                                    .color(if is_active {
                                        theme::GREEN
                                    } else {
                                        Color32::BLACK
                                    });
                                    let btn = egui::Button::new(text)
                                        .fill(if is_active {
                                            theme::tint(theme::GREEN, 0.2)
                                        } else {
                                            theme::GREEN
                                        })
                                        .stroke(Stroke::NONE);
                                    if ui.add_enabled(!is_active, btn).clicked() {
                                        match api.post_json(
                                            "/api/switch-model",
                                            &json!({ "weights_ref": name }),
                                        ) {
                                            Ok(_) => {
                                                ok_toast(
                                                    state,
                                                    format!("Switching model to {name}"),
                                                );
                                                refresh = true;
                                            }
                                            Err(e) => err_toast(state, e),
                                        }
                                    }
                                });
                            });
                        });
                        ui.add_space(6.0);
                    }
                },
            );
            ui.add_space(12.0);

            theme::panel(
                ui,
                "Specialized Sub-Models (Weapons, ANPR, Posture)",
                None,
                |ui| {
                    // The reference stacks the three sub-model cards in a
                    // column; a wrapped row clipped the third card.
                    ui.vertical(|ui| {
                        model_subcard(
                            ui,
                            "Weapon",
                            m.get("weapon_active"),
                            find_registry_entry(m, &["weapon"]),
                            status.as_ref().and_then(|s| s.get("weapon")),
                        );
                        ui.add_space(10.0);
                        model_subcard(
                            ui,
                            "ANPR",
                            m.get("anpr_active"),
                            find_registry_entry(m, &["anpr", "plate"]),
                            status.as_ref().and_then(|s| s.get("anpr")),
                        );
                        ui.add_space(10.0);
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
                },
            );
            ui.add_space(12.0);
            theme::panel(
                ui,
                &format!(
                    "All Model Files & Future Weights Scanner ({} files in models/)",
                    m["files"].as_array().map(|a| a.len()).unwrap_or(0)
                ),
                None,
                |ui| {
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
                },
            );
            ui.add_space(12.0);
            theme::panel(ui, "Model Training & Fine-Tuning Studio", None, |ui| {
                theme::card(ui, |ui| {
                    refresh |= retrain_controls(ui, api, state, false);
                    ui.add_space(4.0);
                    show_train_status(ui, status.as_ref());
                });

                ui.add_space(6.0);
            });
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

/// Snapshots destination: the reference `SnapshotsPanel` result grid (camera
/// and reason filter chips, one tile per intrusion snapshot, tile click opens
/// the annotated/raw viewer) followed by the incident-clip list whose Preview
/// button opens the frame scrubber (`/api/clips/{cam}/{file}/frame|info`).
pub fn show_clips_snaps(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    api: &ApiClient,
    snapshots: Option<&Value>,
    clips: Option<&Value>,
    evidence: Option<&Value>,
    state: &mut UiState,
) -> bool {
    egui::ScrollArea::vertical()
        .id_salt("clips_snaps_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            // ── Snapshots grid (reference SnapshotsPanel) ─────────────────
            let snaps: Vec<Value> = snapshots
                .and_then(|v| v["snapshots"].as_array())
                .map(|a| a.to_vec())
                .unwrap_or_default();
            let cams: Vec<i64> = snaps
                .iter()
                .filter_map(|s| s["cam_id"].as_i64())
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect();
            let reasons: Vec<String> = snaps
                .iter()
                .filter_map(|s| s["reason"].as_str())
                .filter(|r| !r.is_empty())
                .map(str::to_string)
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect();
            let tag_color = |reason: &str| match reason {
                "weapon" | "breach" => theme::RED,
                "posture" => theme::AMBER,
                _ => theme::CYAN,
            };
            let filtered: Vec<&Value> = snaps
                .iter()
                .filter(|s| {
                    if let Some(c) = state.snap_cam {
                        if s["cam_id"].as_i64() != Some(c) {
                            return false;
                        }
                    }
                    if let Some(r) = &state.snap_reason_sel {
                        if s["reason"].as_str() != Some(r.as_str()) {
                            return false;
                        }
                    }
                    true
                })
                .collect();
            theme::panel(
                ui,
                &format!("Snapshots  ({}/{})", filtered.len(), snaps.len()),
                None,
                |ui| {
                    if !snaps.is_empty() {
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
                            if ref_chip(ui, "All cams", state.snap_cam.is_none(), theme::GREEN)
                                .clicked()
                            {
                                state.snap_cam = None;
                            }
                            for c in &cams {
                                if ref_chip(
                                    ui,
                                    &format!("CAM-{:02}", c + 1),
                                    state.snap_cam == Some(*c),
                                    theme::GREEN,
                                )
                                .clicked()
                                {
                                    state.snap_cam = Some(*c);
                                }
                            }
                            ui.add_space(8.0);
                            if ref_chip(
                                ui,
                                "All",
                                state.snap_reason_sel.is_none(),
                                theme::GREEN,
                            )
                            .clicked()
                            {
                                state.snap_reason_sel = None;
                            }
                            for r in &reasons {
                                if ref_chip(
                                    ui,
                                    r,
                                    state.snap_reason_sel.as_deref() == Some(r.as_str()),
                                    tag_color(r),
                                )
                                .clicked()
                                {
                                    state.snap_reason_sel = Some(r.clone());
                                }
                            }
                        });
                        ui.add_space(8.0);
                        theme::divider(ui);
                        ui.add_space(8.0);
                    }
                    if snapshots.is_none() {
                        theme::empty_state(ui, "Loading snapshots...");
                        return;
                    }
                    if snaps.is_empty() {
                        theme::empty_state(
                            ui,
                            "No snapshots.\nThey appear on a fence breach, a weapon, or a crouch / lying.",
                        );
                        return;
                    }
                    if filtered.is_empty() {
                        theme::empty_state(ui, "No snapshots match these filters.");
                        return;
                    }
                    let items: Vec<PreviewItem> = filtered
                        .iter()
                        .map(|s| {
                            let cam = ji64(s, &["cam_id"]).unwrap_or(0);
                            let file = jstr(s, &["file", "raw_file"]).unwrap_or("");
                            let url = if file.is_empty() {
                                String::new()
                            } else {
                                media_path("/snap", cam, file)
                            };
                            let reason = s["reason"].as_str().unwrap_or("");
                            let detail = s["detail"].as_str().unwrap_or("");
                            let mut label = format!(
                                "CAM-{:02} · {}",
                                cam + 1,
                                if reason.is_empty() {
                                    "snapshot".to_string()
                                } else {
                                    reason.to_uppercase()
                                }
                            );
                            if !detail.is_empty() {
                                label.push_str(&format!(" · {detail}"));
                            }
                            PreviewItem {
                                url: url.clone(),
                                raw_url: jstr(s, &["raw_file", "file"])
                                    .map(|f| media_path("/snap", cam, f)),
                                label,
                                play_url: format!("{}{}", api.base, url),
                                event_id: jstr(s, &["event_id", "id"]).map(str::to_string),
                                acked: jstr(s, &["acked_by"]).is_some(),
                                ..Default::default()
                            }
                        })
                        .collect();
                    let mut clicked: Option<usize> = None;
                    result_grid(ui, filtered.len(), 280.0, 12.0, &mut |ui, idx, tw, th| {
                        let s = filtered[idx];
                        let item = &items[idx];
                        let cam = s["cam_id"].as_i64().unwrap_or(0);
                        let reason = s["reason"].as_str().unwrap_or("");
                        let detail = s["detail"].as_str().unwrap_or("");
                        let ts = s["ts"].as_f64().unwrap_or(0.0);
                        egui::Frame::new()
                            .fill(theme::SURFACE_ALT)
                            .stroke(Stroke::new(1.0_f32, theme::BORDER))
                            .corner_radius(egui::CornerRadius::same(theme::RADIUS))
                            .inner_margin(egui::Margin::same(0))
                            .show(ui, |ui| {
                                ui.set_width(tw);
                                let img_h = (th - 46.0).max(40.0);
                                let resp = if item.url.is_empty() {
                                    let (rect, r) =
                                        ui.allocate_exact_size(Vec2::new(tw, img_h), Sense::click());
                                    ui.painter().rect_filled(rect, 0.0, Color32::BLACK);
                                    r
                                } else {
                                    thumb(ui, ctx, api, state, &item.url, Vec2::new(tw, img_h))
                                };
                                if resp.clicked() {
                                    clicked = Some(idx);
                                }
                                ui.add_space(5.0);
                                ui.horizontal(|ui| {
                                    ui.add_space(8.0);
                                    ui.spacing_mut().item_spacing.x = 6.0;
                                    ui.label(
                                        RichText::new(format!("CAM-{:02}", cam + 1))
                                            .size(11.0)
                                            .strong()
                                            .color(theme::TEXT),
                                    );
                                    let mut label = reason.to_uppercase();
                                    if !detail.is_empty() {
                                        label.push_str(&format!(" · {detail}"));
                                    }
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(label)
                                                .size(10.0)
                                                .strong()
                                                .color(tag_color(reason)),
                                        )
                                        .truncate(),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.add_space(6.0);
                                        ui.label(
                                            RichText::new(hms(ts)).size(10.0).color(theme::MUTED),
                                        );
                                    });
                                });
                            });
                    });
                    if let Some(idx) = clicked {
                        open_preview_list(ctx, api, state, items, idx);
                    }
                },
            );
            ui.add_space(12.0);

            // ── Incident clips (source of the frame scrubber) ─────────────
            let clip_arr: Vec<Value> = clips
                .and_then(|v| v["clips"].as_array())
                .map(|a| a.to_vec())
                .unwrap_or_default();
            let clip_filtered: Vec<&Value> = clip_arr
                .iter()
                .filter(|c| matches_filters(&state.clip_cam_filter, &state.clip_reason, c))
                .collect();
            theme::panel(
                ui,
                &format!(
                    "Incident Clips  ({}/{})",
                    clip_filtered.len(),
                    clip_arr.len()
                ),
                None,
                |ui| {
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
                    theme::small_mono(ui, "Preview opens the clip frame scrubber (drag the timeline to fetch frames at 0.1s steps)");
                    if clips.is_none() {
                        ui.label("Loading clips...");
                        return;
                    }
                    if clip_arr.is_empty() {
                        theme::empty_state(ui, "No incident clips recorded yet.");
                        return;
                    }
                    if clip_filtered.is_empty() {
                        theme::empty_state(ui, "No clips match these filters.");
                        return;
                    }
                    let clip_items: Vec<PreviewItem> = clip_filtered
                        .iter()
                        .map(|c| {
                            let cam = ji64(c, &["cam_id"]).unwrap_or(0);
                            let file = jstr(c, &["file"]).unwrap_or("");
                            PreviewItem {
                                url: jstr(c, &["thumb", "poster", "snap", "snapshot"])
                                    .map(|f| media_path("/snap", cam, f))
                                    .unwrap_or_default(),
                                label: file.to_string(),
                                raw_url: jstr(c, &["raw_file"])
                                    .map(|f| media_path("/clips", cam, f)),
                                event_id: jstr(c, &["event_id", "id"]).map(str::to_string),
                                acked: jstr(c, &["acked_by"]).is_some(),
                                clip: Some((*c).clone()),
                                play_url: format!("{}/clips/{cam}/{file}", api.base),
                            }
                        })
                        .collect();
                    for (idx, c) in clip_filtered.iter().enumerate() {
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
                                theme::small_mono(
                                    ui,
                                    format!("CAM-{:02} {dur:.1}s", cam + 1),
                                );
                            });
                            ui.horizontal_wrapped(|ui| {
                                let url = format!("{}/clips/{cam}/{file}", api.base);
                                if ui.small_button("Preview").clicked() {
                                    open_preview_list(
                                        ctx,
                                        api,
                                        state,
                                        clip_items.clone(),
                                        idx,
                                    );
                                }
                                if ui.small_button("Quick Open").clicked() {
                                    let _ = std::process::Command::new("cmd")
                                        .args(["/c", "start", "", &url])
                                        .spawn();
                                }
                                if ui.small_button("Folder").clicked() {
                                    let local = c["path"]
                                        .as_str()
                                        .or_else(|| c["abs_path"].as_str());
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
                },
            );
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

/// Reference `_typeLabel` for ANPR vehicle classes.
fn anpr_type_label(t: &str) -> String {
    match t {
        "two_wheeler" => "2-wheeler".into(),
        "pickup_truck" => "Pickup truck".into(),
        "auto_rickshaw" => "Auto".into(),
        "unknown" => "Unknown".into(),
        _ => {
            let mut cs = t.chars();
            match cs.next() {
                Some(c) => c.to_uppercase().collect::<String>() + cs.as_str(),
                None => String::new(),
            }
        }
    }
}

/// "Previous" chip (reference `_chip`): filled accent when selected, outlined
/// muted otherwise.
fn ref_chip(ui: &mut egui::Ui, label: &str, on: bool, accent: Color32) -> egui::Response {
    theme::seg(ui, label, on, accent)
}

/// `GET /api/anpr/results` grid — one tile per vehicle arrival with its
/// picture, plate and vehicle type; camera + type filter chips; tile click
/// opens the zoomable viewer.
pub fn show_anpr(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    api: &ApiClient,
    anpr: Option<&Value>,
    _watchlists: Option<&Value>,
    state: &mut UiState,
) -> bool {
    let rows: Vec<Value> = anpr
        .and_then(|v| v["results"].as_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let loaded = anpr.is_some();

    let cams: Vec<i64> = rows
        .iter()
        .filter_map(|r| r["cam_id"].as_i64())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut types: Vec<String> = rows
        .iter()
        .filter_map(|r| r["vehicle_type"].as_str())
        .filter(|t| !t.is_empty())
        .map(str::to_string)
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    types.sort();

    let filtered: Vec<&Value> = rows
        .iter()
        .filter(|r| {
            if let Some(c) = state.anpr_cam {
                if r["cam_id"].as_i64() != Some(c) {
                    return false;
                }
            }
            if let Some(t) = &state.anpr_type {
                if r["vehicle_type"].as_str() != Some(t.as_str()) {
                    return false;
                }
            }
            true
        })
        .collect();

    egui::ScrollArea::vertical()
        .id_salt("anpr_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            theme::panel(
                ui,
                &format!("ANPR  ({}/{})", filtered.len(), rows.len()),
                None,
                |ui| {
                    if !rows.is_empty() {
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
                            if ref_chip(ui, "All cams", state.anpr_cam.is_none(), theme::GREEN)
                                .clicked()
                            {
                                state.anpr_cam = None;
                            }
                            for c in &cams {
                                if ref_chip(
                                    ui,
                                    &format!("CAM-{:02}", c + 1),
                                    state.anpr_cam == Some(*c),
                                    theme::GREEN,
                                )
                                .clicked()
                                {
                                    state.anpr_cam = Some(*c);
                                }
                            }
                            ui.add_space(8.0);
                            if ref_chip(ui, "All types", state.anpr_type.is_none(), theme::GREEN)
                                .clicked()
                            {
                                state.anpr_type = None;
                            }
                            for t in &types {
                                if ref_chip(
                                    ui,
                                    &anpr_type_label(t),
                                    state.anpr_type.as_deref() == Some(t.as_str()),
                                    theme::GREEN,
                                )
                                .clicked()
                                {
                                    state.anpr_type = Some(t.clone());
                                }
                            }
                        });
                        ui.add_space(8.0);
                        theme::divider(ui);
                        ui.add_space(8.0);
                    }
                    if !loaded {
                        theme::empty_state(ui, "Loading ANPR results...");
                        return;
                    }
                    if rows.is_empty() {
                        theme::empty_state(
                            ui,
                            "No ANPR results yet.\nThey appear the moment a vehicle is detected on a stream.",
                        );
                        return;
                    }
                    if filtered.is_empty() {
                        theme::empty_state(ui, "No ANPR results match these filters.");
                        return;
                    }
                    let items: Vec<PreviewItem> = filtered
                        .iter()
                        .map(|r| {
                            let cam = r["cam_id"].as_i64().unwrap_or(0);
                            let file = r["file"].as_str().unwrap_or("");
                            let plate = r["plate"].as_str().unwrap_or("");
                            let vt = r["vehicle_type"].as_str().unwrap_or("");
                            let mut label = format!(
                                "CAM-{:02} · {}",
                                cam + 1,
                                if plate.is_empty() { "plate unread" } else { plate }
                            );
                            if !vt.is_empty() {
                                label.push_str(&format!(" · {}", anpr_type_label(vt)));
                            }
                            let url = if file.is_empty() {
                                String::new()
                            } else {
                                media_path("/anpr_snap", cam, file)
                            };
                            PreviewItem {
                                play_url: format!("{}{}", api.base, url),
                                url,
                                label,
                                ..Default::default()
                            }
                        })
                        .collect();
                    let n = filtered.len();
                    let mut clicked: Option<usize> = None;
                    result_grid(ui, n, 280.0, 12.0, &mut |ui, idx, tw, th| {
                        let r = filtered[idx];
                        let item = &items[idx];
                        let cam = r["cam_id"].as_i64().unwrap_or(0);
                        let plate = r["plate"].as_str().unwrap_or("");
                        let vt = r["vehicle_type"].as_str().unwrap_or("");
                        let ts = r["ts"].as_f64().unwrap_or(0.0);
                        egui::Frame::new()
                            .fill(theme::SURFACE_ALT)
                            .stroke(Stroke::new(1.0_f32, theme::BORDER))
                            .corner_radius(egui::CornerRadius::same(theme::RADIUS))
                            .inner_margin(egui::Margin::same(0))
                            .show(ui, |ui| {
                                ui.set_width(tw);
                                let img_h = (th - 50.0).max(40.0);
                                let resp = if item.url.is_empty() {
                                    let (rect, r) = ui
                                        .allocate_exact_size(Vec2::new(tw, img_h), Sense::click());
                                    ui.painter().rect_filled(rect, 0.0, Color32::BLACK);
                                    r
                                } else {
                                    thumb(ui, ctx, api, state, &item.url, Vec2::new(tw, img_h))
                                };
                                if resp.clicked() {
                                    clicked = Some(idx);
                                }
                                ui.add_space(5.0);
                                ui.horizontal(|ui| {
                                    ui.add_space(8.0);
                                    ui.spacing_mut().item_spacing.x = 6.0;
                                    ui.label(
                                        RichText::new(format!("CAM-{:02}", cam + 1))
                                            .size(11.0)
                                            .strong()
                                            .color(theme::TEXT),
                                    );
                                    let (ptxt, pcol) = if plate.is_empty() {
                                        ("unread".to_string(), theme::MUTED)
                                    } else {
                                        (plate.to_string(), theme::GREEN)
                                    };
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(ptxt).size(10.0).strong().color(pcol),
                                        )
                                        .truncate(),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.add_space(6.0);
                                        ui.label(
                                            RichText::new(hms(ts)).size(10.0).color(theme::MUTED),
                                        );
                                    });
                                });
                                if !vt.is_empty() {
                                    ui.horizontal(|ui| {
                                        ui.add_space(8.0);
                                        ui.label(
                                            RichText::new(anpr_type_label(vt))
                                                .size(10.0)
                                                .strong()
                                                .color(theme::CYAN),
                                        );
                                    });
                                }
                            });
                    });
                    if let Some(idx) = clicked {
                        open_preview_list(ctx, api, state, items, idx);
                    }
                },
            );
        });
    false
}

/// `GET /api/face/results` grid — one tile per person arrival with the
/// captured picture, matched identity (or "unknown"), similarity and votes;
/// camera + All/Matched/Unknown filter chips; tile click opens the burst
/// pictures in the viewer. Gallery identities, enrollment and watchlists live
/// in a collapsed admin section underneath (local server extensions).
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
    let rows: Vec<Value> = faces
        .and_then(|v| v["results"].as_array())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let loaded = faces.is_some();
    let cams: Vec<i64> = rows
        .iter()
        .filter_map(|r| r["cam_id"].as_i64())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let matched_n = rows
        .iter()
        .filter(|r| r["on_watchlist"].as_bool().unwrap_or(false))
        .count();
    let filtered: Vec<&Value> = rows
        .iter()
        .filter(|r| {
            if let Some(c) = state.face_cam {
                if r["cam_id"].as_i64() != Some(c) {
                    return false;
                }
            }
            if let Some(w) = state.face_filter {
                if r["on_watchlist"].as_bool().unwrap_or(false) != w {
                    return false;
                }
            }
            true
        })
        .collect();

    egui::ScrollArea::vertical()
        .id_salt("faces_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let title = format!(
                "FACES  ({}/{}){}",
                filtered.len(),
                rows.len(),
                if matched_n > 0 {
                    format!("  ·  {matched_n} matched")
                } else {
                    String::new()
                }
            );
            theme::panel(ui, &title, None, |ui| {
                if !rows.is_empty() {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
                        if ref_chip(ui, "All cams", state.face_cam.is_none(), theme::GREEN)
                            .clicked()
                        {
                            state.face_cam = None;
                        }
                        for c in &cams {
                            if ref_chip(
                                ui,
                                &format!("CAM-{:02}", c + 1),
                                state.face_cam == Some(*c),
                                theme::GREEN,
                            )
                            .clicked()
                            {
                                state.face_cam = Some(*c);
                            }
                        }
                        ui.add_space(8.0);
                        if ref_chip(ui, "All", state.face_filter.is_none(), theme::GREEN).clicked()
                        {
                            state.face_filter = None;
                        }
                        if ref_chip(ui, "Matched", state.face_filter == Some(true), theme::RED)
                            .clicked()
                        {
                            state.face_filter = Some(true);
                        }
                        if ref_chip(ui, "Unknown", state.face_filter == Some(false), theme::GREEN)
                            .clicked()
                        {
                            state.face_filter = Some(false);
                        }
                    });
                    ui.add_space(8.0);
                    theme::divider(ui);
                    ui.add_space(8.0);
                }
                if !loaded {
                    theme::empty_state(ui, "Loading face results...");
                    return;
                }
                if rows.is_empty() {
                    theme::empty_state(
                        ui,
                        "No face results yet.\nThey appear the moment a person is detected on a stream.",
                    );
                    return;
                }
                if filtered.is_empty() {
                    theme::empty_state(ui, "No face results match these filters.");
                    return;
                }
                // One viewer item list per row: the burst of pictures.
                let row_items: Vec<Vec<PreviewItem>> = filtered
                    .iter()
                    .map(|r| {
                        let cam = r["cam_id"].as_i64().unwrap_or(0);
                        let on_watchlist = r["on_watchlist"].as_bool().unwrap_or(false);
                        let name = r["matched_name"].as_str().unwrap_or("");
                        let who = if on_watchlist {
                            if name.is_empty() { "MATCH" } else { name }
                        } else {
                            "unknown"
                        };
                        r["files"]
                            .as_array()
                            .map(|a| {
                                a.iter()
                                    .filter_map(|f| f.as_str())
                                    .enumerate()
                                    .map(|(i, f)| {
                                        let url = media_path("/face_snap", cam, f);
                                        PreviewItem {
                                            play_url: format!("{}{}", api.base, url),
                                            url,
                                            label: format!(
                                                "CAM-{:02} · {who} · {}/{}",
                                                cam + 1,
                                                i + 1,
                                                r["files"].as_array().map(|x| x.len()).unwrap_or(0)
                                            ),
                                            ..Default::default()
                                        }
                                    })
                                    .collect()
                            })
                            .unwrap_or_default()
                    })
                    .collect();
                let n = filtered.len();
                let mut clicked: Option<(usize, usize)> = None;
                result_grid(ui, n, 280.0, 12.0, &mut |ui, idx, tw, th| {
                    let r = filtered[idx];
                    let cam = r["cam_id"].as_i64().unwrap_or(0);
                    let on_watchlist = r["on_watchlist"].as_bool().unwrap_or(false);
                    let name = r["matched_name"].as_str().unwrap_or("");
                    let sim = r["similarity"].as_f64().unwrap_or(0.0);
                    let ts = r["ts"].as_f64().unwrap_or(0.0);
                    let first_url = row_items[idx]
                        .first()
                        .map(|it| it.url.clone())
                        .unwrap_or_default();
                    egui::Frame::new()
                        .fill(theme::SURFACE_ALT)
                        .stroke(Stroke::new(
                            if on_watchlist { 1.5_f32 } else { 1.0_f32 },
                            if on_watchlist { theme::RED } else { theme::BORDER },
                        ))
                        .corner_radius(egui::CornerRadius::same(theme::RADIUS))
                        .inner_margin(egui::Margin::same(0))
                        .show(ui, |ui| {
                            ui.set_width(tw);
                            let img_h = (th - if on_watchlist { 62.0 } else { 44.0 }).max(40.0);
                            let resp = if first_url.is_empty() {
                                let (rect, r) =
                                    ui.allocate_exact_size(Vec2::new(tw, img_h), Sense::click());
                                ui.painter().rect_filled(rect, 0.0, Color32::BLACK);
                                r
                            } else {
                                thumb(ui, ctx, api, state, &first_url, Vec2::new(tw, img_h))
                            };
                            if resp.clicked() {
                                clicked = Some((idx, 0));
                            }
                            ui.add_space(5.0);
                            ui.horizontal(|ui| {
                                ui.add_space(8.0);
                                ui.spacing_mut().item_spacing.x = 6.0;
                                ui.label(
                                    RichText::new(format!("CAM-{:02}", cam + 1))
                                        .size(11.0)
                                        .strong()
                                        .color(theme::TEXT),
                                );
                                let (who, wcol) = if on_watchlist {
                                    (
                                        if name.is_empty() {
                                            "MATCH".to_string()
                                        } else {
                                            name.to_string()
                                        },
                                        theme::RED,
                                    )
                                } else {
                                    ("unknown".to_string(), theme::MUTED)
                                };
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(who).size(10.0).strong().color(wcol),
                                    )
                                    .truncate(),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.add_space(6.0);
                                    ui.label(
                                        RichText::new(hms(ts)).size(10.0).color(theme::MUTED),
                                    );
                                });
                            });
                            if on_watchlist {
                                ui.horizontal(|ui| {
                                    ui.add_space(8.0);
                                    ui.label(
                                        RichText::new(format!(
                                            "sim {:.0}%  ·  {}/{} votes",
                                            sim * 100.0,
                                            r["votes"].as_i64().unwrap_or(0),
                                            r["of"].as_i64().unwrap_or(0)
                                        ))
                                        .size(10.0)
                                        .strong()
                                        .color(theme::CYAN),
                                    );
                                });
                            }
                        });
                });
                if let Some((idx, _)) = clicked {
                    let items = row_items.get(idx).cloned().unwrap_or_default();
                    if !items.is_empty() {
                        open_preview_list(ctx, api, state, items, 0);
                    }
                }
            });

            ui.add_space(8.0);
            // Local server extensions (not in the Flutter reference): watchlist
            // entries, identity enrollment and the gallery listing.
            let id = ui.make_persistent_id("faces_admin_ext");
            let cs = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                id,
                false,
            );
            cs.show_header(ui, |ui| {
                ui.label(
                    RichText::new(theme::tracked("Gallery, enrollment & watchlists"))
                        .size(10.5)
                        .color(theme::MUTED),
                );
            })
            .body(|ui| {
                theme::panel(ui, "Face Watchlists & VIP", None, |ui| {
                    refresh |= watchlist_editor(
                        ui,
                        api,
                        watchlists,
                        state,
                        &["face_bolo", "face_vip"],
                    );
                    ui.add_space(6.0);
                });
                ui.add_space(8.0);
                theme::panel(ui, "Enroll Identity", None, |ui| {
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
                                                    ok_toast(
                                                        state,
                                                        format!("Enrolled {name} ({id})"),
                                                    );
                                                    state.enroll_id.clear();
                                                    state.enroll_name.clear();
                                                    state.enroll_image_path.clear();
                                                    refresh = true;
                                                }
                                                Err(e) => err_toast(state, e),
                                            }
                                        }
                                        Err(e) => err_toast(
                                            state,
                                            format!("cannot read image {path}: {e}"),
                                        ),
                                    }
                                }
                            }
                        });
                        theme::small_mono(ui, "image is read locally and sent base64-encoded");
                    });
                    ui.add_space(6.0);
                });
                ui.add_space(8.0);
                theme::panel(ui, "Face Gallery Identities", None, |ui| {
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
                                            ok_toast(
                                                state,
                                                format!("Deleted gallery identity {del_id}"),
                                            );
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
                                    let resp =
                                        thumb(ui, ctx, api, state, &url, Vec2::new(88.0, 88.0));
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
                });
            });
        });
    refresh
}

/// Local `YYYY-MM-DD HH:MM:SS` for a Unix timestamp (reference `_fmtTs`).
fn ev_ts(ts: f64) -> String {
    let secs = ts as i64;
    if secs <= 0 {
        return "—".to_string();
    }
    let off = crate::local_offset_secs();
    let (clock, _) = crate::format_clock(secs, off);
    let days = (secs + off).div_euclid(86_400);
    let (year, month, day) = crate::civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02} {clock}")
}

/// Incident detail summary shown in the evidence table (reference `_detail`).
fn ev_detail(d: &Value) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(p) = d.get("plate").and_then(Value::as_str) {
        if !p.is_empty() {
            parts.push(format!("plate {p}"));
        }
    }
    if let Some(t) = d.get("type").and_then(Value::as_str) {
        if !t.is_empty() && t != "risk" {
            parts.push(t.to_string());
        }
    }
    if d.get("weapon").and_then(Value::as_bool) == Some(true) {
        parts.push("weapon".into());
    }
    if d.get("breach").and_then(Value::as_bool) == Some(true) {
        parts.push("breach".into());
    }
    if let Some(z) = d.get("breach_zones").and_then(Value::as_array) {
        if !z.is_empty() {
            parts.push(
                z.iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join(", "),
            );
        }
    }
    if let Some(a) = d.get("anomalies").and_then(Value::as_array) {
        if !a.is_empty() {
            parts.push(
                a.iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join(", "),
            );
        }
    }
    if parts.is_empty() {
        "—".to_string()
    } else {
        parts.join(" · ")
    }
}

fn reload_chain_records(api: &ApiClient, state: &mut UiState) {
    match api.get_json("/api/evidence/recent?limit=60") {
        Ok(v) => {
            state.evidence_recent = Some(v);
            state.evidence_recent_err.clear();
        }
        Err(e) => state.evidence_recent_err = e,
    }
}

/// Reference `Panel` with zero inner padding, a full-bleed body and header
/// actions for the Evidence destination (incident table / chain list).
fn ev_panel(
    ui: &mut egui::Ui,
    title: &str,
    width: f32,
    height: f32,
    actions: impl FnOnce(&mut egui::Ui),
    add_contents: impl FnOnce(&mut egui::Ui),
) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    let radius = egui::CornerRadius::same(theme::RADIUS);
    let header = Rect::from_min_size(rect.min, Vec2::new(width, 36.0));
    {
        let p = ui.painter();
        p.rect_filled(rect, radius, theme::SURFACE);
        p.rect_filled(
            Rect::from_min_max(rect.min, Pos2::new(rect.right(), header.bottom())),
            egui::CornerRadius {
                nw: theme::RADIUS,
                ne: theme::RADIUS,
                sw: 0,
                se: 0,
            },
            theme::SURFACE_ALT,
        );
        p.rect_filled(
            Rect::from_min_size(header.min, Vec2::new(3.0, header.height())),
            0.0,
            theme::BORDER_STRONG,
        );
        p.hline(
            header.x_range(),
            header.bottom(),
            Stroke::new(1.0_f32, theme::BORDER),
        );
        p.text(
            header.left_center() + egui::vec2(14.0, 0.0),
            Align2::LEFT_CENTER,
            theme::tracked(title),
            egui::FontId::new(10.5, theme::bold_family()),
            theme::TEXT,
        );
        p.rect_stroke(
            rect,
            radius,
            Stroke::new(1.0_f32, theme::BORDER),
            egui::StrokeKind::Inside,
        );
    }
    let action_rect = Rect::from_min_max(
        Pos2::new(rect.right() - 320.0, header.top()),
        Pos2::new(rect.right() - 8.0, header.bottom()),
    );
    ui.scope_builder(
        egui::UiBuilder::new()
            .max_rect(action_rect)
            .layout(Layout::right_to_left(Align::Center)),
        |ui| actions(ui),
    );
    let body = Rect::from_min_max(
        Pos2::new(rect.left() + 1.0, header.bottom() + 1.0),
        Pos2::new(rect.right() - 1.0, rect.bottom() - 1.0),
    );
    ui.scope_builder(
        egui::UiBuilder::new()
            .max_rect(body)
            .layout(Layout::top_down(Align::Min)),
        |ui| {
            ui.set_clip_rect(body.intersect(ui.clip_rect()));
            add_contents(ui);
        },
    );
}

/// Evidence destination, matching the reference `EvidencePanel`: SHA-256 chain
/// integrity card on top; below it, side by side, the Incident log table
/// (level / camera chips, fixed columns, alternating row tint) and the latest
/// chain records (`#hash16 ← prev8`).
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
        reload_chain_records(api, state);
    }

    // ── integrity card ────────────────────────────────────────────────
    let verify_val: Option<Value> = state.ev_verify.clone().or_else(|| evidence.cloned());
    let ok = verify_val
        .as_ref()
        .and_then(|v| v.get("ok"))
        .and_then(Value::as_bool)
        == Some(true);
    let failed = verify_val.is_some() && !ok;
    let (color, headline, sub): (Color32, &str, String) = if !state.ev_verify_err.is_empty() {
        (theme::AMBER, "UNVERIFIED", state.ev_verify_err.clone())
    } else if let Some(v) = &verify_val {
        if ok {
            (
                theme::GREEN,
                "CHAIN INTACT",
                format!(
                    "{} records verified · no tampering detected",
                    ji64(v, &["records"]).unwrap_or(0)
                ),
            )
        } else {
            (
                theme::RED,
                "INTEGRITY FAILURE",
                format!(
                    "Chain breaks at record {} — evidence after this point cannot be trusted. Preserve {} and escalate.",
                    ji64(v, &["bad_line"]).unwrap_or(0),
                    jstr(v, &["path"]).unwrap_or("the chain file")
                ),
            )
        }
    } else {
        (theme::MUTED, "NOT CHECKED", String::new())
    };
    let tip = verify_val
        .as_ref()
        .and_then(|v| v.get("tip"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let checked = verify_val.as_ref().and_then(|v| {
        jf64(v, &["checked_at"]).map(|c| (c, jf64(v, &["elapsed_ms"]).unwrap_or(0.0)))
    });
    let mut do_verify = false;
    let mut copy_tip: Option<String> = None;
    let full_w = ui.available_width();
    let card = egui::Frame::new()
        .fill(if failed {
            theme::tint(theme::RED, 0.10)
        } else {
            theme::SURFACE
        })
        .stroke(Stroke::new(
            1.0_f32,
            if failed { theme::RED } else { theme::BORDER },
        ))
        .corner_radius(egui::CornerRadius::same(theme::RADIUS))
        .inner_margin(egui::Margin {
            left: 18,
            right: 14,
            top: 12,
            bottom: 12,
        })
        .show(ui, |ui| {
            ui.set_width((full_w - 34.0).max(200.0));
            ui.horizontal(|ui| {
                let (ir, _) = ui.allocate_exact_size(Vec2::splat(30.0), Sense::hover());
                icons::paint(
                    ui,
                    ir,
                    if ok { Icon::ShieldCheck } else { Icon::Warn },
                    color,
                );
                ui.add_space(10.0);
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.label(
                        RichText::new(theme::tracked("EVIDENCE CHAIN · SHA-256"))
                            .size(9.0)
                            .color(theme::MUTED),
                    );
                    ui.label(RichText::new(headline).size(17.0).strong().color(color));
                    if !sub.is_empty() {
                        ui.label(RichText::new(&sub).size(11.5).color(theme::MUTED));
                    }
                    if let Some(t) = &tip {
                        ui.add_space(2.0);
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            ui.label(
                                RichText::new(theme::tracked("TIP"))
                                    .size(9.0)
                                    .color(theme::FAINT),
                            );
                            ui.add(
                                egui::Label::new(
                                    RichText::new(t).monospace().size(10.5).color(theme::MUTED),
                                )
                                .truncate(),
                            );
                            if ui
                                .add(egui::Button::new(RichText::new("Copy").size(10.0)).small())
                                .clicked()
                            {
                                copy_tip = Some(t.clone());
                            }
                        });
                    }
                });
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.vertical(|ui| {
                        ui.with_layout(Layout::top_down(Align::Max), |ui| {
                            let btn = egui::Button::new(
                                RichText::new(theme::tracked("VERIFY NOW"))
                                    .family(theme::bold_family())
                                    .size(11.0)
                                    .color(Color32::BLACK),
                            )
                            .fill(theme::GREEN)
                            .stroke(Stroke::NONE)
                            .min_size(Vec2::new(128.0, 30.0));
                            if ui.add(btn).clicked() {
                                do_verify = true;
                            }
                            if let Some((c, ms)) = checked {
                                ui.add_space(4.0);
                                ui.label(
                                    RichText::new(format!("checked {} · {ms} ms", hms(c)))
                                        .monospace()
                                        .size(9.5)
                                        .color(theme::MUTED),
                                );
                            }
                        });
                    });
                });
            });
        });
    // 4px status bar on the left edge of the card.
    let cr = card.response.rect;
    ui.painter().rect_filled(
        Rect::from_min_size(
            cr.min + egui::vec2(1.0, 1.0),
            Vec2::new(4.0, cr.height() - 2.0),
        ),
        egui::CornerRadius::same(2),
        color,
    );
    if let Some(t) = copy_tip {
        ui.ctx().copy_text(t);
        ok_toast(state, "Tip hash copied");
    }
    if do_verify {
        state.ev_verify_err.clear();
        match api.get_json("/api/evidence/verify") {
            Ok(v) => {
                state.ev_verify = Some(v);
                ok_toast(state, "Evidence chain re-verified");
            }
            Err(e) => state.ev_verify_err = e,
        }
    }

    ui.add_space(12.0);

    // ── incident log + chain records ──────────────────────────────────
    let rows: Vec<Value> = events
        .and_then(|v| v.get("events"))
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let available = events
        .map(|v| v.get("available").and_then(Value::as_bool) != Some(false))
        .unwrap_or(false);
    let counts = events
        .and_then(|v| v.get("counts"))
        .cloned()
        .unwrap_or(Value::Null);
    let critical = ji64(&counts, &["Critical"]).unwrap_or(0);
    let high = ji64(&counts, &["High"]).unwrap_or(0);
    let cams: Vec<i64> = rows
        .iter()
        .filter_map(|r| ji64(r, &["cam_id"]))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let filtered: Vec<Value> = rows
        .iter()
        .filter(|r| {
            if let Some(l) = &state.ev_level {
                if jstr(r, &["level", "severity"]) != Some(l.as_str()) {
                    return false;
                }
            }
            if let Some(c) = state.ev_cam {
                if ji64(r, &["cam_id"]) != Some(c) {
                    return false;
                }
            }
            true
        })
        .cloned()
        .collect();

    let gap = 12.0;
    let left_w = ((full_w - gap) * 3.0 / 5.0).floor().max(320.0);
    let right_w = (full_w - gap - left_w).max(200.0);
    let row_h = ui.available_height().max(280.0);
    let list_h = (row_h - 36.0 - 1.0 - 42.0 - 25.0 - 2.0).max(90.0);
    let mut reload_events = false;
    let mut reload_records = false;

    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing = Vec2::ZERO;

        // ── Incident log ──────────────────────────────────────────────
        ev_panel(
            ui,
            "Incident log",
            left_w,
            row_h,
            |ui| {
                ui.add_space(8.0);
                ui.label(
                    RichText::new(format!("HIGH {high}"))
                        .monospace()
                        .size(10.5)
                        .strong()
                        .color(theme::AMBER),
                );
                ui.add_space(8.0);
                ui.label(
                    RichText::new(format!("CRITICAL {critical}"))
                        .monospace()
                        .size(10.5)
                        .strong()
                        .color(theme::RED),
                );
                ui.add_space(6.0);
                if ui
                    .add(egui::Button::new(RichText::new("Reload").size(10.0)).small())
                    .clicked()
                {
                    reload_events = true;
                }
            },
            |ui| {
                egui::Frame::new()
                    .inner_margin(egui::Margin {
                        left: 12,
                        right: 12,
                        top: 8,
                        bottom: 8,
                    })
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
                            if ref_chip(
                                ui,
                                "ALL LEVELS",
                                state.ev_level.is_none(),
                                theme::GREEN,
                            )
                            .clicked()
                            {
                                state.ev_level = None;
                            }
                            if ref_chip(
                                ui,
                                "CRITICAL",
                                state.ev_level.as_deref() == Some("Critical"),
                                theme::RED,
                            )
                            .clicked()
                            {
                                state.ev_level = Some("Critical".into());
                            }
                            if ref_chip(
                                ui,
                                "HIGH",
                                state.ev_level.as_deref() == Some("High"),
                                theme::AMBER,
                            )
                            .clicked()
                            {
                                state.ev_level = Some("High".into());
                            }
                            ui.add_space(10.0);
                            if ref_chip(ui, "ALL CAMS", state.ev_cam.is_none(), theme::GREEN)
                                .clicked()
                            {
                                state.ev_cam = None;
                            }
                            for c in &cams {
                                if ref_chip(
                                    ui,
                                    &crate::cam_label(*c),
                                    state.ev_cam == Some(*c),
                                    theme::GREEN,
                                )
                                .clicked()
                                {
                                    state.ev_cam = Some(*c);
                                }
                            }
                        });
                    });
                theme::divider(ui);
                let (hrect, _) = ui.allocate_exact_size(
                    Vec2::new(ui.available_width().max(10.0), 25.0),
                    Sense::hover(),
                );
                {
                    let p = ui.painter();
                    p.rect_filled(hrect, 0.0, theme::SURFACE_ALT);
                    let head_font = egui::FontId::new(9.0, theme::bold_family());
                    let mut hx = hrect.left() + 12.0;
                    for (label, w) in [
                        ("TIME (LOCAL)", 138.0),
                        ("CAM", 64.0),
                        ("LEVEL", 78.0),
                        ("SCORE", 50.0),
                        ("P / V", 60.0),
                        ("DETAIL", 0.0),
                    ] {
                        p.text(
                            Pos2::new(hx, hrect.center().y),
                            Align2::LEFT_CENTER,
                            theme::tracked(label),
                            head_font.clone(),
                            theme::MUTED,
                        );
                        hx += if w > 0.0 { w } else { 40.0 };
                    }
                    let hash_x = (hrect.right() - 12.0 - 98.0).max(hx);
                    p.text(
                        Pos2::new(hash_x, hrect.center().y),
                        Align2::LEFT_CENTER,
                        theme::tracked("EV HASH"),
                        head_font,
                        theme::MUTED,
                    );
                }
                if events.is_none() {
                    theme::empty_state(ui, "Loading incidents...");
                } else if !available {
                    theme::empty_state(
                        ui,
                        "Event store not open yet — the inference worker starts it once the pipeline runs.",
                    );
                } else if filtered.is_empty() {
                    theme::empty_state(ui, "No incidents recorded for this filter.");
                } else {
                    egui::ScrollArea::vertical()
                        .id_salt("ev_incident_rows")
                        .max_height(list_h)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 0.0;
                            for (i, r) in filtered.iter().enumerate() {
                                let level = jstr(r, &["level", "severity"]).unwrap_or("");
                                let color = match level {
                                    "Critical" => theme::RED,
                                    "High" => theme::AMBER,
                                    "Plate" => theme::PLATE,
                                    _ => theme::MUTED,
                                };
                                let parsed: Value;
                                let d: &Value = match r.get("details") {
                                    Some(Value::String(s)) => {
                                        parsed = serde_json::from_str::<Value>(s)
                                            .unwrap_or(Value::Null);
                                        &parsed
                                    }
                                    Some(v) => v,
                                    None => &Value::Null,
                                };
                                let detail = ev_detail(d);
                                let hash = jstr(r, &["ev_hash"]).unwrap_or("");
                                let (rect, _) = ui.allocate_exact_size(
                                    Vec2::new(ui.available_width().max(10.0), 30.0),
                                    Sense::hover(),
                                );
                                if i % 2 == 1 {
                                    ui.painter().rect_filled(
                                        rect,
                                        0.0,
                                        Color32::from_rgba_unmultiplied(255, 255, 255, 8),
                                    );
                                }
                                ui.painter().rect_filled(
                                    Rect::from_min_size(rect.min, Vec2::new(2.0, rect.height())),
                                    0.0,
                                    color,
                                );
                                let inner = Rect::from_min_max(
                                    Pos2::new(rect.left() + 12.0, rect.top()),
                                    Pos2::new(rect.right() - 12.0, rect.bottom()),
                                );
                                ui.scope_builder(
                                    egui::UiBuilder::new()
                                        .max_rect(inner)
                                        .layout(Layout::left_to_right(Align::Center)),
                                    |ui| {
                                        let cell =
                                            |ui: &mut egui::Ui, w: f32, text: RichText| {
                                                ui.allocate_ui_with_layout(
                                                    Vec2::new(w, 24.0),
                                                    Layout::left_to_right(Align::Center),
                                                    |ui| {
                                                        ui.set_width(w);
                                                        ui.add(
                                                            egui::Label::new(text).truncate(),
                                                        );
                                                    },
                                                );
                                            };
                                        let mono = |t: String, col: Color32| {
                                            RichText::new(t).monospace().size(11.0).color(col)
                                        };
                                        cell(
                                            ui,
                                            138.0,
                                            mono(
                                                ev_ts(jf64(r, &["ts"]).unwrap_or(0.0)),
                                                theme::TEXT,
                                            ),
                                        );
                                        cell(
                                            ui,
                                            64.0,
                                            mono(
                                                crate::cam_label(
                                                    ji64(r, &["cam_id"]).unwrap_or(0),
                                                ),
                                                theme::TEXT,
                                            ),
                                        );
                                        cell(
                                            ui,
                                            78.0,
                                            RichText::new(level.to_uppercase())
                                                .size(10.0)
                                                .strong()
                                                .color(color),
                                        );
                                        cell(
                                            ui,
                                            50.0,
                                            mono(
                                                format!(
                                                    "{:.0}",
                                                    jf64(r, &["score"]).unwrap_or(0.0)
                                                ),
                                                theme::TEXT,
                                            ),
                                        );
                                        cell(
                                            ui,
                                            60.0,
                                            mono(
                                                format!(
                                                    "{} / {}",
                                                    ji64(r, &["persons"]).unwrap_or(0),
                                                    ji64(r, &["vehicles"]).unwrap_or(0)
                                                ),
                                                theme::MUTED,
                                            ),
                                        );
                                        let detail_w =
                                            (ui.available_width() - 90.0 - 8.0).max(40.0);
                                        cell(
                                            ui,
                                            detail_w,
                                            RichText::new(detail).size(11.0).color(theme::MUTED),
                                        );
                                        let htxt = if hash.is_empty() {
                                            "—".to_string()
                                        } else {
                                            format!(
                                                "{}…",
                                                hash.chars().take(10).collect::<String>()
                                            )
                                        };
                                        let resp = ui
                                            .allocate_ui_with_layout(
                                                Vec2::new(90.0, 24.0),
                                                Layout::left_to_right(Align::Center),
                                                |ui| {
                                                    ui.set_width(90.0);
                                                    ui.add(
                                                        egui::Label::new(
                                                            RichText::new(htxt)
                                                                .monospace()
                                                                .size(10.5)
                                                                .color(theme::FAINT),
                                                        )
                                                        .truncate(),
                                                    );
                                                },
                                            )
                                            .response;
                                        resp.on_hover_text(if hash.is_empty() {
                                            "not chained".to_string()
                                        } else {
                                            hash.to_string()
                                        });
                                    },
                                );
                            }
                        });
                }
            },
        );
        ui.add_space(gap);

        // ── Chain records (latest) ────────────────────────────────────
        ev_panel(
            ui,
            "Chain records (latest)",
            right_w,
            row_h,
            |ui| {
                ui.add_space(6.0);
                if ui
                    .add(egui::Button::new(RichText::new("Reload").size(10.0)).small())
                    .clicked()
                {
                    reload_records = true;
                }
            },
            |ui| {
                let recs: Vec<Value> = match &state.evidence_recent {
                    None => Vec::new(),
                    Some(Value::Array(a)) => a.clone(),
                    Some(v) => ["records", "entries", "chain", "recent", "items"]
                        .iter()
                        .find_map(|k| v.get(*k).and_then(|x| x.as_array()).cloned())
                        .unwrap_or_default(),
                };
                if state.evidence_recent.is_none() {
                    if state.evidence_recent_err.is_empty() {
                        theme::empty_state(ui, "Loading chain records...");
                    } else {
                        theme::empty_state(ui, &state.evidence_recent_err);
                    }
                } else if recs.is_empty() {
                    theme::empty_state(ui, "Chain is empty.");
                } else {
                    egui::ScrollArea::vertical()
                        .id_salt("ev_chain_records")
                        .max_height((row_h - 38.0).max(60.0))
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 0.0;
                            let w = ui.available_width();
                            for (i, rec) in recs.iter().enumerate() {
                                if i > 0 {
                                    theme::divider(ui);
                                }
                                let ev = rec.get("event").cloned().unwrap_or(Value::Null);
                                let h: String = jstr(rec, &["hash"])
                                    .unwrap_or("")
                                    .chars()
                                    .take(16)
                                    .collect();
                                let p: String = jstr(rec, &["prev_hash"])
                                    .unwrap_or("")
                                    .chars()
                                    .take(8)
                                    .collect();
                                egui::Frame::new()
                                    .inner_margin(egui::Margin {
                                        left: 12,
                                        right: 8,
                                        top: 7,
                                        bottom: 7,
                                    })
                                    .show(ui, |ui| {
                                        ui.set_width((w - 22.0).max(120.0));
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 8.0;
                                            ui.label(
                                                RichText::new(ev_ts(
                                                    jf64(rec, &["timestamp"]).unwrap_or(0.0),
                                                ))
                                                .monospace()
                                                .size(11.0)
                                                .color(theme::TEXT),
                                            );
                                            if let Some(c) = ji64(&ev, &["cam_id"]) {
                                                ui.label(
                                                    RichText::new(crate::cam_label(c))
                                                        .monospace()
                                                        .size(11.0)
                                                        .color(theme::TEXT),
                                                );
                                            }
                                            let kind = jstr(&ev, &["type"])
                                                .or_else(|| jstr(&ev, &["level"]))
                                                .or_else(|| jstr(&ev, &["category"]))
                                                .unwrap_or("event")
                                                .to_uppercase();
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(kind)
                                                        .size(9.5)
                                                        .strong()
                                                        .color(theme::CYAN),
                                                )
                                                .truncate(),
                                            );
                                        });
                                        ui.add_space(3.0);
                                        ui.label(
                                            RichText::new(format!("#{h}  ← {p}"))
                                                .monospace()
                                                .size(10.0)
                                                .color(theme::FAINT),
                                        );
                                    });
                            }
                        });
                }
            },
        );
    });

    if reload_events {
        refresh = true;
    }
    if reload_records {
        reload_chain_records(api, state);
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
fn outline_btn(ui: &mut egui::Ui, label: &str, color: Color32) -> egui::Response {
    ui.add(
        egui::Button::new(
            RichText::new(label)
                .family(theme::bold_family())
                .size(11.0)
                .color(color),
        )
        .fill(Color32::TRANSPARENT)
        .stroke(Stroke::new(1.0_f32, theme::BORDER)),
    )
}

/// Reference `SettingsPanel` order: Backend Process Management, Remote Access,
/// Server Connection, Polling, Console, About. The Rust-only extras (adaptive
/// calibration, offline retraining, box review pool, pipeline config) remain
/// reachable under a collapsed "Advanced" section at the bottom.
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

    // Seed the backend path fields from the live server once.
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

    egui::ScrollArea::vertical()
        .id_salt("settings_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            // ── Backend Process Management ─────────────────────────────
            theme::panel(ui, "Backend Process Management", None, |ui| {
                let pid = server_mgr.pid();
                let reachable = status.is_some();
                let (badge, badge_col) = if let Some(p) = pid {
                    (format!("ONLINE • PID {p}"), theme::GREEN)
                } else if reachable {
                    ("ONLINE • EXTERNAL".to_string(), theme::GREEN)
                } else {
                    ("STOPPED".to_string(), theme::RED)
                };
                let mode = if pid.is_some() {
                    "Managed (started by this client)"
                } else if reachable {
                    "Attached (server already running)"
                } else {
                    "Stopped"
                };
                ui.horizontal(|ui| {
                    theme::status_badge(ui, &badge, badge_col);
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(format!("Launch Mode: {mode}"))
                            .size(12.0)
                            .color(theme::MUTED),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Logs")
                                        .family(theme::bold_family())
                                        .size(10.5)
                                        .color(theme::MUTED),
                                )
                                .fill(Color32::TRANSPARENT)
                                .stroke(Stroke::new(1.0_f32, theme::BORDER)),
                            )
                            .on_hover_text("Open Terminal Logs")
                            .clicked()
                        {
                            state.open_console = true;
                        }
                        if pid.is_some() {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("Stop")
                                            .family(theme::bold_family())
                                            .size(11.0)
                                            .color(Color32::WHITE),
                                    )
                                    .fill(theme::RED)
                                    .stroke(Stroke::NONE),
                                )
                                .clicked()
                            {
                                server_mgr.stop();
                                ok_toast(state, "Backend stopped");
                                refresh = true;
                            }
                            ui.add_space(4.0);
                            if outline_btn(ui, "Restart", theme::TEXT).clicked() {
                                state.confirm_restart = true;
                            }
                        } else if theme::filled_button(
                            ui,
                            "Turn On Backend",
                            theme::GREEN,
                            Color32::BLACK,
                        )
                        .clicked()
                        {
                            server_mgr.start_with_paths(
                                state.server_port,
                                state.server_https_port,
                                &state.server_config_path,
                                &state.server_models_dir,
                                &state.server_data_dir,
                            );
                            ok_toast(state, "Backend start requested");
                            refresh = true;
                        }
                    });
                });
                if !server_mgr.status.is_empty() {
                    ui.add_space(4.0);
                    theme::small_mono(ui, format!("backend: {}", server_mgr.status));
                }
                if state.confirm_restart {
                    ui.add_space(6.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(
                                "Restart the local backend now? Live feeds stop until it is back.",
                            )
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
                            ok_toast(state, "Backend restarting");
                            refresh = true;
                        }
                        if ui.button("Cancel").clicked() {
                            state.confirm_restart = false;
                        }
                    });
                }

                ui.add_space(14.0);
                theme::divider(ui);
                ui.add_space(14.0);

                ui.label(
                    RichText::new("Backend Config File")
                        .size(11.0)
                        .color(theme::MUTED),
                );
                ui.add_space(6.0);
                ui.add(
                    egui::TextEdit::singleline(&mut state.server_config_path)
                        .hint_text("config.yaml (ships next to the server)")
                        .desired_width(f32::INFINITY),
                );
                ui.add_space(10.0);
                ui.label(
                    RichText::new("Models Directory")
                        .size(11.0)
                        .color(theme::MUTED),
                );
                ui.add_space(6.0);
                ui.add(
                    egui::TextEdit::singleline(&mut state.server_models_dir)
                        .hint_text("models (ships next to the server)")
                        .desired_width(f32::INFINITY),
                );
                ui.add_space(10.0);
                ui.label(
                    RichText::new("Data Directory")
                        .size(11.0)
                        .color(theme::MUTED),
                );
                ui.add_space(6.0);
                ui.add(
                    egui::TextEdit::singleline(&mut state.server_data_dir)
                        .hint_text("data")
                        .desired_width(f32::INFINITY),
                );
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    theme::field_label(ui, "http port");
                    ui.add(egui::DragValue::new(&mut state.server_port).range(1..=65535));
                    ui.add_space(8.0);
                    theme::field_label(ui, "https port");
                    ui.add(egui::DragValue::new(&mut state.server_https_port).range(1..=65535));
                });
                ui.add_space(6.0);
                ui.label(
                    RichText::new(
                        "The native ibvap-server.exe ships next to the client and \
                         takes these as --config / --models-dir / --data-dir when \
                         the client launches it. Clear a field to use the server \
                         defaults.",
                    )
                    .size(10.0)
                    .color(theme::MUTED),
                );
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if outline_btn(ui, "Save Backend Paths", theme::TEXT).clicked() {
                            ok_toast(state, "Backend settings saved.");
                        }
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Reset to defaults")
                                        .family(theme::bold_family())
                                        .size(11.0)
                                        .color(theme::GREEN),
                                )
                                .fill(Color32::TRANSPARENT)
                                .stroke(Stroke::NONE),
                            )
                            .clicked()
                        {
                            state.server_config_path.clear();
                            state.server_models_dir.clear();
                            state.server_data_dir.clear();
                            state.server_port = crate::BACKEND_PORT;
                            state.server_https_port = crate::BACKEND_HTTPS_PORT;
                        }
                    });
                });
            });
            ui.add_space(12.0);

            // ── Remote Access ──────────────────────────────────────────
            theme::panel(ui, "Remote Access", None, |ui| {
                remote_access_panel(ui, settings, tunnel_mgr, state, status);
            });
            ui.add_space(12.0);

            // ── Server Connection ──────────────────────────────────────
            theme::panel(ui, "Server Connection", None, |ui| {
                ui.label(
                    RichText::new("Base URL — the IBVAP HTTP listener")
                        .size(11.0)
                        .color(theme::MUTED),
                );
                ui.add_space(8.0);
                let mut connect = false;
                ui.horizontal(|ui| {
                    let bw = (ui.available_width() - 100.0).max(140.0);
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut settings.server_url)
                            .hint_text("http://host:8090")
                            .desired_width(bw),
                    );
                    if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                        connect = true;
                    }
                    if theme::filled_button(ui, "Connect", theme::GREEN, Color32::BLACK).clicked()
                    {
                        connect = true;
                    }
                });
                if connect {
                    let v = settings
                        .server_url
                        .trim()
                        .trim_end_matches('/')
                        .to_string();
                    let host = v
                        .strip_prefix("http://")
                        .or_else(|| v.strip_prefix("https://"))
                        .unwrap_or("");
                    if host.trim().is_empty() {
                        err_toast(
                            state,
                            "Base URL must start with http:// or https:// and include a host",
                        );
                    } else {
                        settings.server_url = v.clone();
                        match settings.save() {
                            Ok(()) => {
                                ok_toast(state, format!("Connecting to {v}…"));
                                refresh = true;
                            }
                            Err(e) => err_toast(state, e),
                        }
                    }
                }
                ui.add_space(6.0);
                ui.label(
                    RichText::new("default http://127.0.0.1:8090")
                        .size(10.0)
                        .color(theme::MUTED),
                );
                ui.add_space(14.0);
                theme::divider(ui);
                ui.add_space(12.0);
                theme::field_label(ui, "API WRITE TOKEN");
                ui.add_space(6.0);
                let mut save_token = false;
                ui.horizontal(|ui| {
                    let bw = (ui.available_width() - 170.0).max(140.0);
                    ui.add(
                        egui::TextEdit::singleline(&mut settings.api_token)
                            .password(!state.show_token)
                            .hint_text("not needed - read automatically from the local backend")
                            .desired_width(bw),
                    );
                    if outline_btn(ui, if state.show_token { "Hide" } else { "Show" }, theme::MUTED)
                        .on_hover_text(if state.show_token {
                            "Hide token"
                        } else {
                            "Show token"
                        })
                        .clicked()
                    {
                        state.show_token = !state.show_token;
                    }
                    if outline_btn(ui, "Save token", theme::TEXT).clicked() {
                        save_token = true;
                    }
                });
                if save_token {
                    settings.api_token = settings.api_token.trim().to_string();
                    match settings.save() {
                        Ok(()) => {
                            ok_toast(state, "API token saved.");
                            refresh = true;
                        }
                        Err(e) => err_toast(state, e),
                    }
                }
                ui.add_space(6.0);
                ui.label(
                    RichText::new(
                        "The server refuses camera, fence, model and shutdown changes \
                         from other machines unless this token is sent. Local servers \
                         need nothing here.",
                    )
                    .size(10.0)
                    .color(theme::MUTED),
                );
            });
            ui.add_space(12.0);

            // ── Polling ────────────────────────────────────────────────
            theme::panel(ui, "Polling", None, |ui| {
                let mut ms = (settings.poll_secs * 1000.0).clamp(300.0, 5000.0);
                ui.label(
                    RichText::new(format!("/status every {:.0} ms", ms.round()))
                        .size(12.0)
                        .color(theme::TEXT),
                );
                let resp = ui.add(
                    egui::Slider::new(&mut ms, 300.0..=5000.0)
                        .step_by(100.0)
                        .show_value(false),
                );
                if resp.changed() {
                    settings.poll_secs = (ms / 1000.0).clamp(0.3, 5.0);
                }
                if resp.drag_stopped() || (resp.changed() && !resp.dragged()) {
                    if let Err(e) = settings.save() {
                        err_toast(state, e);
                    }
                }
                ui.label(
                    RichText::new(
                        "Lower = snappier UI, more requests. 1000 ms matches the web dashboard.",
                    )
                    .size(10.0)
                    .color(theme::MUTED),
                );
            });
            ui.add_space(12.0);

            // ── Console ────────────────────────────────────────────────
            theme::panel(ui, "Console", None, |ui| {
                let mut alarm = settings.sound_alarm;
                if ui
                    .checkbox(&mut alarm, RichText::new("Audible alarm").size(13.0).color(theme::TEXT))
                    .changed()
                {
                    settings.sound_alarm = alarm;
                    if let Err(e) = settings.save() {
                        err_toast(state, e);
                    }
                }
                ui.label(
                    RichText::new("Repeats every 6 s while a critical alert is unacknowledged.")
                        .size(11.0)
                        .color(theme::MUTED),
                );
                ui.add_space(8.0);
                theme::field_label(ui, "KEYBOARD");
                ui.add_space(6.0);
                for (keys, what) in [
                    ("Ctrl+1 .. Ctrl+9", "Switch view"),
                    ("Ctrl+K", "Acknowledge newest alarm"),
                    ("Ctrl+Shift+K", "Acknowledge all alarms"),
                    ("F5", "Refresh now"),
                ] {
                    ui.horizontal(|ui| {
                        ui.allocate_ui_with_layout(
                            Vec2::new(130.0, 18.0),
                            Layout::left_to_right(Align::Center),
                            |ui| {
                                ui.label(RichText::new(keys).monospace().size(11.5).color(theme::TEXT));
                            },
                        );
                        ui.label(RichText::new(what).size(11.5).color(theme::MUTED));
                    });
                }
            });
            ui.add_space(12.0);

            // ── About ──────────────────────────────────────────────────
            theme::panel(ui, "About", None, |ui| {
                ui.label(
                    RichText::new("IBVAP Command Client")
                        .strong()
                        .size(11.5)
                        .color(theme::TEXT),
                );
                ui.add_space(4.0);
                ui.label(
                    RichText::new(
                        "AI-Based Intelligent Video Analytics Platform for Border Surveillance.\n\
                         Supports full backend lifecycle management, real-time mosaic surveillance, \
                         weapons detection, ANPR license plate parsing, pose estimation, and \
                         hot-swapping of every trained model.",
                    )
                    .size(11.0)
                    .color(theme::MUTED),
                );
            });
            ui.add_space(12.0);

            // ── Advanced (Rust-only extras, collapsed by default) ──────
            let adv_id = ui.make_persistent_id("settings_advanced");
            let adv = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                adv_id,
                false,
            );
            adv.show_header(ui, |ui| {
                ui.label(
                    RichText::new(theme::tracked("ADVANCED — CALIBRATION, RETRAINING, BOX REVIEW, PIPELINE"))
                        .size(10.5)
                        .color(theme::MUTED),
                );
            })
            .body(|ui| {
                theme::panel(ui, "Adaptive Calibration", None, |ui| {
                    theme::card(ui, |ui| {
                        refresh |= calibration_controls(ui, api, state);
                        if let Some(cal) = status.and_then(|s| s.pointer("/learning/calibration"))
                        {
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
                                let compact =
                                    serde_json::to_string(cal.get("snapshot").unwrap_or(cal))
                                        .unwrap_or_default();
                                theme::small_mono(
                                    ui,
                                    compact.chars().take(160).collect::<String>(),
                                );
                            });
                        }
                    });
                });
                ui.add_space(12.0);

                theme::panel(ui, "Offline Retraining", None, |ui| {
                    theme::card(ui, |ui| {
                        refresh |= retrain_controls(ui, api, state, false);
                        ui.add_space(4.0);
                        show_train_status(ui, status);
                    });
                });
                ui.add_space(12.0);

                theme::panel(ui, "Learning Review Pool & Box Review", None, |ui| {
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
                                    let verdict =
                                        it["verdict"].as_str().unwrap_or("pending");
                                    let sel = state.review_id.as_deref() == Some(id);
                                    let url = format!("/learn/thumb/{id}.jpg");
                                    let resp =
                                        thumb(ui, ctx, api, state, &url, Vec2::new(64.0, 40.0));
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
                                                    it["boxes"]
                                                        .as_array()
                                                        .map(|a| a.len())
                                                        .unwrap_or(0)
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
                                ui.add(
                                    egui::DragValue::new(&mut state.review_new_cls).range(0..=99),
                                );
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
                                                    ok_toast(
                                                        state,
                                                        format!("Saved {verdict} for {id}"),
                                                    );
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
                });
                ui.add_space(12.0);

                theme::panel(ui, "Pipeline Config", None, |ui| {
                    refresh |= pipeline_config_editor(ui, api, state);
                });
            });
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
