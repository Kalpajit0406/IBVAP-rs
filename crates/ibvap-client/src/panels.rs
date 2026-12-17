//! IBVAP command-center panels: mosaic monitor, alerts, fences, cameras,
//! models, snapshots/clips, ANPR, faces, evidence and learning/settings.
use crate::client::{ApiClient, ClientSettings};
use crate::live_ws::{decode_jpeg_to_egui, draw_overlays, CameraFeed};
use crate::managers::{qr_matrix, ServerManager, TunnelManager};
use crate::theme;
use eframe::egui::{
    self, Align, Align2, Color32, Layout, Pos2, Rect, RichText, Sense, Stroke, TextureHandle, Vec2,
};
use ibvap_core::Fence;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;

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
        }
    }
}

fn ok_toast(state: &mut UiState, msg: impl Into<String>) {
    state.toast = Some((msg.into(), false));
}
fn err_toast(state: &mut UiState, msg: impl Into<String>) {
    state.toast = Some((msg.into(), true));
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

pub fn open_preview(
    ctx: &egui::Context,
    api: &ApiClient,
    state: &mut UiState,
    url: &str,
    label: &str,
) {
    match api.get_bytes(url).and_then(|b| {
        decode_jpeg_to_egui(&b).ok_or_else(|| "could not decode JPEG".to_string())
    }) {
        Ok(img) => {
            state.preview_url = url.to_string();
            state.preview_label = label.to_string();
            state.preview_snap_file = Some(label.to_string());
            state.preview_tex =
                Some(ctx.load_texture("snapshot_preview", img, egui::TextureOptions::LINEAR));
        }
        Err(e) => {
            state.preview_snap_file = None;
            state.toast = Some((format!("snapshot preview failed: {e}"), true));
        }
    }
}

pub fn show_preview_modal(ctx: &egui::Context, state: &mut UiState) {
    if state.preview_snap_file.is_none() {
        return;
    }
    let mut open = true;
    let mut close = false;
    egui::Window::new(format!("Snapshot — {}", state.preview_label))
        .id(egui::Id::new("snapshot_preview_modal"))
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
            if let Some(tex) = &state.preview_tex {
                let sz = tex.size_vec2();
                let w = 760.0_f32.min(sz.x.max(320.0));
                let h = w * sz.y / sz.x.max(1.0);
                ui.image((tex.id(), Vec2::new(w, h.min(560.0))));
                ui.add_space(4.0);
                theme::small_mono(ui, &state.preview_url);
            } else {
                theme::empty_state(ui, "No image loaded");
            }
            if ui.button("Close").clicked() {
                close = true;
            }
        });
    if !open || close {
        state.preview_snap_file = None;
        state.preview_tex = None;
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
        let specialised = !matches!(state.retrain_mode.as_str(), "detector" | "posture");
        if !compact && specialised {
            ui.label("epochs");
            ui.add(egui::DragValue::new(&mut state.retrain_epochs).range(0..=500));
            ui.label("batch");
            ui.add(egui::DragValue::new(&mut state.retrain_batch).range(0..=256));
            if state.retrain_mode == "thermal" {
                ui.label("freeze");
                ui.add(egui::DragValue::new(&mut state.retrain_freeze).range(0..=64));
            }
        }
        if state.retrain_mode == "anpr" {
            ui.checkbox(&mut state.retrain_ocr, "--ocr");
        }
        if ui.button("Start Retrain").clicked() {
            let mut body = serde_json::Map::new();
            body.insert("mode".into(), json!(state.retrain_mode));
            if state.retrain_dry_run {
                body.insert("dry_run".into(), json!(true));
            }
            if specialised && state.retrain_epochs > 0 {
                body.insert("epochs".into(), json!(state.retrain_epochs));
            }
            if specialised && state.retrain_batch > 0 {
                body.insert("batch".into(), json!(state.retrain_batch));
            }
            if state.retrain_mode == "thermal" && state.retrain_freeze > 0 {
                body.insert("freeze".into(), json!(state.retrain_freeze));
            }
            if state.retrain_mode == "anpr" {
                body.insert(
                    "target".into(),
                    json!(if state.retrain_ocr { "ocr" } else { "detector" }),
                );
            }
            match api.post_json("/api/learn/retrain", &Value::Object(body)) {
                Ok(v) => {
                    ok_toast(
                        state,
                        format!(
                            "Retrain started: {}",
                            v["script"].as_str().unwrap_or("?")
                        ),
                    );
                    refresh = true;
                }
                Err(e) => err_toast(state, e),
            }
        }
    });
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
        ui.label(RichText::new(format!("CAM-{:02}", cam_id + 1)).strong().color(theme::TEXT));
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
                        ok_toast(state, format!("Reconnect requested for CAM-{:02}", cam_id + 1));
                        refresh = true;
                    }
                    Err(e) => err_toast(state, e),
                }
            }
            let pinned = mains.contains(&cam_id);
            if ui.small_button(if pinned { "Unpin" } else { "Pin" }).clicked() {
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
    draw_overlays(
        &painter,
        rect,
        feed.and_then(|f| f.meta.as_ref()),
        &cam_fences,
        settings.show_fences,
        settings.show_trails,
        settings.show_skeletons,
    );
    if state.draft.active && state.draft.cam_id == cam_id {
        painter.rect_stroke(
            rect,
            egui::CornerRadius::same(3),
            Stroke::new(1.5_f32, theme::AMBER),
            egui::StrokeKind::Inside,
        );
        if resp.clicked() {
            if let Some(pos) = resp.interact_pointer_pos() {
                let nx = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0) as f64;
                let ny = ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0) as f64;
                state.draft.points.push([
                    (nx * 10000.0).round() / 10000.0,
                    (ny * 10000.0).round() / 10000.0,
                ]);
            }
        }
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
        if draft_pts.len() >= 2 {
            painter.line(draft_pts.clone(), Stroke::new(2.0_f32, theme::PLATE));
        }
        for dp in draft_pts {
            painter.circle_filled(dp, 4.0, theme::PLATE);
        }
    }
    ui.add_space(4.0);
    refresh
}

fn save_fences(
    api: &ApiClient,
    fences: &[Fence],
    state: &mut UiState,
) -> bool {
    let mut all: Vec<Value> = fences
        .iter()
        .filter_map(|f| serde_json::to_value(f).ok())
        .collect();
    all.push(state.draft.to_fence_json());
    match api.post_json("/api/fences", &json!({ "fences": all })) {
        Ok(_) => {
            ok_toast(state, "Fence saved");
            state.draft.points.clear();
            state.draft.active = false;
            true
        }
        Err(e) => {
            err_toast(state, e);
            false
        }
    }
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
                    if ui.selectable_label(state.monitor_tab == idx, *label).clicked() {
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
                                        theme::status_badge(
                                            ui,
                                            sev,
                                            theme::severity_color(sev),
                                        );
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
                                        ui.selectable_value(
                                            &mut state.draft.severity,
                                            s.into(),
                                            s,
                                        );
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
                                        ui.selectable_value(
                                            &mut state.draft.inbound,
                                            d.into(),
                                            d,
                                        );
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
                        ui.horizontal_wrapped(|ui| {
                            theme::small_mono(
                                ui,
                                format!("{} points", state.draft.points.len()),
                            );
                            if ui.small_button("Clear points").clicked() {
                                state.draft.points.clear();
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
                                    ui.with_layout(
                                        Layout::right_to_left(Align::Center),
                                        |ui| {
                                            if ui.small_button("Delete").clicked() {
                                                match api
                                                    .delete_json(&format!("/api/fences/{}", f.id))
                                                {
                                                    Ok(_) => {
                                                        ok_toast(state, "Fence deleted");
                                                        refresh_needed = true;
                                                    }
                                                    Err(e) => err_toast(state, e),
                                                }
                                            }
                                        },
                                    );
                                });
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
                            theme::small_mono(ui, format!("Review pool: {n} items ({pending} pending)"));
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
        if ui
            .selectable_label(layout_mode == "grid", "Grid")
            .clicked()
        {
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
    if state.draft.active {
        ui.label(
            RichText::new(format!(
                "Fence drawing active for CAM-{:02} — click target tile to add vertices ({} pts).",
                state.draft.cam_id + 1,
                state.draft.points.len()
            ))
            .color(theme::AMBER)
            .size(11.5),
        );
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
                                    let tw = (main_w - if mcols == 2 { 6.0 } else { 0.0 }) / mcols as f32;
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
                let tile_w = ((avail.x - 16.0 - (cols as f32 - 1.0) * 6.0) / cols as f32).max(180.0);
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
                    ("Engine", status["engine"].as_str().unwrap_or("ibvap-rs").into()),
                    ("Provider", status["provider"].as_str().unwrap_or("none").into()),
                    ("Active Model", status["active_model"].as_str().unwrap_or("?").into()),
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
                        ui.label(
                            RichText::new(v)
                                .monospace()
                                .size(14.0)
                                .color(theme::TEXT),
                        );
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
                            status["learning"]["harvester"]["harvested"]
                                .to_string(),
                        ),
                        (
                            "kept",
                            status["learning"]["harvester"]["kept"].to_string(),
                        ),
                        (
                            "pending",
                            status["learning"]["harvester"]["pending"].to_string(),
                        ),
                        (
                            "anpr confirmed",
                            status["anpr"]["confirmed"].to_string(),
                        ),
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

pub fn show_cameras(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    api: &ApiClient,
    streams: Option<&Value>,
    mobile_info: Option<&Value>,
    state: &mut UiState,
) -> bool {
    let mut refresh = false;
    egui::ScrollArea::vertical()
        .id_salt("cameras_scroll")
        .show(ui, |ui| {
            theme::section_header(ui, "Camera Streams");
            theme::card(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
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
                            .desired_width(260.0),
                    );
                    if ui.button("Probe").clicked() {
                        if state.new_stream_url.trim().is_empty() {
                            err_toast(state, "URL is required");
                        } else {
                            state.probe_result = match api.post_json(
                                "/api/streams/probe",
                                &json!({ "url": state.new_stream_url }),
                            ) {
                                Ok(v) => {
                                    if v["ok"].as_bool().unwrap_or(false) {
                                        format!(
                                            "OK codec={} {}x{} fps={:.1} latency={:.0}ms",
                                            v["codec"].as_str().unwrap_or("-"),
                                            v["width"].as_u64().unwrap_or(0),
                                            v["height"].as_u64().unwrap_or(0),
                                            v["fps"].as_f64().unwrap_or(0.0),
                                            v["latency_ms"].as_f64().unwrap_or(0.0)
                                        )
                                    } else {
                                        format!("FAILED: {}", v["error"].as_str().unwrap_or("probe failed"))
                                    }
                                }
                                Err(e) => e,
                            };
                        }
                    }
                    if ui.button("Add Stream").clicked() {
                        if state.new_stream_url.trim().is_empty() {
                            err_toast(state, "URL is required");
                        } else {
                            match api.post_json(
                                "/api/streams",
                                &json!({
                                    "name": state.new_stream_name,
                                    "url": state.new_stream_url
                                }),
                            ) {
                                Ok(_) => {
                                    state.new_stream_name.clear();
                                    ok_toast(state, "Stream added");
                                    refresh = true;
                                }
                                Err(e) => err_toast(state, e),
                            }
                        }
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    if ui.button("ONVIF Discover").clicked() {
                        match api.post_json("/api/streams/discover", &json!({})) {
                            Ok(v) => {
                                state.discovered =
                                    v["devices"].as_array().cloned().unwrap_or_default();
                                ok_toast(
                                    state,
                                    format!("ONVIF found {} devices", state.discovered.len()),
                                );
                            }
                            Err(e) => err_toast(state, e),
                        }
                    }
                    if !state.probe_result.is_empty() {
                        theme::small_mono(ui, &state.probe_result);
                    }
                });
                for d in &state.discovered {
                    let rtsp = d["suggested_rtsp"].as_str().unwrap_or("");
                    if ui.button(format!("Use {rtsp}")).clicked() {
                        state.new_stream_url = rtsp.to_string();
                    }
                }
            });

            ui.add_space(6.0);
            if let Some(arr) = streams.and_then(|v| v["streams"].as_array()) {
                if arr.is_empty() {
                    theme::empty_state(ui, "No camera streams configured");
                }
                for s in arr {
                    let cid = s["id"].as_i64().unwrap_or(0);
                    let name = s["name"].as_str().unwrap_or("");
                    let stype = s["type"].as_str().unwrap_or("");
                    theme::card(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            theme::status_badge(ui, &format!("#{cid}"), theme::CYAN);
                            ui.label(RichText::new(name).strong().color(theme::TEXT));
                            theme::small_mono(ui, format!("[{stype}]"));
                            theme::small_mono(ui, s["url"].as_str().unwrap_or(""));
                            if stype == "phone" && ui.small_button("QR").clicked() {
                                state.qr_cam_id = Some(cid);
                            }
                            if ui.small_button("Edit").clicked() {
                                state.stream_edit_id = Some(cid);
                                state.edit_stream_name = name.to_string();
                                state.edit_stream_url =
                                    s["raw_url"].as_str().unwrap_or("").to_string();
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
                                refresh |= stream_delete_or_toast(api, state, cid);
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

            if let Some(qcid) = state.qr_cam_id {
                ui.add_space(6.0);
                let lan_ip = mobile_info
                    .and_then(|m| m["lan_ip"].as_str())
                    .unwrap_or("127.0.0.1");
                let https_port = mobile_info
                    .and_then(|m| m["https_port"].as_u64())
                    .unwrap_or(8443);
                let url = format!("https://{lan_ip}:{https_port}/cam/{qcid}");
                theme::card(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("Phone Camera QR — Slot {qcid}"))
                                .strong()
                                .color(theme::TEXT),
                        );
                        if ui.small_button("Close").clicked() {
                            state.qr_cam_id = None;
                        }
                    });
                    theme::small_mono(ui, &url);
                    render_qr(ui, &url, 150.0);
                });
            }
            let _ = ctx;
        });
    refresh
}

pub fn show_models(
    ui: &mut egui::Ui,
    api: &ApiClient,
    models: Option<&Value>,
    state: &mut UiState,
) -> bool {
    let mut refresh = false;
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
                    RichText::new(format!(
                        "Active: {}",
                        m["active"].as_str().unwrap_or("?")
                    ))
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
                            if enabled && loaded { theme::GREEN } else { theme::MUTED },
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
                                RichText::new(
                                    p["label"].as_str().unwrap_or(name.as_str()),
                                )
                                .strong()
                                .color(theme::TEXT),
                            );
                            theme::small_mono(ui, name);
                            if p["ref"].as_bool().unwrap_or(false) {
                                theme::status_badge(ui, "REGISTRY", theme::CYAN);
                            }
                            let delta = p["delta"].as_f64().or_else(|| {
                                Some(
                                    p["ft_mAP"].as_f64()? - p["base_mAP"].as_f64()?,
                                )
                            });
                            if let Some(d) = delta {
                                let col = if d >= 0.0 { theme::GREEN } else { theme::RED };
                                theme::status_badge(
                                    ui,
                                    &format!("{:+.3} mAP", d),
                                    col,
                                );
                            }
                            if let Some(w) = p["weights"].as_str() {
                                theme::small_mono(ui, w);
                            }
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.button("Activate").clicked() {
                                    let configured =
                                        p["configured"].as_bool().unwrap_or(false);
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
                .filter(|c| {
                    matches_filters(&state.clip_cam_filter, &state.clip_reason, c)
                })
                .collect();
            theme::small_mono(&mut cols[0], format!("{} / {} clips", filtered.len(), arr.len()));
            egui::ScrollArea::vertical()
                .id_salt("clips_scroll")
                .max_height(620.0)
                .show(&mut cols[0], |ui| {
                    for c in filtered {
                        let file = c["file"].as_str().unwrap_or("");
                        let reason = c["reason"].as_str().unwrap_or("");
                        let sev = c["severity"].as_str().unwrap_or("");
                        let dur = c["duration_s"].as_f64().unwrap_or(0.0);
                        let cam = c["cam_id"].as_i64().unwrap_or(0);
                        theme::card(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                theme::status_badge(
                                    ui,
                                    sev,
                                    theme::severity_color(sev),
                                );
                                ui.label(RichText::new(reason).strong().color(theme::TEXT));
                                theme::small_mono(ui, format!("CAM-{:02} {dur:.1}s", cam + 1));
                            });
                            ui.horizontal_wrapped(|ui| {
                                let url = format!("{}/clips/{cam}/{file}", api.base);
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
                .filter(|s| {
                    matches_filters(&state.snap_cam_filter, &state.snap_reason, s)
                })
                .collect();
            theme::small_mono(&mut cols[1], format!("{} / {} snapshots", filtered.len(), arr.len()));
            egui::ScrollArea::vertical()
                .id_salt("snaps_scroll")
                .max_height(620.0)
                .show(&mut cols[1], |ui| {
                    for s in filtered {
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
                                    open_preview(
                                        ctx,
                                        api,
                                        state,
                                        &format!("/snap/{cam}/{file}"),
                                        file,
                                    );
                                }
                                if ui.small_button("Quick Open").clicked() && !file.is_empty() {
                                    let url = format!("{}/snap/{cam}/{file}", api.base);
                                    let _ = std::process::Command::new("cmd")
                                        .args(["/c", "start", "", &url])
                                        .spawn();
                                }
                                if ui.small_button("Folder").clicked() {
                                    let local = s["path"]
                                        .as_str()
                                        .or_else(|| s["abs_path"].as_str());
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
                    if k.contains("bolo") { theme::RED } else { theme::GREEN },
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
                                let resp = thumb(
                                    ui,
                                    ctx,
                                    api,
                                    state,
                                    &url,
                                    Vec2::new(96.0, 54.0),
                                );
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
            theme::section_header(ui, "Gallery Identities");
            if let Some(arr) = gallery.and_then(|v| v["identities"].as_array()) {
                if arr.is_empty() {
                    theme::empty_state(ui, "No gallery identities enrolled");
                }
                ui.horizontal_wrapped(|ui| {
                    for id in arr {
                        let ident = id["id"].as_str().unwrap_or("");
                        let name = id["name"].as_str().unwrap_or(ident);
                        let url = id["thumb"]
                            .as_str()
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("/face_gallery_thumb/{ident}.jpg"));
                        theme::card(ui, |ui| {
                            let resp = thumb(
                                ui,
                                ctx,
                                api,
                                state,
                                &url,
                                Vec2::new(88.0, 88.0),
                            );
                            if resp.clicked() {
                                open_preview(ctx, api, state, &url, name);
                            }
                            ui.label(RichText::new(name).strong().color(theme::TEXT));
                            theme::small_mono(
                                ui,
                                format!("{} photos", id["n_photos"].as_u64().unwrap_or(0)),
                            );
                        });
                    }
                });
            } else {
                theme::empty_state(ui, "Loading face gallery...");
            }
            ui.add_space(6.0);
            theme::section_header(ui, "Recent Face Captures");
            if let Some(arr) = faces.and_then(|v| v["results"].as_array()) {
                if arr.is_empty() {
                    theme::empty_state(ui, "No face captures yet");
                }
                for r in arr.iter().take(60) {
                    let cam = r["cam_id"].as_i64().unwrap_or(0);
                    let file = r["file"]
                        .as_str()
                        .or_else(|| r["snap"].as_str())
                        .unwrap_or("");
                    let matched = r["matched_name"].as_str().unwrap_or("unknown");
                    let sim = r["similarity"].as_f64().unwrap_or(0.0);
                    theme::card(ui, |ui| {
                        ui.horizontal(|ui| {
                            if !file.is_empty() {
                                let url = format!("/face_snap/{cam}/{file}");
                                let resp = thumb(
                                    ui,
                                    ctx,
                                    api,
                                    state,
                                    &url,
                                    Vec2::new(72.0, 72.0),
                                );
                                if resp.clicked() {
                                    open_preview(ctx, api, state, &url, file);
                                }
                            }
                            ui.vertical(|ui| {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(matched).strong().color(theme::TEXT),
                                    );
                                    theme::status_badge(
                                        ui,
                                        &format!("sim {sim:.2}"),
                                        if sim >= 0.5 { theme::GREEN } else { theme::MUTED },
                                    );
                                    if r["watchlist_hit"].as_bool().unwrap_or(false) {
                                        theme::status_badge(ui, "BOLO HIT", theme::RED);
                                    }
                                });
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
    theme::section_header(ui, "Events & Tamper-Evident Chain");
    ui.horizontal_wrapped(|ui| {
        if let Some(ev) = evidence {
            let ok = ev["ok"].as_bool().unwrap_or(false);
            theme::status_badge(
                ui,
                &format!(
                    "CHAIN {} ({} records)",
                    if ok { "VERIFIED" } else { "TAMPERED" },
                    ev["records"].as_i64().unwrap_or(0)
                ),
                if ok { theme::GREEN } else { theme::RED },
            );
            if let Some(ms) = ev["elapsed_ms"].as_f64() {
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
                ui.add(
                    egui::TextEdit::singleline(&mut state.ack_operator).desired_width(100.0),
                );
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
    if let Some(rows) = events.and_then(|v| v["events"].as_array()) {
        theme::card(ui, |ui| {
            egui::Grid::new("events_table")
                .striped(true)
                .spacing([12.0, 4.0])
                .show(ui, |ui| {
                    for h in ["TIME", "SEV", "CATEGORY", "CAM", "SCORE", "ACK", ""] {
                        theme::field_label(ui, h);
                    }
                    ui.end_row();
                    for r in rows {
                        let sev = r["severity"].as_str().unwrap_or("Normal");
                        if state.filter_severity != "all" && sev != state.filter_severity {
                            continue;
                        }
                        let id = r["event_id"].as_str().unwrap_or("");
                        let cat = r["category"].as_str().unwrap_or("");
                        let ts = r["ts"].as_f64().unwrap_or(0.0);
                        let ack_by = r["acked_by"].as_str().unwrap_or("");
                        theme::small_mono(ui, format!("{:.0}", ts));
                        theme::status_badge(ui, sev, theme::severity_color(sev));
                        ui.label(RichText::new(cat).strong().color(theme::TEXT));
                        theme::mono(ui, r["cam_id"].to_string());
                        theme::mono(
                            ui,
                            format!("{:.2}", r["score"].as_f64().unwrap_or(0.0)),
                        );
                        if !ack_by.is_empty() {
                            theme::small_mono(ui, ack_by);
                        } else {
                            if ui.small_button("Ack").clicked() {
                                state.ack_event_id = Some(id.to_string());
                            }
                        }
                        if !ack_by.is_empty() {
                            theme::small_mono(ui, "✓");
                        } else {
                            ui.label("");
                        }
                        ui.end_row();
                    }
                });
        });
    } else {
        theme::empty_state(ui, "Loading events...");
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
        if let (Some(start), Some(end)) = (state.review_drag_start.take(), resp.interact_pointer_pos()) {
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
        let r = Rect::from_two_pos(
            norm_to_pos(x, y),
            norm_to_pos(x + w, y + h),
        );
        let col = if state.review_sel == Some(i) {
            theme::GREEN
        } else {
            theme::CYAN
        };
        painter.rect_stroke(
            r,
            egui::CornerRadius::same(1),
            Stroke::new(if state.review_sel == Some(i) { 2.4_f32 } else { 1.5_f32 }, col),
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
                            if enabled { "CALIBRATION ON" } else { "CALIBRATION OFF" },
                            if enabled { theme::GREEN } else { theme::MUTED },
                        );
                        let compact =
                            serde_json::to_string(cal.get("snapshot").unwrap_or(cal))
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
                            let resp = thumb(
                                ui,
                                ctx,
                                api,
                                state,
                                &url,
                                Vec2::new(64.0, 40.0),
                            );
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
                            format!("{} boxes{}", state.review_boxes.len(), if invalid { " — INVALID" } else { "" }),
                        );
                    });
                    cols[1].horizontal_wrapped(|ui| {
                        for verdict in ["keep", "drop", "background"] {
                            if ui.button(format!("Save {verdict}")).clicked() {
                                if state.review_boxes.iter().any(|b| !b.valid()) {
                                    err_toast(state, "box review: every box must be within 0..1 bounds");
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
            theme::section_header(ui, "Client Settings, Local Server & Tunnel");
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
                        if ui.small_button("Start").clicked() {
                            server_mgr.start(8090, 8443, "config.yaml");
                        }
                        if ui.small_button("Stop").clicked() {
                            server_mgr.stop();
                        }
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Cloudflared Tunnel").strong().color(theme::TEXT));
                        let st = tunnel_mgr.status.lock().unwrap().clone();
                        theme::status_badge(ui, &st, theme::MUTED);
                        if ui.small_button("Start Tunnel").clicked() {
                            tunnel_mgr.start(&settings.server_url);
                        }
                        if ui.small_button("Stop Tunnel").clicked() {
                            tunnel_mgr.stop();
                        }
                    });
                    if let Some(pub_url) = tunnel_mgr.public_url.lock().unwrap().clone() {
                        theme::small_mono(ui, &pub_url);
                        render_qr(ui, &pub_url, 140.0);
                    }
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
}
