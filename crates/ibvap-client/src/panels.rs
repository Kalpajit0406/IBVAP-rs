//! UI panels & interactive fence/QR/watchlist/clips/learning components for IBVAP-rs client.
use crate::client::{ApiClient, ClientSettings};
use crate::live_ws::{decode_jpeg_to_egui, draw_overlays, CameraFeed};
use crate::managers::{qr_matrix, ServerManager, TunnelManager};
use eframe::egui::{self, Color32, Pos2, Rect, Stroke, TextureHandle, Vec2};
use ibvap_core::Fence;
use serde_json::{json, Value};
use std::collections::HashMap;

pub struct FenceDraft {
    pub active: bool,
    pub cam_id: i64,
    pub kind: String,
    pub label: String,
    pub severity: String,
    pub direction: String,
    pub inbound: String,
    pub armed_from: String,
    pub armed_to: String,
    pub loiter_after_s: f64,
    pub points: Vec<[f64; 2]>,
}

impl Default for FenceDraft {
    fn default() -> Self {
        Self {
            active: false,
            cam_id: 0,
            kind: "polygon".into(),
            label: "Zone 1".into(),
            severity: "Critical".into(),
            direction: "both".into(),
            inbound: "a2b".into(),
            armed_from: String::new(),
            armed_to: String::new(),
            loiter_after_s: 10.0,
            points: Vec::new(),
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
    pub toast: Option<(String, bool)>,
    pub preview_snap_file: Option<String>,
    pub preview_tex: Option<TextureHandle>,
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
            toast: None,
            preview_snap_file: None,
            preview_tex: None,
        }
    }
}

pub fn render_qr(ui: &mut egui::Ui, url: &str, max_px: f32) {
    let Some(mat) = qr_matrix(url) else {
        ui.label("Invalid QR data");
        return;
    };
    let n = mat.len() as f32;
    let mod_px = (max_px / n).max(2.0);
    let total = mod_px * n;
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(total + 16.0), egui::Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, 4.0, Color32::WHITE);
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
) -> bool {
    let mut refresh_needed = false;
    ui.horizontal(|ui| {
        ui.heading("Live Surveillance Mosaic");
        ui.separator();
        ui.checkbox(&mut settings.show_fences, "Fences");
        ui.checkbox(&mut settings.show_trails, "Trails");
        ui.checkbox(&mut settings.show_skeletons, "Skeletons");
        ui.separator();
        if ui
            .selectable_label(state.draft.active, if state.draft.active { "Drawing Fence (Active)" } else { "+ Draw Fence" })
            .clicked()
        {
            state.draft.active = !state.draft.active;
            if !state.draft.active {
                state.draft.points.clear();
            }
        }
    });

    if state.draft.active {
        ui.group(|ui| {
            ui.horizontal(|ui| {
                ui.label("Cam:");
                ui.add(egui::DragValue::new(&mut state.draft.cam_id).range(0..=31));
                egui::ComboBox::from_id_salt("fence_kind")
                    .selected_text(&state.draft.kind)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut state.draft.kind, "polygon".into(), "polygon");
                        ui.selectable_value(&mut state.draft.kind, "line".into(), "line");
                    });
                ui.label("Label:");
                ui.add(egui::TextEdit::singleline(&mut state.draft.label).desired_width(110.0));
                egui::ComboBox::from_id_salt("fence_sev")
                    .selected_text(&state.draft.severity)
                    .show_ui(ui, |ui| {
                        for s in ["Critical", "High", "Medium"] {
                            ui.selectable_value(&mut state.draft.severity, s.into(), s);
                        }
                    });
                ui.label(format!("Points: {}", state.draft.points.len()));
                if ui.button("Clear pts").clicked() {
                    state.draft.points.clear();
                }
                let min_pts = if state.draft.kind == "line" { 2 } else { 3 };
                if ui
                    .add_enabled(state.draft.points.len() >= min_pts, egui::Button::new("Save Fence"))
                    .clicked()
                {
                    let mut all_fences: Vec<Value> = fences
                        .iter()
                        .filter_map(|f| serde_json::to_value(f).ok())
                        .collect();
                    all_fences.push(json!({
                        "cam_id": state.draft.cam_id,
                        "kind": state.draft.kind,
                        "points": state.draft.points,
                        "direction": state.draft.direction,
                        "inbound": state.draft.inbound,
                        "targets": ["any"],
                        "label": state.draft.label,
                        "enabled": true,
                        "severity": state.draft.severity,
                        "loiter_after_s": state.draft.loiter_after_s,
                        "armed_from": state.draft.armed_from,
                        "armed_to": state.draft.armed_to,
                    }));
                    match api.post_json("/api/fences", &json!({ "fences": all_fences })) {
                        Ok(_) => {
                            state.toast = Some(("Fence saved".into(), false));
                            state.draft.points.clear();
                            state.draft.active = false;
                            refresh_needed = true;
                        }
                        Err(e) => state.toast = Some((e, true)),
                    }
                }
            });
            ui.small("Click points directly onto the target camera tile below to sketch polygon/tripwire vertices.");
        });
    }

    ui.separator();
    if feeds.is_empty() {
        ui.centered_and_justified(|ui| {
            ui.label("Waiting for live frames on /ws/live — configure streams in Streams tab or start server.");
        });
        return refresh_needed;
    }

    let mut cam_ids: Vec<i64> = feeds.keys().copied().collect();
    cam_ids.sort();
    let cols = if cam_ids.len() <= 1 { 1 } else if cam_ids.len() <= 4 { 2 } else { 3 };
    let avail = ui.available_size();
    let tile_w = ((avail.x - 24.0) / cols as f32).max(280.0);
    let tile_h = (tile_w * 9.0 / 16.0).min((avail.y - 30.0).max(200.0));

    egui::ScrollArea::vertical().show(ui, |ui| {
        egui::Grid::new("live_mosaic_grid").spacing([8.0, 8.0]).show(ui, |ui| {
            for (idx, cam_id) in cam_ids.iter().enumerate() {
                let Some(feed) = feeds.get(cam_id) else { continue };
                ui.vertical(|ui| {
                    let risk_lvl = feed.meta.as_ref().map(|m| m.risk.level.as_str()).unwrap_or("Normal");
                    let risk_col = match risk_lvl {
                        "Critical" => Color32::RED,
                        "High" => Color32::from_rgb(249, 115, 22),
                        _ => Color32::from_rgb(34, 197, 94),
                    };
                    ui.horizontal(|ui| {
                        ui.strong(format!("CAM-{:02}", cam_id + 1));
                        ui.colored_label(risk_col, format!("[{risk_lvl}]"));
                        ui.small(format!("{:.1} fps", feed.fps_ema));
                    });

                    let (rect, resp) = ui.allocate_exact_size(Vec2::new(tile_w, tile_h), egui::Sense::click());
                    let painter = ui.painter_at(rect);
                    painter.rect_filled(rect, 4.0, Color32::from_rgb(10, 12, 16));

                    if let Some(img) = &feed.image {
                        let tex = textures.entry(*cam_id).or_insert_with(|| {
                            ctx.load_texture(format!("cam_{cam_id}"), img.clone(), egui::TextureOptions::LINEAR)
                        });
                        tex.set(img.clone(), egui::TextureOptions::LINEAR);
                        painter.image(
                            tex.id(),
                            rect,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::WHITE,
                        );
                    }

                    let cam_fences: Vec<Fence> = fences.iter().filter(|f| f.cam_id == *cam_id).cloned().collect();
                    draw_overlays(
                        &painter,
                        rect,
                        feed.meta.as_ref(),
                        &cam_fences,
                        settings.show_fences,
                        settings.show_trails,
                        settings.show_skeletons,
                    );

                    if state.draft.active && state.draft.cam_id == *cam_id {
                        if resp.clicked() {
                            if let Some(pos) = resp.interact_pointer_pos() {
                                let nx = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0) as f64;
                                let ny = ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0) as f64;
                                state.draft.points.push([(nx * 10000.0).round() / 10000.0, (ny * 10000.0).round() / 10000.0]);
                            }
                        }
                        let draft_pts: Vec<Pos2> = state
                            .draft
                            .points
                            .iter()
                            .map(|p| Pos2::new(rect.left() + p[0] as f32 * rect.width(), rect.top() + p[1] as f32 * rect.height()))
                            .collect();
                        if draft_pts.len() >= 2 {
                            painter.line(draft_pts.clone(), Stroke::new(2.0_f32, Color32::YELLOW));
                        }
                        for dp in draft_pts {
                            painter.circle_filled(dp, 4.0, Color32::YELLOW);
                        }
                    }
                });
                if (idx + 1) % cols == 0 {
                    ui.end_row();
                }
            }
        });
    });

    if !fences.is_empty() {
        ui.separator();
        ui.collapsing(format!("Configured Virtual Fences ({})", fences.len()), |ui| {
            for f in fences {
                ui.horizontal(|ui| {
                    ui.label(format!("[cam {}] {} ({}, {}, {} pts)", f.cam_id, f.label, f.kind, f.severity, f.points.len()));
                    if ui.button("Delete").clicked() {
                        match api.delete_json(&format!("/api/fences/{}", f.id)) {
                            Ok(_) => refresh_needed = true,
                            Err(e) => state.toast = Some((e, true)),
                        }
                    }
                });
            }
        });
    }
    refresh_needed
}

pub fn show_overview(ui: &mut egui::Ui, status: &Value, health: Option<&Value>) {
    ui.heading("System Overview & Pipeline Health");
    ui.separator();
    ui.horizontal(|ui| {
        ui.group(|ui| {
            ui.label("Engine");
            ui.strong(status["engine"].as_str().unwrap_or("ibvap-rs"));
        });
        ui.group(|ui| {
            ui.label("Provider");
            ui.strong(status["provider"].as_str().unwrap_or("none"));
        });
        ui.group(|ui| {
            ui.label("Active Model");
            ui.strong(status["active_model"].as_str().unwrap_or("?"));
        });
        ui.group(|ui| {
            ui.label("Inference EMA");
            ui.strong(format!("{:.2} ms", status["inference_ms"].as_f64().unwrap_or(0.0)));
        });
        ui.group(|ui| {
            ui.label("Frames Processed");
            ui.strong(format!("{}", status["frames_processed"].as_u64().unwrap_or(0)));
        });
        if let Some(h) = health {
            ui.group(|ui| {
                ui.label("Unsynced Events");
                ui.strong(format!("{}", h["unsynced_events"].as_i64().unwrap_or(0)));
            });
        }
    });
    ui.separator();
    ui.heading("Configured Devices");
    if let Some(devs) = status["devices"].as_array() {
        egui::Grid::new("dev_grid").striped(true).show(ui, |ui| {
            ui.strong("ID");
            ui.strong("Name");
            ui.strong("Kind");
            ui.strong("State");
            ui.strong("Frames Rx");
            ui.end_row();
            for d in devs {
                ui.label(format!("{}", d["cam_id"]));
                ui.label(d["label"].as_str().unwrap_or("?"));
                ui.label(d["kind"].as_str().unwrap_or("?"));
                let live = d["connected"].as_bool().unwrap_or(false);
                ui.colored_label(if live { Color32::GREEN } else { Color32::GRAY }, d["state"].as_str().unwrap_or("offline"));
                ui.label(format!("{}", d["frames_received"].as_u64().unwrap_or(0)));
                ui.end_row();
            }
        });
    }
}

pub fn show_clips_snaps(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    api: &ApiClient,
    snapshots: Option<&Value>,
    clips: Option<&Value>,
    state: &mut UiState,
) {
    ui.columns(2, |cols| {
        cols[0].heading("20s Incident Video Clips (MP4)");
        if let Some(arr) = clips.and_then(|v| v["clips"].as_array()) {
            cols[0].label(format!("{} recorded clips", arr.len()));
            egui::ScrollArea::vertical().id_salt("clips_scroll").show(&mut cols[0], |ui| {
                for c in arr.iter().take(60) {
                    let file = c["file"].as_str().unwrap_or("");
                    let reason = c["reason"].as_str().unwrap_or("");
                    let sev = c["severity"].as_str().unwrap_or("");
                    let dur = c["duration_s"].as_f64().unwrap_or(0.0);
                    ui.group(|ui| {
                        ui.horizontal(|ui| {
                            ui.strong(format!("[cam {}] {reason} ({sev})", c["cam_id"]));
                            ui.small(format!("{dur:.1}s"));
                            if ui.button("Play").clicked() {
                                let url = format!("{}/clips/{file}", api.base);
                                let _ = std::process::Command::new("cmd").args(["/c", "start", "", &url]).spawn();
                            }
                        });
                        ui.small(file);
                    });
                }
            });
        } else {
            cols[0].label("Loading clips...");
        }

        cols[1].heading("Snapshots");
        if let Some(arr) = snapshots.and_then(|v| v["snapshots"].as_array()) {
            cols[1].label(format!("{} snapshots", arr.len()));
            if let Some(tex) = &state.preview_tex {
                let sz = tex.size_vec2();
                let w = cols[1].available_width().min(360.0);
                let h = w * sz.y / sz.x.max(1.0);
                cols[1].image((tex.id(), Vec2::new(w, h)));
            }
            egui::ScrollArea::vertical().id_salt("snaps_scroll").show(&mut cols[1], |ui| {
                for s in arr.iter().take(60) {
                    let file = s["file"].as_str().unwrap_or("");
                    let reason = s["reason"].as_str().unwrap_or("");
                    ui.horizontal(|ui| {
                        ui.label(format!("[cam {}] {reason}", s["cam_id"]));
                        if ui.button("Preview").clicked() && !file.is_empty() {
                            if let Ok(bytes) = api.get_bytes(&format!("/snap/{file}")) {
                                if let Some(img) = decode_jpeg_to_egui(&bytes) {
                                    state.preview_snap_file = Some(file.to_string());
                                    state.preview_tex = Some(ctx.load_texture("snap_preview", img, egui::TextureOptions::LINEAR));
                                }
                            }
                        }
                    });
                }
            });
        } else {
            cols[1].label("Loading snapshots...");
        }
    });
}

pub fn show_anpr_watchlists(
    ui: &mut egui::Ui,
    api: &ApiClient,
    anpr: Option<&Value>,
    faces: Option<&Value>,
    watchlists: Option<&Value>,
    state: &mut UiState,
) -> bool {
    let mut refresh = false;
    ui.columns(2, |cols| {
        cols[0].heading("Watchlists (Plate BOLO / Whitelist & Face BOLO / VIP)");
        cols[0].group(|ui| {
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("wl_kind")
                    .selected_text(&state.new_wl_kind)
                    .show_ui(ui, |ui| {
                        for k in ["plate_bolo", "plate_whitelist", "face_bolo", "face_vip"] {
                            ui.selectable_value(&mut state.new_wl_kind, k.into(), k);
                        }
                    });
                ui.add(egui::TextEdit::singleline(&mut state.new_wl_value).hint_text("Plate / ID").desired_width(110.0));
                ui.add(egui::TextEdit::singleline(&mut state.new_wl_label).hint_text("Label").desired_width(100.0));
                if ui.button("Add").clicked() && !state.new_wl_value.trim().is_empty() {
                    match api.post_json(
                        "/api/watchlists",
                        &json!({
                            "kind": state.new_wl_kind,
                            "value": state.new_wl_value,
                            "label": state.new_wl_label,
                            "severity": state.new_wl_severity,
                        }),
                    ) {
                        Ok(_) => {
                            state.new_wl_value.clear();
                            state.new_wl_label.clear();
                            refresh = true;
                        }
                        Err(e) => state.toast = Some((e, true)),
                    }
                }
            });
        });
        if let Some(entries) = watchlists.and_then(|v| v["entries"].as_array()) {
            egui::ScrollArea::vertical().id_salt("wl_list").show(&mut cols[0], |ui| {
                for e in entries {
                    let id = e["id"].as_str().unwrap_or("");
                    ui.horizontal(|ui| {
                        ui.strong(e["kind"].as_str().unwrap_or(""));
                        ui.label(e["value"].as_str().unwrap_or(""));
                        ui.small(e["label"].as_str().unwrap_or(""));
                        if ui.button("Remove").clicked()
                            && api.delete_json(&format!("/api/watchlists/{id}")).is_ok()
                        {
                            refresh = true;
                        }
                    });
                }
            });
        }

        cols[1].heading("Recent ANPR Plates & Face Captures");
        if let Some(arr) = anpr.and_then(|v| v["results"].as_array()) {
            cols[1].strong(format!("Plates ({})", arr.len()));
            for r in arr.iter().take(15) {
                cols[1].label(format!(
                    "cam {} | {} ({:.0}%) | {}",
                    r["cam_id"],
                    r["plate"].as_str().unwrap_or("-"),
                    r["plate_conf"].as_f64().unwrap_or(0.0) * 100.0,
                    r["vehicle_type"].as_str().unwrap_or("-")
                ));
            }
        }
        cols[1].separator();
        if let Some(arr) = faces.and_then(|v| v["results"].as_array()) {
            cols[1].strong(format!("Faces ({})", arr.len()));
            for r in arr.iter().take(15) {
                cols[1].label(format!(
                    "cam {} | {} sim={:.2}",
                    r["cam_id"],
                    r["matched_name"].as_str().unwrap_or("unknown"),
                    r["similarity"].as_f64().unwrap_or(0.0)
                ));
            }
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
    ui.horizontal(|ui| {
        ui.heading("Events & Tamper-Evident Chain");
        ui.separator();
        if let Some(ev) = evidence {
            let ok = ev["ok"].as_bool().unwrap_or(false);
            ui.colored_label(
                if ok { Color32::GREEN } else { Color32::RED },
                format!(
                    "Chain {} ({} records)",
                    if ok { "VERIFIED" } else { "TAMPERED" },
                    ev["records"].as_i64().unwrap_or(0)
                ),
            );
        }
        ui.separator();
        if ui.button("Export CSV").clicked() {
            let url = format!("{}/api/events/export", api.base);
            let _ = std::process::Command::new("cmd").args(["/c", "start", "", &url]).spawn();
        }
        egui::ComboBox::from_id_salt("ev_sev_filter")
            .selected_text(&state.filter_severity)
            .show_ui(ui, |ui| {
                for s in ["all", "Critical", "High", "Medium", "Normal"] {
                    ui.selectable_value(&mut state.filter_severity, s.into(), s);
                }
            });
    });

    if let Some(eid) = state.ack_event_id.clone() {
        ui.group(|ui| {
            ui.horizontal(|ui| {
                ui.label(format!("ACK Event {eid}: Operator"));
                ui.add(egui::TextEdit::singleline(&mut state.ack_operator).desired_width(100.0));
                ui.label("Note");
                ui.add(egui::TextEdit::singleline(&mut state.ack_note).desired_width(160.0));
                if ui.button("Submit").clicked() {
                    match api.post_json(
                        &format!("/api/events/{eid}/ack"),
                        &json!({ "operator": state.ack_operator, "note": state.ack_note }),
                    ) {
                        Ok(_) => {
                            state.ack_event_id = None;
                            state.ack_note.clear();
                            refresh = true;
                        }
                        Err(e) => state.toast = Some((e, true)),
                    }
                }
                if ui.button("Cancel").clicked() {
                    state.ack_event_id = None;
                }
            });
        });
    }

    ui.separator();
    if let Some(rows) = events.and_then(|v| v["events"].as_array()) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            for r in rows {
                let sev = r["severity"].as_str().unwrap_or("Normal");
                if state.filter_severity != "all" && sev != state.filter_severity {
                    continue;
                }
                let id = r["event_id"].as_str().unwrap_or("");
                let cat = r["category"].as_str().unwrap_or("");
                let acked = r["acked_by"].as_str();
                ui.horizontal(|ui| {
                    let col = match sev {
                        "Critical" => Color32::RED,
                        "High" => Color32::from_rgb(249, 115, 22),
                        "Medium" => Color32::YELLOW,
                        _ => Color32::GRAY,
                    };
                    ui.colored_label(col, format!("[{sev}]"));
                    ui.strong(cat);
                    ui.label(format!("cam {} score={:.1}", r["cam_id"], r["score"].as_f64().unwrap_or(0.0)));
                    if let Some(op) = acked {
                        ui.small(format!("ACK by {op}"));
                    } else if ui.button("Ack").clicked() {
                        state.ack_event_id = Some(id.to_string());
                    }
                });
            }
        });
    }
    refresh
}

pub fn show_streams_models(
    ui: &mut egui::Ui,
    api: &ApiClient,
    streams: Option<&Value>,
    models: Option<&Value>,
    mobile_info: Option<&Value>,
    state: &mut UiState,
) -> bool {
    let mut refresh = false;
    ui.columns(2, |cols| {
        cols[0].heading("Camera Streams & ONVIF Discovery");
        cols[0].group(|ui| {
            ui.horizontal(|ui| {
                ui.add(egui::TextEdit::singleline(&mut state.new_stream_name).hint_text("Name").desired_width(90.0));
                ui.add(egui::TextEdit::singleline(&mut state.new_stream_url).hint_text("rtsp://... | ws | screen | 0").desired_width(180.0));
                if ui.button("Probe").clicked() {
                    state.probe_result = match api.post_json("/api/streams/probe", &json!({ "url": state.new_stream_url })) {
                        Ok(v) => format!("ok={} codec={}", v["ok"], v["codec"].as_str().unwrap_or("-")),
                        Err(e) => e,
                    };
                }
                if ui.button("Add Stream").clicked() {
                    match api.post_json("/api/streams", &json!({ "name": state.new_stream_name, "url": state.new_stream_url })) {
                        Ok(_) => {
                            state.new_stream_name.clear();
                            refresh = true;
                        }
                        Err(e) => state.toast = Some((e, true)),
                    }
                }
            });
            ui.horizontal(|ui| {
                if ui.button("ONVIF Discover").clicked() {
                    if let Ok(v) = api.post_json("/api/streams/discover", &json!({})) {
                        state.discovered = v["devices"].as_array().cloned().unwrap_or_default();
                    }
                }
                if !state.probe_result.is_empty() {
                    ui.small(&state.probe_result);
                }
            });
            for d in &state.discovered {
                let rtsp = d["suggested_rtsp"].as_str().unwrap_or("");
                if ui.button(format!("Use {}", rtsp)).clicked() {
                    state.new_stream_url = rtsp.to_string();
                }
            }
        });

        if let Some(arr) = streams.and_then(|v| v["streams"].as_array()) {
            for s in arr {
                let cid = s["id"].as_i64().unwrap_or(0);
                let name = s["name"].as_str().unwrap_or("");
                let stype = s["type"].as_str().unwrap_or("");
                cols[0].horizontal(|ui| {
                    ui.label(format!("#{cid} {name} [{stype}]"));
                    if stype == "phone" && ui.button("QR").clicked() {
                        state.qr_cam_id = Some(cid);
                    }
                    if ui.button("Reconnect").clicked() {
                        let _ = api.post_json(&format!("/api/reconnect/{cid}"), &json!({}));
                    }
                    if ui.button("Delete").clicked() && api.delete_json(&format!("/api/streams/{cid}")).is_ok() {
                        refresh = true;
                    }
                });
            }
        }

        if let Some(qcid) = state.qr_cam_id {
            let lan_ip = mobile_info.and_then(|m| m["lan_ip"].as_str()).unwrap_or("127.0.0.1");
            let https_port = mobile_info.and_then(|m| m["https_port"].as_u64()).unwrap_or(8443);
            let url = format!("https://{lan_ip}:{https_port}/cam/{qcid}");
            cols[0].group(|ui| {
                ui.horizontal(|ui| {
                    ui.strong(format!("Phone Camera QR (Slot {qcid})"));
                    if ui.button("Close").clicked() {
                        state.qr_cam_id = None;
                    }
                });
                ui.small(&url);
                render_qr(ui, &url, 150.0);
            });
        }

        cols[1].heading("Detection Models & Registry");
        if let Some(m) = models {
            cols[1].label(format!("Active: {}", m["active"].as_str().unwrap_or("?")));
            if let Some(files) = m["files"].as_array() {
                egui::ScrollArea::vertical().id_salt("model_files").show(&mut cols[1], |ui| {
                    for f in files {
                        let fname = f["name"].as_str().unwrap_or("");
                        let size_mb = f["size_mb"].as_f64().unwrap_or(0.0);
                        ui.horizontal(|ui| {
                            ui.label(format!("{fname} ({size_mb:.1} MB)"));
                            if fname.ends_with(".onnx") && ui.button("Activate").clicked() {
                                match api.post_json("/api/switch-model", &json!({ "weights": fname })) {
                                    Ok(_) => refresh = true,
                                    Err(e) => state.toast = Some((e, true)),
                                }
                            }
                        });
                    }
                });
            }
        }
    });
    refresh
}

#[allow(clippy::too_many_arguments)]
pub fn show_learning_settings(
    ui: &mut egui::Ui,
    api: &ApiClient,
    learn_pool: Option<&Value>,
    settings: &mut ClientSettings,
    server_mgr: &mut ServerManager,
    tunnel_mgr: &mut TunnelManager,
    state: &mut UiState,
) -> bool {
    let mut refresh = false;
    ui.columns(2, |cols| {
        cols[0].heading("Continuous Learning & Calibration");
        cols[0].horizontal(|ui| {
            ui.label("Calib cam:");
            ui.add(egui::DragValue::new(&mut state.calib_cam).range(0..=31));
            if ui.button("Reset").clicked() {
                let _ = api.post_json("/api/learn/calibration", &json!({ "action": "reset", "cam_id": state.calib_cam }));
            }
            if ui.button("Freeze").clicked() {
                let _ = api.post_json("/api/learn/calibration", &json!({ "action": "freeze", "cam_id": state.calib_cam }));
            }
            if ui.button("Unfreeze").clicked() {
                let _ = api.post_json("/api/learn/calibration", &json!({ "action": "unfreeze", "cam_id": state.calib_cam }));
            }
        });
        cols[0].horizontal(|ui| {
            ui.label("Person delta:");
            ui.add(egui::DragValue::new(&mut state.calib_p_delta).speed(0.01).range(-0.15..=0.30));
            ui.label("Vehicle delta:");
            ui.add(egui::DragValue::new(&mut state.calib_v_delta).speed(0.01).range(-0.15..=0.30));
            if ui.button("Set Delta").clicked() {
                let _ = api.post_json(
                    "/api/learn/calibration",
                    &json!({
                        "action": "set",
                        "cam_id": state.calib_cam,
                        "person_delta": state.calib_p_delta,
                        "vehicle_delta": state.calib_v_delta
                    }),
                );
            }
        });
        cols[0].horizontal(|ui| {
            egui::ComboBox::from_id_salt("retrain_mode")
                .selected_text(&state.retrain_mode)
                .show_ui(ui, |ui| {
                    for m in ["detector", "posture", "anpr", "thermal", "weapon"] {
                        ui.selectable_value(&mut state.retrain_mode, m.into(), m);
                    }
                });
            if ui.button("Start Offline Retrain").clicked() {
                if let Err(e) = api.post_json("/api/learn/retrain", &json!({ "mode": state.retrain_mode })) {
                    state.toast = Some((e, true));
                }
            }
        });
        cols[0].separator();
        if let Some(items) = learn_pool.and_then(|v| v["items"].as_array()) {
            cols[0].label(format!("Review Pool: {} items", items.len()));
            egui::ScrollArea::vertical().id_salt("learn_items").show(&mut cols[0], |ui| {
                for it in items.iter().take(30) {
                    let id = it["id"].as_str().unwrap_or("");
                    let v = it["verdict"].as_str().unwrap_or("pending");
                    ui.horizontal(|ui| {
                        ui.label(format!("{id} [{v}]"));
                        for act in ["keep", "drop", "background"] {
                            if ui.small_button(act).clicked()
                                && api.post_json("/api/learn/review", &json!({ "id": id, "verdict": act })).is_ok()
                            {
                                refresh = true;
                            }
                        }
                    });
                }
            });
        }

        cols[1].heading("Client Settings, Server & Cloudflared Tunnel");
        cols[1].horizontal(|ui| {
            ui.label("Server URL:");
            ui.text_edit_singleline(&mut settings.server_url);
        });
        cols[1].horizontal(|ui| {
            ui.label("API Token:");
            ui.add(egui::TextEdit::singleline(&mut settings.api_token).password(true));
        });
        cols[1].checkbox(&mut settings.sound_alarm, "Play audio alarm on High/Critical");
        if cols[1].button("Save Client Settings").clicked() {
            match settings.save() {
                Ok(()) => state.toast = Some(("Settings saved".into(), false)),
                Err(e) => state.toast = Some((e, true)),
            }
        }
        cols[1].separator();
        cols[1].horizontal(|ui| {
            ui.strong("Local Server:");
            ui.label(&server_mgr.status);
            if ui.button("Start").clicked() {
                server_mgr.start(8090, 8443, "config.yaml");
            }
            if ui.button("Stop").clicked() {
                server_mgr.stop();
            }
        });
        cols[1].horizontal(|ui| {
            ui.strong("Cloudflared Tunnel:");
            let st = tunnel_mgr.status.lock().unwrap().clone();
            ui.label(st);
            if ui.button("Start Tunnel").clicked() {
                tunnel_mgr.start(&settings.server_url);
            }
            if ui.button("Stop Tunnel").clicked() {
                tunnel_mgr.stop();
            }
        });
        if let Some(pub_url) = tunnel_mgr.public_url.lock().unwrap().clone() {
            cols[1].small(&pub_url);
            render_qr(&mut cols[1], &pub_url, 140.0);
        }
    });
    refresh
}
