//! IBVAP-rs native desktop command center (`eframe` / `egui`).
mod client;
mod live_ws;
mod managers;
mod panels;
mod theme;

use client::{ApiClient, ClientSettings};
use eframe::egui::{self, Align, Color32, Layout, RichText, Stroke, TextureHandle};
use ibvap_core::Fence;
use live_ws::LiveWsClient;
use managers::{ServerManager, TunnelManager};
use panels::UiState;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Monitor,
    Overview,
    Cameras,
    Models,
    Snapshots,
    Anpr,
    Faces,
    Evidence,
    Settings,
}

const TABS: [(Tab, &str); 9] = [
    (Tab::Monitor, "Monitor"),
    (Tab::Overview, "Overview"),
    (Tab::Cameras, "Cameras"),
    (Tab::Models, "Models"),
    (Tab::Snapshots, "Snapshots"),
    (Tab::Anpr, "ANPR"),
    (Tab::Faces, "Faces"),
    (Tab::Evidence, "Evidence"),
    (Tab::Settings, "Settings"),
];

#[derive(Default, Clone)]
struct PolledData {
    status: Option<Value>,
    health: Option<Value>,
    fences: Vec<Fence>,
    snapshots: Option<Value>,
    clips: Option<Value>,
    anpr: Option<Value>,
    faces: Option<Value>,
    face_gallery: Option<Value>,
    watchlists: Option<Value>,
    events: Option<Value>,
    evidence: Option<Value>,
    streams: Option<Value>,
    models: Option<Value>,
    mobile_info: Option<Value>,
    learn_pool: Option<Value>,
    error: Option<String>,
    last_top_event_id: String,
}

fn trigger_alarm_beep() {
    #[cfg(windows)]
    unsafe {
        #[link(name = "user32")]
        unsafe extern "system" {
            fn MessageBeep(u_type: u32) -> i32;
        }
        let _ = MessageBeep(0x0000_0010);
    }
}

fn utc_hms() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let rem = secs % 86_400;
    format!("UTC {:02}:{:02}:{:02}", rem / 3600, (rem % 3600) / 60, rem % 60)
}

fn unacked_rows(events: Option<&Value>) -> Vec<Value> {
    events
        .and_then(|v| v["events"].as_array())
        .map(|arr| {
            arr.iter()
                .filter(|r| {
                    r["acked_by"]
                        .as_str()
                        .map(|s| s.is_empty())
                        .unwrap_or(true)
                })
                .cloned()
                .collect()
        })
        .unwrap_or_default()
}

fn snapshot_url_for_event(ev: &Value) -> Option<String> {
    let file = ev["snapshot"]
        .as_str()
        .or_else(|| ev["snap"].as_str())
        .or_else(|| ev["file"].as_str())?;
    if file.is_empty() {
        return None;
    }
    if file.contains('/') {
        Some(format!("/snap/{}", file.trim_start_matches('/')))
    } else {
        Some(format!(
            "/snap/{}/{}",
            ev["cam_id"].as_i64().unwrap_or(0),
            file
        ))
    }
}

struct IbvapApp {
    tab: Tab,
    settings: ClientSettings,
    api: ApiClient,
    live_ws: LiveWsClient,
    polled: Arc<Mutex<PolledData>>,
    force_refresh: Arc<AtomicBool>,
    textures: HashMap<i64, TextureHandle>,
    ui_state: UiState,
    server_mgr: ServerManager,
    tunnel_mgr: TunnelManager,
    sound_flag: Arc<AtomicBool>,
    stop_poller: Arc<AtomicBool>,
    worker_gen: u64,
    show_alerts: bool,
    show_console: bool,
}

impl IbvapApp {
    fn new(server_override: Option<String>) -> Self {
        let mut settings = ClientSettings::load_or_default();
        if let Some(url) = server_override {
            settings.server_url = url;
        }
        let api = ApiClient::new(
            settings.server_url.trim(),
            settings.api_token.trim(),
        );
        let live_ws = LiveWsClient::spawn(api.ws_live_url(None));
        let polled = Arc::new(Mutex::new(PolledData::default()));
        let force_refresh = Arc::new(AtomicBool::new(true));
        let sound_flag = Arc::new(AtomicBool::new(settings.sound_alarm));
        let stop_poller = Arc::new(AtomicBool::new(false));

        let mut server_mgr = ServerManager::default();
        if settings.auto_start_server {
            server_mgr.start(8090, 8443, "config.yaml");
        }

        Self::spawn_poller(
            api.clone(),
            polled.clone(),
            force_refresh.clone(),
            sound_flag.clone(),
            stop_poller.clone(),
            settings.poll_secs,
        );

        Self {
            tab: Tab::Monitor,
            settings,
            api,
            live_ws,
            polled,
            force_refresh,
            textures: HashMap::new(),
            ui_state: UiState::default(),
            server_mgr,
            tunnel_mgr: TunnelManager::default(),
            sound_flag,
            stop_poller,
            worker_gen: 0,
            show_alerts: false,
            show_console: false,
        }
    }

    /// Hot-recreate REST client, websocket feed and poller when saved
    /// `server_url`/`api_token` changes. The old poller generation is stopped.
    fn reconnect_if_settings_changed(&mut self) {
        if !self
            .api
            .differs_from(&self.settings.server_url, &self.settings.api_token)
        {
            return;
        }
        self.stop_poller.store(true, Ordering::Relaxed);
        self.worker_gen += 1;
        let active_url = self.settings.server_url.trim().to_string();
        let active_token = self.settings.api_token.trim().to_string();
        self.api = ApiClient::new(&active_url, &active_token);
        self.live_ws = LiveWsClient::spawn(self.api.ws_live_url(None));
        self.textures.clear();
        self.ui_state.thumb_cache.clear();
        self.ui_state.review_tex = None;
        self.ui_state.review_tex_id.clear();
        self.ui_state.preview_tex = None;
        self.ui_state.preview_snap_file = None;
        if let Ok(mut d) = self.polled.lock() {
            d.error = None;
        }
        let stop = Arc::new(AtomicBool::new(false));
        self.stop_poller = stop.clone();
        self.force_refresh.store(true, Ordering::Relaxed);
        Self::spawn_poller(
            self.api.clone(),
            self.polled.clone(),
            self.force_refresh.clone(),
            self.sound_flag.clone(),
            stop,
            self.settings.poll_secs,
        );
        self.ui_state.toast = Some((
            format!(
                "Reconnected to {} (worker generation {})",
                self.api.base, self.worker_gen
            ),
            false,
        ));
    }

    fn spawn_poller(
        api: ApiClient,
        polled: Arc<Mutex<PolledData>>,
        force_refresh: Arc<AtomicBool>,
        sound_flag: Arc<AtomicBool>,
        stop: Arc<AtomicBool>,
        poll_secs: f32,
    ) {
        let interval = Duration::from_secs_f32(poll_secs.clamp(0.2, 10.0));
        std::thread::Builder::new()
            .name("client-poller".into())
            .spawn(move || {
                let mut tick: u64 = 0;
                while !stop.load(Ordering::Relaxed) {
                    let forced = force_refresh.swap(false, Ordering::Relaxed);
                    match api.get_json("/status") {
                        Ok(st) => {
                            let mut d = polled.lock().unwrap();
                            d.status = Some(st);
                            d.error = None;
                        }
                        Err(e) => {
                            polled.lock().unwrap().error = Some(e);
                            std::thread::sleep(interval.min(Duration::from_millis(1200)));
                            continue;
                        }
                    }

                    if forced || tick.is_multiple_of(2) {
                        if let Ok(ev) = api.get_json("/api/events?limit=120") {
                            let mut alarm = false;
                            let mut d = polled.lock().unwrap();
                            if let Some(first) = ev["events"].as_array().and_then(|a| a.first()) {
                                let eid = first["event_id"].as_str().unwrap_or("").to_string();
                                let sev = first["severity"].as_str().unwrap_or("Normal");
                                if !eid.is_empty()
                                    && !d.last_top_event_id.is_empty()
                                    && eid != d.last_top_event_id
                                    && matches!(sev, "Critical" | "High")
                                    && sound_flag.load(Ordering::Relaxed)
                                {
                                    alarm = true;
                                }
                                if !eid.is_empty() {
                                    d.last_top_event_id = eid;
                                }
                            }
                            d.events = Some(ev);
                            drop(d);
                            if alarm {
                                trigger_alarm_beep();
                            }
                        }
                    }

                    if forced || tick.is_multiple_of(4) {
                        let health = api.get_json("/api/health").ok();
                        let fences = api
                            .get_json("/api/fences")
                            .ok()
                            .and_then(|v| v.get("fences").cloned())
                            .and_then(|arr| serde_json::from_value::<Vec<Fence>>(arr).ok());
                        let ev_ver = api.get_json("/api/evidence/verify").ok();
                        let streams = api.get_json("/api/streams").ok();
                        let models = api.get_json("/api/models").ok();
                        let mut d = polled.lock().unwrap();
                        if let Some(h) = health {
                            d.health = Some(h);
                        }
                        if let Some(f) = fences {
                            d.fences = f;
                        }
                        if let Some(v) = ev_ver {
                            d.evidence = Some(v);
                        }
                        if let Some(s) = streams {
                            d.streams = Some(s);
                        }
                        if let Some(m) = models {
                            d.models = Some(m);
                        }
                    }

                    if forced || tick.is_multiple_of(6) {
                        let snaps = api.get_json("/api/snapshots?limit=80").ok();
                        let clips = api.get_json("/api/clips?limit=80").ok();
                        let anpr = api.get_json("/api/anpr/results?limit=40").ok();
                        let faces = api.get_json("/api/face/results?limit=40").ok();
                        let gallery = api.get_json("/api/face/gallery").ok();
                        let wl = api.get_json("/api/watchlists").ok();
                        let mob = api.get_json("/api/mobile-info").ok();
                        let pool = api.get_json("/api/learn/pool").ok();
                        let mut d = polled.lock().unwrap();
                        if let Some(x) = snaps {
                            d.snapshots = Some(x);
                        }
                        if let Some(x) = clips {
                            d.clips = Some(x);
                        }
                        if let Some(x) = anpr {
                            d.anpr = Some(x);
                        }
                        if let Some(x) = faces {
                            d.faces = Some(x);
                        }
                        if let Some(x) = gallery {
                            d.face_gallery = Some(x);
                        }
                        if let Some(x) = wl {
                            d.watchlists = Some(x);
                        }
                        if let Some(x) = mob {
                            d.mobile_info = Some(x);
                        }
                        if let Some(x) = pool {
                            d.learn_pool = Some(x);
                        }
                    }

                    tick += 1;
                    // Short forced refresh cadence while keeping idle traffic low.
                    let sleep_for = if forced { interval.min(Duration::from_millis(250)) } else { interval };
                    let mut slept = Duration::ZERO;
                    while slept < sleep_for && !stop.load(Ordering::Relaxed) {
                        let step = Duration::from_millis(100).min(sleep_for - slept);
                        std::thread::sleep(step);
                        slept += step;
                    }
                }
            })
            .ok();
    }

    fn show_header(&mut self, ctx: &egui::Context, data: &PolledData, ws_ok: bool) {
        let unacked = unacked_rows(data.events.as_ref()).len();
        let retraining = data
            .status
            .as_ref()
            .and_then(|s| s.pointer("/learning/last_train/state"))
            .and_then(|v| v.as_str())
            == Some("running");
        let mut toggle_alerts = false;
        let mut refresh = false;
        let mut toggle_console = false;
        egui::TopBottomPanel::top("ibvap_header")
            .exact_height(48.0)
            .frame(
                egui::Frame::new()
                    .fill(theme::SURFACE)
                    .stroke(Stroke::new(1.0_f32, theme::BORDER))
                    .inner_margin(egui::Margin {
                        left: 12,
                        right: 12,
                        top: 6,
                        bottom: 6,
                    }),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("IBVAP")
                            .size(19.0)
                            .strong()
                            .color(theme::TEXT),
                    );
                    ui.label(
                        RichText::new("COMMAND")
                            .size(10.0)
                            .color(theme::CYAN)
                            .strong(),
                    );
                    ui.add_space(6.0);
                    let (link_txt, link_col) = if data.error.is_some() {
                        ("● OFFLINE", theme::RED)
                    } else if ws_ok {
                        ("● LIVE", theme::GREEN)
                    } else {
                        ("● REST", theme::AMBER)
                    };
                    theme::status_badge(ui, link_txt, link_col);
                    theme::status_badge(ui, &self.api.base, theme::MUTED);
                    if unacked > 0
                        && theme::status_badge(
                            ui,
                            &format!("ALARMS {}", unacked),
                            theme::RED,
                        )
                        .interact(egui::Sense::click())
                        .clicked()
                    {
                        toggle_alerts = true;
                    }
                    if retraining {
                        ui.add(egui::Spinner::new().size(13.0));
                        theme::status_badge(ui, "RETRAINING", theme::AMBER);
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(utc_hms())
                                .monospace()
                                .size(11.5)
                                .color(theme::MUTED),
                        );
                        if ui.small_button("Refresh").clicked() {
                            refresh = true;
                        }
                        if ui
                            .selectable_label(self.show_console, "Console")
                            .clicked()
                        {
                            toggle_console = true;
                        }
                        let bell = if unacked > 0 {
                            format!("Alerts ({unacked})")
                        } else {
                            "Alerts".to_string()
                        };
                        if ui.selectable_label(self.show_alerts, bell).clicked() {
                            toggle_alerts = true;
                        }
                    });
                });
            });
        if toggle_alerts {
            self.show_alerts = !self.show_alerts;
        }
        if toggle_console {
            self.show_console = !self.show_console;
        }
        if refresh {
            self.force_refresh.store(true, Ordering::Relaxed);
        }
    }

    fn show_banner(&mut self, ctx: &egui::Context, data: &PolledData, ws_ok: bool) {
        let unacked = unacked_rows(data.events.as_ref());
        let top_alarm = unacked
            .iter()
            .find(|r| matches!(r["severity"].as_str(), Some("Critical") | Some("High")))
            .cloned();
        let offline = data.error.clone();
        if offline.is_none() && top_alarm.is_none() && (ws_ok || data.status.is_none()) {
            return;
        }
        egui::TopBottomPanel::top("ibvap_banner")
            .frame(
                egui::Frame::new()
                    .fill(theme::SURFACE)
                    .stroke(Stroke::new(1.0_f32, theme::BORDER))
                    .inner_margin(egui::Margin {
                        left: 12,
                        right: 12,
                        top: 3,
                        bottom: 3,
                    }),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if let Some(ref err) = offline {
                        ui.label(
                            RichText::new(format!("LINK LOST — {err}"))
                                .color(theme::RED)
                                .size(11.5)
                                .strong(),
                        );
                    } else if let Some(ev) = top_alarm {
                        theme::status_badge(
                            ui,
                            ev["severity"].as_str().unwrap_or("High"),
                            theme::severity_color(ev["severity"].as_str().unwrap_or("High")),
                        );
                        ui.label(
                            RichText::new(format!(
                                "ALARM: {} on CAM-{:02}",
                                ev["category"].as_str().unwrap_or("event"),
                                ev["cam_id"].as_i64().unwrap_or(0) + 1
                            ))
                            .color(theme::TEXT)
                            .strong(),
                        );
                        if ui.small_button("Open alerts").clicked() {
                            self.show_alerts = true;
                        }
                    }
                    if offline.is_none() && !ws_ok && data.status.is_some() {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(
                                RichText::new("Live link stale — using REST poll")
                                    .color(theme::AMBER)
                                    .size(11.0),
                            );
                        });
                    }
                });
            });
    }

    fn show_footer(&mut self, ctx: &egui::Context, data: &PolledData) {
        egui::TopBottomPanel::bottom("ibvap_footer")
            .exact_height(24.0)
            .frame(
                egui::Frame::new()
                    .fill(theme::SURFACE)
                    .stroke(Stroke::new(1.0_f32, theme::BORDER))
                    .inner_margin(egui::Margin {
                        left: 10,
                        right: 10,
                        top: 2,
                        bottom: 2,
                    }),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    theme::small_mono(ui, "ibvap-rs command center");
                    if let Some(st) = &data.status {
                        let active = st["pipeline_active"].as_bool().unwrap_or(false);
                        theme::status_badge(
                            ui,
                            if active { "PIPELINE" } else { "API ONLY" },
                            if active { theme::GREEN } else { theme::AMBER },
                        );
                        let cams = st["cameras"].as_object();
                        let total_cams = cams.map(|m| m.len()).unwrap_or(0);
                        let live_cams = cams
                            .map(|m| {
                                m.values()
                                    .filter(|c| c["live"].as_bool().unwrap_or(false))
                                    .count()
                            })
                            .unwrap_or(0);
                        let unacked = unacked_rows(data.events.as_ref()).len();
                        theme::small_mono(
                            ui,
                            format!(
                                "cams {live_cams}/{total_cams} · provider={} · model={} · fps={:.1} · infer={:.1}ms · frames={} · alarms={} · uptime={:.0}s",
                                st["provider"].as_str().unwrap_or("none"),
                                st["active_model"].as_str().unwrap_or("-"),
                                st["fps"].as_f64().unwrap_or(0.0),
                                st["inference_ms"].as_f64().unwrap_or(0.0),
                                st["frames_processed"].as_u64().unwrap_or(0),
                                unacked,
                                st["uptime_s"].as_f64().unwrap_or(0.0)
                            ),
                        );
                    } else {
                        theme::small_mono(ui, "connecting...");
                    }
                    if let Some((msg, is_err)) = &self.ui_state.toast {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let col = if *is_err { theme::RED } else { theme::GREEN };
                            ui.label(RichText::new(msg).color(col).size(11.0).strong());
                        });
                    }
                });
            });
    }

    fn show_nav(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("ibvap_nav")
            .resizable(false)
            .exact_width(148.0)
            .frame(
                egui::Frame::new()
                    .fill(theme::SURFACE)
                    .stroke(Stroke::new(1.0_f32, theme::BORDER))
                    .inner_margin(egui::Margin::same(8)),
            )
            .show(ctx, |ui| {
                theme::field_label(ui, "destination");
                ui.add_space(2.0);
                for (i, (tab, label)) in TABS.iter().enumerate() {
                    let selected = self.tab == *tab;
                    let text = format!("{:<2}  {}", i + 1, label);
                    let resp = ui.add_sized(
                        [ui.available_width(), 28.0],
                        egui::Button::new(
                            RichText::new(text)
                                .size(12.0)
                                .color(if selected { theme::GREEN } else { theme::TEXT }),
                        )
                        .fill(if selected { theme::RAISED } else { Color32::TRANSPARENT })
                        .stroke(if selected {
                            Stroke::new(1.0_f32, theme::BORDER_STRONG)
                        } else {
                            Stroke::NONE
                        }),
                    );
                    if resp.clicked() {
                        self.tab = *tab;
                    }
                }
                ui.add_space(8.0);
                ui.separator();
                theme::small_mono(ui, "Ctrl+1…9 switch tabs");
                theme::small_mono(ui, "IBVAP-rs desktop");
            });
    }

    fn show_alert_drawer(
        &mut self,
        ctx: &egui::Context,
        data: &PolledData,
        feeds: &HashMap<i64, live_ws::CameraFeed>,
    ) {
        let mut close = false;
        egui::SidePanel::right("alert_drawer")
            .resizable(true)
            .default_width(340.0)
            .frame(
                egui::Frame::new()
                    .fill(theme::SURFACE)
                    .stroke(Stroke::new(1.0_f32, theme::BORDER_STRONG))
                    .inner_margin(egui::Margin::same(10)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    theme::section_header(ui, "Alert Drawer");
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.small_button("Close").clicked() {
                            close = true;
                        }
                    });
                });
                let unacked = unacked_rows(data.events.as_ref());
                ui.horizontal(|ui| {
                    theme::status_badge(
                        ui,
                        &format!("{} UNACKED", unacked.len()),
                        if unacked.is_empty() { theme::GREEN } else { theme::RED },
                    );
                    if let Some(st) = &data.status {
                        if let Some(mosaic) = st.get("mosaic") {
                            theme::small_mono(
                                ui,
                                format!("layout={}", mosaic["mode"].as_str().unwrap_or("grid")),
                            );
                        }
                    }
                });
                ui.separator();
                egui::ScrollArea::vertical()
                    .id_salt("alert_drawer_scroll")
                    .stick_to_bottom(false)
                    .show(ui, |ui| {
                        let all = data
                            .events
                            .as_ref()
                            .and_then(|v| v["events"].as_array())
                            .cloned()
                            .unwrap_or_default();
                        if all.is_empty() {
                            theme::empty_state(ui, "No alerts");
                        }
                        for ev in all.iter().take(60) {
                            let sev = ev["severity"].as_str().unwrap_or("Normal");
                            let acked = ev["acked_by"]
                                .as_str()
                                .map(|s| !s.is_empty())
                                .unwrap_or(false);
                            let id = ev["event_id"].as_str().unwrap_or("");
                            theme::card(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    theme::status_badge(ui, sev, theme::severity_color(sev));
                                    ui.label(
                                        RichText::new(ev["category"].as_str().unwrap_or("event"))
                                            .strong()
                                            .color(theme::TEXT),
                                    );
                                    theme::small_mono(
                                        ui,
                                        format!("CAM-{:02}", ev["cam_id"].as_i64().unwrap_or(0) + 1),
                                    );
                                });
                                theme::small_mono(
                                    ui,
                                    format!(
                                        "id={} score={:.2} acked={}",
                                        id,
                                        ev["score"].as_f64().unwrap_or(0.0),
                                        ev["acked_by"].as_str().filter(|s| !s.is_empty()).unwrap_or("-")
                                    ),
                                );
                                ui.horizontal_wrapped(|ui| {
                                    if let Some(url) = snapshot_url_for_event(ev) {
                                        if ui.small_button("Snapshot").clicked() {
                                            panels::open_preview(
                                                ctx,
                                                &self.api,
                                                &mut self.ui_state,
                                                &url,
                                                url.rsplit('/').next().unwrap_or("snapshot"),
                                            );
                                        }
                                    }
                                    if !acked && ui.small_button("Ack").clicked() {
                                        match self.api.post_json(
                                            &format!("/api/events/{id}/ack"),
                                            &serde_json::json!({
                                                "operator": self.ui_state.ack_operator,
                                                "note": self.ui_state.ack_note
                                            }),
                                        ) {
                                            Ok(_) => {
                                                self.ui_state.toast =
                                                    Some(("Event acknowledged".into(), false));
                                                self.force_refresh.store(true, Ordering::Relaxed);
                                            }
                                            Err(e) => {
                                                self.ui_state.toast = Some((e, true));
                                            }
                                        }
                                    }
                                });
                            });
                        }
                        if let Some(st) = &data.status {
                            if let Some(arr) = st["anpr_results"]["results"].as_array() {
                                if !arr.is_empty() {
                                    ui.separator();
                                    theme::section_header(ui, "Recent ANPR");
                                    for r in arr.iter().take(8) {
                                        ui.horizontal(|ui| {
                                            theme::status_badge(
                                                ui,
                                                r["plate"].as_str().unwrap_or("-"),
                                                theme::PLATE,
                                            );
                                            theme::small_mono(
                                                ui,
                                                format!(
                                                    "cam {} conf {:.2}",
                                                    r["cam_id"],
                                                    r["confidence"].as_f64().unwrap_or(0.0)
                                                ),
                                            );
                                        });
                                    }
                                }
                            }
                        }
                        let live_n = feeds.len();
                        if live_n > 0 {
                            ui.separator();
                            theme::small_mono(ui, format!("{live_n} live camera feeds"));
                        }
                    });
            });
        if close {
            self.show_alerts = false;
        }
    }

    fn show_console_modal(&mut self, ctx: &egui::Context) {
        if !self.show_console {
            return;
        }
        let mut open = true;
        egui::Window::new("Backend Console")
            .id(egui::Id::new("backend_console_modal"))
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_size([760.0, 460.0])
            .frame(
                egui::Frame::new()
                    .fill(theme::SURFACE)
                    .stroke(Stroke::new(1.0_f32, theme::BORDER_STRONG))
                    .corner_radius(egui::CornerRadius::same(3))
                    .inner_margin(egui::Margin::same(12)),
            )
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Local Server").strong().color(theme::TEXT));
                    theme::status_badge(ui, &self.server_mgr.status, theme::CYAN);
                    if ui.small_button("Start").clicked() {
                        self.server_mgr.start(8090, 8443, "config.yaml");
                    }
                    if ui.small_button("Stop").clicked() {
                        self.server_mgr.stop();
                    }
                    if ui.small_button("Clear logs").clicked() {
                        self.server_mgr.logs.lock().unwrap().clear();
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        theme::small_mono(ui, "Endpoint: /api/shutdown stops remote server");
                        if ui.small_button("Shutdown server").clicked() {
                            match self.api.post_json("/api/shutdown", &serde_json::json!({})) {
                                Ok(_) => {
                                    self.ui_state.toast =
                                        Some(("Server shutdown requested".into(), false));
                                }
                                Err(e) => self.ui_state.toast = Some((e, true)),
                            }
                        }
                    });
                });
                ui.separator();
                let lines: Vec<String> = self
                    .server_mgr
                    .logs
                    .lock()
                    .unwrap()
                    .iter()
                    .cloned()
                    .collect();
                egui::ScrollArea::vertical()
                    .id_salt("backend_console_logs")
                    .stick_to_bottom(true)
                    .auto_shrink([false, false])
                    .max_height(360.0)
                    .show(ui, |ui| {
                        if lines.is_empty() {
                            theme::empty_state(
                                ui,
                                "No server output captured yet — start the local server to stream logs.",
                            );
                        }
                        for line in &lines {
                            ui.label(
                                RichText::new(line)
                                    .monospace()
                                    .size(11.0)
                                    .color(if line.starts_with("[err]") {
                                        theme::RED
                                    } else {
                                        theme::TEXT
                                    }),
                            );
                        }
                    });
            });
        if !open {
            self.show_console = false;
        }
    }
}

impl eframe::App for IbvapApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.reconnect_if_settings_changed();
        self.sound_flag
            .store(self.settings.sound_alarm, Ordering::Relaxed);
        ctx.request_repaint_after(Duration::from_millis(33));

        // Ctrl+1..9 destination shortcuts.
        let mut ctrl_tab: Option<Tab> = None;
        ctx.input(|i| {
            let keys = [
                egui::Key::Num1,
                egui::Key::Num2,
                egui::Key::Num3,
                egui::Key::Num4,
                egui::Key::Num5,
                egui::Key::Num6,
                egui::Key::Num7,
                egui::Key::Num8,
                egui::Key::Num9,
            ];
            if i.modifiers.ctrl || i.modifiers.command {
                for (idx, key) in keys.iter().enumerate() {
                    if i.key_pressed(*key) {
                        ctrl_tab = Some(TABS[idx].0);
                    }
                }
            }
        });
        if let Some(t) = ctrl_tab {
            self.tab = t;
        }

        let data = self.polled.lock().unwrap().clone();
        let feeds = self.live_ws.feeds.lock().unwrap().clone();
        let ws_ok = self.live_ws.connected.load(Ordering::Relaxed);

        self.show_header(ctx, &data, ws_ok);
        self.show_banner(ctx, &data, ws_ok);
        self.show_footer(ctx, &data);
        self.show_nav(ctx);
        if self.show_alerts {
            self.show_alert_drawer(ctx, &data, &feeds);
        }

        let mut trigger_refresh = false;
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(theme::BG)
                    .inner_margin(egui::Margin::same(10)),
            )
            .show(ctx, |ui| match self.tab {
                Tab::Monitor => {
                    trigger_refresh |= panels::show_monitor(
                        ui,
                        ctx,
                        &feeds,
                        &mut self.textures,
                        &data.fences,
                        &mut self.settings,
                        &mut self.ui_state,
                        &self.api,
                        data.status.as_ref(),
                        data.events.as_ref(),
                        data.learn_pool.as_ref(),
                    );
                }
                Tab::Overview => match &data.status {
                    Some(st) => panels::show_overview(ui, st, data.health.as_ref()),
                    None => theme::empty_state(ui, "Connecting to IBVAP-rs server..."),
                },
                Tab::Cameras => {
                    trigger_refresh |= panels::show_cameras(
                        ui,
                        ctx,
                        &self.api,
                        data.streams.as_ref(),
                        data.mobile_info.as_ref(),
                        &mut self.ui_state,
                    );
                }
                Tab::Models => {
                    trigger_refresh |= panels::show_models(
                        ui,
                        &self.api,
                        data.models.as_ref(),
                        &mut self.ui_state,
                    );
                }
                Tab::Snapshots => {
                    trigger_refresh |= panels::show_clips_snaps(
                        ui,
                        ctx,
                        &self.api,
                        data.snapshots.as_ref(),
                        data.clips.as_ref(),
                        data.evidence.as_ref(),
                        &mut self.ui_state,
                    );
                }
                Tab::Anpr => {
                    trigger_refresh |= panels::show_anpr(
                        ui,
                        ctx,
                        &self.api,
                        data.anpr.as_ref(),
                        data.watchlists.as_ref(),
                        &mut self.ui_state,
                    );
                }
                Tab::Faces => {
                    trigger_refresh |= panels::show_faces(
                        ui,
                        ctx,
                        &self.api,
                        data.faces.as_ref(),
                        data.face_gallery.as_ref(),
                        data.watchlists.as_ref(),
                        &mut self.ui_state,
                    );
                }
                Tab::Evidence => {
                    trigger_refresh |= panels::show_events_evidence(
                        ui,
                        &self.api,
                        data.events.as_ref(),
                        data.evidence.as_ref(),
                        &mut self.ui_state,
                    );
                }
                Tab::Settings => {
                    trigger_refresh |= panels::show_settings(
                        ui,
                        ctx,
                        &self.api,
                        data.status.as_ref(),
                        data.learn_pool.as_ref(),
                        &mut self.settings,
                        &mut self.server_mgr,
                        &mut self.tunnel_mgr,
                        &mut self.ui_state,
                    );
                }
            });

        panels::show_preview_modal(ctx, &mut self.ui_state);
        self.show_console_modal(ctx);

        if trigger_refresh {
            self.force_refresh.store(true, Ordering::Relaxed);
        }
    }
}

fn main() -> eframe::Result<()> {
    let server = std::env::args().nth(1);
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1360.0, 860.0])
            .with_title("IBVAP-rs — Intelligent Surveillance Command"),
        ..Default::default()
    };
    eframe::run_native(
        "IBVAP-rs",
        options,
        Box::new(|cc| {
            theme::apply(&cc.egui_ctx);
            Ok(Box::new(IbvapApp::new(server)))
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_and_fence_roundtrip() {
        let s = ClientSettings::default();
        let j = serde_json::to_string(&s).unwrap();
        let back: ClientSettings = serde_json::from_str(&j).unwrap();
        assert_eq!(back.server_url, "http://127.0.0.1:8090");

        let raw = serde_json::json!({
            "id": "f_ui1",
            "cam_id": 0,
            "kind": "polygon",
            "points": [[0.1, 0.2], [0.8, 0.2], [0.8, 0.9]],
            "direction": "both",
            "targets": ["person"],
            "label": "Gate",
            "enabled": true,
            "custom_ui_tag": "keep_me"
        });
        let f: Fence = serde_json::from_value(raw).unwrap();
        let v = serde_json::to_value(&f).unwrap();
        assert_eq!(v["custom_ui_tag"], "keep_me");
    }

    #[test]
    fn nav_has_nine_destinations_and_counts_unacked_alerts() {
        assert_eq!(TABS.len(), 9);
        assert_eq!(TABS[0].1, "Monitor");
        assert_eq!(TABS[8].1, "Settings");
        let events = serde_json::json!({
            "events": [
                {"event_id": "a", "severity": "Critical"},
                {"event_id": "b", "severity": "High", "acked_by": "ana"},
                {"event_id": "c", "severity": "Normal", "acked_by": ""}
            ]
        });
        let unacked = unacked_rows(Some(&events));
        assert_eq!(unacked.len(), 2);
        assert_eq!(unacked[0]["event_id"], "a");
    }
}
