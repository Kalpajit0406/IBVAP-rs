//! IBVAP-rs native desktop command center (`eframe` / `egui`).
mod client;
mod live_ws;
mod managers;
mod panels;

use client::{ApiClient, ClientSettings};
use eframe::egui::{self, Color32, TextureHandle};
use ibvap_core::Fence;
use live_ws::LiveWsClient;
use managers::{ServerManager, TunnelManager};
use panels::UiState;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Monitor,
    Overview,
    ClipsSnaps,
    AnprWatchlist,
    EventsEvidence,
    StreamsModels,
    LearningSettings,
}

#[derive(Default, Clone)]
struct PolledData {
    status: Option<Value>,
    health: Option<Value>,
    fences: Vec<Fence>,
    snapshots: Option<Value>,
    clips: Option<Value>,
    anpr: Option<Value>,
    faces: Option<Value>,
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
    _stop_poller: Arc<AtomicBool>,
}

impl IbvapApp {
    fn new(server_override: Option<String>) -> Self {
        let mut settings = ClientSettings::load_or_default();
        if let Some(url) = server_override {
            settings.server_url = url;
        }
        let api = ApiClient::new(&settings.server_url, &settings.api_token);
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
            _stop_poller: stop_poller,
        }
    }

    fn spawn_poller(
        api: ApiClient,
        polled: Arc<Mutex<PolledData>>,
        force_refresh: Arc<AtomicBool>,
        sound_flag: Arc<AtomicBool>,
        stop: Arc<AtomicBool>,
    ) {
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
                            std::thread::sleep(Duration::from_millis(1200));
                            continue;
                        }
                    }

                    if forced || tick.is_multiple_of(2) {
                        if let Ok(ev) = api.get_json("/api/events?limit=80") {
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
                        if let Some(h) = health { d.health = Some(h); }
                        if let Some(f) = fences { d.fences = f; }
                        if let Some(v) = ev_ver { d.evidence = Some(v); }
                        if let Some(s) = streams { d.streams = Some(s); }
                        if let Some(m) = models { d.models = Some(m); }
                    }

                    if forced || tick.is_multiple_of(6) {
                        let snaps = api.get_json("/api/snapshots?limit=60").ok();
                        let clips = api.get_json("/api/clips?limit=60").ok();
                        let anpr = api.get_json("/api/anpr/results?limit=30").ok();
                        let faces = api.get_json("/api/face/results?limit=30").ok();
                        let wl = api.get_json("/api/watchlists").ok();
                        let mob = api.get_json("/api/mobile-info").ok();
                        let pool = api.get_json("/api/learn/pool").ok();
                        let mut d = polled.lock().unwrap();
                        if let Some(x) = snaps { d.snapshots = Some(x); }
                        if let Some(x) = clips { d.clips = Some(x); }
                        if let Some(x) = anpr { d.anpr = Some(x); }
                        if let Some(x) = faces { d.faces = Some(x); }
                        if let Some(x) = wl { d.watchlists = Some(x); }
                        if let Some(x) = mob { d.mobile_info = Some(x); }
                        if let Some(x) = pool { d.learn_pool = Some(x); }
                    }

                    tick += 1;
                    std::thread::sleep(Duration::from_millis(800));
                }
            })
            .ok();
    }
}

impl eframe::App for IbvapApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.sound_flag.store(self.settings.sound_alarm, Ordering::Relaxed);
        ctx.request_repaint_after(Duration::from_millis(33));

        let data = self.polled.lock().unwrap().clone();
        let feeds = self.live_ws.feeds.lock().unwrap().clone();
        let ws_ok = self.live_ws.connected.load(Ordering::Relaxed);

        egui::TopBottomPanel::top("ibvap_top").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.strong("IBVAP-rs");
                ui.separator();
                ui.selectable_value(&mut self.tab, Tab::Monitor, "Monitor");
                ui.selectable_value(&mut self.tab, Tab::Overview, "Overview");
                ui.selectable_value(&mut self.tab, Tab::ClipsSnaps, "Clips & Snaps");
                ui.selectable_value(&mut self.tab, Tab::AnprWatchlist, "ANPR & Watchlists");
                ui.selectable_value(&mut self.tab, Tab::EventsEvidence, "Events & Evidence");
                ui.selectable_value(&mut self.tab, Tab::StreamsModels, "Streams & Models");
                ui.selectable_value(&mut self.tab, Tab::LearningSettings, "Learning & Settings");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if let Some(err) = &data.error {
                        ui.colored_label(Color32::RED, format!("API offline: {err}"));
                    } else if ws_ok {
                        ui.colored_label(Color32::GREEN, "● Live WS");
                    } else {
                        ui.colored_label(Color32::YELLOW, "● REST Ready");
                    }
                    if let Some((msg, is_err)) = &self.ui_state.toast {
                        ui.colored_label(if *is_err { Color32::RED } else { Color32::LIGHT_GREEN }, msg);
                    }
                });
            });
        });

        let mut trigger_refresh = false;
        egui::CentralPanel::default().show(ctx, |ui| {
            match self.tab {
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
                    );
                }
                Tab::Overview => match &data.status {
                    Some(st) => panels::show_overview(ui, st, data.health.as_ref()),
                    None => {
                        ui.label("Connecting to IBVAP-rs server...");
                    }
                },
                Tab::ClipsSnaps => {
                    panels::show_clips_snaps(
                        ui,
                        ctx,
                        &self.api,
                        data.snapshots.as_ref(),
                        data.clips.as_ref(),
                        &mut self.ui_state,
                    );
                }
                Tab::AnprWatchlist => {
                    trigger_refresh |= panels::show_anpr_watchlists(
                        ui,
                        &self.api,
                        data.anpr.as_ref(),
                        data.faces.as_ref(),
                        data.watchlists.as_ref(),
                        &mut self.ui_state,
                    );
                }
                Tab::EventsEvidence => {
                    trigger_refresh |= panels::show_events_evidence(
                        ui,
                        &self.api,
                        data.events.as_ref(),
                        data.evidence.as_ref(),
                        &mut self.ui_state,
                    );
                }
                Tab::StreamsModels => {
                    trigger_refresh |= panels::show_streams_models(
                        ui,
                        &self.api,
                        data.streams.as_ref(),
                        data.models.as_ref(),
                        data.mobile_info.as_ref(),
                        &mut self.ui_state,
                    );
                }
                Tab::LearningSettings => {
                    trigger_refresh |= panels::show_learning_settings(
                        ui,
                        &self.api,
                        data.learn_pool.as_ref(),
                        &mut self.settings,
                        &mut self.server_mgr,
                        &mut self.tunnel_mgr,
                        &mut self.ui_state,
                    );
                }
            }
        });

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
            cc.egui_ctx.set_visuals(egui::Visuals::dark());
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
}
