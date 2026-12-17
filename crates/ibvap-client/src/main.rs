//! IBVAP-rs native client (egui). UI parity target: Flutter client
//! screens — Monitor (mosaic + fence overlay + alert log + fences +
//! learning), Overview (model hot-swap, pipeline stats, cameras,
//! subsystems), Snapshots (grid + filters), Settings (server URL,
//! poll interval, about). See docs/parity/ui-parity.md for what
//! matches and what does not yet.
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(PartialEq, Clone, Copy)]
enum Screen { Monitor, Overview, Snapshots, Settings }

struct App {
    server: String,
    server_edit: String,
    poll_secs: u64,
    screen: Screen,
    status: Arc<Mutex<Option<serde_json::Value>>>,
    snapshots: Arc<Mutex<Option<serde_json::Value>>>,
    error: Arc<Mutex<Option<String>>>,
}
impl App {
    fn new(server: String) -> Self {
        let status = Arc::new(Mutex::new(None));
        let snapshots = Arc::new(Mutex::new(None));
        let error = Arc::new(Mutex::new(None));
        let (s2, sn2, e2, url) =
            (status.clone(), snapshots.clone(), error.clone(), server.clone());
        std::thread::spawn(move || loop {
            match ureq::get(format!("{url}/status")).call() {
                Ok(mut resp) => match resp.body_mut().read_json::<serde_json::Value>() {
                    Ok(v) => { *s2.lock().unwrap() = Some(v); *e2.lock().unwrap() = None; }
                    Err(e) => *e2.lock().unwrap() = Some(e.to_string()),
                },
                Err(e) => *e2.lock().unwrap() = Some(e.to_string()),
            }
            if let Ok(mut resp) = ureq::get(format!("{url}/api/snapshots")).call() {
                if let Ok(v) = resp.body_mut().read_json::<serde_json::Value>() {
                    *sn2.lock().unwrap() = Some(v);
                }
            }
            std::thread::sleep(Duration::from_secs(1));
        });
        Self { server_edit: server.clone(), server, poll_secs: 1,
               screen: Screen::Monitor, status, snapshots, error }
    }
    fn monitor(&mut self, ui: &mut egui::Ui, v: &serde_json::Value) {
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.heading("Monitor");
                // Mosaic placeholder grid with fence overlay drawing:
                // live MJPEG texture lands with Phase 5 parity work.
                let cams = v["cameras"].as_array().cloned().unwrap_or_default();
                let cols = if cams.len() <= 1 { 1 } else if cams.len() <= 4 { 2 } else { 3 };
                egui::Grid::new("mosaic").num_columns(cols).show(ui, |ui| {
                    for (i, c) in cams.iter().enumerate() {
                        let (rect, _) = ui.allocate_exact_size(
                            egui::vec2(320.0, 180.0), egui::Sense::click());
                        let painter = ui.painter_at(rect);
                        painter.rect_filled(rect, 4.0, egui::Color32::from_gray(24));
                        painter.text(rect.left_top() + egui::vec2(8.0, 8.0),
                            egui::Align2::LEFT_TOP,
                            format!("cam {} {} live={} fps={}",
                                c["cam_id"], c["name"].as_str().unwrap_or(""),
                                c["live"], c["fps"]),
                            egui::FontId::proportional(14.0), egui::Color32::WHITE);
                        // fence overlay (normalised points -> tile rect)
                        if let Some(fences) = v["fence_list"].as_array() {
                            for f in fences {
                                if f["cam_id"] != c["cam_id"] { continue; }
                                if let Some(pts) = f["points"].as_array() {
                                    let line: Vec<egui::Pos2> = pts.iter().filter_map(|p| {
                                        Some(egui::pos2(
                                            rect.left() + p[0].as_f64()? as f32 * rect.width(),
                                            rect.top() + p[1].as_f64()? as f32 * rect.height()))
                                    }).collect();
                                    if line.len() > 1 {
                                        painter.add(egui::Shape::line(line,
                                            egui::Stroke::new(2.0_f32, egui::Color32::YELLOW)));
                                    }
                                }
                            }
                        }
                        if (i + 1) % cols == 0 { ui.end_row(); }
                    }
                });
                if cams.is_empty() { ui.label("No cameras reported by server."); }
            });
            ui.separator();
            ui.vertical(|ui| {
                ui.heading("Alert log");
                if let Some(alerts) = v["alerts"].as_array() {
                    for a in alerts.iter().rev().take(20) {
                        ui.label(format!("{} {} cam {}",
                            a["kind"].as_str().unwrap_or("alert"),
                            a["label"].as_str().unwrap_or(""), a["cam_id"]));
                    }
                    if alerts.is_empty() { ui.label("No alerts."); }
                } else { ui.label("No alerts."); }
                ui.separator();
                ui.heading("Virtual fences");
                ui.label(format!("Fences: {}", v["fences"]));
                if let Some(fences) = v["fence_list"].as_array() {
                    for f in fences {
                        ui.label(format!("{} cam {} {} enabled={}",
                            f["label"].as_str().unwrap_or(""), f["cam_id"],
                            f["kind"].as_str().unwrap_or(""), f["enabled"]));
                    }
                }
                ui.separator();
                ui.heading("Continuous learning");
                ui.label(format!("Learning: {}", v["subsystems"]["learning"]));
            });
        });
    }
    fn overview(&mut self, ui: &mut egui::Ui, v: &serde_json::Value) {
        ui.heading("Overview");
        ui.label(format!("Engine: {}", v["engine"].as_str().unwrap_or("?")));
        ui.label(format!("Active model: {}",
            v["active_model"].as_str().unwrap_or("?")));
        ui.separator();
        ui.heading("Pipeline stats");
        ui.label(format!("Frames in: {}  inferred: {}  gated: {}  rate-skipped: {}",
            v["stats"]["frames_in"], v["stats"]["frames_inferred"],
            v["stats"]["frames_gated"], v["stats"]["frames_rate_skipped"]));
        ui.separator();
        ui.heading("Cameras");
        if let Some(cams) = v["cameras"].as_array() {
            for c in cams {
                ui.label(format!("cam {} {} live={} idle={} fps={}",
                    c["cam_id"], c["name"].as_str().unwrap_or(""),
                    c["live"], c["idle"], c["fps"]));
            }
        }
        ui.separator();
        ui.heading("Subsystems");
        if let Some(sub) = v["subsystems"].as_object() {
            for (k, val) in sub { ui.label(format!("{k}: {val}")); }
        }
    }
    fn snapshots(&mut self, ui: &mut egui::Ui) {
        ui.heading("Snapshots");
        let snaps = self.snapshots.lock().unwrap().clone();
        match snaps {
            Some(v) => {
                let items = v.as_array().cloned()
                    .or_else(|| v["snapshots"].as_array().cloned())
                    .unwrap_or_default();
                ui.label(format!("{} snapshots", items.len()));
                for s in items.iter().take(50) {
                    ui.label(format!("cam {} {} {}",
                        s["cam_id"], s["reason"].as_str().unwrap_or(""),
                        s["file"].as_str().unwrap_or("")));
                }
            }
            None => { ui.label("loading snapshots..."); }
        }
    }
    fn settings(&mut self, ui: &mut egui::Ui) {
        ui.heading("Settings");
        ui.horizontal(|ui| {
            ui.label("Server base URL:");
            ui.text_edit_singleline(&mut self.server_edit);
        });
        ui.horizontal(|ui| {
            ui.label("Status poll interval (s):");
            ui.add(egui::DragValue::new(&mut self.poll_secs).range(1..=30));
        });
        ui.label(format!("Connected server: {}", self.server));
        ui.separator();
        ui.label("IBVAP-rs Command Client — Rust rewrite of the Flutter \
                  IBVAP client. Training stays Python, offline.");
    }
}
impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        ctx.request_repaint_after(Duration::from_millis(500));
        egui::TopBottomPanel::top("tabs").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("IBVAP-rs");
                ui.selectable_value(&mut self.screen, Screen::Monitor, "Monitor");
                ui.selectable_value(&mut self.screen, Screen::Overview, "Overview");
                ui.selectable_value(&mut self.screen, Screen::Snapshots, "Snapshots");
                ui.selectable_value(&mut self.screen, Screen::Settings, "Settings");
                if let Some(e) = self.error.lock().unwrap().as_ref() {
                    ui.colored_label(egui::Color32::RED, format!("offline: {e}"));
                }
            });
        });
        egui::CentralPanel::default().show(ctx, |ui| {
            let status = self.status.lock().unwrap().clone();
            match self.screen {
                Screen::Settings => self.settings(ui),
                Screen::Snapshots => self.snapshots(ui),
                Screen::Monitor => match &status {
                    Some(v) => self.monitor(ui, v),
                    None => { ui.label("connecting..."); }
                },
                Screen::Overview => match &status {
                    Some(v) => self.overview(ui, v),
                    None => { ui.label("connecting..."); }
                },
            }
        });
    }
}
fn main() -> eframe::Result<()> {
    let server = std::env::args().nth(1)
        .unwrap_or_else(|| "http://127.0.0.1:8090".to_string());
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 800.0]).with_title("IBVAP-rs"),
        ..Default::default()
    };
    eframe::run_native("IBVAP-rs", options, Box::new(|_| Ok(Box::new(App::new(server)))))
}
