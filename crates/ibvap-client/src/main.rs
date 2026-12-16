
//! IBVAP-rs native client (egui). Phase 5 skeleton: polls /status at
//! 1 Hz like the Flutter client, shows cameras/subsystems/fences.
//! Monitor mosaic + fence editor land with Phase 5 parity work.
use std::sync::{Arc, Mutex};
use std::time::Duration;

struct App {
    server: String,
    status: Arc<Mutex<Option<serde_json::Value>>>,
    error: Arc<Mutex<Option<String>>>,
}
impl App {
    fn new(server: String) -> Self {
        let status = Arc::new(Mutex::new(None));
        let error = Arc::new(Mutex::new(None));
        let (s2, e2, url) = (status.clone(), error.clone(), server.clone());
        std::thread::spawn(move || loop {
            match ureq::get(format!("{url}/status")).call() {
                Ok(mut resp) => match resp.body_mut().read_json::<serde_json::Value>() {
                    Ok(v) => { *s2.lock().unwrap() = Some(v); *e2.lock().unwrap() = None; }
                    Err(e) => *e2.lock().unwrap() = Some(e.to_string()),
                },
                Err(e) => *e2.lock().unwrap() = Some(e.to_string()),
            }
            std::thread::sleep(Duration::from_secs(1));
        });
        Self { server, status, error }
    }
}
impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        ctx.request_repaint_after(Duration::from_millis(500));
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("IBVAP-rs Command Client");
            ui.label(format!("Server: {}", self.server));
            if let Some(e) = self.error.lock().unwrap().as_ref() {
                ui.colored_label(egui::Color32::RED, format!("offline: {e}"));
            }
            let status = self.status.lock().unwrap().clone();
            match status {
                Some(v) => {
                    ui.label(format!("Engine: {}", v["engine"].as_str().unwrap_or("?")));
                    ui.label(format!("Active model: {}", v["active_model"].as_str().unwrap_or("?")));
                    ui.label(format!("Fences: {}", v["fences"]));
                    ui.separator();
                    ui.heading("Cameras");
                    if let Some(cams) = v["cameras"].as_array() {
                        for c in cams {
                            ui.label(format!("cam {} {} live={} fps={}",
                                c["cam_id"], c["name"].as_str().unwrap_or(""),
                                c["live"], c["fps"]));
                        }
                    }
                    ui.separator();
                    ui.heading("Subsystems");
                    if let Some(sub) = v["subsystems"].as_object() {
                        for (k, val) in sub { ui.label(format!("{k}: {val}")); }
                    }
                }
                None => { ui.label("connecting..."); }
            }
        });
    }
}
fn main() -> eframe::Result<()> {
    let server = std::env::args().nth(1)
        .unwrap_or_else(|| "http://127.0.0.1:8090".to_string());
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([960.0, 640.0]).with_title("IBVAP-rs"),
        ..Default::default()
    };
    eframe::run_native("IBVAP-rs", options, Box::new(|_| Ok(Box::new(App::new(server)))))
}
