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
    /// Round-trip latency of the most recent successful `/status` poll.
    latency_ms: Option<u64>,
}

const DEFAULT_SERVER_URL: &str = "http://127.0.0.1:8090";
/// Local backend ports/config, matching the Settings panel and console.
const BACKEND_PORT: u16 = 8090;
const BACKEND_HTTPS_PORT: u16 = 8443;
const BACKEND_CONFIG: &str = "config.yaml";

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

fn unix_now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Civil (year, month, day) from days since the Unix epoch
/// (Howard Hinnant's `civil_from_days`, no chrono dependency).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32; // [1, 12]
    (if m <= 2 { y + 1 } else { y }, m, d)
}

const MONTHS: [&str; 12] = [
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
];

/// Pure clock formatting from Unix seconds: local `HH:MM:SS` at
/// `offset_secs` east of UTC, plus the Zulu date-time group
/// `DDHHMMZ MMM YY` (always UTC).
fn format_clock(unix_secs: i64, offset_secs: i64) -> (String, String) {
    let local_rem = (unix_secs + offset_secs).rem_euclid(86_400);
    let local = format!(
        "{:02}:{:02}:{:02}",
        local_rem / 3600,
        (local_rem % 3600) / 60,
        local_rem % 60
    );
    let days = unix_secs.div_euclid(86_400);
    let rem = unix_secs.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let dtg = format!(
        "{:02}{:02}{:02}Z {} {:02}",
        day,
        rem / 3600,
        (rem % 3600) / 60,
        MONTHS[(month.clamp(1, 12) - 1) as usize],
        year.rem_euclid(100)
    );
    (local, dtg)
}

/// Local UTC offset in seconds, resolved once per process. Windows uses
/// `GetTimeZoneInformation` (same direct-FFI pattern as the alarm beep);
/// other platforms shell out to `date +%z` once. Falls back to UTC.
/// Note: a DST transition mid-session is picked up on next launch.
fn local_offset_secs() -> i64 {
    use std::sync::OnceLock;
    static OFFSET: OnceLock<i64> = OnceLock::new();
    *OFFSET.get_or_init(detect_local_offset_secs)
}

#[cfg(windows)]
fn detect_local_offset_secs() -> i64 {
    unsafe {
        // TIME_ZONE_INFORMATION: Bias, StandardName[32] (UTF-16),
        // StandardDate (SYSTEMTIME, 8*u16), StandardBias,
        // DaylightName[32], DaylightDate, DaylightBias = 172 bytes.
        #[repr(C)]
        struct TimeZoneInformation {
            bias: i32,
            standard_name: [u16; 32],
            standard_date: [u16; 8],
            standard_bias: i32,
            daylight_name: [u16; 32],
            daylight_date: [u16; 8],
            daylight_bias: i32,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetTimeZoneInformation(info: *mut TimeZoneInformation) -> u32;
        }
        let mut info = TimeZoneInformation {
            bias: 0,
            standard_name: [0; 32],
            standard_date: [0; 8],
            standard_bias: 0,
            daylight_name: [0; 32],
            daylight_date: [0; 8],
            daylight_bias: 0,
        };
        // 1 = standard time, 2 = daylight time, 0/0xFFFFFFFF = unknown.
        let kind = GetTimeZoneInformation(&mut info);
        let extra = match kind {
            2 => info.daylight_bias,
            1 => info.standard_bias,
            _ => return 0,
        };
        // Bias is minutes to add to local time to get UTC.
        -(i64::from(info.bias + extra) * 60)
    }
}

#[cfg(not(windows))]
fn detect_local_offset_secs() -> i64 {
    std::process::Command::new("date")
        .arg("+%z")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| parse_utc_offset(&s))
        .unwrap_or(0)
}

/// Parse a `+HHMM` / `-HHMM` UTC offset (as printed by `date +%z`).
#[cfg_attr(windows, allow(dead_code))]
fn parse_utc_offset(s: &str) -> Option<i64> {
    let s = s.trim();
    let (sign, digits) = match s.strip_prefix('-') {
        Some(rest) => (-1i64, rest),
        None => (1i64, s.strip_prefix('+').unwrap_or(s)),
    };
    if digits.len() != 4 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let hours: i64 = digits[..2].parse().ok()?;
    let mins: i64 = digits[2..].parse().ok()?;
    Some(sign * (hours * 3600 + mins * 60))
}

fn header_clock() -> (String, String) {
    format_clock(unix_now_secs(), local_offset_secs())
}

fn unacked_rows(events: Option<&Value>) -> Vec<Value> {
    events
        .and_then(|v| v["events"].as_array())
        .map(|arr| {
            arr.iter()
                .filter(|r| r["acked_by"].as_str().map(|s| s.is_empty()).unwrap_or(true))
                .cloned()
                .collect()
        })
        .unwrap_or_default()
}

/// Aggregate header threat tier.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ThreatTier {
    Nominal,
    Elevated,
    Critical,
}

impl ThreatTier {
    fn label(self) -> &'static str {
        match self {
            ThreatTier::Nominal => "NOMINAL",
            ThreatTier::Elevated => "ELEVATED",
            ThreatTier::Critical => "CRITICAL",
        }
    }
}

/// Normalize a feed risk score to `0.0..=1.0`. The server has shipped
/// both 0..1 and 0..100 scales, so values above 1.5 are read as percent.
fn normalize_risk_score(score: f64) -> f64 {
    if !score.is_finite() || score <= 0.0 {
        0.0
    } else if score > 1.5 {
        (score / 100.0).min(1.0)
    } else {
        score.min(1.0)
    }
}

/// Floor a risk level string contributes to the aggregate max risk, so a
/// `Critical` feed with a low/absent numeric score still reads critical.
fn risk_level_floor(level: &str) -> f64 {
    match level {
        "Critical" => 0.9,
        "High" => 0.65,
        "Medium" => 0.4,
        _ => 0.0,
    }
}

/// Pure tier classification. `max_risk` is normalized `0.0..=1.0`;
/// `unacked_critical` counts unacked Critical/High alerts.
fn threat_tier(
    max_risk: f64,
    any_weapon: bool,
    any_criminal: bool,
    active_breaches: usize,
    unacked: usize,
    unacked_critical: usize,
) -> ThreatTier {
    if any_weapon || any_criminal || max_risk >= 0.8 || unacked_critical > 0 {
        ThreatTier::Critical
    } else if max_risk >= 0.4 || active_breaches > 0 || unacked > 0 {
        ThreatTier::Elevated
    } else {
        ThreatTier::Nominal
    }
}

/// Active geofence breaches from a `/status` payload. Prefers explicit
/// breach fields when the server provides them (`breaches` /
/// `active_breaches`, number or array); otherwise falls back to
/// `geofence.dwelling` (tracks currently dwelling inside a fence),
/// which is the closest live-breach signal in the current payload
/// (`active` counts armed fences and `crossings` is cumulative).
fn geofence_active_breaches(status: Option<&Value>) -> usize {
    let Some(geo) = status.and_then(|s| s.get("geofence")) else {
        return 0;
    };
    for key in ["active_breaches", "breaches", "dwelling"] {
        match geo.get(key) {
            Some(Value::Number(n)) => return n.as_u64().unwrap_or(0) as usize,
            Some(Value::Array(a)) => return a.len(),
            _ => {}
        }
    }
    0
}

struct ThreatReadout {
    tier: ThreatTier,
    max_risk: f64,
    active_threats: usize,
    active_breaches: usize,
    unacked: usize,
}

/// Aggregate live-feed risk, geofence breaches and unacked alerts into
/// the single header readout beside the brand.
fn threat_readout(feeds: &HashMap<i64, live_ws::CameraFeed>, data: &PolledData) -> ThreatReadout {
    let mut max_risk = 0.0f64;
    let mut any_weapon = false;
    let mut any_criminal = false;
    let mut active_threats = 0usize;
    for feed in feeds.values() {
        let Some(meta) = &feed.meta else { continue };
        let risk = normalize_risk_score(meta.risk.score).max(risk_level_floor(&meta.risk.level));
        max_risk = max_risk.max(risk);
        any_weapon |= meta.risk.weapon;
        any_criminal |= meta.risk.criminal_match;
        if meta.risk.weapon
            || meta.risk.criminal_match
            || matches!(meta.risk.level.as_str(), "High" | "Critical")
            || risk >= 0.5
        {
            active_threats += 1;
        }
    }
    let unacked_rows = unacked_rows(data.events.as_ref());
    let unacked_critical = unacked_rows
        .iter()
        .filter(|r| matches!(r["severity"].as_str(), Some("Critical") | Some("High")))
        .count();
    let active_breaches = geofence_active_breaches(data.status.as_ref());
    ThreatReadout {
        tier: threat_tier(
            max_risk,
            any_weapon,
            any_criminal,
            active_breaches,
            unacked_rows.len(),
            unacked_critical,
        ),
        max_risk,
        active_threats,
        active_breaches,
        unacked: unacked_rows.len(),
    }
}

/// Global keyboard shortcuts handled by the shell (Ctrl+1..9 tab
/// switching stays inline in `update`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ShortcutAction {
    Refresh,
    AckLatest,
    AckAll,
}

/// Pure shortcut dispatch: F5 refreshes, Ctrl/Cmd+K acks the latest
/// unacked alert, Ctrl/Cmd+Shift+K acks all of them.
fn classify_shortcut(key: egui::Key, ctrl_or_cmd: bool, shift: bool) -> Option<ShortcutAction> {
    match key {
        egui::Key::F5 => Some(ShortcutAction::Refresh),
        egui::Key::K if ctrl_or_cmd && shift => Some(ShortcutAction::AckAll),
        egui::Key::K if ctrl_or_cmd => Some(ShortcutAction::AckLatest),
        _ => None,
    }
}

/// Reusable destructive-action confirmation modal. `show` returns
/// `Some(true)` when the action button is clicked, `Some(false)` on
/// Cancel/close, and `None` while still pending.
struct ConfirmDialog {
    title: String,
    body: String,
    action_label: String,
}

impl ConfirmDialog {
    fn new(title: &str, body: &str, action_label: &str) -> Self {
        Self {
            title: title.to_string(),
            body: body.to_string(),
            action_label: action_label.to_string(),
        }
    }

    fn show(&self, ctx: &egui::Context) -> Option<bool> {
        let mut open = true;
        let mut decision = None;
        egui::Window::new(&self.title)
            .id(egui::Id::new("confirm_dialog"))
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(380.0)
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .frame(
                egui::Frame::new()
                    .fill(theme::SURFACE)
                    .stroke(Stroke::new(1.0_f32, theme::RED.gamma_multiply(0.7)))
                    .corner_radius(egui::CornerRadius::same(3))
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ctx, |ui| {
                ui.label(RichText::new(&self.body).color(theme::TEXT).size(12.5));
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    let confirm = ui.add(
                        egui::Button::new(
                            RichText::new(&self.action_label).color(theme::RED).strong(),
                        )
                        .fill(theme::RED.gamma_multiply(0.16))
                        .stroke(Stroke::new(1.0_f32, theme::RED.gamma_multiply(0.75))),
                    );
                    if confirm.clicked() {
                        decision = Some(true);
                    }
                    if ui.button("Cancel").clicked() {
                        decision = Some(false);
                    }
                });
            });
        if !open {
            decision = Some(false);
        }
        decision
    }
}

/// What a confirmed `ConfirmDialog` should actually do.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ConfirmAction {
    StopBackend,
    ShutdownServer,
}

/// Server URL editor opened from the header URL badge.
struct ServerDialog {
    url: String,
}

/// Console log lines that count as errors (filter + red coloring).
fn is_error_log_line(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    line.starts_with("[err]")
        || lower.contains("error")
        || lower.contains("panic")
        || lower.contains("fatal")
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
    console_errors_only: bool,
    server_dialog: Option<ServerDialog>,
    pending_confirm: Option<(ConfirmDialog, ConfirmAction)>,
}

impl IbvapApp {
    fn new(server_override: Option<String>) -> Self {
        let mut settings = ClientSettings::load_or_default();
        if let Some(url) = server_override {
            settings.server_url = url;
        }
        let api = ApiClient::new(settings.server_url.trim(), settings.api_token.trim());
        let live_ws = LiveWsClient::spawn(api.ws_live_url(None));
        let polled = Arc::new(Mutex::new(PolledData::default()));
        let force_refresh = Arc::new(AtomicBool::new(true));
        let sound_flag = Arc::new(AtomicBool::new(settings.sound_alarm));
        let stop_poller = Arc::new(AtomicBool::new(false));

        let mut server_mgr = ServerManager::default();
        if settings.auto_start_server {
            server_mgr.start(BACKEND_PORT, BACKEND_HTTPS_PORT, BACKEND_CONFIG);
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
            console_errors_only: false,
            server_dialog: None,
            pending_confirm: None,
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
            // Switching servers clears the previous server's active
            // alert/status state; the new poller repopulates it.
            d.error = None;
            d.events = None;
            d.status = None;
            d.latency_ms = None;
            d.last_top_event_id.clear();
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
                    match api.get_json_timed("/status") {
                        Ok((st, latency_ms)) => {
                            let mut d = polled.lock().unwrap();
                            d.status = Some(st);
                            d.latency_ms = Some(latency_ms);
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
                    let sleep_for = if forced {
                        interval.min(Duration::from_millis(250))
                    } else {
                        interval
                    };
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

    fn show_header(
        &mut self,
        ctx: &egui::Context,
        data: &PolledData,
        feeds: &HashMap<i64, live_ws::CameraFeed>,
        ws_ok: bool,
    ) {
        let unacked = unacked_rows(data.events.as_ref()).len();
        let threat = threat_readout(feeds, data);
        let backend_running = self.server_mgr.is_running();
        let retraining = data
            .status
            .as_ref()
            .and_then(|s| s.pointer("/learning/last_train/state"))
            .and_then(|v| v.as_str())
            == Some("running");
        let mut toggle_alerts = false;
        let mut refresh = false;
        let mut toggle_console = false;
        let mut open_server_dialog = false;
        // 0 = start, 1 = restart, 2 = stop (needs confirmation).
        let mut backend_action: Option<u8> = None;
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
                    // Aggregate threat readout beside the brand.
                    theme::status_badge(
                        ui,
                        &format!(
                            "{} · RISK {:.0}% · T{} B{} U{}",
                            threat.tier.label(),
                            threat.max_risk * 100.0,
                            threat.active_threats,
                            threat.active_breaches,
                            threat.unacked
                        ),
                        theme::threat_color(threat.tier.label()),
                    )
                    .on_hover_text(
                        "Threat tier from live-feed risk (score/level/weapon/criminal), \
                         active geofence breaches (B) and unacked alerts (U). \
                         T = feeds currently threatening.",
                    );
                    let latency = data
                        .latency_ms
                        .map(|ms| format!(" {ms}ms"))
                        .unwrap_or_default();
                    let (link_txt, link_col) = if data.error.is_some() {
                        ("● OFFLINE".to_string(), theme::RED)
                    } else if ws_ok {
                        (format!("● LIVE{latency}"), theme::GREEN)
                    } else {
                        (format!("● REST{latency}"), theme::AMBER)
                    };
                    theme::status_badge(ui, &link_txt, link_col)
                        .on_hover_text("Latency of the last /status poll");
                    if theme::status_badge(ui, &self.api.base, theme::MUTED)
                        .interact(egui::Sense::click())
                        .on_hover_text("Click to change server")
                        .clicked()
                    {
                        open_server_dialog = true;
                    }
                    if unacked > 0
                        && theme::status_badge(ui, &format!("ALARMS {}", unacked), theme::RED)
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
                        let (local, dtg) = header_clock();
                        ui.label(
                            RichText::new(format!("{local} L · {dtg}"))
                                .monospace()
                                .size(11.5)
                                .color(theme::MUTED),
                        )
                        .on_hover_text("Local time · Zulu date-time group");
                        if ui.small_button("Refresh").clicked() {
                            refresh = true;
                        }
                        if ui.selectable_label(self.show_console, "Console").clicked() {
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
                        // Local backend Start/Restart/Stop pill.
                        if ui
                            .add_enabled(backend_running, egui::Button::new("Stop").small())
                            .on_hover_text("Stop the local backend (asks first)")
                            .clicked()
                        {
                            backend_action = Some(2);
                        }
                        if ui
                            .add_enabled(backend_running, egui::Button::new("Restart").small())
                            .on_hover_text("Restart the local backend")
                            .clicked()
                        {
                            backend_action = Some(1);
                        }
                        if ui
                            .add_enabled(!backend_running, egui::Button::new("Start").small())
                            .on_hover_text("Start the local backend")
                            .clicked()
                        {
                            backend_action = Some(0);
                        }
                        theme::status_badge(
                            ui,
                            if backend_running {
                                "SRV ●"
                            } else {
                                "SRV ○"
                            },
                            if backend_running {
                                theme::GREEN
                            } else {
                                theme::MUTED
                            },
                        )
                        .on_hover_text(format!("Local backend: {}", self.server_mgr.status));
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
        if open_server_dialog {
            self.server_dialog = Some(ServerDialog {
                url: self.settings.server_url.clone(),
            });
        }
        match backend_action {
            Some(0) => {
                self.server_mgr
                    .start(BACKEND_PORT, BACKEND_HTTPS_PORT, BACKEND_CONFIG);
            }
            Some(1) => {
                self.server_mgr.stop();
                self.server_mgr
                    .start(BACKEND_PORT, BACKEND_HTTPS_PORT, BACKEND_CONFIG);
                self.ui_state.toast = Some(("Backend restarting".into(), false));
            }
            Some(2) => {
                self.pending_confirm = Some((
                    ConfirmDialog::new(
                        "Stop local backend?",
                        "The locally managed IBVAP-rs server process will be \
                         stopped. Live feeds and polling will go offline \
                         until it is started again.",
                        "Stop backend",
                    ),
                    ConfirmAction::StopBackend,
                ));
            }
            _ => {}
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
                        egui::Button::new(RichText::new(text).size(12.0).color(if selected {
                            theme::GREEN
                        } else {
                            theme::TEXT
                        }))
                        .fill(if selected {
                            theme::RAISED
                        } else {
                            Color32::TRANSPARENT
                        })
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
                theme::small_mono(ui, "F5 refresh");
                theme::small_mono(ui, "Ctrl+K ack latest");
                theme::small_mono(ui, "Ctrl+Shift+K ack all");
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
                        if unacked.is_empty() {
                            theme::GREEN
                        } else {
                            theme::RED
                        },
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
                                        format!(
                                            "CAM-{:02}",
                                            ev["cam_id"].as_i64().unwrap_or(0) + 1
                                        ),
                                    );
                                });
                                theme::small_mono(
                                    ui,
                                    format!(
                                        "id={} score={:.2} acked={}",
                                        id,
                                        ev["score"].as_f64().unwrap_or(0.0),
                                        ev["acked_by"]
                                            .as_str()
                                            .filter(|s| !s.is_empty())
                                            .unwrap_or("-")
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

    /// Server URL editor (opened by clicking the header URL badge).
    /// Applying updates settings, persists them, and reconnects the
    /// REST client, live websocket and poller via the existing
    /// `reconnect_if_settings_changed` path.
    fn show_server_dialog(&mut self, ctx: &egui::Context) {
        let Some(dialog) = &mut self.server_dialog else {
            return;
        };
        let mut open = true;
        let mut apply = false;
        let mut cancel = false;
        egui::Window::new("Server")
            .id(egui::Id::new("server_dialog"))
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(420.0)
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .frame(
                egui::Frame::new()
                    .fill(theme::SURFACE)
                    .stroke(Stroke::new(1.0_f32, theme::BORDER_STRONG))
                    .corner_radius(egui::CornerRadius::same(3))
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ctx, |ui| {
                theme::field_label(ui, "server url");
                let edit = ui.add(
                    egui::TextEdit::singleline(&mut dialog.url)
                        .desired_width(f32::INFINITY)
                        .hint_text(DEFAULT_SERVER_URL),
                );
                if edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                    apply = true;
                }
                ui.add_space(4.0);
                ui.label(
                    RichText::new(
                        "Switching servers clears the active alert state \
                         from the current server; feeds and alerts reload \
                         from the new server.",
                    )
                    .color(theme::AMBER)
                    .size(11.5),
                );
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if ui.button("Apply & reconnect").clicked() {
                        apply = true;
                    }
                    if ui.button("Cancel").clicked() {
                        cancel = true;
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .small_button(format!("Reset to {DEFAULT_SERVER_URL}"))
                            .clicked()
                        {
                            dialog.url = DEFAULT_SERVER_URL.to_string();
                        }
                    });
                });
            });
        if cancel || !open {
            self.server_dialog = None;
            return;
        }
        if apply {
            let url = dialog.url.trim().trim_end_matches('/').to_string();
            self.server_dialog = None;
            if url.is_empty() {
                self.ui_state.toast = Some(("Server URL is empty".into(), true));
                return;
            }
            if url == self.settings.server_url.trim().trim_end_matches('/') {
                return;
            }
            self.settings.server_url = url;
            if let Err(e) = self.settings.save() {
                self.ui_state.toast = Some((format!("Save settings: {e}"), true));
            }
            // Recreates API client + live ws + poller, clears alert
            // state, and toasts the new endpoint.
            self.reconnect_if_settings_changed();
            self.force_refresh.store(true, Ordering::Relaxed);
        }
    }

    /// Render and resolve any pending confirmation dialog.
    fn show_pending_confirm(&mut self, ctx: &egui::Context) {
        let Some((dialog, action)) = &self.pending_confirm else {
            return;
        };
        let action = *action;
        match dialog.show(ctx) {
            None => {}
            Some(false) => self.pending_confirm = None,
            Some(true) => {
                self.pending_confirm = None;
                match action {
                    ConfirmAction::StopBackend => {
                        self.server_mgr.stop();
                        self.ui_state.toast = Some(("Local backend stopped".into(), false));
                    }
                    ConfirmAction::ShutdownServer => {
                        match self.api.post_json("/api/shutdown", &serde_json::json!({})) {
                            Ok(_) => {
                                self.ui_state.toast =
                                    Some(("Server shutdown requested".into(), false));
                            }
                            Err(e) => self.ui_state.toast = Some((e, true)),
                        }
                    }
                }
            }
        }
    }

    /// Acknowledge one event via the same API call the alert drawer uses.
    fn ack_event(&self, event_id: &str) -> Result<(), String> {
        self.api
            .post_json(
                &format!("/api/events/{event_id}/ack"),
                &serde_json::json!({
                    "operator": self.ui_state.ack_operator,
                    "note": self.ui_state.ack_note
                }),
            )
            .map(|_| ())
    }

    /// Ctrl+K / Ctrl+Shift+K handling against the latest polled events
    /// (newest first, matching the poller's alarm detection).
    fn ack_shortcut(&mut self, data: &PolledData, all: bool) {
        let unacked = unacked_rows(data.events.as_ref());
        let targets: Vec<String> = unacked
            .iter()
            .take(if all { usize::MAX } else { 1 })
            .filter_map(|r| r["event_id"].as_str().map(str::to_string))
            .filter(|id| !id.is_empty())
            .collect();
        if targets.is_empty() {
            self.ui_state.toast = Some(("No unacked alerts".into(), false));
            return;
        }
        let mut acked = 0usize;
        let mut last_err: Option<String> = None;
        for id in &targets {
            match self.ack_event(id) {
                Ok(()) => acked += 1,
                Err(e) => last_err = Some(e),
            }
        }
        self.ui_state.toast = Some(match (acked, last_err) {
            (0, Some(e)) => (e, true),
            (n, Some(e)) => (format!("Acked {n}, last error: {e}"), true),
            (1, None) => ("Event acknowledged".into(), false),
            (n, None) => (format!("Acked {n} alerts"), false),
        });
        self.force_refresh.store(true, Ordering::Relaxed);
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
                        self.server_mgr.start(BACKEND_PORT, BACKEND_HTTPS_PORT, BACKEND_CONFIG);
                    }
                    if ui.small_button("Stop").clicked() {
                        self.pending_confirm = Some((
                            ConfirmDialog::new(
                                "Stop local backend?",
                                "The locally managed IBVAP-rs server process \
                                 will be stopped. Live feeds and polling \
                                 will go offline until it is started again.",
                                "Stop backend",
                            ),
                            ConfirmAction::StopBackend,
                        ));
                    }
                    if ui.small_button("Clear logs").clicked() {
                        self.server_mgr.logs.lock().unwrap().clear();
                    }
                    if ui.small_button("Copy All Logs").clicked() {
                        let all: Vec<String> = self
                            .server_mgr
                            .logs
                            .lock()
                            .unwrap()
                            .iter()
                            .cloned()
                            .collect();
                        ctx.copy_text(all.join("\n"));
                        self.ui_state.toast = Some((
                            format!("Copied {} log lines", all.len()),
                            false,
                        ));
                    }
                    ui.checkbox(&mut self.console_errors_only, "Errors only");
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        theme::small_mono(ui, "Endpoint: /api/shutdown stops remote server");
                        if ui.small_button("Shutdown server").clicked() {
                            self.pending_confirm = Some((
                                ConfirmDialog::new(
                                    "Shut down server?",
                                    "POST /api/shutdown stops the connected \
                                     IBVAP-rs server (which may be remote). \
                                     It will need to be started again on \
                                     that machine.",
                                    "Shutdown server",
                                ),
                                ConfirmAction::ShutdownServer,
                            ));
                        }
                    });
                });
                ui.separator();
                let errors_only = self.console_errors_only;
                let lines: Vec<String> = self
                    .server_mgr
                    .logs
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|line| !errors_only || is_error_log_line(line))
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
                                if errors_only {
                                    "No error lines in the captured server output."
                                } else {
                                    "No server output captured yet — start the local server to stream logs."
                                },
                            );
                        }
                        for line in &lines {
                            ui.label(
                                RichText::new(line)
                                    .monospace()
                                    .size(11.0)
                                    .color(if is_error_log_line(line) {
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

        // Ctrl+1..9 destination shortcuts, plus F5 / Ctrl+K /
        // Ctrl+Shift+K shell shortcuts.
        let mut ctrl_tab: Option<Tab> = None;
        let mut shortcut: Option<ShortcutAction> = None;
        let typing = ctx.wants_keyboard_input();
        ctx.input(|i| {
            let ctrl_or_cmd = i.modifiers.ctrl || i.modifiers.command;
            for key in [egui::Key::F5, egui::Key::K] {
                if i.key_pressed(key) {
                    if let Some(action) = classify_shortcut(key, ctrl_or_cmd, i.modifiers.shift) {
                        // Don't ack while the operator is typing in a
                        // text field; F5 refresh is always safe.
                        if action == ShortcutAction::Refresh || !typing {
                            shortcut = Some(action);
                        }
                    }
                }
            }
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

        match shortcut {
            Some(ShortcutAction::Refresh) => {
                self.force_refresh.store(true, Ordering::Relaxed);
            }
            Some(ShortcutAction::AckLatest) => self.ack_shortcut(&data, false),
            Some(ShortcutAction::AckAll) => self.ack_shortcut(&data, true),
            None => {}
        }

        self.show_header(ctx, &data, &feeds, ws_ok);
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
        self.show_server_dialog(ctx);
        // Confirmation renders last so it sits above the console.
        self.show_pending_confirm(ctx);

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

    #[test]
    fn threat_tier_classification() {
        // Quiet scene: nominal.
        assert_eq!(threat_tier(0.1, false, false, 0, 0, 0), ThreatTier::Nominal);
        // Any unacked alert, breach, or mid risk elevates.
        assert_eq!(
            threat_tier(0.1, false, false, 0, 1, 0),
            ThreatTier::Elevated
        );
        assert_eq!(
            threat_tier(0.1, false, false, 2, 0, 0),
            ThreatTier::Elevated
        );
        assert_eq!(
            threat_tier(0.4, false, false, 0, 0, 0),
            ThreatTier::Elevated
        );
        // Weapon / criminal / very high risk / critical unacked: critical.
        assert_eq!(threat_tier(0.1, true, false, 0, 0, 0), ThreatTier::Critical);
        assert_eq!(threat_tier(0.1, false, true, 0, 0, 0), ThreatTier::Critical);
        assert_eq!(
            threat_tier(0.85, false, false, 0, 0, 0),
            ThreatTier::Critical
        );
        assert_eq!(
            threat_tier(0.1, false, false, 0, 3, 1),
            ThreatTier::Critical
        );
        assert_eq!(ThreatTier::Critical.label(), "CRITICAL");
    }

    #[test]
    fn risk_score_normalization_and_level_floor() {
        assert_eq!(normalize_risk_score(0.0), 0.0);
        assert_eq!(normalize_risk_score(0.75), 0.75);
        assert_eq!(normalize_risk_score(75.0), 0.75);
        assert_eq!(normalize_risk_score(250.0), 1.0);
        assert_eq!(normalize_risk_score(f64::NAN), 0.0);
        assert_eq!(risk_level_floor("Critical"), 0.9);
        assert_eq!(risk_level_floor("Normal"), 0.0);
        assert_eq!(risk_level_floor(""), 0.0);
    }

    #[test]
    fn geofence_breaches_prefer_explicit_fields() {
        let dwelling =
            serde_json::json!({"geofence": {"active": 4, "crossings": 9, "dwelling": 2}});
        assert_eq!(geofence_active_breaches(Some(&dwelling)), 2);
        let explicit = serde_json::json!({"geofence": {"active_breaches": 3, "dwelling": 2}});
        assert_eq!(geofence_active_breaches(Some(&explicit)), 3);
        let list = serde_json::json!({"geofence": {"breaches": [{}, {}]}});
        assert_eq!(geofence_active_breaches(Some(&list)), 2);
        assert_eq!(geofence_active_breaches(None), 0);
        assert_eq!(geofence_active_breaches(Some(&serde_json::json!({}))), 0);
    }

    #[test]
    fn clock_local_and_zulu_dtg() {
        // Epoch: 1970-01-01 00:00:00 UTC.
        assert_eq!(
            format_clock(0, 0),
            ("00:00:00".to_string(), "010000Z JAN 70".to_string())
        );
        // 2026-12-17 19:50:12 UTC = 2026-12-18 01:20:12 at UTC+05:30.
        assert_eq!(
            format_clock(1_797_537_012, 5 * 3600 + 1800),
            ("01:20:12".to_string(), "171950Z DEC 26".to_string())
        );
        // Negative offset wraps to the previous local day.
        assert_eq!(format_clock(0, -3600).0, "23:00:00");
        assert_eq!(parse_utc_offset("+0530"), Some(19_800));
        assert_eq!(parse_utc_offset("-0500"), Some(-18_000));
        assert_eq!(parse_utc_offset("UTC"), None);
    }

    #[test]
    fn shortcut_dispatch() {
        assert_eq!(
            classify_shortcut(egui::Key::F5, false, false),
            Some(ShortcutAction::Refresh)
        );
        assert_eq!(
            classify_shortcut(egui::Key::K, true, false),
            Some(ShortcutAction::AckLatest)
        );
        assert_eq!(
            classify_shortcut(egui::Key::K, true, true),
            Some(ShortcutAction::AckAll)
        );
        assert_eq!(classify_shortcut(egui::Key::K, false, false), None);
        assert_eq!(classify_shortcut(egui::Key::K, false, true), None);
        assert_eq!(classify_shortcut(egui::Key::A, true, false), None);
    }

    #[test]
    fn console_error_line_detection() {
        assert!(is_error_log_line("[err] bind failed"));
        assert!(is_error_log_line("2026 ERROR camera offline"));
        assert!(is_error_log_line("thread panicked at src/main.rs"));
        assert!(!is_error_log_line("[out] listening on 8090"));
    }
}
