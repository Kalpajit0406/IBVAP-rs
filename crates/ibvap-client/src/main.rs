//! IBVAP-rs native desktop command center (`eframe` / `egui`).
mod client;
mod icons;
mod live_ws;
mod managers;
mod panels;
mod theme;

use client::{ApiClient, ClientSettings};
use eframe::egui::{
    self, Align, Align2, Color32, CornerRadius, FontFamily, FontId, Layout, Margin, Rect, RichText,
    Sense, Stroke, TextureHandle,
};
use ibvap_core::Fence;
use live_ws::LiveWsClient;
use managers::{ServerManager, TunnelManager};
use panels::UiState;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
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
    /// Unix seconds of the most recent successful `/status` poll (data age).
    last_ok_unix: Option<i64>,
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
pub(crate) fn format_clock(unix_secs: i64, offset_secs: i64) -> (String, String) {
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
pub(crate) fn local_offset_secs() -> i64 {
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
        let mut decision = None;
        egui::Window::new(&self.title)
            .id(egui::Id::new("confirm_dialog"))
            .title_bar(false)
            .collapsible(false)
            .resizable(false)
            .default_width(380.0)
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .frame(
                egui::Frame::new()
                    .fill(theme::SURFACE)
                    .stroke(Stroke::new(1.0_f32, theme::BORDER_STRONG))
                    .corner_radius(CornerRadius::same(3))
                    .inner_margin(Margin {
                        left: 20,
                        right: 16,
                        top: 18,
                        bottom: 12,
                    }),
            )
            .show(ctx, |ui| {
                ui.set_width(380.0);
                ui.label(
                    RichText::new(&self.title)
                        .family(theme::bold_family())
                        .size(15.0)
                        .color(theme::TEXT),
                );
                ui.add_space(10.0);
                ui.label(RichText::new(&self.body).color(theme::MUTED).size(13.0));
                ui.add_space(14.0);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if theme::filled_button(
                        ui,
                        &self.action_label.to_uppercase(),
                        theme::RED,
                        Color32::WHITE,
                    )
                    .clicked()
                    {
                        decision = Some(true);
                    }
                    ui.add_space(6.0);
                    if theme::link_button(ui, "CANCEL", theme::MUTED).clicked() {
                        decision = Some(false);
                    }
                });
            });
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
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

pub(crate) fn snapshot_url_for_event(ev: &Value) -> Option<String> {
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

// ── command-shell presentation helpers (mirroring the Flutter chrome) ──────

/// Four-state link view used by the header badge, the link-warning strip and
/// the footer. A failed `/status` poll is offline, a live `/status` without
/// the websocket feed is degraded, and no payload yet is still connecting.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LinkState {
    Online,
    Degraded,
    Connecting,
    Offline,
}

fn link_style(link: LinkState) -> (Color32, &'static str) {
    match link {
        LinkState::Online => (theme::GREEN, "LINK UP"),
        LinkState::Degraded => (theme::AMBER, "DEGRADED"),
        LinkState::Connecting => (theme::AMBER, "CONNECTING"),
        LinkState::Offline => (theme::RED, "LINK DOWN"),
    }
}

fn link_state(data: &PolledData, ws_ok: bool) -> LinkState {
    if data.error.is_some() {
        LinkState::Offline
    } else if data.status.is_none() {
        LinkState::Connecting
    } else if ws_ok {
        LinkState::Online
    } else {
        LinkState::Degraded
    }
}

fn color_lerp(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let mix = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
    Color32::from_rgb(mix(a.r(), b.r()), mix(a.g(), b.g()), mix(a.b(), b.b()))
}

/// `1s`, `12s`, `3m 05s`, `2h 10m`, `<1s` - the footer / banner age format.
fn fmt_age_secs(secs: i64) -> String {
    let s = secs.max(0);
    if s < 1 {
        "<1s".to_string()
    } else if s < 60 {
        format!("{s}s")
    } else if s < 3600 {
        format!("{}m {}s", s / 60, s % 60)
    } else {
        format!("{}h {}m", s / 3600, (s % 3600) / 60)
    }
}

/// Age of the displayed `/status` picture in seconds (`None` before the first
/// good poll).
fn data_age_secs(data: &PolledData) -> Option<i64> {
    data.last_ok_unix.map(|t| (unix_now_secs() - t).max(0))
}

/// Host[:port] of a URL (`http://192.168.1.5:8090/` → `192.168.1.5:8090`).
fn url_host(url: &str) -> String {
    let u = url.trim();
    let rest = u.split_once("://").map(|(_, r)| r).unwrap_or(u);
    let host = rest.split(['/', '?', '#']).next().unwrap_or(rest);
    let host = host.rsplit('@').next().unwrap_or(host);
    if host.is_empty() {
        u.to_string()
    } else {
        host.to_string()
    }
}

/// `CAM-07` (ids are 1-based for display, matching the panel code).
pub(crate) fn cam_label(cam_id: i64) -> String {
    format!("CAM-{:02}", cam_id + 1)
}

/// Operator-readable drivers of the aggregate threat picture, most severe
/// first: `WEAPON CAM-02`, `BREACH CAM-00`, `CRIMINAL CAM-03`, `CRITICAL …`,
/// then `HIGH …` / `POSTURE …`. Sources are the live websocket feed metadata
/// and `/status.meta` (the reference's `ThreatPicture.from`).
fn threat_reasons(feeds: &HashMap<i64, live_ws::CameraFeed>, data: &PolledData) -> Vec<String> {
    let mut crit: Vec<String> = Vec::new();
    let mut high: Vec<String> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    let push = |list: &mut Vec<String>, seen: &mut Vec<String>, s: String| {
        if !seen.contains(&s) {
            seen.push(s.clone());
            list.push(s);
        }
    };
    let mut cams: Vec<i64> = feeds.keys().copied().collect();
    cams.sort_unstable();
    for cam in cams {
        let Some(feed) = feeds.get(&cam) else {
            continue;
        };
        let Some(meta) = &feed.meta else { continue };
        let label = cam_label(cam);
        let level = meta.risk.level.as_str();
        if meta.risk.weapon {
            push(&mut crit, &mut seen, format!("WEAPON {label}"));
        }
        if meta.risk.criminal_match {
            push(&mut crit, &mut seen, format!("CRIMINAL {label}"));
        }
        if level == "Critical" && !meta.risk.weapon {
            push(&mut crit, &mut seen, format!("CRITICAL {label}"));
        } else if level == "High" && !meta.risk.weapon && !meta.risk.criminal_match {
            push(&mut high, &mut seen, format!("HIGH {label}"));
        }
    }
    if let Some(meta) = data
        .status
        .as_ref()
        .and_then(|s| s.get("meta"))
        .and_then(|m| m.as_object())
    {
        let mut keys: Vec<i64> = meta.keys().filter_map(|k| k.parse::<i64>().ok()).collect();
        keys.sort_unstable();
        for id in keys {
            let Some(m) = meta.get(&id.to_string()) else {
                continue;
            };
            let label = cam_label(id);
            let level = m["level"].as_str().unwrap_or("Normal");
            let weapon =
                m["weapon"].as_bool().unwrap_or(false) || m["armed"].as_bool().unwrap_or(false);
            let breach = m["breach"].as_bool().unwrap_or(false);
            let anomalies = m["anomalies"]
                .as_array()
                .map(|a| !a.is_empty())
                .unwrap_or(false);
            if weapon {
                push(&mut crit, &mut seen, format!("WEAPON {label}"));
            }
            if breach {
                push(&mut crit, &mut seen, format!("BREACH {label}"));
            }
            if level == "Critical" && !weapon && !breach {
                push(&mut crit, &mut seen, format!("CRITICAL {label}"));
            }
            if weapon || breach || level == "Critical" {
                continue;
            }
            if level == "High" {
                push(&mut high, &mut seen, format!("HIGH {label}"));
            }
            if anomalies {
                push(&mut high, &mut seen, format!("POSTURE {label}"));
            }
        }
    }
    crit.extend(high);
    crit
}

/// Cameras reporting into the threat picture: `/status.mosaic.ids` when the
/// server lists them, otherwise the number of live websocket feeds.
fn cams_reporting(feeds: &HashMap<i64, live_ws::CameraFeed>, data: &PolledData) -> usize {
    let from_status = data
        .status
        .as_ref()
        .and_then(|s| s.pointer("/mosaic/ids"))
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .unwrap_or(0);
    if from_status > 0 {
        from_status
    } else {
        feeds.len()
    }
}

fn alarm_title(ev: &Value) -> String {
    ev["category"]
        .as_str()
        .filter(|s| !s.is_empty())
        .unwrap_or("event")
        .to_uppercase()
}

fn alarm_detail(ev: &Value) -> String {
    for key in ["detail", "description", "message", "zone", "plate", "label"] {
        if let Some(s) = ev[key].as_str().filter(|s| !s.trim().is_empty()) {
            return s.to_string();
        }
    }
    format!("score {:.2}", ev["score"].as_f64().unwrap_or(0.0))
}

fn alarm_time(ev: &Value) -> String {
    match ev["ts"].as_i64().or_else(|| ev["timestamp"].as_i64()) {
        Some(ts) if ts > 0 => format_clock(ts, local_offset_secs()).0,
        _ => "--:--:--".to_string(),
    }
}

/// 1x54 vertical rule between header sections.
fn header_divider(ui: &mut egui::Ui) {
    let (r, _) = ui.allocate_exact_size(egui::vec2(1.0, 54.0), Sense::hover());
    ui.painter().rect_filled(r, 0.0, theme::BORDER);
}

/// `ConnectionBadge`: 7px status dot, tracked label and (when online) the
/// `/status` round-trip in ms.
fn connection_badge(ui: &mut egui::Ui, link: LinkState, latency_ms: Option<u64>) {
    let (color, label) = link_style(link);
    let (dot, _) = ui.allocate_exact_size(egui::vec2(7.0, 7.0), Sense::hover());
    let p = ui.painter();
    if link == LinkState::Online {
        p.circle_filled(dot.center(), 5.5, theme::tint(color, 0.25));
    }
    p.circle_filled(dot.center(), 3.5, color);
    ui.add_space(7.0);
    ui.label(
        RichText::new(theme::tracked(label))
            .family(theme::bold_family())
            .size(10.0)
            .color(color),
    );
    if link == LinkState::Online {
        if let Some(ms) = latency_ms {
            ui.add_space(6.0);
            ui.label(theme::data(format!("{ms}ms"), 10.0, theme::MUTED));
        }
    }
}

/// `_ServerChip`: outlined host chip with a server glyph and edit hint.
fn server_chip(ui: &mut egui::Ui, host: &str) -> egui::Response {
    let inner = egui::Frame::new()
        .fill(Color32::TRANSPARENT)
        .stroke(Stroke::new(1.0_f32, theme::BORDER))
        .corner_radius(CornerRadius::same(3))
        .inner_margin(Margin {
            left: 8,
            right: 8,
            top: 4,
            bottom: 4,
        })
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 0.0;
                icons::icon(ui, icons::Icon::Server, 13.0, theme::MUTED);
                ui.add_space(6.0);
                ui.label(theme::data(host, 11.0, theme::TEXT));
                ui.add_space(4.0);
                icons::icon(ui, icons::Icon::Edit, 11.0, theme::FAINT);
            });
        });
    inner
        .response
        .interact(Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text("Change server")
}

/// Tinted, outlined, clickable pill whose content is laid out horizontally by
/// `add_contents` (the backend state pill in the header).
fn pill_button(
    ui: &mut egui::Ui,
    fill: Color32,
    border: Color32,
    add_contents: impl FnOnce(&mut egui::Ui),
) -> egui::Response {
    let inner = egui::Frame::new()
        .fill(fill)
        .stroke(Stroke::new(1.0_f32, border))
        .corner_radius(CornerRadius::same(3))
        .inner_margin(Margin {
            left: 10,
            right: 8,
            top: 6,
            bottom: 6,
        })
        .show(ui, |ui| {
            ui.horizontal(|ui| add_contents(ui));
        });
    inner
        .response
        .interact(Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// One row of the backend popup menu: 16px glyph, 8px gap, 12px label.
fn menu_row(
    ui: &mut egui::Ui,
    icon: icons::Icon,
    icon_color: Color32,
    label: &str,
    text_color: Color32,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(
        egui::vec2(ui.available_width().max(200.0), 28.0),
        Sense::click(),
    );
    if resp.hovered() {
        ui.painter().rect_filled(
            rect.shrink2(egui::vec2(2.0, 1.0)),
            CornerRadius::same(3),
            theme::tint(Color32::WHITE, 0.06),
        );
    }
    icons::paint(
        ui,
        Rect::from_center_size(
            egui::pos2(rect.left() + 16.0, rect.center().y),
            egui::vec2(16.0, 16.0),
        ),
        icon,
        icon_color,
    );
    ui.painter().text(
        egui::pos2(rect.left() + 32.0, rect.center().y),
        Align2::LEFT_CENTER,
        label,
        FontId::new(12.0, FontFamily::Proportional),
        text_color,
    );
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// AlarmBanner action button: white outline, white fill when `filled`.
fn banner_button(ui: &mut egui::Ui, label: &str, filled: bool) -> egui::Response {
    let dark = Color32::from_rgb(0x7A, 0x14, 0x14);
    let text = RichText::new(theme::tracked(label))
        .family(theme::bold_family())
        .size(10.5)
        .color(if filled { dark } else { Color32::WHITE });
    ui.add(
        egui::Button::new(text)
            .fill(if filled {
                Color32::WHITE
            } else {
                Color32::TRANSPARENT
            })
            .stroke(Stroke::new(1.0_f32, Color32::WHITE)),
    )
}

/// `StatusFooter._item`: 9px faint label + 5px gap + 10.5px mono value.
fn footer_item(ui: &mut egui::Ui, key: &str, value: &str, color: Option<Color32>) {
    ui.label(
        RichText::new(theme::tracked(key))
            .family(theme::bold_family())
            .size(9.0)
            .color(theme::FAINT),
    );
    ui.add_space(5.0);
    ui.label(theme::data(value, 10.5, color.unwrap_or(theme::MUTED)));
    ui.add_space(18.0);
}

/// Shown for the Monitor stage while no `/status` payload has arrived:
/// `BackendOfflineCard`-style notice with a retry action.
pub(crate) fn offline_card(ui: &mut egui::Ui, error: Option<&str>) -> bool {
    let mut retry = false;
    let w = (ui.available_width() - 40.0).clamp(240.0, 520.0);
    ui.vertical_centered(|ui| {
        ui.add_space(28.0);
        egui::Frame::new()
            .fill(theme::SURFACE)
            .stroke(Stroke::new(1.0_f32, theme::BORDER))
            .corner_radius(CornerRadius::same(3))
            .inner_margin(Margin::same(18))
            .show(ui, |ui| {
                ui.set_width(w);
                ui.horizontal(|ui| {
                    icons::icon(ui, icons::Icon::Server, 26.0, theme::MUTED);
                    ui.add_space(8.0);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 2.0;
                        ui.label(
                            RichText::new("Server unreachable")
                                .family(theme::bold_family())
                                .size(14.0)
                                .color(theme::TEXT),
                        );
                        ui.label(
                            RichText::new(
                                error.unwrap_or("No response from the IBVAP-rs server yet."),
                            )
                            .size(11.5)
                            .color(theme::MUTED),
                        );
                    });
                });
                ui.add_space(10.0);
                ui.label(
                    RichText::new(
                        "Start the backend with \u{201c}Turn On Backend\u{201d} in the header, \
                         or check the server address from the header chip.",
                    )
                    .size(11.5)
                    .color(theme::MUTED),
                );
                ui.add_space(10.0);
                if theme::outline_button(ui, "RETRY").clicked() {
                    retry = true;
                }
            });
    });
    retry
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
    poll_ms: Arc<AtomicU32>,
    stop_poller: Arc<AtomicBool>,
    worker_gen: u64,
    show_alerts: bool,
    show_console: bool,
    console_errors_only: bool,
    server_dialog: Option<ServerDialog>,
    pending_confirm: Option<(ConfirmDialog, ConfirmAction)>,
    backend_menu_open: bool,
    backend_menu_modes: bool,
    backend_menu_pos: egui::Pos2,
    backend_menu_just_opened: bool,
    toast_seen: Option<(String, f64)>,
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
        let poll_ms = Arc::new(AtomicU32::new(
            (settings.poll_secs * 1000.0).round().clamp(200.0, 10_000.0) as u32,
        ));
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
            poll_ms.clone(),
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
            poll_ms,
            stop_poller,
            worker_gen: 0,
            show_alerts: false,
            show_console: false,
            console_errors_only: false,
            server_dialog: None,
            pending_confirm: None,
            backend_menu_open: false,
            backend_menu_modes: false,
            backend_menu_pos: egui::Pos2::ZERO,
            backend_menu_just_opened: false,
            toast_seen: None,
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
            d.last_ok_unix = None;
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
            self.poll_ms.clone(),
            stop,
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
        poll_ms: Arc<AtomicU32>,
        stop: Arc<AtomicBool>,
    ) {
        std::thread::Builder::new()
            .name("client-poller".into())
            .spawn(move || {
                let mut tick: u64 = 0;
                while !stop.load(Ordering::Relaxed) {
                    // Read the interval every tick so the Settings slider takes
                    // effect without restarting the poller.
                    let interval = Duration::from_millis(
                        poll_ms.load(Ordering::Relaxed).clamp(200, 10_000) as u64,
                    );
                    let forced = force_refresh.swap(false, Ordering::Relaxed);
                    match api.get_json_timed("/status") {
                        Ok((st, latency_ms)) => {
                            let mut d = polled.lock().unwrap();
                            d.status = Some(st);
                            d.latency_ms = Some(latency_ms);
                            d.last_ok_unix = Some(unix_now_secs());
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
        let unacked_n = unacked_rows(data.events.as_ref()).len();
        let threat = threat_readout(feeds, data);
        let link = link_state(data, ws_ok);
        let link_up = link == LinkState::Online;
        let backend_running = self.server_mgr.is_running();
        let backend_pid = self.server_mgr.pid();
        let backend_managed = self.server_mgr.managed;
        let backend_up = self.server_mgr.uptime_secs().unwrap_or(0);
        let retraining = data
            .status
            .as_ref()
            .and_then(|s| s.pointer("/learning/last_train/state"))
            .and_then(|v| v.as_str())
            == Some("running");
        // A managed child that is alive but has not answered `/status` yet is
        // still booting: show the orange "Starting Backend…" pill for a while.
        let is_starting = backend_running && backend_managed && !link_up && backend_up < 25;

        let reasons = threat_reasons(feeds, data);
        let (lvl_label, lvl_color): (&str, Color32) = if link_up {
            (
                threat.tier.label(),
                theme::threat_color(threat.tier.label()),
            )
        } else {
            ("UNKNOWN", theme::MUTED)
        };
        let reason_line = if reasons.is_empty() {
            if !link_up {
                "no live picture".to_string()
            } else {
                let n = cams_reporting(feeds, data);
                format!("{n} cam{} reporting", if n == 1 { "" } else { "s" })
            }
        } else {
            let head = reasons
                .iter()
                .take(2)
                .cloned()
                .collect::<Vec<_>>()
                .join(" \u{00B7} ");
            if reasons.len() > 2 {
                format!("{head}  +{}", reasons.len() - 2)
            } else {
                head
            }
        };
        let reason_tip = format!(
            "{}\nRISK {:.0}% \u{00B7} THREATS {} \u{00B7} BREACHES {} \u{00B7} UNACKED {}",
            if reasons.is_empty() {
                "Threat condition".to_string()
            } else {
                reasons.join("\n")
            },
            threat.max_risk * 100.0,
            threat.active_threats,
            threat.active_breaches,
            threat.unacked
        );
        let host = url_host(&self.api.base);

        let mut toggle_alerts = false;
        let mut refresh = false;
        let mut open_server_dialog = false;
        let mut menu_toggle = false;
        let mut menu_anchor: Option<egui::Pos2> = None;
        // 0 = start, 1 = restart, 2 = stop (needs confirmation), 3 = console.
        let mut backend_action: Option<u8> = None;

        egui::TopBottomPanel::top("ibvap_header")
            .exact_height(54.0)
            .frame(egui::Frame::new().fill(theme::SURFACE))
            .show(ctx, |ui| {
                let row_w = ui.available_width();
                ui.allocate_ui_with_layout(
                    egui::vec2(row_w, 54.0),
                    Layout::left_to_right(Align::Center),
                    |ui| {
                        ui.spacing_mut().item_spacing.x = 0.0;
                        let full = ui.max_rect();
                        ui.painter().hline(
                            full.x_range(),
                            full.bottom() - 0.5,
                            Stroke::new(1.0_f32, theme::BORDER),
                        );

                        // ── brand ────────────────────────────────────────────
                        ui.add_space(16.0);
                        let (box_rect, _) =
                            ui.allocate_exact_size(egui::vec2(30.0, 30.0), Sense::hover());
                        ui.painter().rect_stroke(
                            box_rect,
                            CornerRadius::same(3),
                            Stroke::new(1.4_f32, theme::GREEN),
                            egui::StrokeKind::Inside,
                        );
                        icons::paint(
                            ui,
                            Rect::from_center_size(box_rect.center(), egui::vec2(18.0, 18.0)),
                            icons::Icon::Shield,
                            theme::GREEN,
                        );
                        ui.add_space(10.0);
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 1.0;
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 0.0;
                                ui.label(
                                    RichText::new("I\u{2009}B\u{2009}")
                                        .family(theme::bold_family())
                                        .size(15.0)
                                        .color(theme::TEXT),
                                );
                                ui.label(
                                    RichText::new("V\u{2009}A\u{2009}P")
                                        .family(theme::bold_family())
                                        .size(15.0)
                                        .color(theme::GREEN),
                                );
                            });
                            ui.label(
                                RichText::new(theme::tracked("BORDER SURVEILLANCE C2"))
                                    .family(theme::bold_family())
                                    .size(8.5)
                                    .color(theme::MUTED),
                            );
                        });
                        ui.add_space(16.0);
                        header_divider(ui);

                        // ── threat readout (250px) ───────────────────────────
                        let readout_bg = if link_up && lvl_color == theme::RED {
                            theme::tint(theme::RED, 0.16)
                        } else {
                            Color32::TRANSPARENT
                        };
                        egui::Frame::new()
                            .fill(readout_bg)
                            .inner_margin(Margin {
                                left: 14,
                                right: 14,
                                top: 0,
                                bottom: 0,
                            })
                            .show(ui, |ui| {
                                ui.set_width(250.0 - 28.0);
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 0.0;
                                    let (bar, _) = ui
                                        .allocate_exact_size(egui::vec2(4.0, 34.0), Sense::hover());
                                    ui.painter().rect_filled(bar, 0.0, lvl_color);
                                    ui.add_space(10.0);
                                    let inner = ui
                                        .allocate_ui_with_layout(
                                            egui::vec2(188.0, 54.0),
                                            Layout::top_down(Align::Min),
                                            |ui| {
                                                ui.spacing_mut().item_spacing.y = 0.0;
                                                ui.add_space(5.0);
                                                ui.label(
                                                    RichText::new(theme::tracked(
                                                        "THREAT CONDITION",
                                                    ))
                                                    .family(theme::bold_family())
                                                    .size(8.5)
                                                    .color(theme::MUTED),
                                                );
                                                ui.add_space(1.0);
                                                ui.label(
                                                    RichText::new(theme::tracked(lvl_label))
                                                        .family(theme::mono_bold_family())
                                                        .size(15.0)
                                                        .color(lvl_color),
                                                );
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(reason_line.clone())
                                                            .size(10.0)
                                                            .color(theme::MUTED),
                                                    )
                                                    .truncate(),
                                                );
                                            },
                                        )
                                        .response;
                                    inner.on_hover_text(reason_tip.clone());
                                });
                            });
                        header_divider(ui);

                        // ── middle: link badge, server chip, retraining ──────
                        let mid_w = (ui.available_width() - 560.0).max(120.0);
                        ui.allocate_ui_with_layout(
                            egui::vec2(mid_w, 54.0),
                            Layout::left_to_right(Align::Center),
                            |ui| {
                                ui.spacing_mut().item_spacing.x = 0.0;
                                ui.add_space(14.0);
                                connection_badge(ui, link, data.latency_ms);
                                ui.add_space(14.0);
                                if server_chip(ui, &host).clicked() {
                                    open_server_dialog = true;
                                }
                                if retraining {
                                    ui.add_space(14.0);
                                    ui.add(egui::Spinner::new().size(11.0).color(theme::AMBER));
                                    ui.add_space(6.0);
                                    ui.label(
                                        RichText::new(theme::tracked("RETRAINING"))
                                            .family(theme::bold_family())
                                            .size(10.0)
                                            .color(theme::AMBER),
                                    );
                                }
                            },
                        );

                        // ── right cluster (laid out right to left) ───────────
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 0.0;
                            // DtgClock: local HH:MM:SS over the Zulu DTG
                            ui.add_space(16.0);
                            let (local, dtg) = header_clock();
                            ui.allocate_ui_with_layout(
                                egui::vec2(116.0, 54.0),
                                Layout::top_down(Align::Max),
                                |ui| {
                                    ui.spacing_mut().item_spacing.y = 0.0;
                                    ui.add_space(10.0);
                                    ui.label(theme::data_bold(local, 15.0, theme::TEXT));
                                    ui.label(
                                        RichText::new(dtg)
                                            .family(FontFamily::Monospace)
                                            .size(9.5)
                                            .color(theme::MUTED),
                                    );
                                },
                            );
                            ui.add_space(16.0);
                            header_divider(ui);
                            // Refresh now (F5)
                            if theme::icon_button(
                                ui,
                                icons::Icon::Sync,
                                18.0,
                                theme::MUTED,
                                "Refresh now (F5)",
                            )
                            .clicked()
                            {
                                refresh = true;
                            }
                            ui.add_space(6.0);
                            // Alert log (bell with pending badge)
                            let bell = theme::icon_button(
                                ui,
                                icons::Icon::Bell,
                                16.0,
                                if unacked_n > 0 {
                                    theme::RED
                                } else {
                                    theme::MUTED
                                },
                                "Alert log",
                            );
                            if unacked_n > 0 {
                                let br = Rect::from_min_size(
                                    egui::pos2(bell.rect.right() - 14.0, bell.rect.top() + 2.0),
                                    egui::vec2(14.0, 13.0),
                                );
                                let p = ui.painter();
                                p.rect_filled(br, CornerRadius::same(6), theme::RED);
                                p.text(
                                    br.center(),
                                    Align2::CENTER_CENTER,
                                    unacked_n.min(99).to_string(),
                                    FontId::new(8.0, theme::bold_family()),
                                    Color32::WHITE,
                                );
                            }
                            if bell.clicked() {
                                toggle_alerts = true;
                            }
                            ui.add_space(2.0);
                            // BackendControlButton
                            if is_starting {
                                let resp = pill_button(
                                    ui,
                                    theme::tint(theme::AMBER, 0.13),
                                    theme::tint(theme::AMBER, 0.9),
                                    |ui| {
                                        ui.spacing_mut().item_spacing.x = 0.0;
                                        ui.add(egui::Spinner::new().size(12.0).color(theme::AMBER));
                                        ui.add_space(8.0);
                                        ui.label(
                                            RichText::new("Starting Backend\u{2026}")
                                                .family(theme::bold_family())
                                                .size(11.0)
                                                .color(theme::AMBER),
                                        );
                                    },
                                );
                                if resp.clicked() {
                                    backend_action = Some(3);
                                }
                            } else if backend_running || link_up {
                                let label = match backend_pid {
                                    Some(pid) => format!("Backend (PID {pid})"),
                                    None => "Backend Online".to_string(),
                                };
                                let resp = pill_button(
                                    ui,
                                    theme::tint(theme::GREEN, 0.12),
                                    theme::tint(theme::GREEN, 0.45),
                                    |ui| {
                                        ui.spacing_mut().item_spacing.x = 0.0;
                                        let (dot, _) = ui.allocate_exact_size(
                                            egui::vec2(8.0, 8.0),
                                            Sense::hover(),
                                        );
                                        ui.painter().circle_filled(dot.center(), 4.0, theme::GREEN);
                                        ui.add_space(6.0);
                                        ui.label(
                                            RichText::new(label.as_str())
                                                .family(theme::bold_family())
                                                .size(11.0)
                                                .color(theme::GREEN),
                                        );
                                        ui.add_space(4.0);
                                        icons::icon(
                                            ui,
                                            icons::Icon::ChevronDown,
                                            12.0,
                                            theme::GREEN,
                                        );
                                    },
                                );
                                let resp = resp
                                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                                    .on_hover_text("Backend Controls");
                                if resp.clicked() {
                                    menu_toggle = true;
                                    menu_anchor = Some(egui::pos2(
                                        resp.rect.left(),
                                        resp.rect.bottom() + 2.0,
                                    ));
                                }
                            } else {
                                let (rect, resp) =
                                    ui.allocate_exact_size(egui::vec2(158.0, 30.0), Sense::click());
                                let fill = if resp.is_pointer_button_down_on() {
                                    theme::GREEN.gamma_multiply(0.82)
                                } else if resp.hovered() {
                                    theme::GREEN.gamma_multiply(0.92)
                                } else {
                                    theme::GREEN
                                };
                                ui.painter().rect_filled(rect, CornerRadius::same(3), fill);
                                icons::paint(
                                    ui,
                                    Rect::from_center_size(
                                        egui::pos2(rect.left() + 18.0, rect.center().y),
                                        egui::vec2(14.0, 14.0),
                                    ),
                                    icons::Icon::Play,
                                    Color32::BLACK,
                                );
                                ui.painter().text(
                                    egui::pos2(rect.left() + 30.0, rect.center().y),
                                    Align2::LEFT_CENTER,
                                    "Turn On Backend",
                                    FontId::new(12.0, theme::bold_family()),
                                    Color32::BLACK,
                                );
                                let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
                                if resp.clicked() {
                                    backend_action = Some(0);
                                }
                                ui.add_space(4.0);
                                let more = theme::icon_button(
                                    ui,
                                    icons::Icon::ChevronDown,
                                    12.0,
                                    theme::GREEN,
                                    "Choose Startup Mode",
                                );
                                if more.clicked() {
                                    menu_toggle = true;
                                    menu_anchor = Some(egui::pos2(
                                        more.rect.right() - 226.0,
                                        more.rect.bottom() + 2.0,
                                    ));
                                }
                                ui.add_space(4.0);
                                if theme::icon_button(
                                    ui,
                                    icons::Icon::Terminal,
                                    18.0,
                                    theme::MUTED,
                                    "Backend Console",
                                )
                                .clicked()
                                {
                                    backend_action = Some(3);
                                }
                            }
                        });
                    },
                );
            });

        if toggle_alerts {
            self.show_alerts = !self.show_alerts;
        }
        if refresh {
            self.force_refresh.store(true, Ordering::Relaxed);
        }
        if open_server_dialog {
            self.server_dialog = Some(ServerDialog {
                url: self.settings.server_url.clone(),
            });
        }

        // ── backend popup menu (positioned under the pill) ────────────────
        if menu_toggle {
            if self.backend_menu_open {
                self.backend_menu_open = false;
            } else {
                self.backend_menu_open = true;
                self.backend_menu_modes = !(backend_running || link_up);
                let a = menu_anchor.unwrap_or(egui::pos2(900.0, 56.0));
                let screen = ctx.screen_rect();
                self.backend_menu_pos = egui::pos2(
                    a.x.clamp(4.0, (screen.right() - 240.0).max(4.0)),
                    a.y.min((screen.bottom() - 180.0).max(4.0)),
                );
                self.backend_menu_just_opened = true;
            }
        }
        if self.backend_menu_open {
            let just_opened = self.backend_menu_just_opened;
            self.backend_menu_just_opened = false;
            let modes = self.backend_menu_modes;
            let mut chosen: Option<u8> = None;
            let area = egui::Area::new(egui::Id::new("ibvap_backend_menu"))
                .order(egui::Order::Foreground)
                .fixed_pos(self.backend_menu_pos)
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(Color32::from_rgb(0x1E, 0x29, 0x3B))
                        .stroke(Stroke::new(1.0_f32, theme::BORDER))
                        .corner_radius(CornerRadius::same(3))
                        .inner_margin(Margin::same(4))
                        .show(ui, |ui| {
                            ui.set_min_width(214.0);
                            ui.spacing_mut().item_spacing.y = 2.0;
                            if modes {
                                if menu_row(
                                    ui,
                                    icons::Icon::Play,
                                    theme::GREEN,
                                    "Start server",
                                    theme::TEXT,
                                )
                                .clicked()
                                {
                                    chosen = Some(0);
                                }
                                ui.horizontal(|ui| {
                                    ui.add_space(28.0);
                                    ui.label(
                                        RichText::new("Ports 8090 / 8443 \u{00B7} config.yaml")
                                            .size(10.0)
                                            .color(theme::MUTED),
                                    );
                                });
                                ui.add_space(2.0);
                                if menu_row(
                                    ui,
                                    icons::Icon::Terminal,
                                    theme::MUTED,
                                    "Open backend console",
                                    theme::TEXT,
                                )
                                .clicked()
                                {
                                    chosen = Some(3);
                                }
                            } else {
                                if menu_row(
                                    ui,
                                    icons::Icon::Terminal,
                                    theme::GREEN,
                                    "View Console Logs",
                                    theme::TEXT,
                                )
                                .clicked()
                                {
                                    chosen = Some(3);
                                }
                                if menu_row(
                                    ui,
                                    icons::Icon::Sync,
                                    theme::AMBER,
                                    "Restart Backend",
                                    theme::TEXT,
                                )
                                .clicked()
                                {
                                    chosen = Some(1);
                                }
                                if menu_row(
                                    ui,
                                    icons::Icon::Stop,
                                    theme::RED,
                                    "Stop Backend",
                                    theme::RED,
                                )
                                .clicked()
                                {
                                    chosen = Some(2);
                                }
                            }
                        });
                });
            let pointer = ctx.input(|i| i.pointer.interact_pos());
            let over = pointer
                .map(|p| area.response.rect.contains(p))
                .unwrap_or(false);
            let pressed = ctx.input(|i| i.pointer.any_pressed());
            let escaped = ctx.input(|i| i.key_pressed(egui::Key::Escape));
            if let Some(code) = chosen {
                self.backend_menu_open = false;
                backend_action = Some(code);
            } else if escaped || (!just_opened && pressed && !over) {
                self.backend_menu_open = false;
            }
        }

        match backend_action {
            Some(0) => {
                self.backend_menu_open = false;
                self.server_mgr
                    .start(BACKEND_PORT, BACKEND_HTTPS_PORT, BACKEND_CONFIG);
                self.show_console = true;
            }
            Some(1) => {
                self.backend_menu_open = false;
                self.server_mgr.stop();
                self.server_mgr
                    .start(BACKEND_PORT, BACKEND_HTTPS_PORT, BACKEND_CONFIG);
                self.show_console = true;
                self.ui_state.toast = Some(("Backend restarting".into(), false));
            }
            Some(2) => {
                self.backend_menu_open = false;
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
            Some(3) => {
                self.backend_menu_open = false;
                self.show_console = true;
            }
            _ => {}
        }
    }

    /// The reference stacks two strips under the header: the pulsing
    /// `AlarmBanner` for the newest unacknowledged alarm and the
    /// `_LinkWarning` strip while the link is degraded or down.
    fn show_banner(&mut self, ctx: &egui::Context, data: &PolledData, ws_ok: bool) {
        let unacked = unacked_rows(data.events.as_ref());
        let top_alarm = unacked
            .iter()
            .find(|r| matches!(r["severity"].as_str(), Some("Critical") | Some("High")))
            .cloned();
        let link = link_state(data, ws_ok);
        let offline = link == LinkState::Offline;
        let warn = offline || link == LinkState::Degraded;

        if let Some(ev) = top_alarm {
            let n = unacked.len();
            let t = ctx.input(|i| i.time) as f32;
            // 700 ms out, 700 ms back (repeat reverse).
            let pulse = 0.5 - 0.5 * (t * std::f32::consts::TAU / 1.4).cos();
            let fill = color_lerp(
                Color32::from_rgb(0x4A, 0x0E, 0x0E),
                Color32::from_rgb(0x7A, 0x14, 0x14),
                pulse,
            );
            let pink = Color32::from_rgb(0xFF, 0xC9, 0xC9);
            let pale = Color32::from_rgb(0xFF, 0xDA, 0xDA);
            let dark = Color32::from_rgb(0x7A, 0x14, 0x14);
            let mut view = false;
            let mut ack = false;
            let mut ack_all = false;
            egui::TopBottomPanel::top("ibvap_alarm_banner")
                .exact_height(38.0)
                .frame(egui::Frame::new().fill(fill))
                .show(ctx, |ui| {
                    let full = ui.max_rect();
                    ui.painter().rect_filled(
                        Rect::from_min_size(full.min, egui::vec2(5.0, full.height())),
                        0.0,
                        theme::RED,
                    );
                    let row_w = ui.available_width();
                    ui.allocate_ui_with_layout(
                        egui::vec2(row_w, 38.0),
                        Layout::right_to_left(Align::Center),
                        |ui| {
                            ui.spacing_mut().item_spacing.x = 0.0;
                            ui.add_space(10.0);
                            if n > 1 {
                                let r = banner_button(ui, "ACK ALL", false)
                                    .on_hover_text("Acknowledge all pending alarms (Ctrl+Shift+K)");
                                if r.clicked() {
                                    ack_all = true;
                                }
                                ui.add_space(6.0);
                            }
                            let r = banner_button(ui, "ACK", true)
                                .on_hover_text("Acknowledge this alarm (Ctrl+K)");
                            if r.clicked() {
                                ack = true;
                            }
                            ui.add_space(6.0);
                            if banner_button(ui, "VIEW", false).clicked() {
                                view = true;
                            }
                            ui.add_space(12.0);
                            if n > 1 {
                                egui::Frame::new()
                                    .fill(Color32::WHITE)
                                    .corner_radius(CornerRadius::same(3))
                                    .inner_margin(Margin {
                                        left: 7,
                                        right: 7,
                                        top: 2,
                                        bottom: 2,
                                    })
                                    .show(ui, |ui| {
                                        ui.label(
                                            RichText::new(theme::tracked(&format!("{n} PENDING")))
                                                .family(theme::bold_family())
                                                .size(9.5)
                                                .color(dark),
                                        );
                                    });
                                ui.add_space(12.0);
                            }
                            ui.label(theme::data(alarm_time(&ev), 11.0, pink));
                            ui.add_space(10.0);
                            ui.add(
                                egui::Label::new(
                                    RichText::new(alarm_detail(&ev)).size(12.0).color(pale),
                                )
                                .truncate(),
                            );
                            ui.add_space(10.0);
                            ui.label(
                                RichText::new(theme::tracked(&alarm_title(&ev)))
                                    .family(theme::bold_family())
                                    .size(12.0)
                                    .color(pink),
                            );
                            ui.add_space(10.0);
                            ui.label(theme::data_bold(
                                cam_label(ev["cam_id"].as_i64().unwrap_or(0)),
                                12.0,
                                Color32::WHITE,
                            ));
                            ui.add_space(14.0);
                            ui.label(
                                RichText::new(theme::tracked("ALARM"))
                                    .family(theme::bold_family())
                                    .size(11.0)
                                    .color(Color32::WHITE),
                            );
                            ui.add_space(10.0);
                            icons::icon(ui, icons::Icon::Warn, 18.0, Color32::WHITE);
                            ui.add_space(12.0);
                        },
                    );
                });
            if view {
                self.tab = Tab::Monitor;
                self.show_alerts = true;
                if let Some(url) = snapshot_url_for_event(&ev) {
                    let name = url.rsplit('/').next().unwrap_or("snapshot").to_string();
                    panels::open_preview(ctx, &self.api, &mut self.ui_state, &url, &name);
                }
            }
            if ack {
                self.ack_shortcut(data, false);
            }
            if ack_all {
                self.ack_shortcut(data, true);
            }
        }

        if warn {
            let color = if offline { theme::RED } else { theme::AMBER };
            let age = data_age_secs(data);
            let msg = match (&data.error, age) {
                (Some(err), Some(a)) => format!(
                    "{err} \u{00B7} displayed data is {a}s old and may not reflect the current situation"
                ),
                (Some(err), None) => err.clone(),
                (None, Some(a)) => format!(
                    "Live link stale \u{2014} using REST poll \u{00B7} displayed data is {a}s old and may not reflect the current situation"
                ),
                (None, None) => "No response from server".to_string(),
            };
            let mut retry = false;
            egui::TopBottomPanel::top("ibvap_link_warning")
                .exact_height(28.0)
                .frame(egui::Frame::new().fill(theme::tint(color, 0.12)))
                .show(ctx, |ui| {
                    let full = ui.max_rect();
                    ui.painter().hline(
                        full.x_range(),
                        full.bottom() - 0.5,
                        Stroke::new(1.0_f32, theme::tint(color, 0.5)),
                    );
                    let row_w = ui.available_width();
                    ui.allocate_ui_with_layout(
                        egui::vec2(row_w, 28.0),
                        Layout::left_to_right(Align::Center),
                        |ui| {
                            ui.spacing_mut().item_spacing.x = 0.0;
                            ui.add_space(14.0);
                            icons::icon(
                                ui,
                                if offline {
                                    icons::Icon::LinkOff
                                } else {
                                    icons::Icon::Network
                                },
                                15.0,
                                color,
                            );
                            ui.add_space(8.0);
                            ui.label(
                                RichText::new(theme::tracked(if offline {
                                    "LINK DOWN"
                                } else {
                                    "LINK DEGRADED"
                                }))
                                .family(theme::bold_family())
                                .size(10.0)
                                .color(color),
                            );
                            ui.add_space(10.0);
                            let total = ui.available_width();
                            ui.allocate_ui_with_layout(
                                egui::vec2((total - 78.0).max(40.0), 28.0),
                                Layout::left_to_right(Align::Center),
                                |ui| {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(&msg).size(11.5).color(theme::TEXT),
                                        )
                                        .truncate(),
                                    );
                                },
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.add_space(14.0);
                                if theme::link_button(ui, "RETRY", theme::CYAN).clicked() {
                                    retry = true;
                                }
                            });
                        },
                    );
                });
            if retry {
                self.force_refresh.store(true, Ordering::Relaxed);
            }
        }
    }

    fn show_footer(&mut self, ctx: &egui::Context, data: &PolledData) {
        let ws_ok = self.live_ws.connected.load(Ordering::Relaxed);
        let link = link_state(data, ws_ok);
        let age = data_age_secs(data);
        let age_color = match age {
            None => theme::MUTED,
            Some(a) if a > 10 => theme::RED,
            Some(_) if link != LinkState::Online => theme::AMBER,
            Some(_) => theme::MUTED,
        };
        let age_txt = match age {
            Some(a) => fmt_age_secs(a),
            None => "\u{2014}".to_string(),
        };

        // CAMS from `/status.cameras` ({id: {live: bool}}).
        let (cams_txt, cams_color) = match &data.status {
            None => ("\u{2014}".to_string(), None),
            Some(st) => match st["cameras"].as_object() {
                Some(m) => {
                    let total = m.len();
                    let live = m
                        .values()
                        .filter(|c| c["live"].as_bool().unwrap_or(false))
                        .count();
                    let col = if total > 0 && live < total {
                        Some(theme::AMBER)
                    } else {
                        None
                    };
                    (format!("{live}/{total} LIVE"), col)
                }
                None => ("\u{2014}".to_string(), None),
            },
        };

        // COMPUTE from `/status.device` (falls back to `provider`).
        let (compute_txt, compute_color) = match &data.status {
            None => ("\u{2014}".to_string(), None),
            Some(st) => {
                let dev = st["device"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .or_else(|| st["provider"].as_str().filter(|s| !s.is_empty()))
                    .unwrap_or("unknown");
                let on_gpu = !dev.is_empty() && dev != "cpu" && dev != "unknown";
                if on_gpu {
                    (format!("GPU {dev}"), None)
                } else {
                    (dev.to_uppercase(), Some(theme::AMBER))
                }
            }
        };

        let model_txt = data
            .status
            .as_ref()
            .and_then(|s| s["active_model"].as_str())
            .unwrap_or("\u{2014}")
            .to_string();
        let fps_txt = match &data.status {
            Some(st) => format!("{:.0}", st["fps"].as_f64().unwrap_or(0.0)),
            None => "\u{2014}".to_string(),
        };
        let infer_txt = match &data.status {
            Some(st) => format!("{:.1}ms", st["inference_ms"].as_f64().unwrap_or(0.0)),
            None => "\u{2014}".to_string(),
        };
        let mode_txt = data
            .status
            .as_ref()
            .and_then(|s| s["input_mode"].as_str())
            .map(|s| s.to_uppercase())
            .unwrap_or_else(|| "\u{2014}".to_string());

        // BACKEND: managed child → PID + uptime; otherwise EXTERNAL / NOT RUNNING.
        let pid = self.server_mgr.pid();
        let up = self.server_mgr.uptime_secs();
        let backend_txt = match pid {
            Some(p) => match up {
                Some(u) => format!("PID {p} \u{00B7} UP {}", fmt_age_secs(u as i64)),
                None => format!("PID {p}"),
            },
            None if link == LinkState::Online => "EXTERNAL".to_string(),
            None => "NOT RUNNING".to_string(),
        };

        // TUNNEL: public host while running, CONNECTING while busy, else OFF.
        let tunnel_running = self.tunnel_mgr.is_running();
        let tunnel_state = self
            .tunnel_mgr
            .state
            .lock()
            .map(|s| s.clone())
            .unwrap_or_default();
        let tunnel_url = self
            .tunnel_mgr
            .public_url
            .lock()
            .ok()
            .and_then(|g| g.clone());
        let (tunnel_txt, tunnel_color) = if tunnel_running {
            let host = tunnel_url
                .as_deref()
                .map(|u| {
                    let h = url_host(u);
                    h.split(':').next().unwrap_or(&h).to_string()
                })
                .filter(|h| !h.is_empty())
                .unwrap_or_else(|| "UP".to_string());
            (host, Some(theme::GREEN))
        } else if matches!(
            tunnel_state.as_str(),
            "starting" | "verifying" | "connecting"
        ) {
            ("CONNECTING".to_string(), None)
        } else {
            ("OFF".to_string(), None)
        };

        let unacked_n = unacked_rows(data.events.as_ref()).len();
        let alarms_txt = format!("{unacked_n} PENDING");
        let alarms_color = if unacked_n > 0 {
            Some(theme::RED)
        } else {
            None
        };

        egui::TopBottomPanel::bottom("ibvap_footer")
            .exact_height(24.0)
            .frame(egui::Frame::new().fill(theme::SURFACE))
            .show(ctx, |ui| {
                let full = ui.max_rect();
                ui.painter().hline(
                    full.x_range(),
                    full.top() + 0.5,
                    Stroke::new(1.0_f32, theme::BORDER),
                );
                let row_w = ui.available_width();
                ui.allocate_ui_with_layout(
                    egui::vec2(row_w, 24.0),
                    Layout::left_to_right(Align::Center),
                    |ui| {
                        ui.spacing_mut().item_spacing.x = 0.0;
                        ui.add_space(12.0);
                        footer_item(ui, "DATA", &age_txt, Some(age_color));
                        footer_item(ui, "CAMS", &cams_txt, cams_color);
                        footer_item(ui, "COMPUTE", &compute_txt, compute_color);
                        footer_item(ui, "MODEL", &model_txt, None);
                        footer_item(ui, "FPS", &fps_txt, None);
                        footer_item(ui, "INFER", &infer_txt, None);
                        footer_item(ui, "MODE", &mode_txt, None);
                        footer_item(ui, "BACKEND", &backend_txt, None);
                        footer_item(ui, "TUNNEL", &tunnel_txt, tunnel_color);
                        footer_item(ui, "ALARMS", &alarms_txt, alarms_color);
                    },
                );
            });
    }

    /// 72px icon NavigationRail: nine destinations with upper-case labels,
    /// green-tinted selection, a red pending-count badge on Monitor and
    /// `Label  (Ctrl+N)` tooltips.
    fn show_nav(&mut self, ctx: &egui::Context, pending: usize) {
        const DEST_ICONS: [icons::Icon; 9] = [
            icons::Icon::Grid,
            icons::Icon::Dashboard,
            icons::Icon::Camera,
            icons::Icon::Models,
            icons::Icon::Photos,
            icons::Icon::Car,
            icons::Icon::Face,
            icons::Icon::ShieldCheck,
            icons::Icon::Settings,
        ];
        egui::SidePanel::left("ibvap_nav")
            .resizable(false)
            .exact_width(72.0)
            .frame(egui::Frame::new().fill(theme::SURFACE))
            .show(ctx, |ui| {
                let full = ui.max_rect();
                ui.painter().rect_filled(
                    Rect::from_min_size(
                        egui::pos2(full.right() - 1.0, full.top()),
                        egui::vec2(1.0, full.height()),
                    ),
                    0.0,
                    theme::BORDER,
                );
                ui.add_space(8.0);
                for (i, (tab, label)) in TABS.iter().enumerate() {
                    let selected = self.tab == *tab;
                    let (rect, resp) =
                        ui.allocate_exact_size(egui::vec2(72.0, 58.0), Sense::click());
                    let hovered = resp.hovered();
                    let p = ui.painter();
                    let pill = rect.shrink2(egui::vec2(8.0, 6.0));
                    if selected {
                        p.rect_filled(pill, CornerRadius::same(3), theme::tint(theme::GREEN, 0.13));
                    } else if hovered {
                        p.rect_filled(
                            pill,
                            CornerRadius::same(3),
                            theme::tint(Color32::WHITE, 0.05),
                        );
                    }
                    let col = if selected {
                        theme::GREEN
                    } else if hovered {
                        theme::TEXT
                    } else {
                        theme::MUTED
                    };
                    let icon_rect = Rect::from_center_size(
                        egui::pos2(rect.center().x, rect.top() + 22.0),
                        egui::vec2(20.0, 20.0),
                    );
                    icons::paint(ui, icon_rect, DEST_ICONS[i], col);
                    if i == 0 && pending > 0 {
                        let txt = pending.min(99).to_string();
                        let galley = p.layout_no_wrap(
                            txt,
                            FontId::new(8.5, theme::bold_family()),
                            Color32::WHITE,
                        );
                        let bw = (galley.size().x + 8.0).max(15.0);
                        let br = Rect::from_center_size(
                            egui::pos2(icon_rect.right() - 1.0, icon_rect.top() + 2.0),
                            egui::vec2(bw, 13.0),
                        );
                        p.rect_filled(br, CornerRadius::same(7), theme::RED);
                        p.galley(br.center() - galley.size() * 0.5, galley, Color32::WHITE);
                    }
                    let p = ui.painter();
                    p.text(
                        egui::pos2(rect.center().x, rect.bottom() - 13.0),
                        Align2::CENTER_CENTER,
                        theme::tracked(label),
                        FontId::new(9.5, theme::bold_family()),
                        col,
                    );
                    let resp = resp
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .on_hover_text(format!("{label}  (Ctrl+{})", i + 1));
                    if resp.clicked() {
                        self.tab = *tab;
                    }
                }
            });
    }

    /// Floating SnackBar-style notice at the bottom centre; auto-dismisses
    /// after four seconds.
    fn show_toast(&mut self, ctx: &egui::Context) {
        let Some((msg, is_err)) = self.ui_state.toast.clone() else {
            self.toast_seen = None;
            return;
        };
        let now = ctx.input(|i| i.time);
        let started = match &self.toast_seen {
            Some((m, t)) if m == &msg => *t,
            _ => {
                self.toast_seen = Some((msg.clone(), now));
                now
            }
        };
        const TOAST_SECS: f64 = 4.0;
        let age = now - started;
        if age >= TOAST_SECS {
            self.ui_state.toast = None;
            self.toast_seen = None;
            return;
        }
        ctx.request_repaint_after(Duration::from_millis(100));
        let accent = if is_err { theme::RED } else { theme::GREEN };
        egui::Area::new(egui::Id::new("ibvap_toast"))
            .order(egui::Order::Foreground)
            .anchor(Align2::CENTER_BOTTOM, egui::vec2(0.0, -38.0))
            .interactable(false)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(theme::RAISED)
                    .stroke(Stroke::new(1.0_f32, theme::BORDER_STRONG))
                    .corner_radius(CornerRadius::same(3))
                    .inner_margin(Margin {
                        left: 14,
                        right: 14,
                        top: 9,
                        bottom: 9,
                    })
                    .show(ui, |ui| {
                        ui.set_max_width(520.0);
                        ui.horizontal(|ui| {
                            icons::icon(
                                ui,
                                if is_err {
                                    icons::Icon::Warn
                                } else {
                                    icons::Icon::Check
                                },
                                14.0,
                                accent,
                            );
                            ui.label(RichText::new(&msg).size(12.0).color(theme::TEXT));
                        });
                    });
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
                    .inner_margin(Margin::same(10)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    icons::icon(ui, icons::Icon::Warn, 16.0, theme::AMBER);
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(theme::tracked("ALERT LOG"))
                            .family(theme::bold_family())
                            .size(15.0)
                            .color(theme::TEXT),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if theme::icon_button(ui, icons::Icon::Close, 14.0, theme::MUTED, "Close")
                            .clicked()
                        {
                            close = true;
                        }
                    });
                });
                theme::divider(ui);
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
                ui.add_space(4.0);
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
                                        RichText::new(
                                            ev["category"]
                                                .as_str()
                                                .unwrap_or("event")
                                                .to_uppercase(),
                                        )
                                        .family(theme::bold_family())
                                        .size(11.0)
                                        .color(theme::TEXT),
                                    );
                                    theme::small_mono(
                                        ui,
                                        cam_label(ev["cam_id"].as_i64().unwrap_or(0)),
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
                                        if theme::outline_button(ui, "SNAPSHOT").clicked() {
                                            panels::open_preview(
                                                ctx,
                                                &self.api,
                                                &mut self.ui_state,
                                                &url,
                                                url.rsplit('/').next().unwrap_or("snapshot"),
                                            );
                                        }
                                    }
                                    if !acked && theme::outline_button(ui, "ACK").clicked() {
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
                                    ui.add_space(6.0);
                                    theme::divider(ui);
                                    ui.add_space(6.0);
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
                            ui.add_space(6.0);
                            theme::divider(ui);
                            theme::small_mono(ui, format!("{live_n} live camera feeds"));
                        }
                    });
            });
        if close {
            self.show_alerts = false;
        }
    }

    /// Server URL editor (opened from the header server chip). Applying
    /// updates settings, persists them, and reconnects the REST client, live
    /// websocket and poller via `reconnect_if_settings_changed`.
    fn show_server_dialog(&mut self, ctx: &egui::Context) {
        let Some(dialog) = &mut self.server_dialog else {
            return;
        };
        let mut apply = false;
        let mut cancel = false;
        egui::Window::new("SERVER CONNECTION")
            .id(egui::Id::new("server_dialog"))
            .title_bar(false)
            .collapsible(false)
            .resizable(false)
            .default_width(420.0)
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .frame(
                egui::Frame::new()
                    .fill(theme::SURFACE)
                    .stroke(Stroke::new(1.0_f32, theme::BORDER_STRONG))
                    .corner_radius(CornerRadius::same(3))
                    .inner_margin(Margin::same(0)),
            )
            .show(ctx, |ui| {
                let w = 420.0;
                ui.set_width(w);
                egui::Frame::new()
                    .inner_margin(Margin {
                        left: 20,
                        right: 20,
                        top: 18,
                        bottom: 14,
                    })
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("SERVER CONNECTION")
                                    .family(theme::bold_family())
                                    .size(15.0)
                                    .color(theme::TEXT),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if theme::icon_button(
                                    ui,
                                    icons::Icon::Close,
                                    14.0,
                                    theme::MUTED,
                                    "Close",
                                )
                                .clicked()
                                {
                                    cancel = true;
                                }
                            });
                        });
                        ui.add_space(10.0);
                        theme::field_label(ui, "IBVAP HTTP LISTENER");
                        ui.add_space(6.0);
                        let edit = ui.add(
                            egui::TextEdit::singleline(&mut dialog.url)
                                .desired_width(f32::INFINITY)
                                .font(egui::TextStyle::Monospace)
                                .hint_text("http://host:8090"),
                        );
                        if edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                            apply = true;
                        }
                        ui.add_space(8.0);
                        ui.label(
                            RichText::new(
                                "Switching servers clears the alert log. Write actions against a \
                                 remote server need its API token (Settings \u{2192} Server).",
                            )
                            .color(theme::MUTED)
                            .size(11.0),
                        );
                    });
                theme::divider(ui);
                egui::Frame::new()
                    .inner_margin(Margin {
                        left: 12,
                        right: 12,
                        top: 8,
                        bottom: 10,
                    })
                    .show(ui, |ui| {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if theme::filled_button(ui, "CONNECT", theme::CYAN, Color32::BLACK)
                                .clicked()
                            {
                                apply = true;
                            }
                            ui.add_space(4.0);
                            if theme::link_button(ui, "CANCEL", theme::MUTED).clicked() {
                                cancel = true;
                            }
                            ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                                if theme::link_button(ui, "USE LOCAL DEFAULT", theme::MUTED)
                                    .clicked()
                                {
                                    dialog.url = DEFAULT_SERVER_URL.to_string();
                                }
                            });
                        });
                    });
            });
        if cancel {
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
            .default_size([860.0, 560.0])
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(0x0F, 0x17, 0x2A))
                    .stroke(Stroke::new(1.0_f32, theme::BORDER_STRONG))
                    .corner_radius(CornerRadius::same(3))
                    .inner_margin(Margin::same(0)),
            )
            .show(ctx, |ui| {
                let running = self.server_mgr.is_running();
                egui::Frame::new()
                    .fill(Color32::from_rgb(0x1E, 0x29, 0x3B))
                    .inner_margin(Margin {
                        left: 12,
                        right: 12,
                        top: 8,
                        bottom: 8,
                    })
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            icons::icon(ui, icons::Icon::Terminal, 18.0, theme::GREEN);
                            ui.add_space(2.0);
                            ui.label(
                                RichText::new("Local Server")
                                    .family(theme::bold_family())
                                    .size(13.0)
                                    .color(theme::TEXT),
                            );
                            theme::status_badge(
                                ui,
                                &self.server_mgr.status,
                                if running { theme::GREEN } else { theme::AMBER },
                            );
                            if theme::filled_button(ui, "START", theme::GREEN, Color32::BLACK).clicked() {
                                self.server_mgr
                                    .start(BACKEND_PORT, BACKEND_HTTPS_PORT, BACKEND_CONFIG);
                            }
                            if theme::outline_button(ui, "RESTART").clicked() {
                                self.server_mgr.stop();
                                self.server_mgr
                                    .start(BACKEND_PORT, BACKEND_HTTPS_PORT, BACKEND_CONFIG);
                            }
                            if theme::filled_button(ui, "STOP", theme::RED, Color32::WHITE).clicked() {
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
                        });
                    });
                egui::Frame::new()
                    .fill(Color32::from_rgb(0x02, 0x06, 0x17))
                    .inner_margin(Margin::same(12))
                    .show(ui, |ui| {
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
                                ui.set_min_height(360.0);
                                if lines.is_empty() {
                                    theme::empty_state(
                                        ui,
                                        if errors_only {
                                            "No error lines in the captured server output."
                                        } else {
                                            "No server output captured yet \u{2014} start the local server to stream logs."
                                        },
                                    );
                                }
                                for line in &lines {
                                    ui.label(
                                        RichText::new(line)
                                            .family(FontFamily::Monospace)
                                            .size(11.5)
                                            .color(if is_error_log_line(line) {
                                                theme::RED
                                            } else {
                                                theme::TEXT
                                            }),
                                    );
                                }
                            });
                    });
                egui::Frame::new()
                    .fill(Color32::from_rgb(0x1E, 0x29, 0x3B))
                    .inner_margin(Margin {
                        left: 12,
                        right: 12,
                        top: 6,
                        bottom: 6,
                    })
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            theme::small_mono(ui, "Endpoint: /api/shutdown stops remote server");
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if theme::outline_button(ui, "SHUTDOWN SERVER").clicked() {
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
                                ui.add_space(6.0);
                                if theme::outline_button(ui, "COPY ALL LOGS").clicked() {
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
                                ui.add_space(6.0);
                                if theme::outline_button(ui, "CLEAR LOGS").clicked() {
                                    self.server_mgr.logs.lock().unwrap().clear();
                                }
                                ui.add_space(6.0);
                                ui.checkbox(&mut self.console_errors_only, "Errors only");
                            });
                        });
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
        self.poll_ms.store(
            (self.settings.poll_secs * 1000.0)
                .round()
                .clamp(200.0, 10_000.0) as u32,
            Ordering::Relaxed,
        );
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

        let pending = unacked_rows(data.events.as_ref()).len();
        self.show_header(ctx, &data, &feeds, ws_ok);
        self.show_banner(ctx, &data, ws_ok);
        self.show_footer(ctx, &data);
        self.show_nav(ctx, pending);
        if self.show_alerts {
            self.show_alert_drawer(ctx, &data, &feeds);
        }

        // Monitor manages its own stage / sidebar padding (0); every other
        // destination sits in the reference's 14px `padded` body.
        let tab = self.tab;
        let body_pad = if tab == Tab::Monitor { 0 } else { 14 };
        let mut trigger_refresh = false;
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(theme::BG)
                    .inner_margin(Margin::same(body_pad)),
            )
            .show(ctx, |ui| match tab {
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
                        data.error.as_deref(),
                    );
                }
                Tab::Overview => match &data.status {
                    Some(st) => {
                        trigger_refresh |= panels::show_overview(
                            ui,
                            &self.api,
                            st,
                            &mut self.ui_state,
                            data.health.as_ref(),
                        );
                    }
                    None => {
                        trigger_refresh |= offline_card(ui, data.error.as_deref());
                    }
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

        if self.ui_state.open_console {
            self.ui_state.open_console = false;
            self.show_console = true;
        }
        panels::show_preview_modal(ctx, &mut self.ui_state);
        self.show_console_modal(ctx);
        self.show_server_dialog(ctx);
        // Confirmation renders last so it sits above the console.
        self.show_pending_confirm(ctx);
        // Floating SnackBar-style toast (auto-dismisses after 4 s).
        self.show_toast(ctx);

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
