//! Outbound alert sinks & store-and-forward engine (`sinks.py` + `alert_forward.py` parity)
//! plus Telegram Bot API, zero-dep MQTT v3.1.1, and Windows audio alarm cues.
use crate::event_payload;
use ibvap_core::Config;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::io::{Read, Write};
use std::net::{TcpStream, UdpSocket};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

fn sev_rank(s: &str) -> u8 {
    match s {
        "Info" => 0,
        "Low" => 1,
        "Medium" => 2,
        "High" => 3,
        "Critical" => 4,
        _ => 0,
    }
}

pub fn severity_at_least(severity: &str, minimum: &str) -> bool {
    sev_rank(severity) >= sev_rank(minimum)
}

fn cef_sev(s: &str) -> u8 {
    match s {
        "Info" => 2,
        "Low" => 3,
        "Medium" => 5,
        "High" => 7,
        "Critical" => 10,
        _ => 5,
    }
}

fn now_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub trait AlertSink: Send + Sync {
    fn kind(&self) -> &'static str;
    fn label(&self) -> &str;
    fn enabled(&self) -> bool;
    fn min_severity(&self) -> &str;
    fn target(&self) -> String;
    fn send(&self, row: &Value) -> Result<String, String>;
    fn wants(&self, row: &Value) -> bool {
        let sev = row
            .get("severity")
            .and_then(|v| v.as_str())
            .unwrap_or("Info");
        self.enabled() && severity_at_least(sev, self.min_severity())
    }
}

pub struct WebhookSink {
    pub label: String,
    pub enabled: bool,
    pub min_severity: String,
    pub url: String,
    pub timeout_s: f64,
    pub headers: Vec<(String, String)>,
}

impl WebhookSink {
    pub fn from_val(v: &Value) -> Self {
        let raw_url = v.get("url").and_then(|x| x.as_str()).unwrap_or("");
        // Rewrite localhost -> 127.0.0.1 to avoid 2s Windows IPv6 fallback delay.
        let url = raw_url
            .replace("://localhost:", "://127.0.0.1:")
            .replace("://localhost/", "://127.0.0.1/");
        let headers = v
            .get("headers")
            .and_then(|h| h.as_object())
            .map(|m| {
                m.iter()
                    .map(|(k, v)| (k.clone(), v.as_str().unwrap_or("").to_string()))
                    .collect()
            })
            .unwrap_or_default();
        let enabled =
            v.get("enabled").and_then(|x| x.as_bool()).unwrap_or(false) && !url.is_empty();
        Self {
            label: v
                .get("label")
                .and_then(|x| x.as_str())
                .unwrap_or("webhook")
                .to_string(),
            enabled,
            min_severity: v
                .get("min_severity")
                .and_then(|x| x.as_str())
                .unwrap_or("Info")
                .to_string(),
            url,
            timeout_s: v.get("timeout_s").and_then(|x| x.as_f64()).unwrap_or(5.0),
            headers,
        }
    }
}

impl AlertSink for WebhookSink {
    fn kind(&self) -> &'static str {
        "webhook"
    }
    fn label(&self) -> &str {
        &self.label
    }
    fn enabled(&self) -> bool {
        self.enabled
    }
    fn min_severity(&self) -> &str {
        &self.min_severity
    }
    fn target(&self) -> String {
        self.url.clone()
    }
    fn send(&self, row: &Value) -> Result<String, String> {
        let agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs_f64(self.timeout_s.max(0.5))))
            .build()
            .new_agent();
        let mut req = agent
            .post(&self.url)
            .header("Content-Type", "application/json")
            .header(
                "X-IBVAP-Event-Id",
                row.get("event_id").and_then(|v| v.as_str()).unwrap_or(""),
            );
        for (k, v) in &self.headers {
            req = req.header(k, v);
        }
        let body = event_payload(row);
        match req.send_json(&body) {
            Ok(resp) => Ok(format!("HTTP {}", resp.status().as_u16())),
            Err(e) => Err(e.to_string()),
        }
    }
}

pub struct SyslogSink {
    pub label: String,
    pub enabled: bool,
    pub min_severity: String,
    pub host: String,
    pub port: u16,
    pub tcp: bool,
    pub timeout_s: f64,
}

impl SyslogSink {
    pub fn from_val(v: &Value) -> Self {
        let host = v
            .get("host")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        let enabled =
            v.get("enabled").and_then(|x| x.as_bool()).unwrap_or(false) && !host.is_empty();
        Self {
            label: v
                .get("label")
                .and_then(|x| x.as_str())
                .unwrap_or("syslog")
                .to_string(),
            enabled,
            min_severity: v
                .get("min_severity")
                .and_then(|x| x.as_str())
                .unwrap_or("Info")
                .to_string(),
            host,
            port: v.get("port").and_then(|x| x.as_u64()).unwrap_or(514) as u16,
            tcp: v
                .get("protocol")
                .and_then(|x| x.as_str())
                .unwrap_or("udp")
                .eq_ignore_ascii_case("tcp"),
            timeout_s: v.get("timeout_s").and_then(|x| x.as_f64()).unwrap_or(5.0),
        }
    }

    fn format_cef(row: &Value) -> String {
        let sev = row
            .get("severity")
            .and_then(|v| v.as_str())
            .unwrap_or("Info");
        let cat = row
            .get("category")
            .and_then(|v| v.as_str())
            .unwrap_or("event");
        let eid = row.get("event_id").and_then(|v| v.as_str()).unwrap_or("");
        let cam = row.get("cam_id").and_then(|v| v.as_i64()).unwrap_or(0);
        let score = row.get("score").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let evh = row.get("ev_hash").and_then(|v| v.as_str()).unwrap_or("");
        let pri = 13 * 8 + if sev == "Critical" { 2 } else { 4 };
        let ts = row.get("ts_utc").and_then(|v| v.as_str()).unwrap_or("-");
        let site = row
            .get("site_id")
            .and_then(|v| v.as_str())
            .unwrap_or("ibvap");
        format!("<{pri}>1 {ts} {site} ibvap - - - CEF:0|IBVAP|BorderVideoAnalytics|2|{cat}|{cat}|{}|externalId={eid} cs2={cam} cs3={evh} cn3={score}", cef_sev(sev))
    }
}

impl AlertSink for SyslogSink {
    fn kind(&self) -> &'static str {
        "syslog"
    }
    fn label(&self) -> &str {
        &self.label
    }
    fn enabled(&self) -> bool {
        self.enabled
    }
    fn min_severity(&self) -> &str {
        &self.min_severity
    }
    fn target(&self) -> String {
        format!(
            "{}://{}:{}",
            if self.tcp { "tcp" } else { "udp" },
            self.host,
            self.port
        )
    }
    fn send(&self, row: &Value) -> Result<String, String> {
        let msg = Self::format_cef(row);
        let addr = format!("{}:{}", self.host, self.port);
        let dur = Duration::from_secs_f64(self.timeout_s.max(0.5));
        if self.tcp {
            let mut s = TcpStream::connect(&addr).map_err(|e| e.to_string())?;
            let _ = s.set_write_timeout(Some(dur));
            let framed = format!("{} {msg}", msg.len());
            s.write_all(framed.as_bytes()).map_err(|e| e.to_string())?;
        } else {
            let sock = UdpSocket::bind("0.0.0.0:0").map_err(|e| e.to_string())?;
            let _ = sock.set_write_timeout(Some(dur));
            sock.send_to(msg.as_bytes(), &addr)
                .map_err(|e| e.to_string())?;
        }
        Ok("sent".into())
    }
}

pub struct MqttSink {
    pub label: String,
    pub enabled: bool,
    pub min_severity: String,
    pub host: String,
    pub port: u16,
    pub topic: String,
    pub qos: u8,
    pub timeout_s: f64,
}

impl MqttSink {
    pub fn from_val(v: &Value) -> Self {
        let host = v
            .get("host")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        let enabled =
            v.get("enabled").and_then(|x| x.as_bool()).unwrap_or(false) && !host.is_empty();
        Self {
            label: v
                .get("label")
                .and_then(|x| x.as_str())
                .unwrap_or("mqtt")
                .to_string(),
            enabled,
            min_severity: v
                .get("min_severity")
                .and_then(|x| x.as_str())
                .unwrap_or("High")
                .to_string(),
            host,
            port: v.get("port").and_then(|x| x.as_u64()).unwrap_or(1883) as u16,
            topic: v
                .get("topic")
                .and_then(|x| x.as_str())
                .unwrap_or("ibvap/events")
                .to_string(),
            qos: v.get("qos").and_then(|x| x.as_u64()).unwrap_or(1).min(1) as u8,
            timeout_s: v.get("timeout_s").and_then(|x| x.as_f64()).unwrap_or(5.0),
        }
    }

    fn encode_len(mut len: usize, out: &mut Vec<u8>) {
        loop {
            let mut b = (len % 128) as u8;
            len /= 128;
            if len > 0 {
                b |= 0x80;
            }
            out.push(b);
            if len == 0 {
                break;
            }
        }
    }
}

impl AlertSink for MqttSink {
    fn kind(&self) -> &'static str {
        "mqtt"
    }
    fn label(&self) -> &str {
        &self.label
    }
    fn enabled(&self) -> bool {
        self.enabled
    }
    fn min_severity(&self) -> &str {
        &self.min_severity
    }
    fn target(&self) -> String {
        format!("mqtt://{}:{}/{}", self.host, self.port, self.topic)
    }
    fn send(&self, row: &Value) -> Result<String, String> {
        let mut s = TcpStream::connect(format!("{}:{}", self.host, self.port))
            .map_err(|e| e.to_string())?;
        let dur = Duration::from_secs_f64(self.timeout_s.max(0.5));
        let _ = s.set_read_timeout(Some(dur));
        let _ = s.set_write_timeout(Some(dur));
        // MQTT 3.1.1 CONNECT packet
        let cid = b"ibvap-rs";
        let mut rem = Vec::new();
        rem.extend_from_slice(&[0, 4, b'M', b'Q', b'T', b'T', 4, 2, 0, 10]); // clean session, keepalive=10
        rem.extend_from_slice(&(cid.len() as u16).to_be_bytes());
        rem.extend_from_slice(cid);
        let mut pkt = vec![0x10];
        Self::encode_len(rem.len(), &mut pkt);
        pkt.extend_from_slice(&rem);
        s.write_all(&pkt).map_err(|e| e.to_string())?;
        let mut ack = [0u8; 4];
        s.read_exact(&mut ack).map_err(|e| e.to_string())?;
        if ack[0] != 0x20 || ack[3] != 0 {
            return Err("MQTT CONNACK rejected".into());
        }
        // PUBLISH
        let sev = row
            .get("severity")
            .and_then(|v| v.as_str())
            .unwrap_or("info")
            .to_lowercase();
        let topic = format!("{}/{}", self.topic, sev);
        let payload = event_payload(row).to_string();
        let mut pub_rem = Vec::new();
        pub_rem.extend_from_slice(&(topic.len() as u16).to_be_bytes());
        pub_rem.extend_from_slice(topic.as_bytes());
        if self.qos == 1 {
            pub_rem.extend_from_slice(&1u16.to_be_bytes());
        }
        pub_rem.extend_from_slice(payload.as_bytes());
        let mut pub_pkt = vec![0x30 | ((self.qos & 1) << 1)];
        Self::encode_len(pub_rem.len(), &mut pub_pkt);
        pub_pkt.extend_from_slice(&pub_rem);
        s.write_all(&pub_pkt).map_err(|e| e.to_string())?;
        if self.qos == 1 {
            let mut puback = [0u8; 4];
            let _ = s.read_exact(&mut puback);
        }
        let _ = s.write_all(&[0xE0, 0x00]); // DISCONNECT
        Ok("published".into())
    }
}

pub struct TelegramSink {
    pub label: String,
    pub enabled: bool,
    pub min_severity: String,
    pub bot_token: String,
    pub chat_id: String,
}

impl TelegramSink {
    pub fn from_val(v: &Value) -> Self {
        let bot_token = v
            .get("bot_token")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        let chat_id = v
            .get("chat_id")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        let enabled = v.get("enabled").and_then(|x| x.as_bool()).unwrap_or(false)
            && !bot_token.is_empty()
            && !chat_id.is_empty();
        Self {
            label: v
                .get("label")
                .and_then(|x| x.as_str())
                .unwrap_or("Telegram")
                .to_string(),
            enabled,
            min_severity: v
                .get("min_severity")
                .and_then(|x| x.as_str())
                .unwrap_or("Critical")
                .to_string(),
            bot_token,
            chat_id,
        }
    }
}

impl AlertSink for TelegramSink {
    fn kind(&self) -> &'static str {
        "telegram"
    }
    fn label(&self) -> &str {
        &self.label
    }
    fn enabled(&self) -> bool {
        self.enabled
    }
    fn min_severity(&self) -> &str {
        &self.min_severity
    }
    fn target(&self) -> String {
        format!("telegram:{}", self.chat_id)
    }
    fn send(&self, row: &Value) -> Result<String, String> {
        let sev = row
            .get("severity")
            .and_then(|v| v.as_str())
            .unwrap_or("Alert");
        let cat = row
            .get("category")
            .and_then(|v| v.as_str())
            .unwrap_or("event");
        let cam = row.get("cam_id").and_then(|v| v.as_i64()).unwrap_or(0);
        let score = row.get("score").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let msg = format!(
            "[IBVAP] {sev} · {cat} · CAM-{:02} (score {score:.0})",
            cam + 1
        );
        let url = format!("https://api.telegram.org/bot{}/sendMessage", self.bot_token);
        match ureq::post(&url).send_json(json!({"chat_id": self.chat_id, "text": msg})) {
            Ok(resp) => Ok(format!("HTTP {}", resp.status().as_u16())),
            Err(e) => Err(e.to_string()),
        }
    }
}

pub struct WindowsAudioSink {
    pub label: String,
    pub enabled: bool,
    pub min_severity: String,
}

impl WindowsAudioSink {
    pub fn from_val(v: &Value) -> Self {
        Self {
            label: v
                .get("label")
                .and_then(|x| x.as_str())
                .unwrap_or("Windows Alarm")
                .to_string(),
            enabled: v.get("enabled").and_then(|x| x.as_bool()).unwrap_or(false),
            min_severity: v
                .get("min_severity")
                .and_then(|x| x.as_str())
                .unwrap_or("Critical")
                .to_string(),
        }
    }
}

impl AlertSink for WindowsAudioSink {
    fn kind(&self) -> &'static str {
        "windows_audio"
    }
    fn label(&self) -> &str {
        &self.label
    }
    fn enabled(&self) -> bool {
        self.enabled
    }
    fn min_severity(&self) -> &str {
        &self.min_severity
    }
    fn target(&self) -> String {
        "local-audio".into()
    }
    fn send(&self, row: &Value) -> Result<String, String> {
        let _ = row;
        #[cfg(windows)]
        unsafe {
            #[link(name = "user32")]
            unsafe extern "system" {
                fn MessageBeep(u_type: u32) -> i32;
            }
            let _ = MessageBeep(0x0000_0010);
        }
        Ok("beep".into())
    }
}

pub fn build_sinks(cfg: Option<&Config>) -> Vec<Box<dyn AlertSink>> {
    let Some(c) = cfg else { return Vec::new() };
    let Some(seq) = c
        .get_path(&["alerts", "sinks"])
        .and_then(|v| v.as_sequence())
    else {
        return Vec::new();
    };
    let mut out: Vec<Box<dyn AlertSink>> = Vec::new();
    for item in seq {
        let Ok(v) = serde_json::to_value(item) else {
            continue;
        };
        let kind = v
            .get("type")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_lowercase();
        match kind.as_str() {
            "webhook" => out.push(Box::new(WebhookSink::from_val(&v))),
            "syslog" => out.push(Box::new(SyslogSink::from_val(&v))),
            "mqtt" => out.push(Box::new(MqttSink::from_val(&v))),
            "telegram" => out.push(Box::new(TelegramSink::from_val(&v))),
            "windows_audio" | "audio" => out.push(Box::new(WindowsAudioSink::from_val(&v))),
            _ => {}
        }
    }
    out
}

pub struct SinkRunnerState {
    pub sink: Box<dyn AlertSink>,
    pub cursor: Option<String>,
    pub failures: u32,
    pub retry_after: Option<Instant>,
    pub sent: u64,
    pub last_ok: Option<f64>,
    pub last_error: String,
}

impl SinkRunnerState {
    pub fn new(sink: Box<dyn AlertSink>) -> Self {
        Self {
            sink,
            cursor: None,
            failures: 0,
            retry_after: None,
            sent: 0,
            last_ok: None,
            last_error: String::new(),
        }
    }
}

pub fn drain_once(
    store: &crate::EventStore,
    sinks: &mut [SinkRunnerState],
    backoff_base_s: f64,
    backoff_max_s: f64,
    batch: i64,
) -> usize {
    let Ok(rows) = store.unsynced(batch) else {
        return 0;
    };
    if rows.is_empty() {
        return 0;
    }
    let now = Instant::now();
    let mut blocked: HashSet<usize> = HashSet::new();
    for row in &rows {
        let eid = row
            .get("event_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        for (idx, st) in sinks.iter_mut().enumerate() {
            if !st.sink.enabled() || blocked.contains(&idx) {
                continue;
            }
            if st.cursor.as_deref().is_some_and(|c| eid.as_str() <= c) {
                continue;
            }
            if !st.sink.wants(row) {
                st.cursor = Some(eid.clone());
                continue;
            }
            if st.retry_after.is_some_and(|t| now < t) {
                blocked.insert(idx);
                continue;
            }
            match st.sink.send(row) {
                Ok(_) => {
                    st.cursor = Some(eid.clone());
                    st.sent += 1;
                    st.failures = 0;
                    st.retry_after = None;
                    st.last_ok = Some(now_s());
                    st.last_error.clear();
                }
                Err(e) => {
                    st.failures += 1;
                    st.last_error = e;
                    let delay = (backoff_base_s * 2.0f64.powi((st.failures - 1).min(10) as i32))
                        .min(backoff_max_s);
                    st.retry_after = Some(now + Duration::from_secs_f64(delay));
                    blocked.insert(idx);
                }
            }
        }
    }
    let mut delivered = 0usize;
    for row in &rows {
        let eid = row.get("event_id").and_then(|v| v.as_str()).unwrap_or("");
        let all_done = sinks
            .iter()
            .filter(|s| s.sink.enabled())
            .all(|s| s.cursor.as_deref().is_some_and(|c| eid <= c));
        if !all_done {
            break;
        }
        if store.mark_synced(eid).is_ok() {
            delivered += 1;
        }
    }
    delivered
}
