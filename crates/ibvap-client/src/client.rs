//! Blocking HTTP REST API client for IBVAP-rs (`ureq v3` + `X-IBVAP-Token`).
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClientSettings {
    pub server_url: String,
    pub api_token: String,
    pub poll_secs: f32,
    pub auto_start_server: bool,
    pub sound_alarm: bool,
    pub show_trails: bool,
    pub show_skeletons: bool,
    pub show_fences: bool,
}

impl Default for ClientSettings {
    fn default() -> Self {
        Self {
            server_url: "http://127.0.0.1:8090".into(),
            api_token: load_default_token(),
            poll_secs: 1.0,
            auto_start_server: false,
            sound_alarm: true,
            show_trails: true,
            show_skeletons: true,
            show_fences: true,
        }
    }
}

impl ClientSettings {
    pub fn load_or_default() -> Self {
        let p = PathBuf::from("data/client_settings.json");
        if let Ok(text) = std::fs::read_to_string(&p) {
            if let Ok(mut parsed) = serde_json::from_str::<Self>(&text) {
                if parsed.api_token.is_empty() {
                    parsed.api_token = load_default_token();
                }
                return parsed;
            }
        }
        Self::default()
    }

    pub fn save(&self) -> Result<(), String> {
        let p = PathBuf::from("data/client_settings.json");
        if let Some(dir) = p.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let txt = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(p, txt).map_err(|e| e.to_string())
    }
}

pub fn load_default_token() -> String {
    if let Ok(t) = std::env::var("IBVAP_TOKEN") {
        let t = t.trim().to_string();
        if !t.is_empty() {
            return t;
        }
    }
    for candidate in [
        "data/api_token",
        "../data/api_token",
        "../../data/api_token",
    ] {
        if let Ok(t) = std::fs::read_to_string(candidate) {
            let t = t.trim().to_string();
            if !t.is_empty() {
                return t;
            }
        }
    }
    String::new()
}

#[derive(Clone)]
pub struct ApiClient {
    pub base: String,
    pub token: String,
    agent: ureq::Agent,
}

impl ApiClient {
    pub fn new(base: impl Into<String>, token: impl Into<String>) -> Self {
        let base_s = base.into().trim_end_matches('/').to_string();
        let is_local =
            base_s.starts_with("http://127.0.0.1") || base_s.starts_with("http://localhost");
        let mut builder = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(6)))
            .http_status_as_error(false);
        if is_local {
            builder = builder.proxy(None);
        }
        Self {
            base: base_s,
            token: token.into(),
            agent: ureq::Agent::new_with_config(builder.build()),
        }
    }

    fn url(&self, path: &str) -> String {
        if path.starts_with('/') {
            format!("{}{}", self.base, path)
        } else {
            format!("{}/{}", self.base, path)
        }
    }

    pub fn ws_live_url(&self, cam_id: Option<i64>) -> String {
        let ws_base = if let Some(rest) = self.base.strip_prefix("https://") {
            format!("wss://{rest}")
        } else if let Some(rest) = self.base.strip_prefix("http://") {
            format!("ws://{rest}")
        } else {
            format!("ws://{}", self.base)
        };
        match cam_id {
            Some(c) => format!("{ws_base}/ws/live?cam_id={c}"),
            None => format!("{ws_base}/ws/live"),
        }
    }

    pub fn get_json(&self, path: &str) -> Result<Value, String> {
        let mut resp = self
            .agent
            .get(&self.url(path))
            .call()
            .map_err(|e| format!("GET {path}: {e}"))?;
        let status = resp.status().as_u16();
        let txt = resp
            .body_mut()
            .read_to_string()
            .map_err(|e| format!("read {path}: {e}"))?;
        let v: Value =
            serde_json::from_str(&txt).unwrap_or_else(|_| json!({ "raw": txt, "status": status }));
        if status >= 400 {
            let msg = v
                .get("error")
                .and_then(|x| x.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| format!("HTTP {status}"));
            return Err(msg);
        }
        Ok(v)
    }

    /// `get_json` plus wall-clock round-trip latency in milliseconds
    /// (request start to body fully read/parsed). Used for the header
    /// LIVE-badge latency readout around the `/status` poll.
    pub fn get_json_timed(&self, path: &str) -> Result<(Value, u64), String> {
        let started = Instant::now();
        let value = self.get_json(path)?;
        Ok((value, started.elapsed().as_millis() as u64))
    }

    pub fn post_json(&self, path: &str, body: &Value) -> Result<Value, String> {
        let mut req = self.agent.post(&self.url(path));
        if !self.token.is_empty() {
            req = req.header("X-IBVAP-Token", &self.token);
        }
        let mut resp = req
            .send_json(body)
            .map_err(|e| format!("POST {path}: {e}"))?;
        let status = resp.status().as_u16();
        let txt = resp
            .body_mut()
            .read_to_string()
            .map_err(|e| format!("read {path}: {e}"))?;
        let v: Value =
            serde_json::from_str(&txt).unwrap_or_else(|_| json!({ "raw": txt, "status": status }));
        if status >= 400 {
            let msg = v
                .get("error")
                .or_else(|| {
                    v.get("errors")
                        .and_then(|a| a.as_array())
                        .and_then(|a| a.first())
                })
                .and_then(|x| x.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| format!("HTTP {status}"));
            return Err(msg);
        }
        Ok(v)
    }

    pub fn delete_json(&self, path: &str) -> Result<Value, String> {
        let mut req = self.agent.delete(&self.url(path));
        if !self.token.is_empty() {
            req = req.header("X-IBVAP-Token", &self.token);
        }
        let mut resp = req.call().map_err(|e| format!("DELETE {path}: {e}"))?;
        let status = resp.status().as_u16();
        let txt = resp
            .body_mut()
            .read_to_string()
            .map_err(|e| format!("read {path}: {e}"))?;
        let v: Value =
            serde_json::from_str(&txt).unwrap_or_else(|_| json!({ "raw": txt, "status": status }));
        if status >= 400 {
            let msg = v
                .get("error")
                .and_then(|x| x.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| format!("HTTP {status}"));
            return Err(msg);
        }
        Ok(v)
    }

    pub fn get_bytes(&self, path: &str) -> Result<Vec<u8>, String> {
        let mut req = self.agent.get(&self.url(path));
        if !self.token.is_empty() {
            req = req.header("X-IBVAP-Token", &self.token);
        }
        let mut resp = req.call().map_err(|e| format!("GET {path}: {e}"))?;
        if resp.status().as_u16() >= 400 {
            return Err(format!("HTTP {}", resp.status().as_u16()));
        }
        resp.body_mut()
            .read_to_vec()
            .map_err(|e| format!("bytes {path}: {e}"))
    }

    /// True when both endpoint and token differ from the live connection.
    pub fn differs_from(&self, base: &str, token: &str) -> bool {
        self.base.trim_end_matches('/') != base.trim().trim_end_matches('/') || self.token != token
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn differing_settings_trigger_reconnect() {
        let api = ApiClient::new("http://127.0.0.1:8090/", "a");
        assert!(api.differs_from("http://127.0.0.1:8090", "b"));
        assert!(api.differs_from("http://127.0.0.1:8091", "a"));
        assert!(!api.differs_from("http://127.0.0.1:8090", "a"));
        assert_eq!(api.ws_live_url(None), "ws://127.0.0.1:8090/ws/live");
    }

    #[test]
    fn recreated_client_works_against_local_stub() {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            for _ in 0..3 {
                let Ok((mut sock, _)) = listener.accept() else {
                    break;
                };
                let mut buf = [0u8; 1024];
                let _ = sock.read(&mut buf);
                let body = r#"{"ok":true}"#;
                let _ = write!(
                    sock,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
            }
        });
        let old = ApiClient::new(format!("http://{addr}"), "token-old");
        assert_eq!(old.get_json("/status").unwrap()["ok"], true);
        let new_base = format!("http://{addr}");
        assert!(old.differs_from(&new_base, "token-new"));
        let recreated = ApiClient::new(&new_base, "token-new");
        assert_eq!(recreated.get_json("/status").unwrap()["ok"], true);
        let (timed, latency_ms) = recreated.get_json_timed("/status").unwrap();
        assert_eq!(timed["ok"], true);
        // Local stub: latency is measured, just sanity-bound it.
        assert!(latency_ms < 5_000);
        server.join().unwrap();
    }
}
