//! Child process supervisors (`ibvap-server.exe`, `cloudflared` quick tunnel) & QR generator.
use qrcode::QrCode;
use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn find_server_exe() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let cand = dir.join("ibvap-server.exe");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    for p in [
        "target/msvc/release/ibvap-server.exe",
        "target/msvc/debug/ibvap-server.exe",
        "ibvap-server.exe",
    ] {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    None
}

fn find_cloudflared_exe() -> Option<PathBuf> {
    for p in [
        r"C:\Program Files (x86)\cloudflared\cloudflared.exe",
        r"C:\Program Files\cloudflared\cloudflared.exe",
    ] {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    Some(PathBuf::from("cloudflared"))
}

pub fn port_open(host_port: &str) -> bool {
    if let Ok(addr) = host_port.parse() {
        TcpStream::connect_timeout(&addr, Duration::from_millis(250)).is_ok()
    } else {
        false
    }
}

pub struct ServerManager {
    child: Option<Child>,
    pub logs: Arc<Mutex<VecDeque<String>>>,
    pub status: String,
    pub managed: bool,
}

impl Default for ServerManager {
    fn default() -> Self {
        Self {
            child: None,
            logs: Arc::new(Mutex::new(VecDeque::with_capacity(300))),
            status: "idle".into(),
            managed: false,
        }
    }
}

impl ServerManager {
    pub fn is_running(&mut self) -> bool {
        if let Some(c) = self.child.as_mut() {
            match c.try_wait() {
                Ok(None) => return true,
                Ok(Some(st)) => {
                    self.status = format!("exited: {st}");
                    self.child = None;
                }
                Err(_) => {
                    self.child = None;
                }
            }
        }
        false
    }

    pub fn start(&mut self, port: u16, https_port: u16, cfg_path: &str) {
        if self.is_running() {
            return;
        }
        if port_open(&format!("127.0.0.1:{port}")) {
            self.status = format!("attached to running server on :{port}");
            self.managed = false;
            return;
        }
        let Some(exe) = find_server_exe() else {
            self.status = "ibvap-server.exe not found next to client or target/msvc".into();
            return;
        };
        let mut cmd = Command::new(&exe);
        cmd.args(["--port", &port.to_string(), "--https-port", &https_port.to_string()]);
        if !cfg_path.trim().is_empty() && PathBuf::from(cfg_path).is_file() {
            cmd.args(["--config", cfg_path]);
        }
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        match cmd.spawn() {
            Ok(mut child) => {
                let logs_out = self.logs.clone();
                if let Some(stdout) = child.stdout.take() {
                    std::thread::spawn(move || {
                        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                            let mut q = logs_out.lock().unwrap();
                            if q.len() >= 300 {
                                q.pop_front();
                            }
                            q.push_back(line);
                        }
                    });
                }
                let logs_err = self.logs.clone();
                if let Some(stderr) = child.stderr.take() {
                    std::thread::spawn(move || {
                        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                            let mut q = logs_err.lock().unwrap();
                            if q.len() >= 300 {
                                q.pop_front();
                            }
                            q.push_back(format!("[err] {line}"));
                        }
                    });
                }
                self.child = Some(child);
                self.managed = true;
                self.status = format!("running ({})", exe.display());
            }
            Err(e) => {
                self.status = format!("spawn failed: {e}");
            }
        }
    }

    pub fn stop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        self.managed = false;
        self.status = "stopped".into();
    }
}

impl Drop for ServerManager {
    fn drop(&mut self) {
        if self.managed {
            self.stop();
        }
    }
}

pub struct TunnelManager {
    child: Option<Child>,
    pub public_url: Arc<Mutex<Option<String>>>,
    pub status: Arc<Mutex<String>>,
}

impl Default for TunnelManager {
    fn default() -> Self {
        Self {
            child: None,
            public_url: Arc::new(Mutex::new(None)),
            status: Arc::new(Mutex::new("stopped".into())),
        }
    }
}

impl TunnelManager {
    pub fn is_running(&mut self) -> bool {
        if let Some(c) = self.child.as_mut() {
            match c.try_wait() {
                Ok(None) => return true,
                _ => self.child = None,
            }
        }
        false
    }

    pub fn start(&mut self, local_url: &str) {
        if self.is_running() {
            return;
        }
        let Some(exe) = find_cloudflared_exe() else {
            *self.status.lock().unwrap() = "cloudflared not found".into();
            return;
        };
        *self.public_url.lock().unwrap() = None;
        *self.status.lock().unwrap() = "starting quick tunnel...".into();
        let mut cmd = Command::new(exe);
        cmd.args(["tunnel", "--no-autoupdate", "--url", local_url])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        match cmd.spawn() {
            Ok(mut child) => {
                if let Some(stderr) = child.stderr.take() {
                    let u = self.public_url.clone();
                    let st = self.status.clone();
                    std::thread::spawn(move || {
                        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                            if let Some(url) = extract_trycloudflare_url(&line) {
                                *u.lock().unwrap() = Some(url);
                                *st.lock().unwrap() = "connected".into();
                            }
                        }
                    });
                }
                if let Some(stdout) = child.stdout.take() {
                    let u = self.public_url.clone();
                    let st = self.status.clone();
                    std::thread::spawn(move || {
                        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                            if let Some(url) = extract_trycloudflare_url(&line) {
                                *u.lock().unwrap() = Some(url);
                                *st.lock().unwrap() = "connected".into();
                            }
                        }
                    });
                }
                self.child = Some(child);
            }
            Err(e) => {
                *self.status.lock().unwrap() = format!("cloudflared failed: {e}");
            }
        }
    }

    pub fn stop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        *self.public_url.lock().unwrap() = None;
        *self.status.lock().unwrap() = "stopped".into();
    }
}

impl Drop for TunnelManager {
    fn drop(&mut self) {
        self.stop();
    }
}

pub fn extract_trycloudflare_url(line: &str) -> Option<String> {
    let idx = line.find("https://")?;
    let tail = &line[idx..];
    let end = tail
        .find(|c: char| c.is_whitespace() || c == '|' || c == '"' || c == '\'')
        .unwrap_or(tail.len());
    let cand = &tail[..end];
    if cand.contains(".trycloudflare.com") {
        Some(cand.to_string())
    } else {
        None
    }
}

/// Build an `N x N` dark-module boolean matrix for rendering a crisp QR code in `egui`.
pub fn qr_matrix(data: &str) -> Option<Vec<Vec<bool>>> {
    let code = QrCode::new(data.as_bytes()).ok()?;
    let w = code.width();
    let colors = code.to_colors();
    let mut rows = Vec::with_capacity(w);
    for r in 0..w {
        let mut row = Vec::with_capacity(w);
        for c in 0..w {
            row.push(colors[r * w + c] == qrcode::Color::Dark);
        }
        rows.push(row);
    }
    Some(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tunnel_url_and_qr_generation() {
        let line = "2026-12-17T10:00:00Z INF |  https://demo-ibvap-test.trycloudflare.com  |";
        assert_eq!(
            extract_trycloudflare_url(line).as_deref(),
            Some("https://demo-ibvap-test.trycloudflare.com")
        );
        let q = qr_matrix("https://192.168.1.10:8443/cam/0").unwrap();
        assert!(!q.is_empty());
        assert_eq!(q.len(), q[0].len());
    }
}
