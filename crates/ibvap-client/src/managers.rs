//! Child process supervisors (`ibvap-server.exe`, `cloudflared` tunnel) & QR generator.
use qrcode::QrCode;
use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Maximum number of log lines retained per manager.
const LOG_CAP: usize = 300;

fn push_log(logs: &Arc<Mutex<VecDeque<String>>>, line: String) {
    let mut q = logs.lock().unwrap();
    if q.len() >= LOG_CAP {
        q.pop_front();
    }
    q.push_back(line);
}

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

/// Locate `cloudflared`: the usual Windows install locations first, then a
/// `PATH` lookup for `cloudflared` / `cloudflared.exe`.
pub fn detect_cloudflared_path() -> Option<PathBuf> {
    for p in [
        r"C:\Program Files (x86)\cloudflared\cloudflared.exe",
        r"C:\Program Files\cloudflared\cloudflared.exe",
    ] {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            for name in ["cloudflared.exe", "cloudflared"] {
                let cand = dir.join(name);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    None
}

pub fn port_open(host_port: &str) -> bool {
    if let Ok(addr) = host_port.parse() {
        TcpStream::connect_timeout(&addr, Duration::from_millis(250)).is_ok()
    } else {
        false
    }
}

// ---------------------------------------------------------------------------
// Tunnel configuration
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TunnelKind {
    Quick,
    Named,
}

/// Which local surface the tunnel exposes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ExposeTarget {
    /// Phone camera page only, via the HTTPS listener.
    PhoneOnly,
    /// The full console, via the plain HTTP listener.
    FullConsole,
}

#[derive(Clone, Debug)]
pub struct TunnelConfig {
    pub kind: TunnelKind,
    /// Public hostname for a named tunnel, e.g. `console.example.com`
    /// (hostname only: no scheme, port, or path). Ignored for quick tunnels.
    pub hostname: String,
    /// Connector token for a named tunnel. Ignored for quick tunnels.
    /// Never written to the tunnel log.
    pub token: String,
    pub target: ExposeTarget,
    /// Explicit path to `cloudflared`; empty means auto-detect
    /// ([`detect_cloudflared_path`]).
    pub cloudflared_path: String,
}

impl Default for TunnelConfig {
    fn default() -> Self {
        Self {
            kind: TunnelKind::Quick,
            hostname: String::new(),
            token: String::new(),
            target: ExposeTarget::PhoneOnly,
            cloudflared_path: String::new(),
        }
    }
}

impl TunnelConfig {
    /// Local origin the tunnel forwards to, per [`ExposeTarget`].
    ///
    /// For a named tunnel this is not passed to `cloudflared` (the ingress
    /// rule lives in the Cloudflare dashboard / tunnel config); it is the
    /// origin that rule should point at.
    pub fn local_url(&self) -> String {
        match self.target {
            ExposeTarget::PhoneOnly => "https://127.0.0.1:8443".into(),
            ExposeTarget::FullConsole => "http://127.0.0.1:8090".into(),
        }
    }

    /// `cloudflared` arguments for this configuration.
    pub fn args(&self) -> Vec<String> {
        match self.kind {
            TunnelKind::Quick => vec![
                "tunnel".into(),
                "--no-autoupdate".into(),
                "--url".into(),
                self.local_url(),
            ],
            TunnelKind::Named => vec![
                "tunnel".into(),
                "--no-autoupdate".into(),
                "run".into(),
                "--token".into(),
                self.token.trim().to_string(),
            ],
        }
    }

    /// Public URL once the tunnel is up, when it is known up front
    /// (named tunnels). Quick tunnels learn theirs from `cloudflared` output.
    pub fn known_public_url(&self) -> Option<String> {
        match self.kind {
            TunnelKind::Named => Some(format!("https://{}", self.hostname.trim())),
            TunnelKind::Quick => None,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let path = self.cloudflared_path.trim();
        if !path.is_empty()
            && (path.contains('/') || path.contains('\\'))
            && !PathBuf::from(path).is_file()
        {
            return Err(format!("cloudflared not found at {path}"));
        }
        if self.kind == TunnelKind::Named {
            validate_hostname(self.hostname.trim())?;
            let token = self.token.trim();
            if token.is_empty() {
                return Err("tunnel token is required for a named tunnel".into());
            }
            if token.chars().any(char::is_whitespace) {
                return Err("tunnel token must not contain whitespace".into());
            }
        }
        Ok(())
    }
}

fn validate_hostname(hostname: &str) -> Result<(), String> {
    if hostname.is_empty() {
        return Err("hostname is required for a named tunnel".into());
    }
    if hostname.contains("://")
        || hostname.contains('/')
        || hostname.contains(':')
        || hostname.chars().any(char::is_whitespace)
    {
        return Err(format!(
            "enter the hostname only, without scheme, port, or path (got {hostname:?})"
        ));
    }
    if hostname.len() > 253 || !hostname.contains('.') {
        return Err(format!(
            "hostname must be a full domain, e.g. console.example.com (got {hostname:?})"
        ));
    }
    for label in hostname.split('.') {
        if label.is_empty()
            || label.len() > 63
            || label.starts_with('-')
            || label.ends_with('-')
            || !label.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
        {
            return Err(format!("invalid hostname {hostname:?}"));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Server manager
// ---------------------------------------------------------------------------

pub struct ServerManager {
    child: Option<Child>,
    /// When the currently managed child was spawned (for the `UP` readout).
    started_at: Option<Instant>,
    pub logs: Arc<Mutex<VecDeque<String>>>,
    pub status: String,
    pub managed: bool,
}

impl Default for ServerManager {
    fn default() -> Self {
        Self {
            child: None,
            started_at: None,
            logs: Arc::new(Mutex::new(VecDeque::with_capacity(LOG_CAP))),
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
                    self.started_at = None;
                }
                Err(_) => {
                    self.child = None;
                    self.started_at = None;
                }
            }
        }
        false
    }

    /// OS process id of the child server this client spawned (for the
    /// header's `Backend (PID n)` pill and the footer's `BACKEND` item).
    pub fn pid(&mut self) -> Option<u32> {
        if !self.is_running() {
            return None;
        }
        self.child.as_ref().map(|c| c.id())
    }

    /// Whole seconds since the managed child was spawned, if it is alive.
    pub fn uptime_secs(&mut self) -> Option<u64> {
        if !self.is_running() {
            return None;
        }
        self.started_at.map(|t| t.elapsed().as_secs())
    }

    pub fn start(&mut self, port: u16, https_port: u16, cfg_path: &str) {
        self.start_with_paths(port, https_port, cfg_path, "", "");
    }

    /// Like [`ServerManager::start`], additionally passing `--models-dir` /
    /// `--data-dir` to the server when non-empty (assumed backend CLI flags;
    /// the directories are passed through as given, existence is the
    /// server's concern).
    pub fn start_with_paths(
        &mut self,
        port: u16,
        https_port: u16,
        cfg_path: &str,
        models_dir: &str,
        data_dir: &str,
    ) {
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
        cmd.args([
            "--port",
            &port.to_string(),
            "--https-port",
            &https_port.to_string(),
        ]);
        if !cfg_path.trim().is_empty() && PathBuf::from(cfg_path).is_file() {
            cmd.args(["--config", cfg_path]);
        }
        if !models_dir.trim().is_empty() {
            cmd.args(["--models-dir", models_dir.trim()]);
        }
        if !data_dir.trim().is_empty() {
            cmd.args(["--data-dir", data_dir.trim()]);
        }
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        match cmd.spawn() {
            Ok(mut child) => {
                if let Some(stdout) = child.stdout.take() {
                    let logs = self.logs.clone();
                    std::thread::spawn(move || {
                        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                            push_log(&logs, line);
                        }
                    });
                }
                if let Some(stderr) = child.stderr.take() {
                    let logs = self.logs.clone();
                    std::thread::spawn(move || {
                        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                            push_log(&logs, format!("[err] {line}"));
                        }
                    });
                }
                self.child = Some(child);
                self.started_at = Some(Instant::now());
                self.managed = true;
                self.status = format!("running ({})", exe.display());
            }
            Err(e) => {
                self.status = format!("spawn failed: {e}");
            }
        }
    }

    /// Stop (if we manage the child) and start again with the same
    /// arguments as [`ServerManager::start`]. If attached to an external
    /// server this simply re-attaches.
    #[allow(dead_code)] // header/settings use restart_with_paths
    pub fn restart(&mut self, port: u16, https_port: u16, cfg_path: &str) {
        self.restart_with_paths(port, https_port, cfg_path, "", "");
    }

    /// [`ServerManager::restart`] preserving models/data directories.
    pub fn restart_with_paths(
        &mut self,
        port: u16,
        https_port: u16,
        cfg_path: &str,
        models_dir: &str,
        data_dir: &str,
    ) {
        self.stop();
        self.start_with_paths(port, https_port, cfg_path, models_dir, data_dir);
    }

    pub fn stop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        self.started_at = None;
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

// ---------------------------------------------------------------------------
// Tunnel manager
// ---------------------------------------------------------------------------

/// Supervises a `cloudflared` child process.
///
/// `state` (mirrored into the legacy `status` field) is one of
/// `"stopped"`, `"starting"`, `"verifying"`, `"running"`,
/// `"running (unverified)"`, or `"error: ..."`.
pub struct TunnelManager {
    child: Option<Child>,
    pub public_url: Arc<Mutex<Option<String>>>,
    /// Legacy alias of `state`, kept in sync for existing panels.
    pub status: Arc<Mutex<String>>,
    pub state: Arc<Mutex<String>>,
    /// Last [`LOG_CAP`] lines of `cloudflared` stdout/stderr
    /// (stderr lines are prefixed with `[err] `). Kept across `stop()`.
    pub logs: Arc<Mutex<VecDeque<String>>>,
    /// Bumped on every start/stop so reader/verify threads from a previous
    /// incarnation cannot mutate current state.
    generation: Arc<AtomicU64>,
}

impl Default for TunnelManager {
    fn default() -> Self {
        Self {
            child: None,
            public_url: Arc::new(Mutex::new(None)),
            status: Arc::new(Mutex::new("stopped".into())),
            state: Arc::new(Mutex::new("stopped".into())),
            logs: Arc::new(Mutex::new(VecDeque::with_capacity(LOG_CAP))),
            generation: Arc::new(AtomicU64::new(0)),
        }
    }
}

/// Set `state` and its legacy `status` mirror (sequentially, never nested).
fn set_tunnel_state(status: &Arc<Mutex<String>>, state: &Arc<Mutex<String>>, value: &str) {
    *state.lock().unwrap() = value.to_string();
    *status.lock().unwrap() = value.to_string();
}

fn host_from_https_url(url: &str) -> Option<String> {
    let rest = url.strip_prefix("https://")?;
    let host = rest.split(['/', ':']).next()?;
    if host.is_empty() {
        None
    } else {
        Some(host.to_string())
    }
}

/// One reachability probe: DNS-resolve `host` and TCP-connect to port 443.
fn probe_https(host: &str) -> bool {
    let Ok(addrs) = (host, 443u16).to_socket_addrs() else {
        return false;
    };
    addrs
        .into_iter()
        .any(|addr| TcpStream::connect_timeout(&addr, Duration::from_millis(2500)).is_ok())
}

/// After the public URL is known, verify the edge answers on :443
/// (retrying while DNS / tunnel registration settles), then move
/// `"verifying"` to `"running"` or `"running (unverified)"`.
/// Aborts silently if the tunnel was stopped/restarted meanwhile.
fn spawn_verify(
    url: String,
    status: Arc<Mutex<String>>,
    state: Arc<Mutex<String>>,
    logs: Arc<Mutex<VecDeque<String>>>,
    generation: Arc<AtomicU64>,
    gen: u64,
) {
    std::thread::spawn(move || {
        let Some(host) = host_from_https_url(&url) else {
            return;
        };
        let mut reachable = false;
        for attempt in 0..8 {
            if generation.load(Ordering::SeqCst) != gen {
                return;
            }
            if probe_https(&host) {
                reachable = true;
                break;
            }
            if attempt + 1 < 8 {
                std::thread::sleep(Duration::from_secs(1));
            }
        }
        if generation.load(Ordering::SeqCst) != gen {
            return;
        }
        // Only advance out of "verifying": an exit/stop meanwhile wins.
        if state.lock().unwrap().as_str() != "verifying" {
            return;
        }
        if reachable {
            push_log(&logs, format!("[tunnel] verified reachable: {url}"));
            set_tunnel_state(&status, &state, "running");
        } else {
            push_log(
                &logs,
                format!("[tunnel] could not verify reachability of {url} (DNS/edge may still be settling)"),
            );
            set_tunnel_state(&status, &state, "running (unverified)");
        }
    });
}

impl TunnelManager {
    pub fn is_running(&mut self) -> bool {
        if let Some(c) = self.child.as_mut() {
            match c.try_wait() {
                Ok(None) => return true,
                Ok(Some(st)) => {
                    self.child = None;
                    if self.state.lock().unwrap().as_str() != "stopped" {
                        *self.public_url.lock().unwrap() = None;
                        self.set_state(&format!("error: cloudflared exited ({st})"));
                        push_log(&self.logs, format!("[tunnel] cloudflared exited ({st})"));
                    }
                }
                Err(_) => {
                    self.child = None;
                }
            }
        }
        false
    }

    fn set_state(&self, value: &str) {
        set_tunnel_state(&self.status, &self.state, value);
    }

    /// Compatibility wrapper: quick tunnel to an arbitrary local URL,
    /// auto-detecting `cloudflared`.
    #[allow(dead_code)] // compat wrapper around start_with
    pub fn start(&mut self, local_url: &str) {
        let args = vec![
            "tunnel".to_string(),
            "--no-autoupdate".to_string(),
            "--url".to_string(),
            local_url.to_string(),
        ];
        self.start_inner(
            None,
            args,
            None,
            true,
            format!("quick tunnel -> {local_url}"),
        );
    }

    /// Start a tunnel from a full [`TunnelConfig`] (quick or named).
    pub fn start_with(&mut self, cfg: &TunnelConfig) {
        if self.is_running() {
            return;
        }
        if let Err(e) = cfg.validate() {
            push_log(&self.logs, format!("[tunnel] invalid config: {e}"));
            self.set_state(&format!("error: {e}"));
            return;
        }
        let exe = if cfg.cloudflared_path.trim().is_empty() {
            None // auto-detect inside start_inner
        } else {
            Some(PathBuf::from(cfg.cloudflared_path.trim()))
        };
        // Log a description that never includes the token.
        let desc = match cfg.kind {
            TunnelKind::Quick => format!("quick tunnel -> {}", cfg.local_url()),
            TunnelKind::Named => format!(
                "named tunnel -> https://{} (ingress should point at {})",
                cfg.hostname.trim(),
                cfg.local_url()
            ),
        };
        self.start_inner(
            exe,
            cfg.args(),
            cfg.known_public_url(),
            cfg.kind == TunnelKind::Quick,
            desc,
        );
    }

    fn start_inner(
        &mut self,
        exe: Option<PathBuf>,
        args: Vec<String>,
        known_url: Option<String>,
        extract_quick_url: bool,
        desc: String,
    ) {
        if self.is_running() {
            return;
        }
        let Some(exe) = exe.or_else(detect_cloudflared_path) else {
            push_log(
                &self.logs,
                "[tunnel] cloudflared not found (install it or set its path)".into(),
            );
            self.set_state("error: cloudflared not found (install it or set its path)");
            return;
        };
        let gen = self.generation.fetch_add(1, Ordering::SeqCst) + 1;
        *self.public_url.lock().unwrap() = None;
        self.set_state("starting");
        push_log(&self.logs, format!("[tunnel] starting {desc}"));
        let mut cmd = Command::new(&exe);
        cmd.args(&args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        match cmd.spawn() {
            Ok(mut child) => {
                let verify_started = Arc::new(AtomicBool::new(false));
                for (stream, is_err) in [
                    (
                        child
                            .stdout
                            .take()
                            .map(|s| Box::new(s) as Box<dyn std::io::Read + Send>),
                        false,
                    ),
                    (
                        child
                            .stderr
                            .take()
                            .map(|s| Box::new(s) as Box<dyn std::io::Read + Send>),
                        true,
                    ),
                ] {
                    let Some(stream) = stream else { continue };
                    let public_url = self.public_url.clone();
                    let status = self.status.clone();
                    let state = self.state.clone();
                    let logs = self.logs.clone();
                    let generation = self.generation.clone();
                    let verify_started = verify_started.clone();
                    std::thread::spawn(move || {
                        for line in BufReader::new(stream).lines().map_while(Result::ok) {
                            if is_err {
                                push_log(&logs, format!("[err] {line}"));
                            } else {
                                push_log(&logs, line.clone());
                            }
                            if !extract_quick_url || generation.load(Ordering::SeqCst) != gen {
                                continue;
                            }
                            let Some(url) = extract_trycloudflare_url(&line) else {
                                continue;
                            };
                            // First URL wins; spawn exactly one verifier.
                            if verify_started.swap(true, Ordering::SeqCst) {
                                continue;
                            }
                            *public_url.lock().unwrap() = Some(url.clone());
                            set_tunnel_state(&status, &state, "verifying");
                            spawn_verify(
                                url,
                                status.clone(),
                                state.clone(),
                                logs.clone(),
                                generation.clone(),
                                gen,
                            );
                        }
                    });
                }
                self.child = Some(child);
                if let Some(url) = known_url {
                    *self.public_url.lock().unwrap() = Some(url.clone());
                    self.set_state("verifying");
                    spawn_verify(
                        url,
                        self.status.clone(),
                        self.state.clone(),
                        self.logs.clone(),
                        self.generation.clone(),
                        gen,
                    );
                }
            }
            Err(e) => {
                push_log(&self.logs, format!("[tunnel] spawn failed: {e}"));
                self.set_state(&format!("error: cloudflared failed: {e}"));
            }
        }
    }

    /// Kill `cloudflared`, clear the public URL, and set state `"stopped"`.
    /// Logs are kept for inspection.
    pub fn stop(&mut self) {
        self.generation.fetch_add(1, Ordering::SeqCst);
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        *self.public_url.lock().unwrap() = None;
        self.set_state("stopped");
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
        assert_eq!(extract_trycloudflare_url("no url here"), None);
        let q = qr_matrix("https://192.168.1.10:8443/cam/0").unwrap();
        assert!(!q.is_empty());
        assert_eq!(q.len(), q[0].len());
    }

    #[test]
    fn tunnel_config_defaults_and_local_url() {
        let cfg = TunnelConfig::default();
        assert_eq!(cfg.kind, TunnelKind::Quick);
        assert_eq!(cfg.target, ExposeTarget::PhoneOnly);
        assert!(cfg.hostname.is_empty() && cfg.token.is_empty() && cfg.cloudflared_path.is_empty());
        assert_eq!(cfg.local_url(), "https://127.0.0.1:8443");
        assert_eq!(cfg.known_public_url(), None);
        assert!(cfg.validate().is_ok());

        let full = TunnelConfig {
            target: ExposeTarget::FullConsole,
            ..TunnelConfig::default()
        };
        assert_eq!(full.local_url(), "http://127.0.0.1:8090");
    }

    #[test]
    fn tunnel_config_args_quick_and_named() {
        assert_eq!(
            TunnelConfig::default().args(),
            [
                "tunnel",
                "--no-autoupdate",
                "--url",
                "https://127.0.0.1:8443"
            ]
        );
        let full = TunnelConfig {
            target: ExposeTarget::FullConsole,
            ..TunnelConfig::default()
        };
        assert_eq!(full.args().last().unwrap(), "http://127.0.0.1:8090");

        let named = TunnelConfig {
            kind: TunnelKind::Named,
            hostname: "console.example.com".into(),
            token: "  secret-token  ".into(),
            ..TunnelConfig::default()
        };
        assert_eq!(
            named.args(),
            [
                "tunnel",
                "--no-autoupdate",
                "run",
                "--token",
                "secret-token"
            ]
        );
        assert_eq!(
            named.known_public_url().as_deref(),
            Some("https://console.example.com")
        );
    }

    #[test]
    fn tunnel_config_validate_errors() {
        let named = |hostname: &str, token: &str| TunnelConfig {
            kind: TunnelKind::Named,
            hostname: hostname.into(),
            token: token.into(),
            ..TunnelConfig::default()
        };
        assert!(named("console.example.com", "tok").validate().is_ok());
        assert!(named("", "tok").validate().is_err());
        assert!(named("console.example.com", "").validate().is_err());
        assert!(named("console.example.com", "  ").validate().is_err());
        assert!(named("https://console.example.com", "tok")
            .validate()
            .is_err());
        assert!(named("console.example.com:443", "tok").validate().is_err());
        assert!(named("console.example.com/path", "tok").validate().is_err());
        assert!(named("localhost", "tok").validate().is_err());
        assert!(named("-bad.example.com", "tok").validate().is_err());
        assert!(named("console.example.com", "has space")
            .validate()
            .is_err());

        // Quick tunnels ignore hostname/token left over in the form.
        let quick = TunnelConfig {
            hostname: "not a host".into(),
            ..TunnelConfig::default()
        };
        assert!(quick.validate().is_ok());

        // A path-like cloudflared_path must exist; a bare name is left to PATH.
        let bad_path = TunnelConfig {
            cloudflared_path: r"C:\nope\cloudflared.exe".into(),
            ..TunnelConfig::default()
        };
        assert!(bad_path.validate().is_err());
        let bare = TunnelConfig {
            cloudflared_path: "cloudflared".into(),
            ..TunnelConfig::default()
        };
        assert!(bare.validate().is_ok());
    }

    #[test]
    fn detect_cloudflared_path_result_exists_if_found() {
        if let Some(p) = detect_cloudflared_path() {
            assert!(p.is_file(), "detected path should exist: {}", p.display());
        }
    }

    #[test]
    fn tunnel_manager_stop_keeps_logs_and_clears_url() {
        let mut tm = TunnelManager::default();
        assert_eq!(tm.state.lock().unwrap().as_str(), "stopped");
        assert_eq!(tm.status.lock().unwrap().as_str(), "stopped");
        push_log(&tm.logs, "hello".into());
        *tm.public_url.lock().unwrap() = Some("https://x.trycloudflare.com".into());
        tm.stop();
        assert_eq!(tm.state.lock().unwrap().as_str(), "stopped");
        assert!(tm.public_url.lock().unwrap().is_none());
        assert_eq!(tm.logs.lock().unwrap().len(), 1);
    }

    #[test]
    fn log_cap_is_enforced() {
        let logs = Arc::new(Mutex::new(VecDeque::new()));
        for i in 0..(LOG_CAP + 5) {
            push_log(&logs, i.to_string());
        }
        let q = logs.lock().unwrap();
        assert_eq!(q.len(), LOG_CAP);
        assert_eq!(q.front().unwrap(), "5");
    }
}
