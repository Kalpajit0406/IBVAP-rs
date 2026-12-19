//! `ibvap-overlay` — click-through screen overlay (`screen_watch.py` parity).
//!
//! Captures a monitor or screen region, runs the same IBVAP analysis stack as
//! the server (`FullPipeline`: YOLO26n detector + tracker + pose skeletons +
//! firearm detector + ANPR + faces), and paints the results back over that
//! region in a borderless, always-on-top, **click-through** colour-key layered
//! window (the Win32 equivalent of Tk's `-transparentcolor`).
//!
//! ```text
//! ibvap-overlay                          # whole primary monitor
//! ibvap-overlay --monitor 2 --fps 12
//! ibvap-overlay --region 200,120,1280,720 --models-dir models
//! ibvap-overlay --once out.jpg           # headless single pass (no window)
//! ```
//!
//! Esc on the overlay (or Ctrl+C in the terminal) stops it. Detection runs on a
//! width-limited copy (<=1280 px) and boxes are scaled back to the region, the
//! same trick `screen_watch.py` uses. Self-contained: it never touches the
//! server; its pipeline data lives under `--data-dir` (default: temp dir).
mod scene;

use ibvap_core::Config;
use ibvap_inference::{is_thermal_name, Detector, Provider};
use ibvap_logic::{EventStore, EvidenceChain, WatchlistStore};
use ibvap_pipeline::engine::{FrameOutput, FullPipeline, SecondaryModels};
use ibvap_pipeline::AdaptiveSkip;
use scene::{build_scene, Scene, SceneInput};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const MAX_INFER_WIDTH: u32 = 1280;

#[derive(Debug, Clone)]
struct Args {
    monitor: usize,
    region: Option<(i32, i32, i32, i32)>,
    models_dir: Option<PathBuf>,
    data_dir: Option<PathBuf>,
    profile: Option<String>,
    fps: f32,
    once: Option<PathBuf>,
}

fn usage() -> &'static str {
    "ibvap-overlay — click-through detection overlay\n\
     \n\
     USAGE:\n\
     \x20 ibvap-overlay [--monitor N | --region X,Y,W,H] [--models-dir DIR] [--data-dir DIR]\n\
     \x20                [--profile NAME] [--fps N] [--once OUT.jpg]\n\
     \n\
     OPTIONS:\n\
     \x20 --monitor N       Monitor to cover, 1-based (default 1)\n\
     \x20 --region X,Y,W,H  Absolute screen rectangle instead of a whole monitor\n\
     \x20 --models-dir DIR  Models folder (default: $IBVAP_MODELS_DIR, ./models, <exe>/models)\n\
     \x20 --data-dir DIR    Scratch data folder (default: <temp>/ibvap-overlay-data)\n\
     \x20 --profile NAME    Model profile name; a name containing 'thermal' enables the IR stretch\n\
     \x20 --fps N           Target overlay refresh rate, 1-30 (default 10)\n\
     \x20 --once OUT.jpg    Run one capture + detection pass, write the annotated JPEG, exit\n\
     \x20 -h, --help        Show this help\n\
     \n\
     Esc on the overlay stops it; clicks pass straight through to the desktop."
}

fn parse_region_arg(v: &str) -> Result<(i32, i32, i32, i32), String> {
    let parts: Vec<&str> = v.split(',').map(str::trim).collect();
    if parts.len() != 4 {
        return Err(format!("--region expects X,Y,W,H (got '{v}')"));
    }
    let mut n = [0i32; 4];
    for (i, p) in parts.iter().enumerate() {
        n[i] = p
            .parse::<i32>()
            .map_err(|_| format!("--region: '{p}' is not an integer"))?;
    }
    if n[2] <= 0 || n[3] <= 0 {
        return Err("--region: width and height must be positive".into());
    }
    Ok((n[0], n[1], n[2], n[3]))
}

fn parse_args<I: Iterator<Item = String>>(mut it: I) -> Result<Option<Args>, String> {
    let mut args = Args {
        monitor: 1,
        region: None,
        models_dir: None,
        data_dir: None,
        profile: None,
        fps: 10.0,
        once: None,
    };
    while let Some(a) = it.next() {
        let mut need = |name: &str| -> Result<String, String> {
            it.next().ok_or_else(|| format!("{name} needs a value"))
        };
        match a.as_str() {
            "-h" | "--help" => return Ok(None),
            "--monitor" => {
                let v = need("--monitor")?;
                args.monitor = v
                    .parse::<usize>()
                    .ok()
                    .filter(|n| *n >= 1)
                    .ok_or_else(|| format!("--monitor must be a 1-based number (got '{v}')"))?;
            }
            "--region" => {
                let v = need("--region")?;
                args.region = Some(parse_region_arg(&v)?);
            }
            "--models-dir" => args.models_dir = Some(PathBuf::from(need("--models-dir")?)),
            "--data-dir" => args.data_dir = Some(PathBuf::from(need("--data-dir")?)),
            "--profile" => args.profile = Some(need("--profile")?),
            "--fps" => {
                let v = need("--fps")?;
                let f = v
                    .parse::<f32>()
                    .ok()
                    .filter(|f| f.is_finite() && *f > 0.0)
                    .ok_or_else(|| format!("--fps must be a positive number (got '{v}')"))?;
                args.fps = f.clamp(1.0, 30.0);
            }
            "--once" => args.once = Some(PathBuf::from(need("--once")?)),
            other => return Err(format!("unknown argument '{other}' (try --help)")),
        }
    }
    Ok(Some(args))
}

/// Locate the models directory: explicit flag, env var, `./models`, then
/// `<exe dir>/models` (the packaged layout).
fn resolve_models_dir(explicit: Option<&Path>) -> Result<PathBuf, String> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(p) = explicit {
        candidates.push(p.to_path_buf());
    }
    if let Ok(env_dir) = std::env::var("IBVAP_MODELS_DIR") {
        if !env_dir.trim().is_empty() {
            candidates.push(PathBuf::from(env_dir));
        }
    }
    if let Some(exe_dir) = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
    {
        candidates.push(exe_dir.join("models"));
        candidates.push(exe_dir.join("..").join("models"));
        candidates.push(exe_dir.join("..").join("..").join("models"));
    }
    candidates.push(PathBuf::from("models"));
    for c in &candidates {
        if c.join("yolo26n.onnx").is_file() {
            return Ok(c.clone());
        }
    }
    Err(format!(
        "could not find models/yolo26n.onnx (tried: {}); pass --models-dir",
        candidates
            .iter()
            .map(|c| c.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    ))
}

fn find_config(models_dir: &Path) -> Option<Config> {
    // models/ sits next to config.yaml in both the repo and the packaged dist.
    let mut candidates = Vec::new();
    if let Some(parent) = models_dir.parent() {
        candidates.push(parent.join("config.yaml"));
    }
    candidates.push(PathBuf::from("config.yaml"));
    for p in candidates {
        if p.is_file() {
            if let Ok(cfg) = Config::load(&p) {
                return Some(cfg);
            }
        }
    }
    None
}

struct OverlayCtx {
    pipe: FullPipeline,
    region: (i32, i32, i32, i32),
    thermal: bool,
    model_name: String,
    seq: u64,
    last_scene: Scene,
    fps_ema: f32,
    fps: f32,
}

impl OverlayCtx {
    /// Capture the region, downscale to <=1280 px for inference, run one
    /// pipeline pass, and build the overlay scene with coordinates mapped back
    /// to region pixels.
    fn step(&mut self) -> Result<Scene, String> {
        let (left, top, w, h) = self.region;
        let t0 = Instant::now();
        let full = ibvap_capture::screen::capture_region_rgb(left, top, w, h)?;
        let (iw, ih) = (full.width(), full.height());
        let frame = if iw > MAX_INFER_WIDTH {
            let nh = ((ih as f32 * (MAX_INFER_WIDTH as f32 / iw as f32)).round() as u32).max(2);
            image::imageops::resize(
                &full,
                MAX_INFER_WIDTH,
                nh,
                image::imageops::FilterType::Triangle,
            )
        } else {
            full
        };
        let (fw, fh) = (frame.width().max(1), frame.height().max(1));
        self.seq += 1;
        let seq = self.seq;
        self.pipe.push_frame(0, seq, frame);
        let outs = self.pipe.process_tick();
        let out = outs
            .into_iter()
            .find(|o| o.cam_id == 0)
            .ok_or_else(|| "pipeline produced no output for the screen frame".to_string())?;
        let dt = t0.elapsed().as_secs_f32().max(1e-3);
        let inst = 1.0 / dt;
        self.fps_ema = if self.fps_ema <= 0.0 {
            inst
        } else {
            0.85 * self.fps_ema + 0.15 * inst
        };
        let thermal_tag = if self.thermal { " [thermal]" } else { "" };
        let hud = format!(
            "IBVAP overlay \u{2022} {}{} \u{2022} {:.0} fps \u{2022} {} det \u{2022} {} ms",
            self.model_name,
            thermal_tag,
            self.fps_ema,
            out.detections.len(),
            (dt * 1000.0).round() as u32
        );
        let scene = build_scene(&SceneInput {
            detections: &out.detections,
            trails: &out.trails,
            postures: &out.postures,
            weapons: &out.weapons,
            plates: &out.plates,
            inference_size: (fw, fh),
            overlay_size: (iw, ih),
            hud: Some(hud),
        });
        self.last_scene = scene.clone();
        Ok(scene)
    }
}

fn build_ctx(args: &Args, models_dir: &Path, data_dir: &Path) -> Result<OverlayCtx, String> {
    let weights = models_dir.join("yolo26n.onnx");
    let thermal = args.profile.as_deref().is_some_and(is_thermal_name)
        || is_thermal_name(&weights.to_string_lossy());
    let cfg = find_config(models_dir);
    let provider = Provider::from_env();
    eprintln!(
        "[ibvap-overlay] models={} provider={} thermal={thermal}",
        models_dir.display(),
        provider.name()
    );
    let det = Detector::load_batch_with_fallback(&weights, 1, provider)
        .map_err(|e| format!("load {}: {e}", weights.display()))?;
    let models = SecondaryModels::load_from_dir(models_dir, cfg.as_ref(), provider);
    std::fs::create_dir_all(data_dir).map_err(|e| format!("create {}: {e}", data_dir.display()))?;
    let store = Arc::new(
        EventStore::open(&data_dir.join("events.db").to_string_lossy(), None)
            .map_err(|e| format!("open events.db: {e}"))?,
    );
    let evidence = Arc::new(Mutex::new(EvidenceChain::new(
        data_dir.join("evidence.jsonl"),
    )));
    let watchlists = WatchlistStore::open(data_dir.join("watchlists.json"));
    let mut pipe = FullPipeline::new(
        det,
        models,
        cfg,
        data_dir,
        store,
        evidence,
        watchlists,
        Vec::new(),
    );
    pipe.set_models_dir(models_dir.to_path_buf());
    pipe.set_thermal(thermal);
    pipe.encode_jpegs = false; // the overlay never streams JPEGs; skip the encode
                               // The overlay is a demo surface: always infer on fresh frames (motion
                               // gating would freeze boxes on a mostly-static desktop), at the requested
                               // refresh rate.
    pipe.mux.motion_gating = false;
    pipe.mux.skip = AdaptiveSkip::new(args.fps as f64, args.fps as f64);
    let region = match args.region {
        Some(r) => r,
        None => {
            let mons = ibvap_capture::screen::list_monitors();
            let m = mons
                .get(args.monitor - 1)
                .or_else(|| mons.first())
                .ok_or_else(|| "no monitors found".to_string())?;
            if args.monitor > mons.len() {
                eprintln!(
                    "[ibvap-overlay] monitor {} not present ({} found); using monitor 1",
                    args.monitor,
                    mons.len()
                );
            }
            (m.left, m.top, m.width, m.height)
        }
    };
    Ok(OverlayCtx {
        pipe,
        region,
        thermal,
        model_name: "yolo26n".into(),
        seq: 0,
        last_scene: Scene::default(),
        fps_ema: 0.0,
        fps: args.fps,
    })
}

fn run_once(ctx: &mut OverlayCtx, out_path: &Path) -> Result<(), String> {
    let (left, top, w, h) = ctx.region;
    let full = ibvap_capture::screen::capture_region_rgb(left, top, w, h)?;
    let (iw, ih) = (full.width(), full.height());
    let frame = if iw > MAX_INFER_WIDTH {
        let nh = ((ih as f32 * (MAX_INFER_WIDTH as f32 / iw as f32)).round() as u32).max(2);
        image::imageops::resize(
            &full,
            MAX_INFER_WIDTH,
            nh,
            image::imageops::FilterType::Triangle,
        )
    } else {
        full.clone()
    };
    let (fw, fh) = (frame.width().max(1), frame.height().max(1));
    ctx.seq += 1;
    let seq = ctx.seq;
    ctx.pipe.push_frame(0, seq, frame.clone());
    let outs = ctx.pipe.process_tick();
    let out: FrameOutput = outs
        .into_iter()
        .find(|o| o.cam_id == 0)
        .ok_or_else(|| "pipeline produced no output for the screen frame".to_string())?;
    let caption = format!(
        "IBVAP overlay --once: {} detections, {} weapons, {} plates",
        out.detections.len(),
        out.weapons.len(),
        out.plates.len()
    );
    let annotated = ibvap_pipeline::engine::render_annotated_frame(
        &frame,
        &out.detections,
        &out.trails,
        &out.weapons,
        &caption,
    );
    let jpg = ibvap_capture::fast_encode_jpeg(&annotated, 88);
    std::fs::write(out_path, &jpg).map_err(|e| format!("write {}: {e}", out_path.display()))?;
    let scene = build_scene(&SceneInput {
        detections: &out.detections,
        trails: &out.trails,
        postures: &out.postures,
        weapons: &out.weapons,
        plates: &out.plates,
        inference_size: (fw, fh),
        overlay_size: (iw, ih),
        hud: None,
    });
    println!(
        "{}",
        serde_json::json!({
            "ok": true,
            "region": [left, top, w, h],
            "inference_size": [fw, fh],
            "inferred": out.inferred,
            "detections": out.detections.len(),
            "postures": out.postures.len(),
            "weapons": out.weapons.len(),
            "plates": out.plates.len(),
            "scene": {
                "rects": scene.rects.len(),
                "lines": scene.lines.len(),
                "labels": scene.labels.len(),
                "banner": scene.banner.as_ref().map(|b| b.text.clone()),
            },
            "annotated": out_path.display().to_string(),
            "annotated_bytes": jpg.len(),
        })
    );
    Ok(())
}

#[cfg(windows)]
mod win {
    use super::*;
    use std::sync::OnceLock;
    use windows::core::{w, PCWSTR};
    use windows::Win32::Foundation::{
        COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, RECT, SIZE, WPARAM,
    };
    use windows::Win32::Graphics::Gdi::{
        BeginPaint, CreateFontW, CreatePen, CreateSolidBrush, DeleteObject, Ellipse, EndPaint,
        FillRect, GetStockObject, GetTextExtentPoint32W, InvalidateRect, LineTo, MoveToEx,
        Rectangle, SelectObject, SetBkMode, SetTextColor, TextOutW, UpdateWindow,
        CLIP_DEFAULT_PRECIS, DEFAULT_CHARSET, DEFAULT_PITCH, FW_BOLD, HDC, NONANTIALIASED_QUALITY,
        NULL_BRUSH, NULL_PEN, OUT_DEFAULT_PRECIS, PAINTSTRUCT, PS_SOLID, TRANSPARENT,
    };
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::HiDpi::{
        SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DispatchMessageW, GetSystemMetrics, LoadCursorW,
        PeekMessageW, PostQuitMessage, RegisterClassW, SetForegroundWindow,
        SetLayeredWindowAttributes, ShowWindow, TranslateMessage, IDC_ARROW, LWA_COLORKEY, MSG,
        PM_REMOVE, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN,
        SW_SHOW, WM_DESTROY, WM_ERASEBKGND, WM_KEYDOWN, WM_PAINT, WM_QUIT, WNDCLASSW,
        WS_EX_LAYERED, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP, WS_VISIBLE,
    };

    /// Colour treated as fully transparent by the layered window (and by the
    /// hit-test, so every pixel is click-through). Near-black like Python's
    /// `#000001`; no palette colour equals it.
    const KEY: u32 = scene::rgb(1, 0, 0);

    static SCENE: OnceLock<Mutex<Scene>> = OnceLock::new();

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().collect()
    }

    unsafe fn fill_rect(hdc: HDC, r: RECT, color: u32) {
        let br = CreateSolidBrush(COLORREF(color));
        let _ = FillRect(hdc, &r, br);
        let _ = DeleteObject(br.into());
    }

    unsafe fn draw_frame_rect(hdc: HDC, rect: [i32; 4], color: u32, thickness: i32) {
        let pen = CreatePen(PS_SOLID, thickness.max(1), COLORREF(color));
        let old_pen = SelectObject(hdc, pen.into());
        let old_brush = SelectObject(hdc, GetStockObject(NULL_BRUSH));
        let _ = Rectangle(hdc, rect[0], rect[1], rect[2], rect[3]);
        SelectObject(hdc, old_brush);
        SelectObject(hdc, old_pen);
        let _ = DeleteObject(pen.into());
    }

    unsafe fn draw_line(hdc: HDC, a: (i32, i32), b: (i32, i32), color: u32, thickness: i32) {
        let pen = CreatePen(PS_SOLID, thickness.max(1), COLORREF(color));
        let old_pen = SelectObject(hdc, pen.into());
        let _ = MoveToEx(hdc, a.0, a.1, None);
        let _ = LineTo(hdc, b.0, b.1);
        SelectObject(hdc, old_pen);
        let _ = DeleteObject(pen.into());
    }

    unsafe fn draw_dot(hdc: HDC, at: (i32, i32), radius: i32, color: u32) {
        let br = CreateSolidBrush(COLORREF(color));
        let old_brush = SelectObject(hdc, br.into());
        let old_pen = SelectObject(hdc, GetStockObject(NULL_PEN));
        let r = radius.max(1);
        let _ = Ellipse(hdc, at.0 - r, at.1 - r, at.0 + r, at.1 + r);
        SelectObject(hdc, old_pen);
        SelectObject(hdc, old_brush);
        let _ = DeleteObject(br.into());
    }

    unsafe fn draw_label(hdc: HDC, l: &scene::LabelItem) {
        let text = wide(&l.text);
        if text.is_empty() {
            return;
        }
        let font = CreateFontW(
            -l.size.max(10),
            0,
            0,
            0,
            FW_BOLD.0 as i32,
            0,
            0,
            0,
            DEFAULT_CHARSET,
            OUT_DEFAULT_PRECIS,
            CLIP_DEFAULT_PRECIS,
            NONANTIALIASED_QUALITY,
            DEFAULT_PITCH.0 as u32,
            w!("Segoe UI"),
        );
        let old_font = SelectObject(hdc, font.into());
        let _ = SetBkMode(hdc, TRANSPARENT);
        if let Some(bg) = l.bg {
            let mut sz = SIZE::default();
            let _ = GetTextExtentPoint32W(hdc, &text, &mut sz);
            let r = RECT {
                left: l.at.0 - 3,
                top: l.at.1 - 1,
                right: l.at.0 + sz.cx + 3,
                bottom: l.at.1 + sz.cy + 1,
            };
            fill_rect(hdc, r, bg);
        }
        SetTextColor(hdc, COLORREF(l.color));
        let _ = TextOutW(hdc, l.at.0, l.at.1, &text);
        SelectObject(hdc, old_font);
        let _ = DeleteObject(font.into());
    }

    unsafe fn paint(hdc: HDC, scene: &Scene, width: i32, height: i32) {
        // Clear to the transparent key colour.
        fill_rect(
            hdc,
            RECT {
                left: 0,
                top: 0,
                right: width,
                bottom: height,
            },
            KEY,
        );
        for l in &scene.lines {
            draw_line(hdc, l.a, l.b, l.color, l.thickness);
        }
        for r in &scene.rects {
            draw_frame_rect(hdc, r.rect, r.color, r.thickness);
        }
        for d in &scene.dots {
            draw_dot(hdc, d.at, d.radius, d.color);
        }
        for l in &scene.labels {
            draw_label(hdc, l);
        }
        if let Some(h) = &scene.hud {
            draw_label(hdc, h);
        }
        if let Some(h) = &scene.hint {
            draw_label(hdc, h);
        }
        if let Some(b) = &scene.banner {
            draw_label(hdc, b);
        }
    }

    static mut WINDOW_SIZE: (i32, i32) = (0, 0);

    unsafe extern "system" fn wndproc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            WM_PAINT => {
                let mut ps = PAINTSTRUCT::default();
                let hdc = BeginPaint(hwnd, &mut ps);
                if let Some(m) = SCENE.get() {
                    if let Ok(scene) = m.lock() {
                        let (w, h) = WINDOW_SIZE;
                        paint(hdc, &scene, w, h);
                    }
                }
                let _ = EndPaint(hwnd, &ps);
                LRESULT(0)
            }
            WM_ERASEBKGND => LRESULT(1),
            WM_KEYDOWN if wparam.0 == 0x1B => {
                PostQuitMessage(0);
                LRESULT(0)
            }
            WM_DESTROY => {
                PostQuitMessage(0);
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    /// Create the borderless, transparent, always-on-top, click-through window,
    /// then run the capture/infer/paint loop until Esc or WM_QUIT.
    pub fn run_overlay(ctx: &mut OverlayCtx) -> Result<(), String> {
        let (left, top, width, height) = ctx.region;
        let scene_mutex = SCENE.get_or_init(|| Mutex::new(ctx.last_scene.clone()));
        unsafe {
            // Physical-pixel coordinates for both BitBlt capture and the window.
            let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
            WINDOW_SIZE = (width, height);
            let hmodule = GetModuleHandleW(None).map_err(|e| format!("GetModuleHandleW: {e}"))?;
            let hinstance = HINSTANCE(hmodule.0);
            let class_name = w!("IBVAPOverlayWindow");
            let wc = WNDCLASSW {
                style: Default::default(),
                lpfnWndProc: Some(wndproc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinstance,
                hIcon: Default::default(),
                hCursor: LoadCursorW(None, IDC_ARROW).unwrap_or_default(),
                hbrBackground: Default::default(),
                lpszMenuName: PCWSTR::null(),
                lpszClassName: class_name,
            };
            RegisterClassW(&wc);
            let ex_style = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW;
            let hwnd = CreateWindowExW(
                ex_style,
                class_name,
                w!("IBVAP Overlay"),
                WS_POPUP | WS_VISIBLE,
                left,
                top,
                width,
                height,
                None,
                None,
                Some(hinstance),
                None,
            )
            .map_err(|e| format!("CreateWindowExW: {e}"))?;
            // Colour-key transparency: KEY pixels are invisible AND click-through
            // (combined with WS_EX_TRANSPARENT), like Tk's -transparentcolor.
            SetLayeredWindowAttributes(hwnd, COLORREF(KEY), 0, LWA_COLORKEY)
                .map_err(|e| format!("SetLayeredWindowAttributes: {e}"))?;
            let _ = ShowWindow(hwnd, SW_SHOW);
            let _ = SetForegroundWindow(hwnd);
            // Log the virtual-screen extents so multi-monitor coordinates can be checked.
            let vx = GetSystemMetrics(SM_XVIRTUALSCREEN);
            let vy = GetSystemMetrics(SM_YVIRTUALSCREEN);
            let vw = GetSystemMetrics(SM_CXVIRTUALSCREEN);
            let vh = GetSystemMetrics(SM_CYVIRTUALSCREEN);
            eprintln!(
                "[ibvap-overlay] overlay window at ({left},{top}) {width}x{height}; \
                 virtual screen ({vx},{vy}) {vw}x{vh}; Esc to stop"
            );

            let period = Duration::from_secs_f32(1.0 / ctx.fps.clamp(1.0, 30.0));
            let mut last_frame = Instant::now() - period;
            let mut running = true;
            let mut consecutive_errors = 0u32;
            while running {
                // Pump window messages (Esc arrives as WM_KEYDOWN -> PostQuitMessage).
                let mut msg = MSG::default();
                while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                    if msg.message == WM_QUIT {
                        running = false;
                        break;
                    }
                    let _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
                if !running {
                    break;
                }
                if last_frame.elapsed() >= period {
                    last_frame = Instant::now();
                    match ctx.step() {
                        Ok(scene) => {
                            consecutive_errors = 0;
                            if let Ok(mut guard) = scene_mutex.lock() {
                                *guard = scene;
                            }
                            let _ = InvalidateRect(Some(hwnd), None, false);
                            let _ = UpdateWindow(hwnd);
                        }
                        Err(e) => {
                            consecutive_errors += 1;
                            if consecutive_errors == 1 || consecutive_errors.is_multiple_of(50) {
                                eprintln!("[ibvap-overlay] capture/inference error: {e}");
                            }
                            // Keep the window alive (Esc still works) but don't spin.
                            std::thread::sleep(Duration::from_millis(200));
                        }
                    }
                }
                std::thread::sleep(Duration::from_millis(4));
            }
        }
        Ok(())
    }
}

fn main() {
    let args = match parse_args(std::env::args().skip(1)) {
        Ok(Some(a)) => a,
        Ok(None) => {
            println!("{}", usage());
            return;
        }
        Err(e) => {
            eprintln!("ibvap-overlay: {e}\n\n{}", usage());
            std::process::exit(2);
        }
    };
    let models_dir = match resolve_models_dir(args.models_dir.as_deref()) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("ibvap-overlay: {e}");
            std::process::exit(1);
        }
    };
    let data_dir = args.data_dir.clone().unwrap_or_else(|| {
        std::env::temp_dir().join(format!("ibvap-overlay-data-{}", std::process::id()))
    });
    let mut ctx = match build_ctx(&args, &models_dir, &data_dir) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("ibvap-overlay: {e}");
            std::process::exit(1);
        }
    };
    if let Some(out) = &args.once {
        if let Err(e) = run_once(&mut ctx, out) {
            eprintln!("ibvap-overlay: {e}");
            std::process::exit(1);
        }
        return;
    }
    #[cfg(windows)]
    {
        if let Err(e) = win::run_overlay(&mut ctx) {
            eprintln!("ibvap-overlay: {e}");
            std::process::exit(1);
        }
    }
    #[cfg(not(windows))]
    {
        eprintln!("ibvap-overlay: the click-through overlay window is Windows-only");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Result<Option<Args>, String> {
        parse_args(list.iter().map(|s| s.to_string()))
    }

    #[test]
    fn cli_parses_monitor_region_fps_and_refuses_bad_values() {
        let d = args(&[]).unwrap().unwrap();
        assert_eq!(
            (d.monitor, d.region, d.fps, d.once.is_none()),
            (1, None, 10.0, true)
        );
        let a = args(&[
            "--monitor",
            "2",
            "--fps",
            "12",
            "--profile",
            "thermal-x",
            "--once",
            "o.jpg",
        ])
        .unwrap()
        .unwrap();
        assert_eq!(
            (a.monitor, a.fps, a.profile.as_deref(), a.once.as_deref()),
            (2, 12.0, Some("thermal-x"), Some(Path::new("o.jpg")))
        );
        let a = args(&["--region", "10,20,640,360", "--fps", "99"])
            .unwrap()
            .unwrap();
        assert_eq!(a.region, Some((10, 20, 640, 360)));
        assert_eq!(a.fps, 30.0, "fps clamps to 30");
        for bad in [
            vec!["--monitor", "0"],
            vec!["--monitor", "abc"],
            vec!["--region", "1,2,3"],
            vec!["--region", "1,2,0,4"],
            vec!["--region", "a,b,c,d"],
            vec!["--fps", "0"],
            vec!["--fps", "-3"],
            vec!["--fps", "nan"],
            vec!["--bogus"],
            vec!["--monitor"],
        ] {
            assert!(args(&bad).is_err(), "{bad:?} should be rejected");
        }
        assert!(args(&["--help"]).unwrap().is_none());
        assert!(args(&["-h"]).unwrap().is_none());
    }
}
