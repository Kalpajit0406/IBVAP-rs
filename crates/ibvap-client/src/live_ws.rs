//! Live `/ws/live` receiver (`tungstenite` + `zune-jpeg`) & vector overlay renderer (`egui::Painter`).
use eframe::egui::{self, Color32, ColorImage, Pos2, Rect, Stroke, Vec2};
use ibvap_core::{Detection, Fence, PostureFlags, TrackTrail, VehicleTypeResult, WeaponHit, PlateReading, FaceHit};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const SKELETON_EDGES: &[(usize, usize)] = &[
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
];

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RiskInfo {
    #[serde(default)]
    pub score: f64,
    #[serde(default)]
    pub level: String,
    #[serde(default)]
    pub weapon: bool,
    #[serde(default)]
    pub criminal_match: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LiveMeta {
    pub cam_id: i64,
    #[serde(default)]
    pub seq: u64,
    #[serde(default)]
    pub ts: f64,
    #[serde(default)]
    pub width: u32,
    #[serde(default)]
    pub height: u32,
    #[serde(default)]
    pub detections: Vec<Detection>,
    #[serde(default)]
    pub trails: Vec<TrackTrail>,
    #[serde(default)]
    pub postures: HashMap<i64, PostureFlags>,
    #[serde(default)]
    pub weapons: Vec<WeaponHit>,
    #[serde(default)]
    pub plates: Vec<PlateReading>,
    #[serde(default)]
    pub faces: Vec<FaceHit>,
    #[serde(default)]
    pub vehicle_types: HashMap<i64, VehicleTypeResult>,
    #[serde(default)]
    pub risk: RiskInfo,
}

#[derive(Clone, Default)]
pub struct CameraFeed {
    pub frame_seq: u64,
    pub image: Option<ColorImage>,
    pub meta: Option<LiveMeta>,
    pub last_frame_at: Option<Instant>,
    pub fps_ema: f32,
}

pub type SharedFeeds = Arc<Mutex<HashMap<i64, CameraFeed>>>;

pub struct LiveWsClient {
    pub feeds: SharedFeeds,
    pub connected: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
}

impl LiveWsClient {
    pub fn spawn(ws_url: String) -> Self {
        let feeds: SharedFeeds = Arc::new(Mutex::new(HashMap::new()));
        let connected = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));

        let (f_w, c_w, s_w) = (feeds.clone(), connected.clone(), stop.clone());
        std::thread::Builder::new()
            .name("client-live-ws".into())
            .spawn(move || {
                while !s_w.load(Ordering::Relaxed) {
                    match tungstenite::connect(&ws_url) {
                        Ok((mut socket, _)) => {
                            c_w.store(true, Ordering::Relaxed);
                            while !s_w.load(Ordering::Relaxed) {
                                match socket.read() {
                                    Ok(tungstenite::Message::Binary(bin)) => {
                                        if bin.len() > 4 {
                                            let cam_id = i32::from_be_bytes([bin[0], bin[1], bin[2], bin[3]]) as i64;
                                            if let Some(img) = decode_jpeg_to_egui(&bin[4..]) {
                                                let mut map = f_w.lock().unwrap();
                                                let feed = map.entry(cam_id).or_default();
                                                let now = Instant::now();
                                                if let Some(prev) = feed.last_frame_at {
                                                    let dt = (now - prev).as_secs_f32().max(0.001);
                                                    let inst = 1.0 / dt;
                                                    feed.fps_ema = if feed.fps_ema == 0.0 {
                                                        inst
                                                    } else {
                                                        0.85 * feed.fps_ema + 0.15 * inst
                                                    };
                                                }
                                                feed.last_frame_at = Some(now);
                                                feed.frame_seq += 1;
                                                feed.image = Some(img);
                                            }
                                        }
                                    }
                                    Ok(tungstenite::Message::Text(txt)) => {
                                        if let Ok(meta) = serde_json::from_str::<LiveMeta>(&txt) {
                                            let mut map = f_w.lock().unwrap();
                                            let feed = map.entry(meta.cam_id).or_default();
                                            feed.meta = Some(meta);
                                        }
                                    }
                                    Ok(tungstenite::Message::Close(_)) => break,
                                    Ok(_) => {}
                                    Err(_) => break,
                                }
                            }
                            c_w.store(false, Ordering::Relaxed);
                        }
                        Err(_) => {
                            c_w.store(false, Ordering::Relaxed);
                        }
                    }
                    std::thread::sleep(Duration::from_secs(2));
                }
            })
            .ok();

        Self {
            feeds,
            connected,
            stop,
        }
    }
}

impl Drop for LiveWsClient {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

pub fn decode_jpeg_to_egui(bytes: &[u8]) -> Option<ColorImage> {
    let mut dec = zune_jpeg::JpegDecoder::new(zune_jpeg::zune_core::bytestream::ZCursor::new(bytes));
    let pixels = dec.decode().ok()?;
    let info = dec.info()?;
    let (w, h) = (info.width as usize, info.height as usize);
    if info.components == 3 && pixels.len() == w * h * 3 {
        Some(ColorImage::from_rgb([w, h], &pixels))
    } else if info.components == 1 && pixels.len() == w * h {
        let mut rgb = Vec::with_capacity(w * h * 3);
        for g in pixels {
            rgb.extend_from_slice(&[g, g, g]);
        }
        Some(ColorImage::from_rgb([w, h], &rgb))
    } else {
        None
    }
}

/// Draw vector overlays (fences, trails, skeletons, boxes, badges) directly in screen space on top of a frame rect.
pub fn draw_overlays(
    painter: &egui::Painter,
    rect: Rect,
    meta: Option<&LiveMeta>,
    fences: &[Fence],
    show_fences: bool,
    show_trails: bool,
    show_skeletons: bool,
) {
    let to_screen = |nx: f32, ny: f32| -> Pos2 {
        Pos2::new(
            rect.left() + nx.clamp(0.0, 1.0) * rect.width(),
            rect.top() + ny.clamp(0.0, 1.0) * rect.height(),
        )
    };

    if show_fences {
        for f in fences.iter().filter(|x| x.enabled) {
            let color = match f.severity.as_str() {
                "Critical" => Color32::from_rgba_unmultiplied(239, 68, 68, 220),
                "High" => Color32::from_rgba_unmultiplied(249, 115, 22, 220),
                _ => Color32::from_rgba_unmultiplied(59, 130, 246, 220),
            };
            let pts: Vec<Pos2> = f.points.iter().map(|p| to_screen(p[0] as f32, p[1] as f32)).collect();
            if f.kind == "polygon" && pts.len() >= 3 {
                let mut closed = pts.clone();
                closed.push(pts[0]);
                painter.line(closed, Stroke::new(2.0_f32, color));
            } else if pts.len() >= 2 {
                painter.line(pts.clone(), Stroke::new(2.5_f32, color));
            }
            if let Some(&p0) = pts.first() {
                painter.text(
                    p0 + Vec2::new(4.0, -14.0),
                    egui::Align2::LEFT_TOP,
                    &f.label,
                    egui::FontId::proportional(11.0),
                    color,
                );
            }
        }
    }

    let Some(meta) = meta else { return };
    let fw = meta.width.max(1) as f32;
    let fh = meta.height.max(1) as f32;

    if show_trails {
        for tr in &meta.trails {
            if tr.points.len() >= 2 {
                let pts: Vec<Pos2> = tr.points.iter().map(|p| to_screen(p[0], p[1])).collect();
                painter.line(pts, Stroke::new(1.8_f32, Color32::from_rgb(56, 189, 248)));
            }
        }
    }

    for det in &meta.detections {
        let p0 = to_screen(det.bbox[0] / fw, det.bbox[1] / fh);
        let p1 = to_screen(det.bbox[2] / fw, det.bbox[3] / fh);
        let r = Rect::from_two_pos(p0, p1);
        let tid = det.track_id.unwrap_or(-1);
        let posture_txt = meta
            .postures
            .get(&tid)
            .map(|p| p.label())
            .unwrap_or_default();
        let has_weapon = meta.weapons.iter().any(|w| w.person_track == tid && w.confirmed);
        let col = if has_weapon {
            Color32::from_rgb(239, 68, 68)
        } else if !posture_txt.is_empty() {
            Color32::from_rgb(249, 115, 22)
        } else if det.class_id == 0 {
            Color32::from_rgb(34, 211, 238)
        } else {
            Color32::from_rgb(34, 197, 94)
        };
        painter.rect_stroke(r, 2.0, Stroke::new(1.8_f32, col), egui::StrokeKind::Inside);

        let mut tag = format!("{} #{tid} {:.0}%", det.label, det.conf * 100.0);
        if let Some(vt) = meta.vehicle_types.get(&tid) {
            tag.push_str(&format!(" [{}]", vt.label));
        }
        if !posture_txt.is_empty() {
            tag.push_str(&format!(" [{posture_txt}]"));
        }
        if has_weapon {
            tag.push_str(" [WEAPON]");
        }
        painter.text(
            r.left_top() + Vec2::new(2.0, -13.0),
            egui::Align2::LEFT_TOP,
            tag,
            egui::FontId::proportional(11.0),
            col,
        );
    }

    if show_skeletons {
        for pf in meta.postures.values() {
            if let Some(kp) = pf.keypoints {
                for &(a, b) in SKELETON_EDGES {
                    if kp[a][2] > 0.25 && kp[b][2] > 0.25 {
                        painter.line_segment(
                            [to_screen(kp[a][0] / fw, kp[a][1] / fh), to_screen(kp[b][0] / fw, kp[b][1] / fh)],
                            Stroke::new(1.5_f32, Color32::YELLOW),
                        );
                    }
                }
                for j in kp {
                    if j[2] > 0.25 {
                        painter.circle_filled(to_screen(j[0] / fw, j[1] / fh), 2.5, Color32::from_rgb(250, 204, 21));
                    }
                }
            }
        }
    }

    for p in &meta.plates {
        let p0 = to_screen(p.bbox[0] / fw, p.bbox[1] / fh);
        let p1 = to_screen(p.bbox[2] / fw, p.bbox[3] / fh);
        painter.rect_stroke(Rect::from_two_pos(p0, p1), 1.0, Stroke::new(1.5_f32, Color32::GOLD), egui::StrokeKind::Inside);
        painter.text(
            p0 + Vec2::new(0.0, -13.0),
            egui::Align2::LEFT_TOP,
            format!("{} ({:.0}%)", p.text, p.conf * 100.0),
            egui::FontId::proportional(11.0),
            Color32::GOLD,
        );
    }

    for w in &meta.weapons {
        let p0 = to_screen(w.bbox[0] / fw, w.bbox[1] / fh);
        let p1 = to_screen(w.bbox[2] / fw, w.bbox[3] / fh);
        painter.rect_stroke(Rect::from_two_pos(p0, p1), 1.0, Stroke::new(2.2_f32, Color32::RED), egui::StrokeKind::Inside);
    }
}
