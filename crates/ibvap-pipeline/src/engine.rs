//! Full surveillance pipeline orchestrating primary detection, ByteTrack trails,
//! selective secondary AI (Pose, Weapon, ANPR, Vehicle Type, Face), Geofencing,
//! Behaviour heuristics, Risk fusion, Watchlists, Snapshots, Clips, Harvesting, and SQLite/Evidence logging.

use crate::StreamMuxer;
use ibvap_capture::fast_encode_jpeg;
use ibvap_core::{
    Config, Detection, FaceHit, Fence, IncidentClip, PlateReading, PostureFlags, TrackTrail,
    VehicleTypeResult, WatchlistKind, WeaponHit,
};
use ibvap_inference::anpr::AnprEngine;
use ibvap_inference::face::FaceEngine;
use ibvap_inference::pose::{PoseClassifier, PoseEstimator};
use ibvap_inference::vehicle::VehicleTypeClassifier;
use ibvap_inference::weapon::{PersonContext, WeaponDetector};
use ibvap_inference::{Detector, Provider};
use ibvap_logic::behaviour::BehaviourEngine;
use ibvap_logic::calibration::Calibrator;
use ibvap_logic::clips::{ClipRecorder, H264Packet};
use ibvap_logic::event_store::EventStore;
use ibvap_logic::geofence::GeoFenceEngine;
use ibvap_logic::learn::Harvester;
use ibvap_logic::risk::{RiskAssessment, RiskEngine};
use ibvap_logic::snapshots::{
    AnprResultWriter, ArrivalPhase, FaceResultWriter, PersonArrivalTracker, SnapshotWriter,
    VehicleArrivalTracker,
};
use ibvap_logic::watchlist::WatchlistStore;
use ibvap_logic::EvidenceChain;
use image::RgbImage;
use serde_json::json;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn now_epoch_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn utc_hour_approx(epoch_s: f64) -> u32 {
    ((epoch_s.rem_euclid(86_400.0)) / 3600.0) as u32
}

#[derive(Default)]
pub struct SecondaryModels {
    pub pose: Option<PoseEstimator>,
    pub weapon: Option<WeaponDetector>,
    pub anpr: Option<AnprEngine>,
    pub vehicle_cls: Option<VehicleTypeClassifier>,
    pub face: Option<FaceEngine>,
}

impl SecondaryModels {
    pub fn load_from_dir(models_dir: &Path, cfg: Option<&Config>, preferred: Provider) -> Self {
        let mut out = Self::default();
        let enabled = |sec: &str, def: bool| {
            cfg.map(|c| c.bool_path(&[sec, "enabled"], def))
                .unwrap_or(def)
        };

        if enabled("pose", true) {
            let p = models_dir.join("yolo26n-pose.onnx");
            if p.is_file() {
                if let Ok(m) = PoseEstimator::load(&p, cfg, preferred) {
                    out.pose = Some(m);
                }
            }
        }
        if enabled("weapon", true) {
            let p = models_dir.join("weapon_detector.onnx");
            if p.is_file() {
                if let Ok(m) = WeaponDetector::load(&p, cfg, 4, preferred) {
                    out.weapon = Some(m);
                }
            }
        }
        if enabled("anpr", true) {
            let det = models_dir.join("license_plate_detector.onnx");
            let ocr_w = models_dir.join("plate_ocr").join("cct_s_v2_global.onnx");
            let ocr_cfg = models_dir
                .join("plate_ocr")
                .join("cct_s_v2_global_plate_config.yaml");
            if det.is_file() && ocr_w.is_file() && ocr_cfg.is_file() {
                if let Ok(m) = AnprEngine::load(&det, &ocr_w, &ocr_cfg, cfg, preferred) {
                    out.anpr = Some(m);
                }
            }
        }
        if enabled("vehicle_type", true) {
            let w = models_dir.join("vehicle_type_classifier.onnx");
            let cls = models_dir.join("vehicle_type_classes.json");
            if w.is_file() {
                if let Ok(m) = VehicleTypeClassifier::load(
                    &w,
                    if cls.is_file() {
                        Some(cls.as_path())
                    } else {
                        None
                    },
                    cfg,
                    preferred,
                ) {
                    out.vehicle_cls = Some(m);
                }
            }
        }
        if enabled("face", true) {
            // Python parity (`ibvap/face.py`): weights live in
            // <model_root>/models/<pack_name>/, gallery at <model_root>/gallery.json.
            let default_root = models_dir.join("face");
            let face_root = cfg
                .map(|c| c.str_path(&["face", "model_root"], &default_root.to_string_lossy()))
                .map(PathBuf::from)
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(default_root);
            let pack = cfg
                .map(|c| c.str_path(&["face", "pack_name"], "ibvap_face"))
                .unwrap_or_else(|| "ibvap_face".to_string());
            let gallery = cfg
                .map(|c| c.str_path(&["face", "gallery"], ""))
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| face_root.join("gallery.json"));
            if gallery.is_file() {
                if let Some((det, rec)) =
                    ibvap_inference::face::resolve_face_pack(&face_root, &pack, models_dir)
                {
                    if let Ok(m) = FaceEngine::load(&det, &rec, &gallery, cfg, preferred) {
                        out.face = Some(m);
                    }
                }
            }
        }
        out
    }
}

// ---------- Snapshot annotation rasterizer (pure software, no font deps) ----------

/// 5x7 bitmap glyph for the small ASCII subset used in snapshot captions.
fn glyph(c: char) -> [u8; 7] {
    match c.to_ascii_uppercase() {
        'A' => [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'B' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
        'C' => [
            0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110,
        ],
        'D' => [
            0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110,
        ],
        'E' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        'F' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'G' => [
            0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111,
        ],
        'H' => [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'I' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b11111,
        ],
        'J' => [
            0b00111, 0b00010, 0b00010, 0b00010, 0b00010, 0b10010, 0b01100,
        ],
        'K' => [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
        'L' => [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
        'M' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        'N' => [
            0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001,
        ],
        'O' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'P' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'Q' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101,
        ],
        'R' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
        'S' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        'T' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'U' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'V' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
        'W' => [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001,
        ],
        'X' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
        'Y' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'Z' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
        '0' => [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111,
        ],
        '3' => [
            0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
        '6' => [
            0b01110, 0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110,
        ],
        '-' => [
            0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000,
        ],
        '_' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111,
        ],
        ':' => [
            0b00000, 0b00100, 0b00000, 0b00000, 0b00000, 0b00100, 0b00000,
        ],
        '.' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00110, 0b00110,
        ],
        '%' => [
            0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011,
        ],
        '/' => [
            0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000,
        ],
        _ => [0; 7],
    }
}

fn fill_rect(img: &mut RgbImage, x0: i32, y0: i32, x1: i32, y1: i32, color: [u8; 3]) {
    let (w, h) = (img.width() as i32, img.height() as i32);
    let (xa, xb) = (x0.clamp(0, w), x1.clamp(0, w));
    let (ya, yb) = (y0.clamp(0, h), y1.clamp(0, h));
    if xb <= xa || yb <= ya {
        return;
    }
    let px = image::Rgb(color);
    for y in ya..yb {
        for x in xa..xb {
            img.put_pixel(x as u32, y as u32, px);
        }
    }
}

fn stroke_rect(img: &mut RgbImage, b: [f32; 4], color: [u8; 3], t: i32) {
    let (x0, y0, x1, y1) = (
        b[0].round() as i32,
        b[1].round() as i32,
        b[2].round() as i32,
        b[3].round() as i32,
    );
    if x1 - x0 < 2 || y1 - y0 < 2 {
        return;
    }
    fill_rect(img, x0, y0, x1, y0 + t, color);
    fill_rect(img, x0, y1 - t, x1, y1, color);
    fill_rect(img, x0, y0, x0 + t, y1, color);
    fill_rect(img, x1 - t, y0, x1, y1, color);
}

/// Draw `text` with the 5x7 bitmap font; returns the x just past the text.
fn draw_text(
    img: &mut RgbImage,
    x: i32,
    y: i32,
    text: &str,
    scale: i32,
    color: [u8; 3],
    bg: Option<[u8; 3]>,
) -> i32 {
    let scale = scale.max(1);
    let adv = 6 * scale;
    if let Some(bg) = bg {
        let tw = adv * text.chars().count() as i32;
        fill_rect(img, x - 2, y - 2, x + tw + 2, y + 7 * scale + 2, bg);
    }
    let mut cx = x;
    for ch in text.chars() {
        let rows = glyph(ch);
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if bits & (1 << (4 - rx)) != 0 {
                    fill_rect(
                        img,
                        cx + rx * scale,
                        y + ry as i32 * scale,
                        cx + (rx + 1) * scale,
                        y + (ry as i32 + 1) * scale,
                        color,
                    );
                }
            }
        }
        cx += adv;
    }
    cx
}

fn class_color(class_id: i64) -> [u8; 3] {
    match class_id {
        0 => [0, 230, 118],
        2 | 3 | 5 | 7 => [0, 188, 212],
        _ => [255, 179, 0],
    }
}

/// Burn tracked boxes, labels, trails and weapon hits plus a caption into a
/// copy of the clean frame. The clean frame is separately JPEG-encoded as the
/// raw snapshot, so `capture_bytes` writes `<stem>.jpg` (this image) and
/// `<stem>_raw.jpg` (untouched frame).
pub fn render_annotated_frame(
    img: &RgbImage,
    detections: &[Detection],
    trails: &[TrackTrail],
    weapons: &[WeaponHit],
    caption: &str,
) -> RgbImage {
    let mut canvas = img.clone();
    let (w, h) = (canvas.width() as f32, canvas.height() as f32);
    let thick = ((w / 426.0).round() as i32).clamp(2, 5);
    let text_scale = ((w / 640.0).round() as i32).clamp(1, 3);

    // Trails (normalised ground points).
    for tr in trails {
        for pair in tr.points.windows(2) {
            let (ax, ay) = (pair[0][0] * w, pair[0][1] * h);
            let (bx, by) = (pair[1][0] * w, pair[1][1] * h);
            let steps = ((bx - ax).abs().max((by - ay).abs()).ceil() as i32).clamp(1, 4096);
            for s in 0..=steps {
                let t = s as f32 / steps as f32;
                let px = ax + (bx - ax) * t;
                let py = ay + (by - ay) * t;
                fill_rect(
                    &mut canvas,
                    px as i32 - 1,
                    py as i32 - 1,
                    px as i32 + 2,
                    py as i32 + 2,
                    [0, 200, 255],
                );
            }
        }
    }

    // Detections.
    for d in detections {
        let color = class_color(d.class_id);
        stroke_rect(&mut canvas, d.bbox, color, thick);
        let tag = match d.track_id {
            Some(tid) => format!("#{tid} {} {}%", d.label, (d.conf * 100.0).round() as i32),
            None => format!("{} {}%", d.label, (d.conf * 100.0).round() as i32),
        };
        let ty = (d.bbox[1].round() as i32 - 7 * text_scale - 4).max(0);
        draw_text(
            &mut canvas,
            d.bbox[0].round() as i32,
            ty,
            &tag,
            text_scale,
            [255, 255, 255],
            Some([20, 24, 32]),
        );
    }

    // Confirmed weapon hits stand out in red.
    for wh in weapons {
        if wh.confirmed {
            stroke_rect(&mut canvas, wh.bbox, [255, 64, 64], thick + 1);
            let tx = wh.bbox[0].round() as i32;
            let ty = (wh.bbox[3].round() as i32 + 2)
                .min((canvas.height() as i32 - 7 * text_scale - 4).max(0));
            let tag = format!("{} {}%", wh.cls_name, (wh.conf * 100.0).round() as i32);
            draw_text(
                &mut canvas,
                tx,
                ty,
                &tag,
                text_scale,
                [255, 255, 255],
                Some([170, 20, 20]),
            );
        }
    }

    // Caption bar (breach / weapon event label).
    if !caption.trim().is_empty() {
        let text: String = caption.chars().take(64).collect();
        let bar_scale = (text_scale + 1).min(3);
        let text_w = 6 * bar_scale * text.chars().count() as i32;
        let bar_h = 7 * bar_scale + 8;
        let bw = canvas.width() as i32;
        let x0 = ((bw - text_w - 8) / 2).max(0);
        fill_rect(
            &mut canvas,
            x0,
            0,
            (x0 + text_w + 12).min(bw),
            bar_h,
            [200, 30, 30],
        );
        draw_text(
            &mut canvas,
            x0 + 6,
            4,
            &text,
            bar_scale,
            [255, 255, 255],
            None,
        );
    }
    canvas
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct FrameOutput {
    pub cam_id: i64,
    pub seq: u64,
    pub ts: f64,
    pub inferred: bool,
    pub gated: bool,
    pub width: u32,
    pub height: u32,
    pub detections: Vec<Detection>,
    pub trails: Vec<TrackTrail>,
    pub postures: HashMap<i64, PostureFlags>,
    pub weapons: Vec<WeaponHit>,
    pub plates: Vec<PlateReading>,
    pub faces: Vec<FaceHit>,
    pub vehicle_types: HashMap<i64, VehicleTypeResult>,
    pub risk: RiskAssessment,
    pub events_emitted: Vec<String>,
    pub clips_saved: Vec<IncidentClip>,
    #[serde(skip_serializing)]
    pub jpeg: Vec<u8>,
}

/// Enabled/loaded flags for secondary models, published to `/status`.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct SubsystemState {
    pub anpr_enabled: bool,
    pub anpr_loaded: bool,
    pub vehicle_type_enabled: bool,
    pub vehicle_type_loaded: bool,
    pub weapon_enabled: bool,
    pub weapon_loaded: bool,
    pub face_enabled: bool,
    pub face_loaded: bool,
}

pub struct FullPipeline {
    pub mux: StreamMuxer,
    pub models: SecondaryModels,
    pub pose_cls: PoseClassifier,
    pub geofence: GeoFenceEngine,
    pub behaviour: BehaviourEngine,
    pub risk_engine: RiskEngine,
    pub calibrator: Calibrator,
    pub calibration_path: PathBuf,
    pub watchlists: WatchlistStore,
    pub snapshots: SnapshotWriter,
    pub vehicle_arrivals: VehicleArrivalTracker,
    pub anpr_writer: AnprResultWriter,
    pub person_arrivals: PersonArrivalTracker,
    pub face_writer: FaceResultWriter,
    pub clips: ClipRecorder,
    pub harvester: Harvester,
    pub store: Arc<EventStore>,
    pub evidence: Arc<Mutex<EvidenceChain>>,
    pub fences_by_cam: HashMap<i64, Vec<Fence>>,
    pub cam_zones: HashMap<i64, f64>,
    pub cfg: Option<Config>,
    pub encode_jpegs: bool,
    pub jpeg_quality: u8,
    /// Models root used by the watchdog to reload secondary models onto CPU.
    pub models_dir: PathBuf,
    /// Apply the thermal (IR) contrast stretch to incoming frames.
    pub thermal: bool,
    secondary_failover_events: u32,
    pending_frames: HashMap<i64, (u64, RgbImage)>,
    vehicle_type_cache: HashMap<(i64, i64), VehicleTypeResult>,
    last_risk_alert: HashMap<i64, f64>,
    last_risk_level: HashMap<i64, String>,
    model_name: String,
    pass_no: u64,
    /// New face capture attempts run every Nth pass (`face.detect_every`),
    /// mirroring the Python reference; already-finalized matches are read
    /// back every pass through `fresh_hit`.
    pub face_detect_every: u64,
    recent_anpr: VecDeque<serde_json::Value>,
    pub anpr_confirmed_total: u64,
}

impl FullPipeline {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        detector: Detector,
        models: SecondaryModels,
        cfg: Option<Config>,
        data_dir: &Path,
        store: Arc<EventStore>,
        evidence: Arc<Mutex<EvidenceChain>>,
        watchlists: WatchlistStore,
        fences: Vec<Fence>,
    ) -> Self {
        let now = now_epoch_s();
        let mux = StreamMuxer::new(detector, cfg.clone());
        let pre_s = cfg
            .as_ref()
            .map(|c| c.f64_path(&["clips", "pre_s"], 10.0))
            .unwrap_or(10.0);
        let post_s = cfg
            .as_ref()
            .map(|c| c.f64_path(&["clips", "post_s"], 10.0))
            .unwrap_or(10.0);
        let clips_enabled = cfg
            .as_ref()
            .map(|c| c.bool_path(&["clips", "enabled"], true))
            .unwrap_or(true);
        let jpeg_quality = cfg
            .as_ref()
            .map(|c| c.usize_path(&["stream", "jpeg_quality"], 80) as u8)
            .unwrap_or(80);
        let calibration_path = cfg
            .as_ref()
            .map(|c| {
                PathBuf::from(c.str_path(
                    &["learning", "paths", "calibration"],
                    &data_dir.join("calibration.json").to_string_lossy(),
                ))
            })
            .unwrap_or_else(|| data_dir.join("calibration.json"));
        let mut calibrator = Calibrator::from_config(cfg.as_ref(), now);
        if calibrator.enabled {
            match std::fs::read_to_string(&calibration_path) {
                Ok(text) => match serde_json::from_str::<serde_json::Value>(&text) {
                    Ok(v) => calibrator.restore(&v),
                    Err(e) => eprintln!(
                        "ibvap-pipeline: ignored invalid calibration {}: {e}",
                        calibration_path.display()
                    ),
                },
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => eprintln!(
                    "ibvap-pipeline: could not read calibration {}: {e}",
                    calibration_path.display()
                ),
                Err(_) => {}
            }
        }
        let mut out = Self {
            mux,
            models,
            pose_cls: PoseClassifier::from_config(cfg.as_ref()),
            geofence: GeoFenceEngine::from_config(cfg.as_ref()),
            behaviour: BehaviourEngine::from_config(cfg.as_ref()),
            risk_engine: RiskEngine::from_config(cfg.as_ref()),
            calibrator,
            calibration_path,
            watchlists,
            snapshots: SnapshotWriter::from_config(cfg.as_ref(), &data_dir.join("snapshots")),
            vehicle_arrivals: VehicleArrivalTracker::new(
                cfg.as_ref()
                    .map(|c| c.usize_path(&["anpr", "follow_up_max"], 4))
                    .unwrap_or(4),
                cfg.as_ref()
                    .map(|c| c.f64_path(&["anpr", "follow_up_s"], 3.0))
                    .unwrap_or(3.0),
            ),
            anpr_writer: AnprResultWriter::from_config(
                cfg.as_ref(),
                &data_dir.join("anpr_results"),
            ),
            person_arrivals: PersonArrivalTracker::from_config(cfg.as_ref()),
            face_writer: FaceResultWriter::from_config(
                cfg.as_ref(),
                &data_dir.join("face_results"),
            ),
            clips: ClipRecorder::new(data_dir.join("clips"), pre_s, post_s, clips_enabled),
            harvester: Harvester::from_config(cfg.as_ref(), &data_dir.join("learning")),
            store,
            evidence,
            fences_by_cam: HashMap::new(),
            cam_zones: HashMap::new(),
            cfg,
            encode_jpegs: true,
            jpeg_quality,
            models_dir: PathBuf::new(),
            thermal: false,
            secondary_failover_events: 0,
            pending_frames: HashMap::new(),
            vehicle_type_cache: HashMap::new(),
            last_risk_alert: HashMap::new(),
            last_risk_level: HashMap::new(),
            model_name: "yolo26n".into(),
            pass_no: 0,
            face_detect_every: 1,
            recent_anpr: VecDeque::new(),
            anpr_confirmed_total: 0,
        };
        out.face_detect_every = out
            .cfg
            .as_ref()
            .map(|c| c.usize_path(&["face", "detect_every"], 2).max(1) as u64)
            .unwrap_or(2);
        out.set_fences(fences);
        out
    }

    pub fn set_fences(&mut self, fences: Vec<Fence>) {
        self.fences_by_cam.clear();
        for f in fences {
            if f.enabled {
                self.fences_by_cam.entry(f.cam_id).or_default().push(f);
            }
        }
    }

    pub fn set_model_name(&mut self, name: impl Into<String>) {
        self.model_name = name.into();
    }

    /// Directory holding the ONNX weights; used by the GPU->CPU watchdog to
    /// reload secondary models onto `Provider::Cpu` alongside the primary.
    pub fn set_models_dir(&mut self, dir: impl Into<PathBuf>) {
        self.models_dir = dir.into();
    }

    /// Enable/disable the thermal (IR) contrast stretch for incoming frames.
    /// Set when the active profile is `thermal` or its weights filename
    /// contains `thermal`; cleared when switching back to a visible-light model.
    pub fn set_thermal(&mut self, on: bool) {
        self.thermal = on;
    }

    /// Watchdog health surfaced in `/api/health`.
    pub fn is_degraded(&self) -> bool {
        self.mux.degraded
    }

    pub fn last_infer_error(&self) -> Option<String> {
        self.mux.last_infer_error.clone()
    }

    fn reload_secondary_on_cpu(&mut self) {
        if self.models_dir.as_os_str().is_empty() {
            return;
        }
        println!(
            "ibvap-pipeline: watchdog reloading secondary models from {} onto CPU",
            self.models_dir.display()
        );
        self.models = SecondaryModels::load_from_dir(
            &self.models_dir,
            self.cfg.clone().as_ref(),
            Provider::Cpu,
        );
    }

    pub fn subsystem_state(&self) -> SubsystemState {
        let enabled = |sec: &str, def: bool| -> bool {
            self.cfg
                .as_ref()
                .map(|c| c.bool_path(&[sec, "enabled"], def))
                .unwrap_or(def)
        };
        SubsystemState {
            anpr_enabled: enabled("anpr", true),
            anpr_loaded: self.models.anpr.is_some(),
            vehicle_type_enabled: enabled("vehicle_type", true),
            vehicle_type_loaded: self.models.vehicle_cls.is_some(),
            weapon_enabled: enabled("weapon", true),
            weapon_loaded: self.models.weapon.is_some(),
            face_enabled: enabled("face", true),
            face_loaded: self.models.face.is_some(),
        }
    }

    pub fn recent_anpr(&self) -> Vec<serde_json::Value> {
        self.recent_anpr.iter().cloned().collect()
    }

    /// Per-camera fence hot state for `/status`: `{cam_id: {fence_id: bool}}`
    /// covering every enabled fence (polygon: someone inside now; tripwire:
    /// crossed within the re-entry cooldown). Drives the overlay's red fill
    /// and the header breach count, mirroring Python's `_geofence_active`.
    pub fn geofence_active(&self) -> HashMap<i64, std::collections::BTreeMap<String, bool>> {
        let mut out = HashMap::new();
        for (&cam, fences) in &self.fences_by_cam {
            out.insert(cam, self.geofence.active_zones(cam, fences));
        }
        out
    }

    pub fn push_frame(&mut self, cam_id: i64, seq: u64, img: RgbImage) {
        // Thermal-profile preprocessing: percentile contrast stretch before the
        // detector, tracker and snapshot paths all share the enhanced frame.
        let img = if self.thermal {
            ibvap_inference::thermal_stretch(&img)
        } else {
            img
        };
        self.pending_frames.insert(cam_id, (seq, img.clone()));
        self.mux.push_frame(cam_id, seq, img);
    }

    pub fn push_h264(&mut self, cam_id: i64, pkt: H264Packet) -> Vec<IncidentClip> {
        let completed = self.clips.push_packet(cam_id, pkt);
        for clip in &completed {
            let rec = json!({
                "type": "incident_clip",
                "event_id": clip.event_id,
                "cam_id": clip.cam_id,
                "reason": clip.reason,
                "severity": clip.severity,
                "file": clip.file,
                "duration_s": clip.duration_s,
                "sha256": clip.sha256,
            });
            if let Ok(ev) = self.evidence.lock() {
                let _ = ev.append(rec);
            }
        }
        completed
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_event(
        &mut self,
        cam_id: i64,
        severity: &str,
        score: f64,
        persons: i64,
        vehicles: i64,
        category: &str,
        details: serde_json::Value,
        now_s: f64,
    ) -> Option<String> {
        let ev_hash = self.evidence.lock().ok().and_then(|c| {
            c.append(json!({
                "cam_id": cam_id,
                "severity": severity,
                "score": score,
                "category": category,
                "details": details,
                "ts": now_s,
            }))
            .ok()
        });
        let eid = self
            .store
            .log(
                cam_id,
                severity,
                score,
                persons,
                vehicles,
                &details,
                ev_hash.as_deref(),
                category,
            )
            .ok()?;
        let _ = self.clips.trigger(cam_id, &eid, category, severity, now_s);
        Some(eid)
    }

    pub fn process_tick(&mut self) -> Vec<FrameOutput> {
        self.pass_no += 1;
        let now_s = now_epoch_s();
        let hour = utc_hour_approx(now_s);
        let prof = std::env::var_os("IBVAP_PROFILE").is_some();
        let t_tick = Instant::now();
        let tick_results = self.mux.process_tick();
        let t_mux = t_tick.elapsed();
        let mut t_pose = std::time::Duration::ZERO;
        let mut t_weapon = std::time::Duration::ZERO;
        let mut t_anpr = std::time::Duration::ZERO;
        let mut t_vtype = std::time::Duration::ZERO;
        let _ = (&mut t_pose, &mut t_weapon, &mut t_anpr, &mut t_vtype);
        // GPU->CPU watchdog fired inside the muxer: reload the secondary
        // models onto CPU as well so the whole pipeline degrades together.
        if self.mux.failover_events > self.secondary_failover_events {
            self.secondary_failover_events = self.mux.failover_events;
            self.reload_secondary_on_cpu();
        }
        // Face bursts whose window lapsed while they were off the due-list
        // (window expiry, motion gate closed, person left the frame, camera
        // dropped) must still finalize, or the burst's pictures are dropped
        // silently. Runs on every pass — outside the capture pacing below —
        // like the Python reference (`detector._face_pass`).
        if self.models.face.is_some() {
            let verdicts = self.person_arrivals.sweep_expired(now_s);
            for v in verdicts {
                if let Some(rec) = self.face_writer.flush_verdict(&v) {
                    self.face_writer.record(&rec);
                }
            }
        }
        if tick_results.is_empty() {
            return Vec::new();
        }

        // Gather images matched to tick outputs.
        let mut frames: HashMap<i64, RgbImage> = HashMap::new();
        for res in &tick_results {
            if let Some((_, img)) = self.pending_frames.remove(&res.cam_id) {
                frames.insert(res.cam_id, img);
            }
        }

        // Calibration feedback & active threshold filtering on inferred frames.
        let mut filtered_results = tick_results;
        for res in &mut filtered_results {
            if let Some(img) = frames.get(&res.cam_id) {
                let (fw, fh) = (img.width() as f32, img.height() as f32);
                if res.inferred {
                    self.calibrator.observe(res.cam_id, &res.detections, fw, fh);
                    let pf = self.calibrator.person_floor(res.cam_id, 0.30);
                    let vf = self.calibrator.vehicle_floor(res.cam_id, 0.40);
                    let cal = &self.calibrator;
                    let cam_id = res.cam_id;
                    res.detections.retain(|d| {
                        let gp = [
                            (((d.bbox[0] + d.bbox[2]) * 0.5) / fw.max(1.0)).clamp(0.0, 1.0) as f64,
                            (d.bbox[3] / fh.max(1.0)).clamp(0.0, 1.0) as f64,
                        ];
                        if cal.is_suppressed(cam_id, gp) {
                            return false;
                        }
                        if d.class_id == 0 {
                            d.conf >= pf
                        } else if matches!(d.class_id, 2 | 3 | 5 | 7) {
                            d.conf >= vf
                        } else {
                            true
                        }
                    });
                }
            }
        }

        // Batched Pose inference on tracked persons across inferred frames.
        let mut postures_by_cam: HashMap<i64, HashMap<i64, PostureFlags>> = HashMap::new();
        let mut wrists_by_cam_track: HashMap<(i64, i64), Vec<[f32; 2]>> = HashMap::new();
        if let Some(pose_est) = self.models.pose.as_mut() {
            let mut pose_jobs: Vec<(i64, i64, &RgbImage, [f32; 4])> = Vec::new();
            for res in &filtered_results {
                if !res.inferred {
                    continue;
                }
                if let Some(img) = frames.get(&res.cam_id) {
                    for d in &res.detections {
                        if d.class_id == 0 {
                            if let Some(tid) = d.track_id {
                                pose_jobs.push((res.cam_id, tid, img, d.bbox));
                            }
                        }
                    }
                }
            }
            let t_job = Instant::now();
            let pose_out = pose_est.infer_crops(&pose_jobs);
            t_pose += t_job.elapsed();
            if let Ok(kp_map) = pose_out {
                for ((cam_id, tid), kp) in kp_map {
                    let flags = self.pose_cls.classify(cam_id, tid, &kp);
                    let mut wrists = Vec::new();
                    for idx in [
                        ibvap_inference::pose::L_WRIST,
                        ibvap_inference::pose::R_WRIST,
                    ] {
                        if kp[idx][2] > 0.0 {
                            wrists.push([kp[idx][0], kp[idx][1]]);
                        }
                    }
                    if !wrists.is_empty() {
                        wrists_by_cam_track.insert((cam_id, tid), wrists);
                    }
                    postures_by_cam
                        .entry(cam_id)
                        .or_default()
                        .insert(tid, flags);
                }
            }
        }

        // Weapon inference across frames containing persons.
        let mut weapons_by_cam: HashMap<i64, Vec<WeaponHit>> = HashMap::new();
        if let Some(weapon_det) = self.models.weapon.as_mut() {
            let mut w_jobs: Vec<(i64, &RgbImage, Vec<PersonContext>)> = Vec::new();
            for res in &filtered_results {
                if !res.inferred {
                    continue;
                }
                if let Some(img) = frames.get(&res.cam_id) {
                    let persons: Vec<PersonContext> = res
                        .detections
                        .iter()
                        .filter(|d| d.class_id == 0 && d.track_id.is_some())
                        .map(|d| {
                            let tid = d.track_id.unwrap();
                            let aiming = postures_by_cam
                                .get(&res.cam_id)
                                .and_then(|m| m.get(&tid))
                                .is_some_and(|p| p.chest_aim);
                            let wrists = wrists_by_cam_track
                                .get(&(res.cam_id, tid))
                                .cloned()
                                .unwrap_or_default();
                            PersonContext {
                                bbox: d.bbox,
                                track_id: tid,
                                aiming,
                                wrists,
                            }
                        })
                        .collect();
                    if !persons.is_empty() {
                        w_jobs.push((res.cam_id, img, persons));
                    }
                }
            }
            if !w_jobs.is_empty() {
                let t_job = Instant::now();
                let hits = weapon_det.detect_batch(&w_jobs, self.pass_no, now_s);
                t_weapon += t_job.elapsed();
                if let Ok(hits) = hits {
                    weapons_by_cam = hits;
                }
            }
        }

        // ANPR + VehicleType batch on active vehicle detections.
        let mut plates_by_cam: HashMap<i64, Vec<PlateReading>> = HashMap::new();
        if let Some(anpr) = self.models.anpr.as_mut() {
            let mut v_jobs: Vec<(i64, i64, &RgbImage, [f32; 4])> = Vec::new();
            for res in &filtered_results {
                if !res.inferred {
                    continue;
                }
                if let Some(img) = frames.get(&res.cam_id) {
                    for d in &res.detections {
                        if matches!(d.class_id, 2 | 3 | 5 | 7) {
                            if let Some(tid) = d.track_id {
                                v_jobs.push((res.cam_id, tid, img, d.bbox));
                            }
                        }
                    }
                }
            }
            if !v_jobs.is_empty() {
                let t_job = Instant::now();
                let updated = anpr.process_vehicles(&v_jobs, now_s);
                t_anpr += t_job.elapsed();
                if let Ok(updated) = updated {
                    for p in updated {
                        plates_by_cam.entry(p.cam_id).or_default().push(p);
                    }
                }
            }
        }

        let mut vtype_jobs_owned: Vec<(i64, i64, RgbImage, i64)> = Vec::new();
        for res in &filtered_results {
            if let Some(img) = frames.get(&res.cam_id) {
                for d in &res.detections {
                    if matches!(d.class_id, 2 | 3 | 5 | 7) {
                        if let Some(tid) = d.track_id {
                            if !self.vehicle_type_cache.contains_key(&(res.cam_id, tid)) {
                                if let Some(crop) = ibvap_inference::crop_rgb(img, d.bbox) {
                                    vtype_jobs_owned.push((res.cam_id, tid, crop, d.class_id));
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(vcls) = self.models.vehicle_cls.as_mut() {
            if !vtype_jobs_owned.is_empty() {
                let refs: Vec<(i64, i64, &RgbImage, i64)> = vtype_jobs_owned
                    .iter()
                    .map(|(c, t, img, cid)| (*c, *t, img, *cid))
                    .collect();
                let t_job = Instant::now();
                let classified = vcls.classify_batch(&refs, now_s);
                t_vtype += t_job.elapsed();
                if let Ok(classified) = classified {
                    for (k, vt) in classified {
                        self.anpr_writer.attach_vehicle_type(k.0, k.1, &vt);
                        self.vehicle_type_cache.insert(k, vt);
                    }
                }
            }
        }

        // Encode the per-camera preview JPEGs for this tick *in parallel*.
        // The pipeline loop is single-threaded and JPEG encoding is ~50-80 ms
        // per 1280x720 / 1920x1080 frame, so doing it serially inside the loop
        // below made tick time grow linearly with camera count (6 cams ≈ 500
        // ms/tick of pure JPEG, collapsing live FPS to ~2). One scoped thread
        // per camera keeps the tick bounded by the slowest camera instead.
        let mut t_jpeg = std::time::Duration::ZERO;
        let mut jpegs: HashMap<i64, Vec<u8>> = HashMap::new();
        if self.encode_jpegs && frames.len() > 1 {
            let t_par = Instant::now();
            let q = self.jpeg_quality;
            let items: Vec<(i64, &RgbImage)> = frames.iter().map(|(&id, img)| (id, img)).collect();
            let encoded: Vec<(i64, Vec<u8>)> = std::thread::scope(|scope| {
                let handles: Vec<_> = items
                    .into_iter()
                    .map(|(id, img)| {
                        scope.spawn(move || {
                            let t0 = Instant::now();
                            let j = fast_encode_jpeg(img, q);
                            (id, j, t0.elapsed())
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .filter_map(|h| h.join().ok())
                    .map(|(id, j, dt)| {
                        if prof {
                            eprintln!(
                                "[prof] jpeg cam={} {:.1}ms bytes={} dims={}",
                                id,
                                dt.as_secs_f64() * 1000.0,
                                j.len(),
                                frames.get(&id).map(|f| f.dimensions()).unwrap_or_default().0
                            );
                        }
                        (id, j)
                    })
                    .collect()
            });
            jpegs.extend(encoded);
            t_jpeg += t_par.elapsed();
        }

        // Per-camera face recognition, geofence, behaviour, risk, watchlists, snapshots & harvester.
        let mut t_face = std::time::Duration::ZERO;
        let mut t_loop = std::time::Duration::ZERO;
        let mut outputs = Vec::with_capacity(filtered_results.len());
        for res in filtered_results {
            let cam_id = res.cam_id;
            let t_cam = Instant::now();
            let t_face_before = t_face;
            let Some(img) = frames.remove(&cam_id) else {
                continue;
            };
            let (w, h) = img.dimensions();
            let (fw, fh) = (w as f32, h as f32);
            let t_j = Instant::now();
            let jpeg = match jpegs.remove(&cam_id) {
                Some(j) => j,
                None if self.encode_jpegs => fast_encode_jpeg(&img, self.jpeg_quality),
                None => Vec::new(),
            };
            t_jpeg += t_j.elapsed();
            let t_jpeg_pick = t_j.elapsed();

            let postures = postures_by_cam.remove(&cam_id).unwrap_or_default();
            let weapons = weapons_by_cam.remove(&cam_id).unwrap_or_default();
            let plates = plates_by_cam.remove(&cam_id).unwrap_or_default();
            let t_tr = Instant::now();
            let trails = self.mux.trails(cam_id, fw, fh);
            let t_trails = t_tr.elapsed();

            let mut faces = Vec::new();
            if res.inferred {
                if let Some(face_eng) = self.models.face.as_mut() {
                    let persons_all: Vec<(i64, [f32; 4])> = res
                        .detections
                        .iter()
                        .filter(|d| d.class_id == 0)
                        .filter_map(|d| d.track_id.map(|t| (t, d.bbox)))
                        .collect();
                    // Only tracks that still need readings for their current
                    // burst are sent to the model, and only every Nth pass
                    // (`face.detect_every`). Without this gate every inferred
                    // pass re-ran the face model for every person, and an
                    // already-finalized burst re-finalized on every pass —
                    // flooding face_results with duplicate rows for one track
                    // and keeping the GPU busy on people whose burst was done.
                    let persons: Vec<(i64, [f32; 4])> = if self
                        .pass_no
                        .is_multiple_of(self.face_detect_every)
                    {
                        persons_all
                            .iter()
                            .copied()
                            .filter(|(t, _)| self.person_arrivals.wants_capture(cam_id, *t, now_s))
                            .collect()
                    } else {
                        Vec::new()
                    };
                    if !persons.is_empty() {
                        let t_f = Instant::now();
                        let f_out = face_eng.identify_persons(&img, &persons);
                        t_face += t_f.elapsed();
                        if let Ok(captures) = f_out {
                            for cap in captures {
                                if let Some(v) = self.person_arrivals.record(
                                    cam_id,
                                    cap.hit.person_track,
                                    now_s,
                                    Some(&cap.hit),
                                ) {
                                    if let Some(rec) = self.face_writer.flush_verdict(&v) {
                                        self.face_writer.record(&rec);
                                    }
                                }
                                let f_jpg = fast_encode_jpeg(&cap.face_crop, 88);
                                let p_jpg =
                                    cap.person_crop.as_ref().map(|p| fast_encode_jpeg(p, 85));
                                self.face_writer.offer_candidate(
                                    cam_id,
                                    cap.hit.person_track,
                                    &cap.hit,
                                    f_jpg,
                                    p_jpg,
                                    now_s,
                                );
                                faces.push(cap.hit);
                            }
                        }
                    }
                    // Keep a finalized match's box/banner alive for hit_ttl_s
                    // on tracks that were not surveyed this pass (pacing tick
                    // or burst already done), like the Python reference.
                    for (tid, _) in &persons_all {
                        if !faces.iter().any(|f| f.person_track == *tid) {
                            if let Some(fresh) = self.person_arrivals.fresh_hit(cam_id, *tid, now_s) {
                                faces.push(fresh);
                            }
                        }
                    }
                }
            }

            let fences = self.fences_by_cam.get(&cam_id).cloned().unwrap_or_default();
            let breaches = self
                .geofence
                .evaluate(cam_id, &fences, &res.detections, fw, fh, now_s);
            let beh_events = self.behaviour.evaluate(cam_id, &res.detections, fh, now_s);
            let zone_sens = self.cam_zones.get(&cam_id).copied().unwrap_or(0.5);
            let risk = self.risk_engine.assess(
                cam_id,
                zone_sens,
                &res.detections,
                &postures,
                &weapons,
                &faces,
                hour,
            );

            let persons_n = res.detections.iter().filter(|d| d.class_id == 0).count() as i64;
            let vehicles_n = res
                .detections
                .iter()
                .filter(|d| matches!(d.class_id, 2 | 3 | 5 | 7))
                .count() as i64;

            let mut events_emitted = Vec::new();
            for b in &breaches {
                let category = if b.event == "close_following" {
                    "close_following"
                } else {
                    "intrusion"
                };
                if let Some(eid) = self.emit_event(
                    cam_id,
                    &b.severity,
                    risk.score.max(70.0),
                    persons_n,
                    vehicles_n,
                    category,
                    json!(b),
                    now_s,
                ) {
                    events_emitted.push(eid);
                }
                if self
                    .snapshots
                    .should_capture(cam_id, b.track_id, &b.event, now_s)
                {
                    // Annotated + raw pair: boxes/trails/caption burned into the
                    // annotated JPEG, clean frame encoded separately as `_raw.jpg`.
                    let caption = if b.fence_label.trim().is_empty() {
                        b.event.clone()
                    } else {
                        format!("{} {}", b.event, b.fence_label)
                    };
                    let ann =
                        render_annotated_frame(&img, &res.detections, &trails, &weapons, &caption);
                    let ann_jpg = fast_encode_jpeg(&ann, self.jpeg_quality);
                    let raw_jpg = fast_encode_jpeg(&img, self.jpeg_quality);
                    if let Some(rec) = self.snapshots.capture_bytes(
                        cam_id,
                        &b.event,
                        b.track_id,
                        &b.fence_label,
                        Some(&ann_jpg),
                        Some(&raw_jpg),
                        now_s,
                    ) {
                        self.snapshots.record(&rec);
                    }
                }
            }

            for be in &beh_events {
                if let Some(eid) = self.emit_event(
                    cam_id,
                    &be.severity,
                    risk.score,
                    persons_n,
                    vehicles_n,
                    &be.kind,
                    be.details.clone(),
                    now_s,
                ) {
                    events_emitted.push(eid);
                }
            }

            for wh in &weapons {
                if wh.confirmed {
                    let sev = "Critical";
                    if let Some(eid) = self.emit_event(
                        cam_id,
                        sev,
                        95.0,
                        persons_n,
                        vehicles_n,
                        "weapon",
                        json!(wh),
                        now_s,
                    ) {
                        events_emitted.push(eid);
                    }
                    if self
                        .snapshots
                        .should_capture(cam_id, wh.person_track, "weapon", now_s)
                    {
                        let caption = format!("WEAPON {}", wh.cls_name);
                        let ann = render_annotated_frame(
                            &img,
                            &res.detections,
                            &trails,
                            &weapons,
                            &caption,
                        );
                        let ann_jpg = fast_encode_jpeg(&ann, self.jpeg_quality);
                        let raw_jpg = fast_encode_jpeg(&img, self.jpeg_quality);
                        if let Some(rec) = self.snapshots.capture_bytes(
                            cam_id,
                            "weapon",
                            wh.person_track,
                            &wh.cls_name,
                            Some(&ann_jpg),
                            Some(&raw_jpg),
                            now_s,
                        ) {
                            self.snapshots.record(&rec);
                        }
                    }
                }
            }

            // Watchlists (ANPR BOLO + Face BOLO/VIP)
            for p in &plates {
                if p.confirmed {
                    if let Some(rec) = self.anpr_writer.finalize(cam_id, p.track_id, Some(p)) {
                        self.anpr_writer.record(&rec);
                    }
                    self.anpr_confirmed_total += 1;
                    let vt = self
                        .vehicle_type_cache
                        .get(&(cam_id, p.track_id))
                        .map(|v| v.label.clone());
                    let mut item = json!({
                        "cam": cam_id,
                        "cam_id": cam_id,
                        "plate": p.text,
                        "conf": p.conf,
                        "valid": true,
                        "ts": now_s
                    });
                    if let Some(vt) = vt {
                        item["vehicle_type"] = json!(vt);
                    }
                    self.recent_anpr.push_back(item);
                    while self.recent_anpr.len() > 50 {
                        self.recent_anpr.pop_front();
                    }
                    if let Some(m) = self.watchlists.match_plate(&p.text) {
                        let cat = if m.entry.kind == WatchlistKind::PlateBolo {
                            "plate_bolo"
                        } else {
                            "plate_whitelist"
                        };
                        if let Some(eid) = self.emit_event(
                            cam_id,
                            &m.entry.severity,
                            if cat == "plate_bolo" { 85.0 } else { 15.0 },
                            persons_n,
                            vehicles_n,
                            cat,
                            json!({"plate": p.text, "label": m.entry.label, "entry": m.entry}),
                            now_s,
                        ) {
                            events_emitted.push(eid);
                        }
                    }
                }
            }

            for fh_item in &faces {
                if let Some(mid) = &fh_item.matched_id {
                    if fh_item.on_watchlist
                        || self
                            .watchlists
                            .match_face(mid, fh_item.matched_name.as_deref())
                            .is_some()
                    {
                        if let Some(eid) = self.emit_event(
                            cam_id,
                            "Critical",
                            92.0,
                            persons_n,
                            vehicles_n,
                            "criminal",
                            json!(fh_item),
                            now_s,
                        ) {
                            events_emitted.push(eid);
                        }
                    }
                }
            }

            // Track vehicle arrival snapshot capture
            let mut live_tids: HashSet<i64> = HashSet::new();
            for d in &res.detections {
                if let Some(tid) = d.track_id {
                    live_tids.insert(tid);
                    if matches!(d.class_id, 2 | 3 | 5 | 7) && !jpeg.is_empty() {
                        let has_plate = plates.iter().any(|p| p.track_id == tid && p.confirmed);
                        if matches!(
                            self.vehicle_arrivals
                                .classify(cam_id, tid, now_s, has_plate),
                            ArrivalPhase::Arrival | ArrivalPhase::Followup
                        ) {
                            self.anpr_writer
                                .capture_arrival(cam_id, tid, &jpeg, &d.label, now_s);
                        }
                    }
                }
            }
            self.vehicle_arrivals.prune(cam_id, &live_tids);
            self.person_arrivals.prune(cam_id, &live_tids, now_s);

            // Risk level transition alerting (High / Critical)
            let prev_lvl = self
                .last_risk_level
                .get(&cam_id)
                .cloned()
                .unwrap_or_else(|| "Normal".into());
            let prev_alert = self.last_risk_alert.get(&cam_id).copied().unwrap_or(-1e9);
            if risk.level != "Normal" && (risk.level != prev_lvl || now_s - prev_alert >= 30.0) {
                self.last_risk_alert.insert(cam_id, now_s);
                if let Some(eid) = self.emit_event(
                    cam_id,
                    &risk.level,
                    risk.score,
                    persons_n,
                    vehicles_n,
                    "risk",
                    json!(risk),
                    now_s,
                ) {
                    events_emitted.push(eid);
                }
            }
            self.last_risk_level.insert(cam_id, risk.level.clone());

            // Learning frame harvester + clip maintenance
            if !jpeg.is_empty() {
                let thumb =
                    image::imageops::resize(&img, 320, 180, image::imageops::FilterType::Nearest);
                let thumb_jpg = fast_encode_jpeg(&thumb, 70);
                let mname = self.model_name.clone();
                let _ = self.harvester.submit(
                    cam_id,
                    &res.detections,
                    res.inferred,
                    fw,
                    fh,
                    &jpeg,
                    &thumb_jpg,
                    &mname,
                    now_s,
                );
            }

            let mut vtypes_for_cam = HashMap::new();
            for d in &res.detections {
                if let Some(tid) = d.track_id {
                    if let Some(vt) = self.vehicle_type_cache.get(&(cam_id, tid)) {
                        vtypes_for_cam.insert(tid, vt.clone());
                    }
                }
            }

            outputs.push(FrameOutput {
                cam_id,
                seq: res.seq,
                ts: now_s,
                inferred: res.inferred,
                gated: res.gated,
                width: w,
                height: h,
                detections: res.detections,
                trails,
                postures,
                weapons,
                plates,
                faces,
                vehicle_types: vtypes_for_cam,
                risk,
                events_emitted,
                clips_saved: Vec::new(),
                jpeg,
            });
            if prof {
                eprintln!(
                    "[prof]   cam={} inferred={} dets={} total={:.1}ms face={:.1}ms jpegpick={:.1}ms trails={:.1}ms",
                    cam_id,
                    res.inferred,
                    outputs.last().map(|o| o.detections.len()).unwrap_or(0),
                    t_cam.elapsed().as_secs_f64() * 1000.0,
                    (t_face - t_face_before).as_secs_f64() * 1000.0,
                    t_jpeg_pick.as_secs_f64() * 1000.0,
                    t_trails.as_secs_f64() * 1000.0,
                );
            }
            t_loop += t_cam.elapsed();
        }
        if prof {
            eprintln!(
                "[prof] tick pass={} cams={} total={:.1}ms mux={:.1}ms pose={:.1} weapon={:.1} anpr={:.1} vtype={:.1} loop={:.1} (face={:.1} jpeg={:.1})",
                self.pass_no,
                outputs.len(),
                t_tick.elapsed().as_secs_f64() * 1000.0,
                t_mux.as_secs_f64() * 1000.0,
                t_pose.as_secs_f64() * 1000.0,
                t_weapon.as_secs_f64() * 1000.0,
                t_anpr.as_secs_f64() * 1000.0,
                t_vtype.as_secs_f64() * 1000.0,
                t_loop.as_secs_f64() * 1000.0,
                t_face.as_secs_f64() * 1000.0,
                t_jpeg.as_secs_f64() * 1000.0,
            );
        }

        // Sweep ANPR timeouts cleanly
        for rec in self.anpr_writer.sweep_timeouts(now_s) {
            self.anpr_writer.record(&rec);
        }
        while self
            .recent_anpr
            .front()
            .and_then(|v| v["ts"].as_f64())
            .map(|ts| now_s - ts > 60.0)
            .unwrap_or(false)
        {
            self.recent_anpr.pop_front();
        }
        outputs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ibvap_inference::Provider;

    #[test]
    fn full_pipeline_smoke_with_yolo_and_fence() {
        let model_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("models")
            .join("yolo26n.onnx");
        if !model_path.is_file() {
            return;
        }
        let tmp = std::env::temp_dir().join(format!("ibvap_pipe_smoke_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let det = Detector::load_batch_with_fallback(&model_path, 1, Provider::Cpu).unwrap();
        let store =
            Arc::new(EventStore::open(&tmp.join("events.db").to_string_lossy(), None).unwrap());
        let ev = Arc::new(Mutex::new(EvidenceChain::new(tmp.join("evidence.jsonl"))));
        let wl = WatchlistStore::open(tmp.join("watchlists.json"));
        let mut pipe = FullPipeline::new(
            det,
            SecondaryModels::default(),
            None,
            &tmp,
            store,
            ev,
            wl,
            Vec::new(),
        );
        let img = RgbImage::from_pixel(640, 480, image::Rgb([40, 40, 40]));
        pipe.push_frame(0, 1, img);
        let out = pipe.process_tick();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].cam_id, 0);
        assert_eq!(out[0].risk.level, "Normal");
        assert!(out[0].jpeg.starts_with(&[0xFF, 0xD8]));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn annotated_and_raw_snapshots_are_paired_and_distinct() {
        let tmp = std::env::temp_dir().join(format!("ibvap_pipe_dualsnap_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let clean = RgbImage::from_pixel(640, 360, image::Rgb([20, 20, 20]));
        let dets = vec![Detection {
            class_id: 0,
            label: "person".into(),
            conf: 0.91,
            bbox: [100.0, 80.0, 260.0, 330.0],
            track_id: Some(7),
        }];
        let weapons = vec![WeaponHit {
            bbox: [180.0, 150.0, 230.0, 190.0],
            conf: 0.77,
            cls_name: "gun".into(),
            person_track: 7,
            confirmed: true,
        }];
        let trails = vec![TrackTrail {
            track_id: 7,
            points: vec![[0.2, 0.9], [0.3, 0.85], [0.4, 0.8]],
        }];
        let ann = render_annotated_frame(&clean, &dets, &trails, &weapons, "breach Gate");
        assert_ne!(ann.as_raw(), clean.as_raw());
        // Person box border uses the class colour; the interior stays clean.
        assert_eq!(ann.get_pixel(100, 150), &image::Rgb([0, 230, 118]));
        assert_eq!(ann.get_pixel(150, 150), &image::Rgb([20, 20, 20]));
        // Caption bar is drawn at the top in red.
        assert!(ann.pixels().any(|p| *p == image::Rgb([200, 30, 30])));

        let ann_jpg = fast_encode_jpeg(&ann, 85);
        let raw_jpg = fast_encode_jpeg(&clean, 85);
        assert_ne!(ann_jpg, raw_jpg);
        let mut writer = SnapshotWriter::from_config(None, &tmp.join("snapshots"));
        let rec = writer
            .capture_bytes(
                0,
                "breach",
                7,
                "Gate",
                Some(&ann_jpg),
                Some(&raw_jpg),
                1_700_000_000.0,
            )
            .expect("dual snapshot record");
        writer.record(&rec);
        let file = rec["file"].as_str().unwrap();
        let raw_file = rec["raw_file"].as_str().unwrap();
        assert!(file.ends_with(".jpg") && !file.ends_with("_raw.jpg"));
        assert!(raw_file.ends_with("_raw.jpg"));
        assert_ne!(rec["sha256"], rec["raw_sha256"]);
        assert_eq!(
            std::fs::read(tmp.join("snapshots").join(file)).unwrap(),
            ann_jpg
        );
        assert_eq!(
            std::fs::read(tmp.join("snapshots").join(raw_file)).unwrap(),
            raw_jpg
        );
        let idx = std::fs::read_to_string(tmp.join("snapshots/0/index.jsonl")).unwrap();
        assert!(idx.contains("_raw.jpg"));
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
