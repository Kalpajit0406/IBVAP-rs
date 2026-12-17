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
use std::time::{SystemTime, UNIX_EPOCH};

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
        let enabled = |sec: &str, def: bool| cfg.map(|c| c.bool_path(&[sec, "enabled"], def)).unwrap_or(def);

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
            let ocr_cfg = models_dir.join("plate_ocr").join("cct_s_v2_global_plate_config.yaml");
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
                    if cls.is_file() { Some(cls.as_path()) } else { None },
                    cfg,
                    preferred,
                ) {
                    out.vehicle_cls = Some(m);
                }
            }
        }
        if enabled("face", true) {
            let det = models_dir.join("face").join("det_10g.onnx");
            let rec = models_dir.join("face").join("w600k_r50.onnx");
            let gal = models_dir.join("face").join("gallery.json");
            if det.is_file() && rec.is_file() && gal.is_file() {
                if let Ok(m) = FaceEngine::load(&det, &rec, &gal, cfg, preferred) {
                    out.face = Some(m);
                }
            }
        }
        out
    }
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
    pending_frames: HashMap<i64, (u64, RgbImage)>,
    vehicle_type_cache: HashMap<(i64, i64), VehicleTypeResult>,
    last_risk_alert: HashMap<i64, f64>,
    last_risk_level: HashMap<i64, String>,
    model_name: String,
    pass_no: u64,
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
        let pre_s = cfg.as_ref().map(|c| c.f64_path(&["clips", "pre_s"], 10.0)).unwrap_or(10.0);
        let post_s = cfg.as_ref().map(|c| c.f64_path(&["clips", "post_s"], 10.0)).unwrap_or(10.0);
        let clips_enabled = cfg.as_ref().map(|c| c.bool_path(&["clips", "enabled"], true)).unwrap_or(true);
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
                cfg.as_ref().map(|c| c.usize_path(&["anpr", "follow_up_max"], 4)).unwrap_or(4),
                cfg.as_ref().map(|c| c.f64_path(&["anpr", "follow_up_s"], 3.0)).unwrap_or(3.0),
            ),
            anpr_writer: AnprResultWriter::from_config(cfg.as_ref(), &data_dir.join("anpr_results")),
            person_arrivals: PersonArrivalTracker::from_config(cfg.as_ref()),
            face_writer: FaceResultWriter::from_config(cfg.as_ref(), &data_dir.join("face_results")),
            clips: ClipRecorder::new(data_dir.join("clips"), pre_s, post_s, clips_enabled),
            harvester: Harvester::from_config(cfg.as_ref(), &data_dir.join("learning")),
            store,
            evidence,
            fences_by_cam: HashMap::new(),
            cam_zones: HashMap::new(),
            cfg,
            encode_jpegs: true,
            jpeg_quality,
            pending_frames: HashMap::new(),
            vehicle_type_cache: HashMap::new(),
            last_risk_alert: HashMap::new(),
            last_risk_level: HashMap::new(),
            model_name: "yolo26n".into(),
            pass_no: 0,
            recent_anpr: VecDeque::new(),
            anpr_confirmed_total: 0,
        };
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

    pub fn push_frame(&mut self, cam_id: i64, seq: u64, img: RgbImage) {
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
        let ev_hash = self
            .evidence
            .lock()
            .ok()
            .and_then(|c| {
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
            .log(cam_id, severity, score, persons, vehicles, &details, ev_hash.as_deref(), category)
            .ok()?;
        let _ = self.clips.trigger(cam_id, &eid, category, severity, now_s);
        Some(eid)
    }

    pub fn process_tick(&mut self) -> Vec<FrameOutput> {
        self.pass_no += 1;
        let now_s = now_epoch_s();
        let hour = utc_hour_approx(now_s);
        let tick_results = self.mux.process_tick();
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
            if let Ok(kp_map) = pose_est.infer_crops(&pose_jobs) {
                for ((cam_id, tid), kp) in kp_map {
                    let flags = self.pose_cls.classify(cam_id, tid, &kp);
                    let mut wrists = Vec::new();
                    for idx in [ibvap_inference::pose::L_WRIST, ibvap_inference::pose::R_WRIST] {
                        if kp[idx][2] > 0.0 {
                            wrists.push([kp[idx][0], kp[idx][1]]);
                        }
                    }
                    if !wrists.is_empty() {
                        wrists_by_cam_track.insert((cam_id, tid), wrists);
                    }
                    postures_by_cam.entry(cam_id).or_default().insert(tid, flags);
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
                if let Ok(hits) = weapon_det.detect_batch(&w_jobs, self.pass_no, now_s) {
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
                if let Ok(updated) = anpr.process_vehicles(&v_jobs, now_s) {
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
                if let Ok(classified) = vcls.classify_batch(&refs, now_s) {
                    for (k, vt) in classified {
                        self.anpr_writer.attach_vehicle_type(k.0, k.1, &vt);
                        self.vehicle_type_cache.insert(k, vt);
                    }
                }
            }
        }

        // Per-camera face recognition, geofence, behaviour, risk, watchlists, snapshots & harvester.
        let mut outputs = Vec::with_capacity(filtered_results.len());
        for res in filtered_results {
            let cam_id = res.cam_id;
            let Some(img) = frames.remove(&cam_id) else { continue };
            let (w, h) = img.dimensions();
            let (fw, fh) = (w as f32, h as f32);
            let jpeg = if self.encode_jpegs {
                fast_encode_jpeg(&img, self.jpeg_quality)
            } else {
                Vec::new()
            };

            let postures = postures_by_cam.remove(&cam_id).unwrap_or_default();
            let weapons = weapons_by_cam.remove(&cam_id).unwrap_or_default();
            let plates = plates_by_cam.remove(&cam_id).unwrap_or_default();

            let mut faces = Vec::new();
            if res.inferred {
                if let Some(face_eng) = self.models.face.as_mut() {
                    let persons: Vec<(i64, [f32; 4])> = res
                        .detections
                        .iter()
                        .filter(|d| d.class_id == 0)
                        .filter_map(|d| d.track_id.map(|t| (t, d.bbox)))
                        .collect();
                    if let Ok(captures) = face_eng.identify_persons(&img, &persons) {
                        for cap in captures {
                            if let Some(v) = self.person_arrivals.record(cam_id, cap.hit.person_track, now_s, Some(&cap.hit)) {
                                if let Some(rec) = self.face_writer.flush_verdict(&v) {
                                    self.face_writer.record(&rec);
                                }
                            }
                            let f_jpg = fast_encode_jpeg(&cap.face_crop, 88);
                            let p_jpg = cap.person_crop.as_ref().map(|p| fast_encode_jpeg(p, 85));
                            self.face_writer.offer_candidate(cam_id, cap.hit.person_track, &cap.hit, f_jpg, p_jpg, now_s);
                            faces.push(cap.hit);
                        }
                    }
                }
            }

            let fences = self.fences_by_cam.get(&cam_id).cloned().unwrap_or_default();
            let breaches = self.geofence.evaluate(cam_id, &fences, &res.detections, fw, fh, now_s);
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
                if !jpeg.is_empty() && self.snapshots.should_capture(cam_id, b.track_id, &b.event, now_s) {
                    if let Some(rec) = self.snapshots.capture_bytes(cam_id, &b.event, b.track_id, &b.fence_label, Some(&jpeg), None, now_s) {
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
                    if !jpeg.is_empty() && self.snapshots.should_capture(cam_id, wh.person_track, "weapon", now_s) {
                        if let Some(rec) = self.snapshots.capture_bytes(cam_id, "weapon", wh.person_track, &wh.cls_name, Some(&jpeg), None, now_s) {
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
                        let cat = if m.entry.kind == WatchlistKind::PlateBolo { "plate_bolo" } else { "plate_whitelist" };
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
                    if fh_item.on_watchlist || self.watchlists.match_face(mid, fh_item.matched_name.as_deref()).is_some() {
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
                            self.vehicle_arrivals.classify(cam_id, tid, now_s, has_plate),
                            ArrivalPhase::Arrival | ArrivalPhase::Followup
                        ) {
                            self.anpr_writer.capture_arrival(cam_id, tid, &jpeg, &d.label, now_s);
                        }
                    }
                }
            }
            self.vehicle_arrivals.prune(cam_id, &live_tids);
            self.person_arrivals.prune(cam_id, &live_tids, now_s);

            // Risk level transition alerting (High / Critical)
            let prev_lvl = self.last_risk_level.get(&cam_id).cloned().unwrap_or_else(|| "Normal".into());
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
                let thumb = image::imageops::resize(&img, 320, 180, image::imageops::FilterType::Nearest);
                let thumb_jpg = fast_encode_jpeg(&thumb, 70);
                let mname = self.model_name.clone();
                let _ = self.harvester.submit(cam_id, &res.detections, res.inferred, fw, fh, &jpeg, &thumb_jpg, &mname, now_s);
            }

            let mut vtypes_for_cam = HashMap::new();
            for d in &res.detections {
                if let Some(tid) = d.track_id {
                    if let Some(vt) = self.vehicle_type_cache.get(&(cam_id, tid)) {
                        vtypes_for_cam.insert(tid, vt.clone());
                    }
                }
            }

            let trails = self.mux.trails(cam_id, fw, fh);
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
        let store = Arc::new(EventStore::open(&tmp.join("events.db").to_string_lossy(), None).unwrap());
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
}
