
//! Shared types for IBVAP-rs. No HTTP, no inference, no capture types here.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, thiserror::Error)]
pub enum CoreError {
    #[error("config parse: {0}")] Config(String),
    #[error("io: {0}")] Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Detection {
    pub class_id: i64,
    pub label: String,
    pub conf: f32,
    /// xyxy in pixels of the source frame.
    pub bbox: [f32; 4],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub track_id: Option<i64>,
}

impl Detection {
    pub fn center(&self) -> (f32, f32) {
        ((self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0)
    }
}

pub fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let x1 = a[0].max(b[0]); let y1 = a[1].max(b[1]);
    let x2 = a[2].min(b[2]); let y2 = a[3].min(b[3]);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let area = |r: [f32; 4]| (r[2] - r[0]).max(0.0) * (r[3] - r[1]).max(0.0);
    let union = area(a) + area(b) - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

/// Letterbox transform matching ultralytics preprocessing (pad 114 grey).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Letterbox { pub scale: f32, pub pad_x: f32, pub pad_y: f32, pub size: u32 }
impl Letterbox {
    pub fn new(src_w: u32, src_h: u32, size: u32) -> Self {
        let scale = (size as f32 / src_w as f32).min(size as f32 / src_h as f32);
        let nw = (src_w as f32 * scale).round();
        let nh = (src_h as f32 * scale).round();
        Self { scale, pad_x: (size as f32 - nw) / 2.0, pad_y: (size as f32 - nh) / 2.0, size }
    }
    /// Model-space xyxy -> source-space xyxy, clamped.
    pub fn unmap(&self, b: [f32; 4], src_w: u32, src_h: u32) -> [f32; 4] {
        let f = |v: f32, pad: f32, max: u32| ((v - pad) / self.scale).clamp(0.0, max as f32);
        [f(b[0], self.pad_x, src_w), f(b[1], self.pad_y, src_h),
         f(b[2], self.pad_x, src_w), f(b[3], self.pad_y, src_h)]
    }
}

/// Virtual fence. CRITICAL: POST /api/fences replaces the WHOLE set, so
/// unknown keys must round-trip or every save erases them (Dart trap).
/// Field set mirrors `lib/models/fence.dart` (`Fence`) 1:1; `extra` holds
/// every key this struct does not manage (server-owned `created_at`, future
/// backend fields) and is written back untouched.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Fence {
    #[serde(default)] pub id: String,
    #[serde(default)] pub cam_id: i64,
    #[serde(default = "default_kind")] pub kind: String,
    #[serde(default)] pub points: Vec<[f64; 2]>,
    #[serde(default = "default_direction")] pub direction: String,
    #[serde(default = "default_targets")] pub targets: Vec<String>,
    #[serde(default)] pub label: String,
    #[serde(default = "default_true")] pub enabled: bool,
    #[serde(default = "default_severity")] pub severity: String,
    #[serde(default)] pub loiter_after_s: f64,
    #[serde(default)] pub armed_from: String,
    #[serde(default)] pub armed_to: String,
    #[serde(default)] pub inbound: String,
    #[serde(default)] pub follow_window_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at: Option<f64>,
    #[serde(flatten)] pub extra: BTreeMap<String, serde_json::Value>,
}
fn default_kind() -> String { "polygon".into() }
fn default_direction() -> String { "both".into() }
fn default_targets() -> Vec<String> { vec!["any".into()] }
fn default_severity() -> String { "Critical".into() }
fn default_true() -> bool { true }

pub const FENCE_SEVERITIES: &[&str] = &["Info", "Low", "Medium", "High", "Critical"];
pub const FENCE_TARGETS: &[&str] = &["person", "vehicle", "any"];
pub const FENCE_DIRECTIONS: &[&str] = &["a2b", "b2a", "both"];
pub const FENCE_INBOUND: &[&str] = &["", "a2b", "b2a"];
pub const MAX_LOITER_S: f64 = 86400.0;
pub const MAX_FOLLOW_S: f64 = 600.0;

fn is_hhmm(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 5 && b[2] == b':'
        && (b[0] == b'0' || b[0] == b'1') && b[1].is_ascii_digit()
        && b[3].is_ascii_digit() && b[4].is_ascii_digit()
        && b[3] <= b'5'
}

/// Port of `GeoFenceEngine.validate` + `_validate_settings` from
/// `backend/app/ibvap/geofence.py`. Returns human-readable errors; empty means
/// the fence set is usable. Used by POST /api/fences before persisting.
pub fn validate_fences(raw: &serde_json::Value) -> Vec<String> {
    let Some(arr) = raw.as_array() else { return vec!["fences must be a list".into()] };
    let mut errs = Vec::new();
    for (i, r) in arr.iter().enumerate() {
        let p = format!("fence[{i}]");
        let Some(o) = r.as_object() else { errs.push(format!("{p}: not an object")); continue; };
        let kind = o.get("kind").and_then(|v| v.as_str()).unwrap_or("");
        if kind != "polygon" && kind != "line" {
            errs.push(format!("{p}: kind must be one of [\"line\", \"polygon\"]"));
        }
        let pts = o.get("points").and_then(|v| v.as_array());
        let ok_pts = pts.map(|a| a.iter().all(|q| q.as_array().map(|p| p.len() == 2
                && p.iter().all(|v| v.as_f64().map(|f| (0.0..=1.0).contains(&f)).unwrap_or(false)))
                .unwrap_or(false))).unwrap_or(false);
        if !ok_pts {
            errs.push(format!("{p}: points must be a list of [x,y] with 0<=x,y<=1"));
        } else {
            let n = pts.map(|a| a.len()).unwrap_or(0);
            if kind == "polygon" && n < 3 {
                errs.push(format!("{p}: a polygon needs at least 3 points"));
            } else if kind == "line" && n < 2 {
                errs.push(format!("{p}: a line needs at least 2 points"));
            }
        }
        if let Some(d) = o.get("direction") {
            if !d.as_str().map(|s| FENCE_DIRECTIONS.contains(&s)).unwrap_or(false) {
                errs.push(format!("{p}: direction must be one of [\"a2b\", \"b2a\", \"both\"]"));
            }
        }
        if let Some(t) = o.get("targets") {
            let ok = t.as_array().map(|a| a.iter().all(|v| v.as_str()
                    .map(|s| FENCE_TARGETS.contains(&s)).unwrap_or(false))).unwrap_or(false);
            if !ok {
                errs.push(format!("{p}: targets must be a subset of [\"any\", \"person\", \"vehicle\"]"));
            }
        }
        // cam_id must be an integer (numbers like 1.5 and non-numbers are rejected).
        if let Some(c) = o.get("cam_id") {
            let ok = c.as_i64().is_some()
                || c.as_f64().map(|f| f.fract() == 0.0).unwrap_or(false);
            if !ok { errs.push(format!("{p}: cam_id must be an integer")); }
        } else {
            errs.push(format!("{p}: cam_id must be an integer"));
        }
        // _validate_settings: absent and JSON null both mean "unset".
        match o.get("severity") {
            None | Some(serde_json::Value::Null) => {}
            Some(v) => if !v.as_str().map(|s| FENCE_SEVERITIES.contains(&s)).unwrap_or(false) {
                errs.push(format!("{p}: severity must be one of {FENCE_SEVERITIES:?}"));
            },
        }
        let num = |v: &serde_json::Value| -> Option<f64> {
            if v.is_boolean() { None } else { v.as_f64() }
        };
        match o.get("loiter_after_s") {
            None | Some(serde_json::Value::Null) => {}
            Some(v) => if !num(v).map(|f| (0.0..=MAX_LOITER_S).contains(&f)).unwrap_or(false) {
                errs.push(format!("{p}: loiter_after_s must be a number of seconds between 0 and {}", MAX_LOITER_S as i64));
            },
        }
        let str_or_empty = |k: &str| o.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
        let frm = str_or_empty("armed_from");
        let to = str_or_empty("armed_to");
        for (name, val) in [("armed_from", &frm), ("armed_to", &to)] {
            if let Some(v) = o.get(name) {
                if !v.is_null() && !v.is_string() {
                    errs.push(format!("{p}: {name} must be a 24-hour HH:MM time"));
                } else if !val.is_empty() && !is_hhmm(val) {
                    errs.push(format!("{p}: {name} must be a 24-hour HH:MM time"));
                }
            }
        }
        if frm.is_empty() != to.is_empty() {
            errs.push(format!("{p}: armed_from and armed_to must be set together"));
        }
        match o.get("inbound") {
            None | Some(serde_json::Value::Null) => {}
            Some(v) => if !v.as_str().map(|s| FENCE_INBOUND.contains(&s)).unwrap_or(false) {
                errs.push(format!("{p}: inbound must be one of [\"\", \"a2b\", \"b2a\"]"));
            },
        }
        match o.get("follow_window_s") {
            None | Some(serde_json::Value::Null) => {}
            Some(v) => if !num(v).map(|f| (0.0..=MAX_FOLLOW_S).contains(&f)).unwrap_or(false) {
                errs.push(format!("{p}: follow_window_s must be a number of seconds between 0 and {}", MAX_FOLLOW_S as i64));
            },
        }
    }
    errs
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FenceFile {
    #[serde(default)] pub fences: Vec<Fence>,
    #[serde(flatten)] pub extra: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEntry {
    pub name: String,
    #[serde(default)] pub weights: String,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub label: Option<String>,
    #[serde(flatten)] pub extra: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Event {
    pub id: String,
    pub cam_id: i64,
    pub kind: String,
    pub ts: f64,
    #[serde(default)] pub acked: bool,
    #[serde(flatten)] pub extra: BTreeMap<String, serde_json::Value>,
}

/// Same config.yaml as the Python backend. Unknown keys preserved in `raw`.
#[derive(Debug, Clone)]
pub struct Config { pub raw: serde_yaml::Value }
impl Config {
    pub fn load(path: &std::path::Path) -> Result<Self, CoreError> {
        let text = std::fs::read_to_string(path)?;
        let raw: serde_yaml::Value =
            serde_yaml::from_str(&text).map_err(|e| CoreError::Config(e.to_string()))?;
        Ok(Self { raw })
    }
    pub fn sections(&self) -> Vec<String> {
        self.raw.as_mapping().map(|m| m.keys()
            .filter_map(|k| k.as_str().map(str::to_string)).collect()).unwrap_or_default()
    }
    pub fn get_path(&self, path: &[&str]) -> Option<&serde_yaml::Value> {
        let mut cur = &self.raw;
        for p in path { cur = cur.get(*p)?; }
        Some(cur)
    }
    pub fn f64_path(&self, path: &[&str], default: f64) -> f64 {
        self.get_path(path).and_then(|v| v.as_f64()).unwrap_or(default)
    }
    pub fn str_path(&self, path: &[&str], default: &str) -> String {
        self.get_path(path).and_then(|v| v.as_str()).unwrap_or(default).to_string()
    }
}

/// Per-class confidence floors from config model section (detector.py):
/// person 0.30, vehicle 0.40, generic 0.40; classes [0,2,3,5,7].
pub fn conf_floor(class_id: i64, cfg: Option<&Config>) -> f32 {
    let (person, vehicle, generic) = match cfg {
        Some(c) => (c.f64_path(&["model","person_conf"], 0.30) as f32,
                    c.f64_path(&["model","vehicle_conf"], 0.40) as f32,
                    c.f64_path(&["model","conf"], 0.40) as f32),
        None => (0.30, 0.40, 0.40),
    };
    match class_id { 0 => person, 2 | 3 | 5 | 7 => vehicle, _ => generic }
}
pub const COCO_LABELS: &[(i64, &str)] = &[(0,"person"),(2,"car"),(3,"motorcycle"),(5,"bus"),(7,"truck")];
pub fn label_for(class_id: i64) -> String {
    COCO_LABELS.iter().find(|(i,_)| *i == class_id).map(|(_,l)| l.to_string())
        .unwrap_or_else(|| format!("class{class_id}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fence_unknown_keys_round_trip() {
        let src = r#"{"id":"f1","cam_id":0,"kind":"line","points":[[0.1,0.2],[0.9,0.8]],
          "direction":"both","targets":["any"],"label":"Gate","enabled":true,
          "future_field":{"nested":[1,2]},"another":"keep-me"}"#;
        let f: Fence = serde_json::from_str(src).unwrap();
        let out = serde_json::to_value(&f).unwrap();
        assert_eq!(out["future_field"]["nested"][1], 2);
        assert_eq!(out["another"], "keep-me");
        assert_eq!(out["label"], "Gate");
    }
    #[test]
    fn fence_file_round_trip() {
        let src = r#"{"_comment":"x","fences":[{"id":"a","points":[],"targets":[],"label":"","enabled":true,"zzz":1}]}"#;
        let ff: FenceFile = serde_json::from_str(src).unwrap();
        let out = serde_json::to_value(&ff).unwrap();
        assert_eq!(out["_comment"], "x");
        assert_eq!(out["fences"][0]["zzz"], 1);
    }
    #[test]
    fn iou_and_letterbox() {
        assert!((iou([0.,0.,10.,10.],[0.,0.,10.,10.]) - 1.0).abs() < 1e-6);
        assert_eq!(iou([0.,0.,1.,1.],[5.,5.,6.,6.]), 0.0);
        let lb = Letterbox::new(1280, 720, 640);
        assert!((lb.scale - 0.5).abs() < 1e-6);
        let b = lb.unmap([320., 320., 640., 500.], 1280, 720);
        assert!((b[0] - 640.).abs() < 1.0 && (b[2] - 1280.).abs() < 1.0);
    }
    #[test]
    fn conf_floors() {
        assert_eq!(conf_floor(0, None), 0.30);
        assert_eq!(conf_floor(2, None), 0.40);
    }
}
