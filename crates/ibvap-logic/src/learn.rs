//! Continuous-learning candidate harvester (`learn.py` parity).
//! Writes stable high-confidence detections into `data/learning/{frames,labels,thumbs,manifest.jsonl}`.
use ibvap_core::{Config, Detection};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};

pub fn to_yolo_line(cls: i64, bbox: [f32; 4], w: f32, h: f32) -> String {
    let w = w.max(1.0);
    let h = h.max(1.0);
    let cx = ((bbox[0] + bbox[2]) * 0.5 / w).clamp(0.0, 1.0);
    let cy = ((bbox[1] + bbox[3]) * 0.5 / h).clamp(0.0, 1.0);
    let bw = ((bbox[2] - bbox[0]) / w).clamp(0.0, 1.0);
    let bh = ((bbox[3] - bbox[1]) / h).clamp(0.0, 1.0);
    format!("{cls} {cx:.6} {cy:.6} {bw:.6} {bh:.6}\n")
}

pub struct Harvester {
    pub enabled: bool,
    pub root: PathBuf,
    pub min_conf: f32,
    pub min_track_frames: u32,
    pub ambiguous_conf: f32,
    pub rate_limit_s: f64,
    pub max_pool: usize,
    pub classes: HashSet<i64>,
    seen: HashMap<(i64, i64), u32>,
    last_grab: HashMap<i64, f64>,
    pub harvested_total: u64,
    pub skipped_ambiguous: u64,
    seq: u64,
}

impl Harvester {
    /// Count reviewed/pending candidates from the pool manifest and verdict log.
    /// Returns `(kept, pending)`; unreviewed manifest ids are pending.
    pub fn pool_counts(&self) -> (u64, u64) {
        let mut ids: HashSet<String> = HashSet::new();
        if let Ok(text) = std::fs::read_to_string(self.root.join("manifest.jsonl")) {
            for line in text.lines() {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                    if let Some(id) = v.get("id").and_then(|x| x.as_str()) {
                        ids.insert(id.to_string());
                    }
                }
            }
        }
        let mut verdicts: HashMap<String, String> = HashMap::new();
        if let Ok(text) = std::fs::read_to_string(self.root.join("verdicts.jsonl")) {
            for line in text.lines() {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                    if let (Some(id), Some(verdict)) = (
                        v.get("id").and_then(|x| x.as_str()),
                        v.get("verdict").and_then(|x| x.as_str()),
                    ) {
                        if matches!(verdict, "keep" | "drop" | "background") {
                            verdicts.insert(id.to_string(), verdict.to_string());
                        }
                    }
                }
            }
        }
        let kept = verdicts.values().filter(|v| v.as_str() == "keep").count() as u64;
        let pending = ids
            .iter()
            .filter(|id| !verdicts.contains_key(id.as_str()))
            .count() as u64;
        (kept, pending)
    }

    pub fn from_config(cfg: Option<&Config>, default_pool: &Path) -> Self {
        let root = cfg
            .map(|c| {
                PathBuf::from(c.str_path(
                    &["learning", "paths", "pool"],
                    &default_pool.to_string_lossy(),
                ))
            })
            .unwrap_or_else(|| default_pool.to_path_buf());
        let enabled = cfg
            .map(|c| c.bool_path(&["learning", "enabled"], true))
            .unwrap_or(true);
        if enabled {
            for sub in ["frames", "labels", "thumbs", "plates", "weapons"] {
                let _ = std::fs::create_dir_all(root.join(sub));
            }
        }
        let cls_list = cfg
            .map(|c| c.i64_list_path(&["learning", "harvest", "classes"]))
            .unwrap_or_default();
        let classes: HashSet<i64> = if cls_list.is_empty() {
            [0, 2, 3, 5, 7].into_iter().collect()
        } else {
            cls_list.into_iter().collect()
        };
        Self {
            enabled,
            root,
            min_conf: cfg
                .map(|c| c.f64_path(&["learning", "harvest", "min_conf"], 0.55) as f32)
                .unwrap_or(0.55),
            min_track_frames: (cfg
                .map(|c| c.usize_path(&["learning", "harvest", "min_track_frames"], 5))
                .unwrap_or(5) as u32)
                .max(1),
            ambiguous_conf: cfg
                .map(|c| c.f64_path(&["learning", "harvest", "ambiguous_conf"], 0.25) as f32)
                .unwrap_or(0.25),
            rate_limit_s: cfg
                .map(|c| c.f64_path(&["learning", "harvest", "per_cam_rate_limit_s"], 3.0))
                .unwrap_or(3.0),
            max_pool: cfg
                .map(|c| c.usize_path(&["learning", "harvest", "max_pool"], 5000))
                .unwrap_or(5000),
            classes,
            seen: HashMap::new(),
            last_grab: HashMap::new(),
            harvested_total: 0,
            skipped_ambiguous: 0,
            seq: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit(
        &mut self,
        cam_id: i64,
        dets: &[Detection],
        inferred: bool,
        w: f32,
        h: f32,
        jpg_bytes: &[u8],
        thumb_bytes: &[u8],
        model_name: &str,
        now_s: f64,
    ) -> Option<String> {
        if !self.enabled || !inferred || jpg_bytes.is_empty() {
            return None;
        }
        let mut live = HashSet::new();
        for d in dets {
            if let Some(tid) = d.track_id {
                live.insert(tid);
                *self.seen.entry((cam_id, tid)).or_insert(0) += 1;
            }
        }
        self.seen
            .retain(|&(c, t), _| c != cam_id || live.contains(&t));

        let mut rows = String::new();
        let mut mrows = Vec::new();
        let mut any_ambiguous = false;
        for d in dets {
            if !self.classes.contains(&d.class_id) {
                continue;
            }
            if d.conf >= self.ambiguous_conf && d.conf < self.min_conf {
                any_ambiguous = true;
            }
            let stable = d.track_id.is_some_and(|t| {
                self.seen.get(&(cam_id, t)).copied().unwrap_or(0) >= self.min_track_frames
            });
            if d.conf >= self.min_conf && stable {
                rows.push_str(&to_yolo_line(d.class_id, d.bbox, w, h));
                let cx = ((d.bbox[0] + d.bbox[2]) * 0.5 / w.max(1.0)).clamp(0.0, 1.0);
                let cy = ((d.bbox[1] + d.bbox[3]) * 0.5 / h.max(1.0)).clamp(0.0, 1.0);
                let bw = ((d.bbox[2] - d.bbox[0]) / w.max(1.0)).clamp(0.0, 1.0);
                let bh = ((d.bbox[3] - d.bbox[1]) / h.max(1.0)).clamp(0.0, 1.0);
                mrows.push(serde_json::json!({
                    "cls": d.class_id,
                    "conf": (d.conf * 1000.0).round() / 1000.0,
                    "track_stable": true,
                    "track_id": d.track_id.unwrap_or(-1),
                    "xywhn": [cx, cy, bw, bh],
                }));
            }
        }
        if rows.is_empty() || any_ambiguous {
            if any_ambiguous {
                self.skipped_ambiguous += 1;
            }
            return None;
        }
        if let Some(&last) = self.last_grab.get(&cam_id) {
            if now_s - last < self.rate_limit_s {
                return None;
            }
        }
        if self.harvested_total as usize >= self.max_pool {
            return None;
        }
        self.last_grab.insert(cam_id, now_s);
        self.seq += 1;
        let id = format!(
            "h_{:04x}{:04x}",
            std::process::id() & 0xFFFF,
            self.seq & 0xFFFF
        );
        std::fs::write(
            self.root.join("frames").join(format!("{id}.jpg")),
            jpg_bytes,
        )
        .ok()?;
        std::fs::write(self.root.join("labels").join(format!("{id}.txt")), rows).ok()?;
        if !thumb_bytes.is_empty() {
            let _ = std::fs::write(
                self.root.join("thumbs").join(format!("{id}.jpg")),
                thumb_bytes,
            );
        }
        let meta = serde_json::json!({
            "id": id,
            "source": "cam",
            "cam_id": cam_id,
            "ts": (now_s * 100.0).round() / 100.0,
            "wh": [w as i64, h as i64],
            "boxes": mrows,
            "model": model_name,
        });
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.root.join("manifest.jsonl"))
        {
            let _ = writeln!(f, "{meta}");
        }
        self.harvested_total += 1;
        Some(id)
    }
}
