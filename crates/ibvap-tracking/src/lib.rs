//! ByteTrack-style two-stage IoU association (own implementation).
//! High-conf detections match first; low-conf detections then match
//! remaining tracks (the ByteTrack idea), instead of being discarded.
use ibvap_core::{iou, Detection, TrackTrail};
use std::collections::VecDeque;

const DEFAULT_TRAIL_LEN: usize = 32;

#[derive(Debug, Clone)]
struct Track {
    id: i64,
    bbox: [f32; 4],
    class_id: i64,
    label: String,
    conf: f32,
    missed: u32,
    vel: [f32; 2],
    history: VecDeque<[f32; 2]>,
}

fn ground_point(b: [f32; 4]) -> [f32; 2] {
    [(b[0] + b[2]) * 0.5, b[3]]
}

#[derive(Debug)]
pub struct Tracker {
    tracks: Vec<Track>,
    next_id: i64,
    pub high_conf: f32,
    pub match_iou: f32,
    pub max_missed: u32,
    pub max_trail: usize,
}
impl Default for Tracker {
    fn default() -> Self {
        Self {
            tracks: vec![],
            next_id: 1,
            high_conf: 0.5,
            match_iou: 0.3,
            max_missed: 30,
            max_trail: DEFAULT_TRAIL_LEN,
        }
    }
}
impl Tracker {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn active(&self) -> usize {
        self.tracks.len()
    }

    pub fn update(&mut self, mut dets: Vec<Detection>) -> Vec<Detection> {
        let mut matched_track = vec![false; self.tracks.len()];
        // two stages: high conf, then low conf
        for stage_high in [true, false] {
            for det in dets.iter_mut() {
                if det.track_id.is_some() {
                    continue;
                }
                if (det.conf >= self.high_conf) != stage_high {
                    continue;
                }
                let mut best: Option<(usize, f32)> = None;
                for (i, t) in self.tracks.iter().enumerate() {
                    if matched_track[i] || t.class_id != det.class_id {
                        continue;
                    }
                    let v = iou(t.bbox, det.bbox);
                    if v >= self.match_iou && best.map(|(_, bv)| v > bv).unwrap_or(true) {
                        best = Some((i, v));
                    }
                }
                if let Some((i, _)) = best {
                    matched_track[i] = true;
                    let t = &mut self.tracks[i];
                    let prev = ground_point(t.bbox);
                    let cur = ground_point(det.bbox);
                    let dx = cur[0] - prev[0];
                    let dy = cur[1] - prev[1];
                    t.vel = [0.6 * dx + 0.4 * t.vel[0], 0.6 * dy + 0.4 * t.vel[1]];
                    t.bbox = det.bbox;
                    t.conf = det.conf;
                    t.label = det.label.clone();
                    t.missed = 0;
                    t.history.push_back(cur);
                    while t.history.len() > self.max_trail.max(1) {
                        t.history.pop_front();
                    }
                    det.track_id = Some(t.id);
                }
            }
        }
        for (i, t) in self.tracks.iter_mut().enumerate() {
            if !matched_track[i] {
                t.missed += 1;
            }
        }
        self.tracks.retain(|t| t.missed <= self.max_missed);
        for det in dets.iter_mut() {
            if det.track_id.is_none() && det.conf >= self.high_conf {
                let id = self.next_id;
                self.next_id += 1;
                let mut history = VecDeque::with_capacity(self.max_trail.max(1));
                history.push_back(ground_point(det.bbox));
                self.tracks.push(Track {
                    id,
                    bbox: det.bbox,
                    class_id: det.class_id,
                    label: det.label.clone(),
                    conf: det.conf,
                    missed: 0,
                    vel: [0.0, 0.0],
                    history,
                });
                det.track_id = Some(id);
            }
        }
        dets
    }

    /// Carry active track boxes forward by one skipped-frame velocity step.
    /// Used on non-inferred frames (`AdaptiveSkip`) so live overlays track smoothly.
    pub fn carry_forward(&mut self, alpha: f32) -> Vec<Detection> {
        let a = alpha.clamp(0.0, 1.5);
        self.tracks
            .iter_mut()
            .filter(|t| t.missed <= 3)
            .map(|t| {
                let dx = t.vel[0] * a;
                let dy = t.vel[1] * a;
                t.bbox = [
                    t.bbox[0] + dx,
                    t.bbox[1] + dy,
                    t.bbox[2] + dx,
                    t.bbox[3] + dy,
                ];
                Detection {
                    class_id: t.class_id,
                    label: t.label.clone(),
                    conf: t.conf,
                    bbox: t.bbox,
                    track_id: Some(t.id),
                }
            })
            .collect()
    }

    pub fn trails(&self, frame_w: f32, frame_h: f32) -> Vec<TrackTrail> {
        let w = frame_w.max(1.0);
        let h = frame_h.max(1.0);
        self.tracks
            .iter()
            .filter(|t| t.missed <= 3 && !t.history.is_empty())
            .map(|t| TrackTrail {
                track_id: t.id,
                points: t
                    .history
                    .iter()
                    .map(|p| [(p[0] / w).clamp(0.0, 1.0), (p[1] / h).clamp(0.0, 1.0)])
                    .collect(),
            })
            .collect()
    }

    pub fn velocity_of(&self, track_id: i64) -> Option<[f32; 2]> {
        self.tracks.iter().find(|t| t.id == track_id).map(|t| t.vel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn det(conf: f32, x: f32) -> Detection {
        Detection {
            class_id: 0,
            label: "person".into(),
            conf,
            bbox: [x, 0., x + 50., 100.],
            track_id: None,
        }
    }
    #[test]
    fn stable_id_across_frames() {
        let mut t = Tracker::new();
        let a = t.update(vec![det(0.9, 0.)]);
        let b = t.update(vec![det(0.9, 5.)]);
        assert_eq!(a[0].track_id, b[0].track_id);
        assert!(a[0].track_id.is_some());
    }
    #[test]
    fn low_conf_keeps_track_but_never_spawns() {
        let mut t = Tracker::new();
        let a = t.update(vec![det(0.9, 0.)]);
        let b = t.update(vec![det(0.2, 4.)]);
        assert_eq!(a[0].track_id, b[0].track_id);
        let mut t2 = Tracker::new();
        let c = t2.update(vec![det(0.2, 0.)]);
        assert_eq!(c[0].track_id, None);
    }
    #[test]
    fn track_expires() {
        let mut t = Tracker::new();
        t.max_missed = 2;
        t.update(vec![det(0.9, 0.)]);
        for _ in 0..3 {
            t.update(vec![]);
        }
        assert_eq!(t.active(), 0);
    }
    #[test]
    fn trails_and_velocity_carry_forward() {
        let mut t = Tracker::new();
        t.max_trail = 4;
        let a = t.update(vec![det(0.9, 100.)]);
        let tid = a[0].track_id.unwrap();
        let _ = t.update(vec![det(0.9, 110.)]);
        let trails = t.trails(1000.0, 500.0);
        assert_eq!(trails.len(), 1);
        assert_eq!(trails[0].track_id, tid);
        assert_eq!(trails[0].points.len(), 2);
        let carried = t.carry_forward(1.0);
        assert_eq!(carried.len(), 1);
        assert!(carried[0].bbox[0] > 110.0);
        assert!(t.velocity_of(tid).unwrap()[0] > 0.0);
    }
}
