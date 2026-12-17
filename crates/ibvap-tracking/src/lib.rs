
//! ByteTrack-style two-stage IoU association (own implementation).
//! High-conf detections match first; low-conf detections then match
//! remaining tracks (the ByteTrack idea), instead of being discarded.
use ibvap_core::{iou, Detection};

#[derive(Debug, Clone)]
struct Track { id: i64, bbox: [f32; 4], class_id: i64, missed: u32 }

#[derive(Debug)]
pub struct Tracker {
    tracks: Vec<Track>,
    next_id: i64,
    pub high_conf: f32,
    pub match_iou: f32,
    pub max_missed: u32,
}
impl Default for Tracker {
    fn default() -> Self { Self { tracks: vec![], next_id: 1, high_conf: 0.5, match_iou: 0.3, max_missed: 30 } }
}
impl Tracker {
    pub fn new() -> Self { Self::default() }
    pub fn active(&self) -> usize { self.tracks.len() }

    pub fn update(&mut self, mut dets: Vec<Detection>) -> Vec<Detection> {
        let mut matched_track = vec![false; self.tracks.len()];
        // two stages: high conf, then low conf
        for stage_high in [true, false] {
            for det in dets.iter_mut() {
                if det.track_id.is_some() { continue; }
                if (det.conf >= self.high_conf) != stage_high { continue; }
                let mut best: Option<(usize, f32)> = None;
                for (i, t) in self.tracks.iter().enumerate() {
                    if matched_track[i] || t.class_id != det.class_id { continue; }
                    let v = iou(t.bbox, det.bbox);
                    if v >= self.match_iou && best.map(|(_, bv)| v > bv).unwrap_or(true) {
                        best = Some((i, v));
                    }
                }
                if let Some((i, _)) = best {
                    matched_track[i] = true;
                    self.tracks[i].bbox = det.bbox;
                    self.tracks[i].missed = 0;
                    det.track_id = Some(self.tracks[i].id);
                }
            }
        }
        for (i, t) in self.tracks.iter_mut().enumerate() {
            if !matched_track[i] { t.missed += 1; }
        }
        self.tracks.retain(|t| t.missed <= self.max_missed);
        for det in dets.iter_mut() {
            if det.track_id.is_none() && det.conf >= self.high_conf {
                let id = self.next_id; self.next_id += 1;
                self.tracks.push(Track { id, bbox: det.bbox, class_id: det.class_id, missed: 0 });
                det.track_id = Some(id);
            }
        }
        dets
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn det(conf: f32, x: f32) -> Detection {
        Detection { class_id: 0, label: "person".into(), conf, bbox: [x, 0., x + 50., 100.], track_id: None }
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
        let mut t = Tracker::new(); t.max_missed = 2;
        t.update(vec![det(0.9, 0.)]);
        for _ in 0..3 { t.update(vec![]); }
        assert_eq!(t.active(), 0);
    }
}
