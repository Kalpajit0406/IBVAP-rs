//! Phone WebSocket camera queue & adaptive uplink tuner (ports Python `ibvap/ws_capture.py`).
use crate::{fast_decode_jpeg, Frame, FrameSource};
use image::RgbImage;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

fn now_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UplinkProfile {
    pub level: u8,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub jpeg_quality: u8,
}

impl Default for UplinkProfile {
    fn default() -> Self {
        Self {
            level: 2,
            width: 960,
            height: 540,
            fps: 20,
            jpeg_quality: 75,
        }
    }
}

/// Adaptive phone camera upload ladder matching IBVAP `ws_capture.py`.
#[derive(Debug, Clone)]
pub struct UplinkTuner {
    ladder: [UplinkProfile; 4],
    pub enabled: bool,
    pub current_level: usize,
    last_change_s: f64,
    ewma_rtt_ms: f64,
}

impl Default for UplinkTuner {
    fn default() -> Self {
        Self {
            ladder: [
                UplinkProfile {
                    level: 0,
                    width: 480,
                    height: 270,
                    fps: 10,
                    jpeg_quality: 55,
                },
                UplinkProfile {
                    level: 1,
                    width: 640,
                    height: 360,
                    fps: 15,
                    jpeg_quality: 65,
                },
                UplinkProfile {
                    level: 2,
                    width: 960,
                    height: 540,
                    fps: 20,
                    jpeg_quality: 75,
                },
                UplinkProfile {
                    level: 3,
                    width: 1280,
                    height: 720,
                    fps: 24,
                    jpeg_quality: 82,
                },
            ],
            enabled: true,
            current_level: 2,
            last_change_s: now_s(),
            ewma_rtt_ms: 40.0,
        }
    }
}

impl UplinkTuner {
    pub fn current(&self) -> &UplinkProfile {
        &self.ladder[self.current_level.min(3)]
    }

    pub fn observe(&mut self, rtt_ms: f64, queue_depth: usize) -> bool {
        if !self.enabled {
            return false;
        }
        self.ewma_rtt_ms = 0.7 * self.ewma_rtt_ms + 0.3 * rtt_ms.clamp(1.0, 5000.0);
        let t = now_s();
        if t - self.last_change_s < 4.0 {
            return false;
        }
        if (self.ewma_rtt_ms > 220.0 || queue_depth > 3) && self.current_level > 0 {
            self.current_level -= 1;
            self.last_change_s = t;
            return true;
        }
        if self.ewma_rtt_ms < 75.0 && queue_depth == 0 && self.current_level < 3 {
            self.current_level += 1;
            self.last_change_s = t;
            return true;
        }
        false
    }
}

/// Camera is live only while its socket is open and frames are recent.
pub const STALE_AFTER: f64 = 3.0;

#[derive(Debug, Clone, Default)]
pub struct PhoneCamStats {
    pub frames_in: u64,
    pub decode_errors: u64,
    pub last_frame_ts: f64,
    pub width: u32,
    pub height: u32,
    pub connected: bool,
    pub socket_open: bool,
}

#[derive(Debug)]
struct Slot {
    latest: Option<Frame>,
    seq: u64,
    stats: PhoneCamStats,
    tuner: UplinkTuner,
    created_ts: f64,
}

/// Shared latest-frame store populated by `/ws/camera/{cam_id}` HTTP/WS handlers.
#[derive(Debug, Default, Clone)]
pub struct PhoneIngestHub {
    slots: Arc<Mutex<HashMap<i64, Slot>>>,
}

impl PhoneIngestHub {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_jpeg(&self, cam_id: i64, jpeg_bytes: &[u8]) -> Result<UplinkProfile, String> {
        let img = fast_decode_jpeg(jpeg_bytes)?;
        Ok(self.push_rgb(cam_id, img))
    }

    pub fn push_rgb(&self, cam_id: i64, img: RgbImage) -> UplinkProfile {
        let mut map = self.slots.lock().unwrap();
        let slot = map.entry(cam_id).or_insert_with(|| Slot {
            latest: None,
            seq: 0,
            stats: PhoneCamStats::default(),
            tuner: UplinkTuner::default(),
            created_ts: now_s(),
        });
        slot.seq += 1;
        slot.stats.frames_in += 1;
        slot.stats.last_frame_ts = now_s();
        slot.stats.width = img.width();
        slot.stats.height = img.height();
        slot.stats.connected = true;
        let q = usize::from(slot.latest.is_some());
        slot.tuner.observe(45.0, q);
        slot.latest = Some(Frame {
            cam_id,
            seq: slot.seq,
            image: img,
        });
        slot.tuner.current().clone()
    }

    pub fn record_decode_error(&self, cam_id: i64) {
        let mut map = self.slots.lock().unwrap();
        let slot = map.entry(cam_id).or_insert_with(|| Slot {
            latest: None,
            seq: 0,
            stats: PhoneCamStats::default(),
            tuner: UplinkTuner::default(),
            created_ts: now_s(),
        });
        slot.stats.decode_errors += 1;
    }

    pub fn set_connected(&self, cam_id: i64, connected: bool) {
        let mut map = self.slots.lock().unwrap();
        let slot = map.entry(cam_id).or_insert_with(|| Slot {
            latest: None,
            seq: 0,
            stats: PhoneCamStats::default(),
            tuner: UplinkTuner::default(),
            created_ts: now_s(),
        });
        slot.stats.socket_open = connected;
        if !connected {
            slot.stats.connected = false;
        }
    }

    pub fn tuner_snapshot(&self, cam_id: i64) -> UplinkProfile {
        let map = self.slots.lock().unwrap();
        map.get(&cam_id)
            .map(|s| s.tuner.current().clone())
            .unwrap_or_default()
    }

    pub fn set_tuner_enabled(&self, cam_id: i64, enabled: bool) {
        let mut map = self.slots.lock().unwrap();
        let slot = map.entry(cam_id).or_insert_with(|| Slot {
            latest: None,
            seq: 0,
            stats: PhoneCamStats::default(),
            tuner: UplinkTuner::default(),
            created_ts: now_s(),
        });
        slot.tuner.enabled = enabled;
    }

    pub fn set_tuner_level(&self, cam_id: i64, level: usize) -> UplinkProfile {
        let mut map = self.slots.lock().unwrap();
        let slot = map.entry(cam_id).or_insert_with(|| Slot {
            latest: None,
            seq: 0,
            stats: PhoneCamStats::default(),
            tuner: UplinkTuner::default(),
            created_ts: now_s(),
        });
        slot.tuner.current_level = level.min(3);
        slot.tuner.current().clone()
    }

    pub fn stats(&self, cam_id: i64) -> PhoneCamStats {
        let now = now_s();
        let map = self.slots.lock().unwrap();
        map.get(&cam_id)
            .map(|s| {
                let mut st = s.stats.clone();
                st.connected = st.socket_open
                    && st.last_frame_ts > 0.0
                    && (now - st.last_frame_ts) < STALE_AFTER;
                st
            })
            .unwrap_or_default()
    }

    pub fn take_latest(&self, cam_id: i64) -> Option<Frame> {
        let mut map = self.slots.lock().unwrap();
        map.get_mut(&cam_id).and_then(|s| s.latest.take())
    }

    /// Remove disconnected dynamic phone slots with no frames for `max_idle_s`.
    /// Matches Python `WebSocketCapture.STALE_AFTER` / 20 s prune. Returns removed count.
    pub fn prune_idle_phones(&self, max_idle_s: f64) -> usize {
        let now = now_s();
        let mut map = self.slots.lock().unwrap();
        let before = map.len();
        map.retain(|_, slot| {
            if slot.stats.socket_open {
                return true;
            }
            let last = if slot.stats.last_frame_ts > 0.0 {
                slot.stats.last_frame_ts
            } else {
                slot.created_ts
            };
            now - last <= max_idle_s
        });
        before - map.len()
    }
}

pub struct PhoneFrameSource {
    pub cam_id: i64,
    hub: PhoneIngestHub,
}

impl PhoneFrameSource {
    pub fn new(cam_id: i64, hub: PhoneIngestHub) -> Self {
        Self { cam_id, hub }
    }
}

impl FrameSource for PhoneFrameSource {
    fn next_frame(&mut self) -> Option<Frame> {
        self.hub.take_latest(self.cam_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fast_encode_jpeg;

    #[test]
    fn phone_hub_push_and_take() {
        let hub = PhoneIngestHub::new();
        let img = RgbImage::new(32, 24);
        let jpg = fast_encode_jpeg(&img, 80);
        let prof = hub.push_jpeg(3, &jpg).unwrap();
        assert_eq!(prof.width, 960);
        let mut src = PhoneFrameSource::new(3, hub.clone());
        let f = src.next_frame().unwrap();
        assert_eq!(f.cam_id, 3);
        assert_eq!(f.image.dimensions(), (32, 24));
        assert!(src.next_frame().is_none());
        hub.set_connected(3, true);
        assert!(hub.stats(3).socket_open);
        assert!(hub.stats(3).connected);
        hub.set_connected(3, false);
        assert!(!hub.stats(3).connected);
    }
}
