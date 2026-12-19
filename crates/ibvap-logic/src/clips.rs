//! 10s pre- and 10s post-incident video clip ring buffer & pure-Rust ISO BMFF MP4 muxer.
//!
//! Stores per-camera compressed H.264 Annex-B packets in a rolling memory buffer.
//! When an incident triggers (`breach`, `weapon`, `criminal`, `plate_bolo`), captures
//! from the earliest IDR keyframe >= `pre_s` prior to trigger through `post_s` after
//! trigger, muxing directly to a standard `.mp4` (`ftyp` + `mdat` + `moov`/`avc1`/`avcC`).
use crate::sha256_hex;
use ibvap_core::IncidentClip;
use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct H264Packet {
    pub ts_s: f64,
    pub is_keyframe: bool,
    pub width: u32,
    pub height: u32,
    pub annex_b: Vec<u8>,
}

#[derive(Debug)]
struct ActiveClip {
    event_id: String,
    cam_id: i64,
    trigger_ts: f64,
    deadline_ts: f64,
    reason: String,
    severity: String,
    width: u32,
    height: u32,
    packets: Vec<H264Packet>,
}

pub struct ClipRecorder {
    pub enabled: bool,
    pub dir: PathBuf,
    pub pre_s: f64,
    pub post_s: f64,
    pub cooldown_s: f64,
    rings: HashMap<i64, VecDeque<H264Packet>>,
    active: Vec<ActiveClip>,
    last_trigger: HashMap<(i64, String), f64>,
    pub clips_written: u64,
}

impl ClipRecorder {
    pub fn new(dir: impl Into<PathBuf>, pre_s: f64, post_s: f64, enabled: bool) -> Self {
        let dir = dir.into();
        if enabled {
            let _ = std::fs::create_dir_all(&dir);
        }
        Self {
            enabled,
            dir,
            pre_s: pre_s.max(1.0),
            post_s: post_s.max(1.0),
            cooldown_s: 15.0,
            rings: HashMap::new(),
            active: Vec::new(),
            last_trigger: HashMap::new(),
            clips_written: 0,
        }
    }

    pub fn push_packet(&mut self, cam_id: i64, pkt: H264Packet) -> Vec<IncidentClip> {
        if !self.enabled || pkt.annex_b.is_empty() {
            return Vec::new();
        }
        let ring = self.rings.entry(cam_id).or_default();
        ring.push_back(pkt.clone());
        // Keep >= pre_s + 4s, pruning only up to an IDR keyframe so playback always starts clean.
        let keep_since = pkt.ts_s - (self.pre_s + 4.0);
        while ring.len() > 2 && ring.front().is_some_and(|f| f.ts_s < keep_since) {
            if ring
                .get(1)
                .is_some_and(|next| next.is_keyframe || next.ts_s < keep_since)
            {
                ring.pop_front();
            } else {
                break;
            }
        }

        let mut finished = Vec::new();
        let mut i = 0;
        while i < self.active.len() {
            if self.active[i].cam_id == cam_id {
                self.active[i].packets.push(pkt.clone());
                if pkt.ts_s >= self.active[i].deadline_ts {
                    let job = self.active.swap_remove(i);
                    if let Some(clip) = self.finalize_job(job) {
                        finished.push(clip);
                    }
                    continue;
                }
            }
            i += 1;
        }
        finished
    }

    pub fn trigger(
        &mut self,
        cam_id: i64,
        event_id: &str,
        reason: &str,
        severity: &str,
        now_s: f64,
    ) -> bool {
        if !self.enabled {
            return false;
        }
        let key = (cam_id, reason.to_string());
        if let Some(&prev) = self.last_trigger.get(&key) {
            if now_s - prev < self.cooldown_s {
                return false;
            }
        }
        let Some(ring) = self.rings.get(&cam_id) else {
            return false;
        };
        if ring.is_empty() {
            return false;
        }
        self.last_trigger.insert(key, now_s);
        let want_start = now_s - self.pre_s;
        let start_idx = ring
            .iter()
            .rposition(|p| p.is_keyframe && p.ts_s <= want_start)
            .or_else(|| ring.iter().position(|p| p.is_keyframe))
            .unwrap_or(0);
        let packets: Vec<H264Packet> = ring.iter().skip(start_idx).cloned().collect();
        let (w, h) = packets
            .first()
            .map(|p| (p.width.max(2), p.height.max(2)))
            .unwrap_or((1280, 720));
        self.active.push(ActiveClip {
            event_id: event_id.to_string(),
            cam_id,
            trigger_ts: now_s,
            deadline_ts: now_s + self.post_s,
            reason: reason.to_string(),
            severity: severity.to_string(),
            width: w,
            height: h,
            packets,
        });
        true
    }

    pub fn flush_all(&mut self) -> Vec<IncidentClip> {
        let jobs = std::mem::take(&mut self.active);
        jobs.into_iter()
            .filter_map(|j| self.finalize_job(j))
            .collect()
    }

    fn finalize_job(&mut self, job: ActiveClip) -> Option<IncidentClip> {
        let mp4 = mux_h264_mp4(&job.packets, job.width, job.height)?;
        let cam_dir = self.dir.join(job.cam_id.to_string());
        std::fs::create_dir_all(&cam_dir).ok()?;
        let safe_reason: String = job
            .reason
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let safe_eid: String = job
            .event_id
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .take(12)
            .collect();
        let fname = format!(
            "{}_{}_{}.mp4",
            stamp_utc(job.trigger_ts),
            safe_reason,
            safe_eid
        );
        let path = cam_dir.join(&fname);
        std::fs::write(&path, &mp4).ok()?;
        let sha = sha256_hex(&mp4);
        let dur = job
            .packets
            .last()
            .zip(job.packets.first())
            .map(|(l, f)| (l.ts_s - f.ts_s).max(0.1))
            .unwrap_or(self.pre_s + self.post_s);
        let rel = format!("{}/{}", job.cam_id, fname);
        let clip = IncidentClip {
            event_id: job.event_id,
            cam_id: job.cam_id,
            ts: job.trigger_ts,
            reason: job.reason,
            severity: job.severity,
            file: rel,
            duration_s: (dur * 100.0).round() / 100.0,
            pre_s: self.pre_s,
            post_s: self.post_s,
            sha256: Some(sha),
            ev_hash: None,
        };
        let idx = cam_dir.join("index.jsonl");
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(idx)
        {
            let _ = writeln!(f, "{}", serde_json::to_string(&clip).unwrap_or_default());
        }
        self.clips_written += 1;
        Some(clip)
    }
}

pub fn list_clips(dir: &Path, cam_id: Option<i64>, limit: usize) -> Vec<IncidentClip> {
    let mut rows = Vec::new();
    let dirs: Vec<PathBuf> = match cam_id {
        Some(c) => vec![dir.join(c.to_string())],
        None => std::fs::read_dir(dir)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .collect(),
    };
    for d in dirs {
        let Ok(text) = std::fs::read_to_string(d.join("index.jsonl")) else {
            continue;
        };
        for ln in text.lines().filter(|l| !l.trim().is_empty()) {
            if let Ok(c) = serde_json::from_str::<IncidentClip>(ln) {
                rows.push(c);
            }
        }
    }
    rows.sort_by(|a, b| b.ts.partial_cmp(&a.ts).unwrap_or(std::cmp::Ordering::Equal));
    rows.truncate(limit);
    rows
}

fn stamp_utc(ts: f64) -> String {
    let secs = ts.floor() as i64;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (h, mi, s) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}{m:02}{d:02}_{h:02}{mi:02}{s:02}")
}

/// Split H.264 Annex-B byte stream into individual NAL units (without start codes).
pub fn split_annex_b(data: &[u8]) -> Vec<&[u8]> {
    let mut nals = Vec::new();
    let mut i = 0;
    let mut start: Option<usize> = None;
    while i + 2 < data.len() {
        let sc_len = if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            Some(3)
        } else if i + 3 < data.len()
            && data[i] == 0
            && data[i + 1] == 0
            && data[i + 2] == 0
            && data[i + 3] == 1
        {
            Some(4)
        } else {
            None
        };
        if let Some(len) = sc_len {
            if let Some(s) = start {
                if i > s {
                    nals.push(&data[s..i]);
                }
            }
            i += len;
            start = Some(i);
        } else {
            i += 1;
        }
    }
    if let Some(s) = start {
        if s < data.len() {
            nals.push(&data[s..]);
        }
    }
    nals
}

fn mp4_box(tag: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let len = (8 + payload.len()) as u32;
    let mut out = Vec::with_capacity(len as usize);
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(payload);
    out
}

fn full_box(tag: &[u8; 4], version: u8, flags: u32, payload: &[u8]) -> Vec<u8> {
    let mut p = Vec::with_capacity(4 + payload.len());
    p.push(version);
    p.extend_from_slice(&flags.to_be_bytes()[1..4]);
    p.extend_from_slice(payload);
    mp4_box(tag, &p)
}

/// Mux H.264 Annex-B packets into a standard ISO BMFF MP4 file (`ftyp` + `mdat` + `moov`).
pub fn mux_h264_mp4(packets: &[H264Packet], width: u32, height: u32) -> Option<Vec<u8>> {
    if packets.is_empty() {
        return None;
    }
    let mut sps: Option<Vec<u8>> = None;
    let mut pps: Option<Vec<u8>> = None;
    let mut mdat_payload = Vec::new();
    let mut sample_sizes: Vec<u32> = Vec::new();
    let mut sync_samples: Vec<u32> = Vec::new();
    let mut sample_deltas: Vec<u32> = Vec::new();

    const TIMESCALE: u32 = 90_000;
    let mut valid_packets = 0usize;

    for (idx, pkt) in packets.iter().enumerate() {
        let mut avcc_sample = Vec::new();
        let mut has_idr = false;
        for nal in split_annex_b(&pkt.annex_b) {
            if nal.is_empty() {
                continue;
            }
            let nal_type = nal[0] & 0x1F;
            match nal_type {
                7 => {
                    if sps.is_none() {
                        sps = Some(nal.to_vec());
                    }
                }
                8 => {
                    if pps.is_none() {
                        pps = Some(nal.to_vec());
                    }
                }
                5 => {
                    has_idr = true;
                    avcc_sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                    avcc_sample.extend_from_slice(nal);
                }
                1 | 2 | 3 | 4 | 6 => {
                    avcc_sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                    avcc_sample.extend_from_slice(nal);
                }
                _ => {}
            }
        }
        if avcc_sample.is_empty() {
            continue;
        }
        valid_packets += 1;
        sample_sizes.push(avcc_sample.len() as u32);
        if has_idr || pkt.is_keyframe {
            sync_samples.push(valid_packets as u32);
        }
        mdat_payload.extend_from_slice(&avcc_sample);

        let dt = if idx + 1 < packets.len() {
            (packets[idx + 1].ts_s - pkt.ts_s).clamp(0.01, 2.0)
        } else {
            1.0 / 24.0
        };
        sample_deltas.push(((dt * TIMESCALE as f64).round() as u32).max(1));
    }

    let sps = sps?;
    let pps = pps?;
    if sample_sizes.is_empty() || sps.len() < 4 {
        return None;
    }

    // ftyp box
    let mut ftyp_p = Vec::new();
    ftyp_p.extend_from_slice(b"isom");
    ftyp_p.extend_from_slice(&512u32.to_be_bytes());
    ftyp_p.extend_from_slice(b"isomiso2avc1mp41");
    let ftyp = mp4_box(b"ftyp", &ftyp_p);

    let mdat_data_offset = (ftyp.len() + 8) as u32;
    let mdat = mp4_box(b"mdat", &mdat_payload);

    let total_dur: u32 = sample_deltas.iter().sum();

    // mvhd
    let mut mvhd_p = Vec::new();
    mvhd_p.extend_from_slice(&0u32.to_be_bytes()); // ctime
    mvhd_p.extend_from_slice(&0u32.to_be_bytes()); // mtime
    mvhd_p.extend_from_slice(&TIMESCALE.to_be_bytes());
    mvhd_p.extend_from_slice(&total_dur.to_be_bytes());
    mvhd_p.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // rate 1.0
    mvhd_p.extend_from_slice(&0x0100u16.to_be_bytes()); // volume 1.0
    mvhd_p.extend_from_slice(&[0u8; 10]); // reserved
    for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
        mvhd_p.extend_from_slice(&v.to_be_bytes());
    }
    mvhd_p.extend_from_slice(&[0u8; 24]); // pre_defined
    mvhd_p.extend_from_slice(&2u32.to_be_bytes()); // next_track_id
    let mvhd = full_box(b"mvhd", 0, 0, &mvhd_p);

    // tkhd
    let mut tkhd_p = Vec::new();
    tkhd_p.extend_from_slice(&0u32.to_be_bytes());
    tkhd_p.extend_from_slice(&0u32.to_be_bytes());
    tkhd_p.extend_from_slice(&1u32.to_be_bytes()); // track_id
    tkhd_p.extend_from_slice(&0u32.to_be_bytes());
    tkhd_p.extend_from_slice(&total_dur.to_be_bytes());
    tkhd_p.extend_from_slice(&[0u8; 8]);
    tkhd_p.extend_from_slice(&0u16.to_be_bytes()); // layer
    tkhd_p.extend_from_slice(&0u16.to_be_bytes()); // alt group
    tkhd_p.extend_from_slice(&0u16.to_be_bytes()); // volume
    tkhd_p.extend_from_slice(&0u16.to_be_bytes());
    for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
        tkhd_p.extend_from_slice(&v.to_be_bytes());
    }
    tkhd_p.extend_from_slice(&(width << 16).to_be_bytes());
    tkhd_p.extend_from_slice(&(height << 16).to_be_bytes());
    let tkhd = full_box(b"tkhd", 0, 3, &tkhd_p);

    // mdhd
    let mut mdhd_p = Vec::new();
    mdhd_p.extend_from_slice(&0u32.to_be_bytes());
    mdhd_p.extend_from_slice(&0u32.to_be_bytes());
    mdhd_p.extend_from_slice(&TIMESCALE.to_be_bytes());
    mdhd_p.extend_from_slice(&total_dur.to_be_bytes());
    mdhd_p.extend_from_slice(&0x55C4u16.to_be_bytes()); // und
    mdhd_p.extend_from_slice(&0u16.to_be_bytes());
    let mdhd = full_box(b"mdhd", 0, 0, &mdhd_p);

    // hdlr
    let mut hdlr_p = Vec::new();
    hdlr_p.extend_from_slice(&0u32.to_be_bytes());
    hdlr_p.extend_from_slice(b"vide");
    hdlr_p.extend_from_slice(&[0u8; 12]);
    hdlr_p.extend_from_slice(b"VideoHandler\0");
    let hdlr = full_box(b"hdlr", 0, 0, &hdlr_p);

    let vmhd = full_box(b"vmhd", 0, 1, &[0u8; 8]);
    let url_box = full_box(b"url ", 0, 1, &[]);
    let mut dref_p = Vec::new();
    dref_p.extend_from_slice(&1u32.to_be_bytes());
    dref_p.extend_from_slice(&url_box);
    let dref = full_box(b"dref", 0, 0, &dref_p);
    let dinf = mp4_box(b"dinf", &dref);

    // avcC
    let mut avcc_p = vec![1, sps[1], sps[2], sps[3], 0xFF, 0xE1];
    avcc_p.extend_from_slice(&(sps.len() as u16).to_be_bytes());
    avcc_p.extend_from_slice(&sps);
    avcc_p.push(1); // 1 PPS
    avcc_p.extend_from_slice(&(pps.len() as u16).to_be_bytes());
    avcc_p.extend_from_slice(&pps);
    let avcc = mp4_box(b"avcC", &avcc_p);

    // avc1
    let mut avc1_p = Vec::new();
    avc1_p.extend_from_slice(&[0u8; 6]); // reserved
    avc1_p.extend_from_slice(&1u16.to_be_bytes()); // data_ref_index
    avc1_p.extend_from_slice(&[0u8; 16]);
    avc1_p.extend_from_slice(&(width as u16).to_be_bytes());
    avc1_p.extend_from_slice(&(height as u16).to_be_bytes());
    avc1_p.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // 72 dpi
    avc1_p.extend_from_slice(&0x0048_0000u32.to_be_bytes());
    avc1_p.extend_from_slice(&0u32.to_be_bytes());
    avc1_p.extend_from_slice(&1u16.to_be_bytes());
    avc1_p.extend_from_slice(&[0u8; 32]); // compressorname
    avc1_p.extend_from_slice(&0x0018u16.to_be_bytes()); // depth
    avc1_p.extend_from_slice(&(-1i16).to_be_bytes());
    avc1_p.extend_from_slice(&avcc);
    let avc1 = mp4_box(b"avc1", &avc1_p);

    let mut stsd_p = Vec::new();
    stsd_p.extend_from_slice(&1u32.to_be_bytes());
    stsd_p.extend_from_slice(&avc1);
    let stsd = full_box(b"stsd", 0, 0, &stsd_p);

    // stts (run-length encode deltas)
    let mut stts_runs: Vec<(u32, u32)> = Vec::new();
    for d in sample_deltas {
        if let Some(last) = stts_runs.last_mut().filter(|r| r.1 == d) {
            last.0 += 1;
        } else {
            stts_runs.push((1, d));
        }
    }
    let mut stts_p = Vec::new();
    stts_p.extend_from_slice(&(stts_runs.len() as u32).to_be_bytes());
    for (cnt, d) in stts_runs {
        stts_p.extend_from_slice(&cnt.to_be_bytes());
        stts_p.extend_from_slice(&d.to_be_bytes());
    }
    let stts = full_box(b"stts", 0, 0, &stts_p);

    // stss (sync samples)
    let mut stss_p = Vec::new();
    stss_p.extend_from_slice(&(sync_samples.len() as u32).to_be_bytes());
    for s in sync_samples {
        stss_p.extend_from_slice(&s.to_be_bytes());
    }
    let stss = full_box(b"stss", 0, 0, &stss_p);

    // stsc (1 chunk containing all samples)
    let mut stsc_p = Vec::new();
    stsc_p.extend_from_slice(&1u32.to_be_bytes());
    stsc_p.extend_from_slice(&1u32.to_be_bytes());
    stsc_p.extend_from_slice(&(sample_sizes.len() as u32).to_be_bytes());
    stsc_p.extend_from_slice(&1u32.to_be_bytes());
    let stsc = full_box(b"stsc", 0, 0, &stsc_p);

    // stsz
    let mut stsz_p = Vec::new();
    stsz_p.extend_from_slice(&0u32.to_be_bytes());
    stsz_p.extend_from_slice(&(sample_sizes.len() as u32).to_be_bytes());
    for sz in sample_sizes {
        stsz_p.extend_from_slice(&sz.to_be_bytes());
    }
    let stsz = full_box(b"stsz", 0, 0, &stsz_p);

    // stco (single chunk offset pointing to mdat payload)
    let mut stco_p = Vec::new();
    stco_p.extend_from_slice(&1u32.to_be_bytes());
    stco_p.extend_from_slice(&mdat_data_offset.to_be_bytes());
    let stco = full_box(b"stco", 0, 0, &stco_p);

    let mut stbl_p = Vec::new();
    for b in [&stsd, &stts, &stss, &stsc, &stsz, &stco] {
        stbl_p.extend_from_slice(b);
    }
    let stbl = mp4_box(b"stbl", &stbl_p);

    let mut minf_p = Vec::new();
    minf_p.extend_from_slice(&vmhd);
    minf_p.extend_from_slice(&dinf);
    minf_p.extend_from_slice(&stbl);
    let minf = mp4_box(b"minf", &minf_p);

    let mut mdia_p = Vec::new();
    mdia_p.extend_from_slice(&mdhd);
    mdia_p.extend_from_slice(&hdlr);
    mdia_p.extend_from_slice(&minf);
    let mdia = mp4_box(b"mdia", &mdia_p);

    let mut trak_p = Vec::new();
    trak_p.extend_from_slice(&tkhd);
    trak_p.extend_from_slice(&mdia);
    let trak = mp4_box(b"trak", &trak_p);

    let mut moov_p = Vec::new();
    moov_p.extend_from_slice(&mvhd);
    moov_p.extend_from_slice(&trak);
    let moov = mp4_box(b"moov", &moov_p);

    let mut out = Vec::with_capacity(ftyp.len() + mdat.len() + moov.len());
    out.extend_from_slice(&ftyp);
    out.extend_from_slice(&mdat);
    out.extend_from_slice(&moov);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mux_h264_mp4_emits_valid_boxes() {
        let sps = [0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0xC0, 0x1F, 0xDA];
        let pps = [0x00, 0x00, 0x00, 0x01, 0x68, 0xCE, 0x38, 0x80];
        let idr = [0x00, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0x21];
        let mut frame0 = Vec::new();
        frame0.extend_from_slice(&sps);
        frame0.extend_from_slice(&pps);
        frame0.extend_from_slice(&idr);
        let frame1 = vec![0x00, 0x00, 0x00, 0x01, 0x41, 0x9A, 0x22, 0x11];

        let pkts = vec![
            H264Packet {
                ts_s: 10.0,
                is_keyframe: true,
                width: 1280,
                height: 720,
                annex_b: frame0,
            },
            H264Packet {
                ts_s: 10.04,
                is_keyframe: false,
                width: 1280,
                height: 720,
                annex_b: frame1,
            },
        ];
        let mp4 = mux_h264_mp4(&pkts, 1280, 720).expect("muxed mp4");
        assert_eq!(&mp4[4..8], b"ftyp");
        assert!(mp4.windows(4).any(|w| w == b"mdat"));
        assert!(mp4.windows(4).any(|w| w == b"moov"));
        assert!(mp4.windows(4).any(|w| w == b"avcC"));
    }
}
