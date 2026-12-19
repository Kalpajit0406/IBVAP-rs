//! In-app MP4 H.264 clip reader for incident-clip scrubbing.
//!
//! Parses the ISO BMFF files written by [`crate::clips::mux_h264_mp4`]
//! (`moov` -> `trak` -> `mdia` -> `minf` -> `stbl` with `stsd`/`avcC`,
//! `stts`, `stss`, `stsc`, `stsz`, `stco`/`co64` and the `mdat` payload),
//! turns each length-prefixed AVC sample back into Annex-B (prepending the
//! SPS/PPS from `avcC` at every sync sample) and decodes the sequence with
//! `openh264`.
//!
//! Used by `ibvap-server`'s `GET /api/clips/{cam}/{file}/info|frame?t=SECONDS`
//! so `ibvap-client`'s preview modal can scrub clips without an external player.
use std::path::Path;

/// Container-level facts about a clip, cheap to compute (no decoding).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ClipInfo {
    pub width: u32,
    pub height: u32,
    /// Total duration in seconds (sum of `stts` deltas / `mdhd` timescale).
    pub duration_s: f64,
    pub timescale: u32,
    /// Number of coded samples (frames) in the video track.
    pub frame_count: usize,
    pub fps: f64,
    /// Start time (s) and duration (s) of every sync (key) sample.
    pub keyframes_s: Vec<f64>,
    pub codec: String,
}

/// One decoded RGB24 frame.
#[derive(Debug, Clone)]
pub struct DecodedClipFrame {
    /// Sample index in the clip (0-based).
    pub index: usize,
    /// Presentation time in seconds from the clip start.
    pub ts_s: f64,
    pub keyframe: bool,
    pub width: u32,
    pub height: u32,
    /// Tightly packed RGB8 (`width * height * 3` bytes).
    pub rgb: Vec<u8>,
}

#[derive(Debug, Clone)]
struct Sample {
    /// Byte offset of the sample in the file.
    offset: usize,
    size: usize,
    /// Display time in seconds from the start of the track.
    ts_s: f64,
    keyframe: bool,
}

#[derive(Debug, Clone)]
struct Track {
    width: u32,
    height: u32,
    timescale: u32,
    duration_s: f64,
    samples: Vec<Sample>,
    sps: Vec<Vec<u8>>,
    pps: Vec<Vec<u8>>,
    nal_len_size: usize,
    codec: String,
}

struct Reader<'a> {
    data: &'a [u8],
}

fn be_u16(d: &[u8], off: usize) -> Option<u16> {
    d.get(off..off + 2)
        .map(|b| u16::from_be_bytes([b[0], b[1]]))
}
fn be_u32(d: &[u8], off: usize) -> Option<u32> {
    d.get(off..off + 4)
        .map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}
fn be_u64(d: &[u8], off: usize) -> Option<u64> {
    d.get(off..off + 8)
        .map(|b| u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
}

/// Iterate child boxes in `data[start..end]` yielding `(type, payload_start, payload_end, box_start)`.
fn child_boxes(data: &[u8], start: usize, end: usize) -> Vec<([u8; 4], usize, usize, usize)> {
    let mut out = Vec::new();
    let end = end.min(data.len());
    let mut p = start;
    while p + 8 <= end {
        let Some(sz32) = be_u32(data, p) else { break };
        let tag = [data[p + 4], data[p + 5], data[p + 6], data[p + 7]];
        let (hdr, size) = if sz32 == 1 {
            let Some(sz64) = be_u64(data, p + 8) else {
                break;
            };
            (16usize, sz64 as usize)
        } else if sz32 == 0 {
            (8usize, end - p)
        } else {
            (8usize, sz32 as usize)
        };
        if size < hdr || p + size > end {
            break;
        }
        out.push((tag, p + hdr, p + size, p));
        p += size;
    }
    out
}

fn find_box(data: &[u8], start: usize, end: usize, tag: &[u8; 4]) -> Option<(usize, usize)> {
    child_boxes(data, start, end)
        .into_iter()
        .find(|(t, _, _, _)| t == tag)
        .map(|(_, ps, pe, _)| (ps, pe))
}

impl<'a> Reader<'a> {
    fn parse_avcc(avcc: &[u8]) -> (usize, Vec<Vec<u8>>, Vec<Vec<u8>>) {
        // configurationVersion(1), profile(1), compat(1), level(1),
        // 0xFC|lengthSizeMinusOne(1), 0xE0|numOfSPS(1), then SPS[..], numPPS(1), PPS[..]
        let mut sps = Vec::new();
        let mut pps = Vec::new();
        if avcc.len() < 7 {
            return (4, sps, pps);
        }
        let nal_len = ((avcc[4] & 0x03) as usize) + 1;
        let mut p = 5usize;
        let n_sps = (avcc[p] & 0x1F) as usize;
        p += 1;
        for _ in 0..n_sps {
            let Some(len) = be_u16(avcc, p).map(|v| v as usize) else {
                return (nal_len, sps, pps);
            };
            p += 2;
            let Some(nal) = avcc.get(p..p + len) else {
                return (nal_len, sps, pps);
            };
            sps.push(nal.to_vec());
            p += len;
        }
        if p < avcc.len() {
            let n_pps = avcc[p] as usize;
            p += 1;
            for _ in 0..n_pps {
                let Some(len) = be_u16(avcc, p).map(|v| v as usize) else {
                    return (nal_len, sps, pps);
                };
                p += 2;
                let Some(nal) = avcc.get(p..p + len) else {
                    return (nal_len, sps, pps);
                };
                pps.push(nal.to_vec());
                p += len;
            }
        }
        (nal_len, sps, pps)
    }

    fn parse_track(
        &self,
        trak_start: usize,
        trak_end: usize,
        mdat: (usize, usize),
    ) -> Option<Track> {
        let (mdia_s, mdia_e) = find_box(self.data, trak_start, trak_end, b"mdia")?;
        let (mdhd_s, _mdhd_e) = find_box(self.data, mdia_s, mdia_e, b"mdhd")?;
        let d = self.data;
        let version = *d.get(mdhd_s)?;
        let timescale = if version == 1 {
            be_u32(d, mdhd_s + 20)?
        } else {
            be_u32(d, mdhd_s + 12)?
        };
        let timescale = timescale.max(1);
        let (minf_s, minf_e) = find_box(d, mdia_s, mdia_e, b"minf")?;
        let (stbl_s, stbl_e) = find_box(d, minf_s, minf_e, b"stbl")?;
        let boxes = child_boxes(d, stbl_s, stbl_e);
        let get = |tag: &[u8; 4]| {
            boxes
                .iter()
                .find(|(t, _, _, _)| t == tag)
                .map(|(_, s, e, _)| (*s, *e))
        };

        // stsd -> avc1/avc3 -> avcC (+ width/height from the visual sample entry)
        let (stsd_s, stsd_e) = get(b"stsd")?;
        let entry = child_boxes(d, stsd_s + 8, stsd_e).into_iter().next()?;
        let codec_tag = String::from_utf8_lossy(&entry.0).into_owned();
        let entry_payload = entry.1;
        let width = be_u16(d, entry_payload + 24)? as u32;
        let height = be_u16(d, entry_payload + 26)? as u32;
        // VisualSampleEntry: 8 (reserved/dri) + 16 + 2+2 (w,h) + 4+4 + 4 + 2 + 32 + 2 + 2 = 78 bytes
        let children = child_boxes(d, entry_payload + 78, entry.2);
        let (cfg_s, cfg_e) = children
            .iter()
            .find(|(t, _, _, _)| t == b"avcC")
            .map(|(_, s, e, _)| (*s, *e))?;
        let (nal_len_size, sps, pps) = Self::parse_avcc(&d[cfg_s..cfg_e]);

        // stsz: sample_size, sample_count, [sizes]
        let (stsz_s, _) = get(b"stsz")?;
        let fixed = be_u32(d, stsz_s + 4)? as usize;
        let count = be_u32(d, stsz_s + 8)? as usize;
        let mut sizes = Vec::with_capacity(count.min(100_000));
        for i in 0..count {
            let sz = if fixed != 0 {
                fixed
            } else {
                be_u32(d, stsz_s + 12 + i * 4)? as usize
            };
            sizes.push(sz);
        }
        if sizes.is_empty() {
            return None;
        }

        // stco / co64: chunk offsets
        let offsets: Vec<u64> = if let Some((s, _)) = get(b"stco") {
            let n = be_u32(d, s + 4)? as usize;
            (0..n)
                .filter_map(|i| be_u32(d, s + 8 + i * 4).map(|v| v as u64))
                .collect()
        } else if let Some((s, _)) = get(b"co64") {
            let n = be_u32(d, s + 4)? as usize;
            (0..n).filter_map(|i| be_u64(d, s + 8 + i * 8)).collect()
        } else {
            vec![mdat.0 as u64]
        };

        // stsc: entries (first_chunk, samples_per_chunk)
        let (stsc_s, _) = get(b"stsc")?;
        let n_stsc = be_u32(d, stsc_s + 4)? as usize;
        let mut stsc: Vec<(u32, u32)> = Vec::with_capacity(n_stsc);
        for i in 0..n_stsc {
            let first_chunk = be_u32(d, stsc_s + 8 + i * 12)?;
            let spc = be_u32(d, stsc_s + 12 + i * 12)?;
            stsc.push((first_chunk, spc));
        }
        if stsc.is_empty() {
            stsc.push((1, sizes.len() as u32));
        }

        // stss: sync sample numbers (1-based); absent means every sample is a sync sample.
        let key_set: Option<Vec<u32>> = get(b"stss").map(|(s, _)| {
            let n = be_u32(d, s + 4).unwrap_or(0) as usize;
            (0..n).filter_map(|i| be_u32(d, s + 8 + i * 4)).collect()
        });

        // stts: sample durations
        let (stts_s, _) = get(b"stts")?;
        let n_stts = be_u32(d, stts_s + 4)? as usize;
        let mut deltas: Vec<u32> = Vec::with_capacity(sizes.len());
        for i in 0..n_stts {
            let cnt = be_u32(d, stts_s + 8 + i * 8)?;
            let delta = be_u32(d, stts_s + 12 + i * 8)?;
            for _ in 0..cnt {
                if deltas.len() >= sizes.len() {
                    break;
                }
                deltas.push(delta);
            }
        }
        while deltas.len() < sizes.len() {
            let last = deltas.last().copied().unwrap_or(timescale / 24);
            deltas.push(last);
        }

        // Map samples to file offsets through the chunk table.
        let mut samples = Vec::with_capacity(sizes.len());
        let mut sample_idx = 0usize;
        let mut ticks = 0u64;
        for (ci, &chunk_off) in offsets.iter().enumerate() {
            let chunk_no = ci as u32 + 1;
            let spc = stsc
                .iter()
                .rev()
                .find(|(first, _)| *first <= chunk_no)
                .map(|(_, spc)| *spc as usize)
                .unwrap_or(0);
            let mut off = chunk_off as usize;
            for _ in 0..spc {
                if sample_idx >= sizes.len() {
                    break;
                }
                let size = sizes[sample_idx];
                if off + size > d.len() {
                    break;
                }
                let keyframe = match &key_set {
                    Some(set) => set.binary_search(&(sample_idx as u32 + 1)).is_ok(),
                    None => true,
                };
                samples.push(Sample {
                    offset: off,
                    size,
                    ts_s: ticks as f64 / timescale as f64,
                    keyframe,
                });
                ticks += deltas[sample_idx] as u64;
                off += size;
                sample_idx += 1;
            }
            if sample_idx >= sizes.len() {
                break;
            }
        }
        if samples.is_empty() {
            return None;
        }
        let duration_s = ticks as f64 / timescale as f64;
        Some(Track {
            width,
            height,
            timescale,
            duration_s,
            samples,
            sps,
            pps,
            nal_len_size,
            codec: codec_tag,
        })
    }

    fn video_track(&self) -> Result<Track, String> {
        let d = self.data;
        let top = child_boxes(d, 0, d.len());
        let moov = top
            .iter()
            .find(|(t, _, _, _)| t == b"moov")
            .ok_or_else(|| "clip has no moov box".to_string())?;
        let mdat = top
            .iter()
            .find(|(t, _, _, _)| t == b"mdat")
            .map(|(_, s, _, _)| (*s, d.len()))
            .ok_or_else(|| "clip has no mdat box".to_string())?;
        for (tag, ts, te, _) in child_boxes(d, moov.1, moov.2) {
            if &tag == b"trak" {
                if let Some(tr) = self.parse_track(ts, te, mdat) {
                    return Ok(tr);
                }
            }
        }
        Err("clip has no decodable H.264 video track".into())
    }
}

/// Convert one length-prefixed AVC sample to Annex-B (start codes).
/// Returns the byte stream and whether it carries an IDR slice.
fn sample_to_annex_b(
    sample: &[u8],
    nal_len_size: usize,
    sps: &[Vec<u8>],
    pps: &[Vec<u8>],
    prepend_params: bool,
) -> (Vec<u8>, bool) {
    let mut out = Vec::with_capacity(sample.len() + 64);
    let push_nal = |out: &mut Vec<u8>, nal: &[u8]| {
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(nal);
    };
    if prepend_params || nal_len_size == 0 {
        for s in sps {
            push_nal(&mut out, s);
        }
        for p in pps {
            push_nal(&mut out, p);
        }
        if nal_len_size == 0 || nal_len_size > 4 {
            // Unknown length size: fall back to raw Annex-B passthrough.
            out.extend_from_slice(sample);
            return (out, true);
        }
    }
    let mut p = 0usize;
    let mut has_idr = false;
    while p + nal_len_size <= sample.len() {
        let mut len = 0usize;
        for i in 0..nal_len_size {
            len = (len << 8) | sample[p + i] as usize;
        }
        p += nal_len_size;
        if len == 0 || p + len > sample.len() {
            break;
        }
        let nal = &sample[p..p + len];
        if nal[0] & 0x1F == 5 {
            has_idr = true;
        }
        push_nal(&mut out, nal);
        p += len;
    }
    (out, has_idr)
}

fn open_decoder() -> Result<openh264::decoder::Decoder, String> {
    openh264::decoder::Decoder::new().map_err(|e| format!("openh264 decoder init: {e}"))
}

fn decode_sample(
    dec: &mut openh264::decoder::Decoder,
    annex_b: &[u8],
    want: bool,
) -> Result<Option<(u32, u32, Vec<u8>)>, String> {
    use openh264::formats::YUVSource;
    match dec.decode(annex_b) {
        Ok(Some(yuv)) => {
            let (w, h) = yuv.dimensions_i32();
            if w <= 0 || h <= 0 {
                return Ok(None);
            }
            let (w, h) = (w as u32, h as u32);
            if !want {
                // Decoded (keeps the reference chain alive) but not converted.
                return Ok(Some((w, h, Vec::new())));
            }
            let mut rgb = vec![0u8; (w as usize) * (h as usize) * 3];
            yuv.write_rgb8(&mut rgb);
            Ok(Some((w, h, rgb)))
        }
        Ok(None) => Ok(None),
        Err(e) => Err(format!("h264 decode: {e}")),
    }
}

/// Read the container-level clip info (no frame decoding).
pub fn read_clip_info(path: &Path) -> Result<ClipInfo, String> {
    let data = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let r = Reader { data: &data };
    let tr = r.video_track()?;
    let keyframes_s: Vec<f64> = tr
        .samples
        .iter()
        .filter(|s| s.keyframe)
        .map(|s| (s.ts_s * 1000.0).round() / 1000.0)
        .collect();
    Ok(ClipInfo {
        width: tr.width,
        height: tr.height,
        duration_s: (tr.duration_s * 1000.0).round() / 1000.0,
        timescale: tr.timescale,
        frame_count: tr.samples.len(),
        fps: (tr.samples.len() as f64 / tr.duration_s.max(1e-6) * 100.0).round() / 100.0,
        keyframes_s,
        codec: tr.codec,
    })
}

/// Decode the clip frame nearest to `t_s` (seconds from the clip start).
/// Returns `None` when the clip decodes no frame at or before `t_s`.
pub fn decode_clip_frame_at(
    path: &Path,
    t_s: f64,
) -> Result<(ClipInfo, Option<DecodedClipFrame>), String> {
    let data = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let r = Reader { data: &data };
    let tr = r.video_track()?;
    let t_target = t_s.max(0.0);
    // Everything up to and including the last sample at/before t_target has to
    // be decoded (P-frames reference earlier frames); only keep the last one.
    let last_idx = tr
        .samples
        .iter()
        .rposition(|s| s.ts_s <= t_target + 1e-9)
        .unwrap_or(0);
    let mut dec = open_decoder()?;
    let mut last_frame: Option<DecodedClipFrame> = None;
    for (i, s) in tr.samples.iter().enumerate().take(last_idx + 1) {
        let sample = &data[s.offset..s.offset + s.size];
        let (annex_b, idr) = sample_to_annex_b(
            sample,
            tr.nal_len_size,
            &tr.sps,
            &tr.pps,
            s.keyframe || i == 0,
        );
        // Only convert the RGB we might show: the target, keyframes and the
        // first frame (fallback when the target is a hidden frame).
        let want = i == last_idx || s.keyframe || last_frame.is_none();
        match decode_sample(&mut dec, &annex_b, want) {
            Ok(Some((w, h, rgb))) => {
                if want && !rgb.is_empty() {
                    last_frame = Some(DecodedClipFrame {
                        index: i,
                        ts_s: s.ts_s,
                        keyframe: s.keyframe || idr,
                        width: w,
                        height: h,
                        rgb,
                    });
                }
            }
            Ok(None) => {}
            Err(e) => {
                if s.keyframe {
                    // Re-sync at the next keyframe instead of failing the clip.
                    dec = open_decoder()?;
                }
                if i == last_idx && last_frame.is_none() {
                    return Err(e);
                }
            }
        }
    }
    let info = ClipInfo {
        width: tr.width,
        height: tr.height,
        duration_s: (tr.duration_s * 1000.0).round() / 1000.0,
        timescale: tr.timescale,
        frame_count: tr.samples.len(),
        fps: (tr.samples.len() as f64 / tr.duration_s.max(1e-6) * 100.0).round() / 100.0,
        keyframes_s: tr
            .samples
            .iter()
            .filter(|s| s.keyframe)
            .map(|s| (s.ts_s * 1000.0).round() / 1000.0)
            .collect(),
        codec: tr.codec,
    };
    Ok((info, last_frame))
}

/// Decode a sample of frames: every `step`-th sample (>= 1) plus every target
/// in `targets` (sample indices), up to `max_frames` returned. Used by tools
/// and tests that need a whole storyboard rather than a single scrub frame.
pub fn decode_clip_frames(
    path: &Path,
    step: usize,
    max_frames: usize,
) -> Result<(ClipInfo, Vec<DecodedClipFrame>), String> {
    let data = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let r = Reader { data: &data };
    let tr = r.video_track()?;
    let step = step.max(1);
    let mut dec = open_decoder()?;
    let mut frames = Vec::new();
    for (i, s) in tr.samples.iter().enumerate() {
        let want = i % step == 0 && frames.len() < max_frames;
        let sample = &data[s.offset..s.offset + s.size];
        let (annex_b, idr) = sample_to_annex_b(
            sample,
            tr.nal_len_size,
            &tr.sps,
            &tr.pps,
            s.keyframe || i == 0,
        );
        match decode_sample(&mut dec, &annex_b, want) {
            Ok(Some((w, h, rgb))) => {
                if want {
                    frames.push(DecodedClipFrame {
                        index: i,
                        ts_s: s.ts_s,
                        keyframe: s.keyframe || idr,
                        width: w,
                        height: h,
                        rgb,
                    });
                }
                if frames.len() >= max_frames {
                    break;
                }
            }
            Ok(None) => {}
            Err(_) if s.keyframe => {
                dec = open_decoder()?;
            }
            Err(_) => {}
        }
    }
    let info = ClipInfo {
        width: tr.width,
        height: tr.height,
        duration_s: (tr.duration_s * 1000.0).round() / 1000.0,
        timescale: tr.timescale,
        frame_count: tr.samples.len(),
        fps: (tr.samples.len() as f64 / tr.duration_s.max(1e-6) * 100.0).round() / 100.0,
        keyframes_s: tr
            .samples
            .iter()
            .filter(|s| s.keyframe)
            .map(|s| (s.ts_s * 1000.0).round() / 1000.0)
            .collect(),
        codec: tr.codec,
    };
    Ok((info, frames))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clips::{mux_h264_mp4, H264Packet};
    use openh264::formats::YUVBuffer;

    fn rgb_to_yuv420(w: usize, h: usize, frame: usize) -> Vec<u8> {
        let mut yuv = vec![0u8; w * h * 3 / 2];
        let (y_plane, uv) = yuv.split_at_mut(w * h);
        let (u_plane, v_plane) = uv.split_at_mut(w * h / 4);
        for yy in 0..h {
            for xx in 0..w {
                // Moving square so consecutive frames differ visibly.
                let bx = 8 + (frame * 3) % (w - 24);
                let inside = (bx..bx + 16).contains(&xx) && (8..24).contains(&yy);
                let (r, g, b): (i32, i32, i32) = if inside {
                    (220, 40, 40)
                } else {
                    (30, 60 + (yy as u8 / 2) as i32, 140)
                };
                y_plane[yy * w + xx] =
                    (((66 * r + 129 * g + 25 * b + 128) >> 8) + 16).clamp(0, 255) as u8;
                if yy % 2 == 0 && xx % 2 == 0 {
                    let idx = (yy / 2) * (w / 2) + xx / 2;
                    u_plane[idx] =
                        (((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128).clamp(0, 255) as u8;
                    v_plane[idx] =
                        (((112 * r - 94 * g - 18 * b + 128) >> 8) + 128).clamp(0, 255) as u8;
                }
            }
        }
        yuv
    }

    /// Encode `n` frames at 12.5 fps with openh264 and mux them like ClipRecorder.
    fn make_clip(tag: &str, n: usize) -> Option<std::path::PathBuf> {
        let (w, h) = (64usize, 48usize);
        let mut enc = openh264::encoder::Encoder::new().ok()?;
        let mut packets = Vec::new();
        let mut keyframes = 0;
        for i in 0..n {
            let yuv = rgb_to_yuv420(w, h, i);
            let buf = YUVBuffer::from_vec(yuv, w, h);
            let bs = enc.encode(&buf).ok()?;
            let is_key = matches!(
                bs.frame_type(),
                openh264::encoder::FrameType::IDR | openh264::encoder::FrameType::I
            );
            if is_key {
                keyframes += 1;
            }
            packets.push(H264Packet {
                ts_s: i as f64 * 0.08,
                is_keyframe: is_key,
                width: w as u32,
                height: h as u32,
                annex_b: bs.to_vec(),
            });
        }
        assert!(
            keyframes >= 1,
            "openh264 should emit an IDR within {n} frames"
        );
        let mp4 = mux_h264_mp4(&packets, w as u32, h as u32)?;
        let dir =
            std::env::temp_dir().join(format!("ibvap_clip_reader_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("clip.mp4");
        std::fs::write(&path, &mp4).unwrap();
        Some(path)
    }

    #[test]
    fn muxed_clip_parses_info_and_decodes_frames() {
        let Some(path) = make_clip("full", 16) else {
            return;
        };
        let info = read_clip_info(&path).expect("clip info");
        assert_eq!((info.width, info.height), (64, 48));
        assert_eq!(info.codec, "avc1");
        assert_eq!(
            info.frame_count, 16,
            "stsz sample count must match muxed packets"
        );
        // 15 inter-frame deltas at 0.08 s plus the muxer's 1/24 s tail delta.
        assert!(
            (info.duration_s - (15.0 * 0.08 + 1.0 / 24.0)).abs() < 0.02,
            "duration {}",
            info.duration_s
        );
        assert!((info.fps - 12.5).abs() < 0.5, "fps {}", info.fps);
        assert!(!info.keyframes_s.is_empty());
        assert_eq!(info.keyframes_s[0], 0.0);

        // Scrub targets: t=0, middle, end, and past the end (clamps to last).
        for (t, want_idx) in [(0.0, 0usize), (0.41, 5), (0.7, 8), (99.0, 15)] {
            let (_, frame) = decode_clip_frame_at(&path, t).expect("decode at t");
            let frame = frame.unwrap_or_else(|| panic!("no frame decoded at t={t}"));
            assert_eq!(frame.index, want_idx, "t={t}");
            assert_eq!((frame.width, frame.height), (64, 48));
            assert_eq!(frame.rgb.len(), 64 * 48 * 3);
            assert!((frame.ts_s - want_idx as f64 * 0.08).abs() < 1e-6);
        }

        // Frame content: the moving red square moves between t=0 and t=0.56.
        let (_, f0) = decode_clip_frame_at(&path, 0.0).unwrap();
        let (_, f7) = decode_clip_frame_at(&path, 0.56).unwrap();
        let (f0, f7) = (f0.unwrap(), f7.unwrap());
        assert_ne!(f0.rgb, f7.rgb, "decoded frames should change over time");
        // Background pixel is blue-ish, square pixel red-ish.
        let px = |f: &DecodedClipFrame, x: usize, y: usize| {
            let o = (y * 64 + x) * 3;
            (f.rgb[o], f.rgb[o + 1], f.rgb[o + 2])
        };
        let (r0, _, b0) = px(&f0, 12, 16);
        assert!(r0 > 150 && b0 < 120, "red square at t=0: r={r0} b={b0}");
        let (r7, _, b7) = px(&f7, 7 * 3 + 20, 16);
        assert!(
            r7 > 150 && b7 < 120,
            "red square moved at t=0.56: r={r7} b={b7}"
        );

        // Storyboard decode: every 4th sample.
        let (info2, frames) = decode_clip_frames(&path, 4, 10).unwrap();
        assert_eq!(info2.frame_count, 16);
        assert_eq!(frames.len(), 4);
        assert_eq!(
            frames.iter().map(|f| f.index).collect::<Vec<_>>(),
            vec![0, 4, 8, 12]
        );

        // A non-keyframe late in the clip decodes through the reference chain.
        let (_, f_late) = decode_clip_frame_at(&path, 15.0 * 0.08).unwrap();
        assert!(f_late.is_some());

        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn garbage_and_missing_files_report_clear_errors() {
        let dir =
            std::env::temp_dir().join(format!("ibvap_clip_reader_bad_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let junk = dir.join("junk.mp4");
        std::fs::write(&junk, b"not an mp4 at all").unwrap();
        let e = read_clip_info(&junk).unwrap_err();
        assert!(e.contains("moov"), "unexpected error: {e}");
        let e = decode_clip_frame_at(&junk, 1.0).unwrap_err();
        assert!(
            e.contains("moov") || e.contains("track"),
            "unexpected error: {e}"
        );
        let missing = dir.join("does_not_exist.mp4");
        assert!(read_clip_info(&missing).unwrap_err().contains("read"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
