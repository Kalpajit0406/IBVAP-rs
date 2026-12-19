//! Frame sources. RTSP (retina + openh264) is in `rtsp`; this crate ships the
//! trait, a synthetic source (server MJPEG + tests), a JPEG-directory
//! source, MJPEG multipart encoding, and RTSP credential redaction
//! (rtsp_capture.redact parity).

#[derive(Debug, Clone)]
pub struct Frame {
    pub cam_id: i64,
    pub seq: u64,
    pub image: image::RgbImage,
}

pub trait FrameSource {
    fn next_frame(&mut self) -> Option<Frame>;
    /// True when `next_frame` already sleeps to the source frame rate.
    fn self_paced(&self) -> bool {
        false
    }
}

/// Deterministic synthetic camera: gradient + moving box. Used so the
/// server MJPEG path is real end-to-end before RTSP lands.
pub struct SyntheticSource {
    pub cam_id: i64,
    seq: u64,
    pub w: u32,
    pub h: u32,
}
impl SyntheticSource {
    pub fn new(cam_id: i64) -> Self {
        Self {
            cam_id,
            seq: 0,
            w: 640,
            h: 360,
        }
    }
}
impl FrameSource for SyntheticSource {
    fn next_frame(&mut self) -> Option<Frame> {
        let mut img = image::RgbImage::new(self.w, self.h);
        for (x, y, p) in img.enumerate_pixels_mut() {
            *p = image::Rgb([(x * 255 / self.w) as u8, (y * 255 / self.h) as u8, 64]);
        }
        let bx = ((self.seq * 7) % (self.w as u64 - 80)) as u32;
        for y in 120..240 {
            for x in bx..bx + 60 {
                img.put_pixel(x, y, image::Rgb([255, 255, 255]));
            }
        }
        self.seq += 1;
        Some(Frame {
            cam_id: self.cam_id,
            seq: self.seq,
            image: img,
        })
    }
}

/// Directory of JPEGs as a camera (golden-set replay without ffmpeg).
pub struct JpegDirSource {
    pub cam_id: i64,
    files: Vec<std::path::PathBuf>,
    idx: usize,
    seq: u64,
}
impl JpegDirSource {
    pub fn new(cam_id: i64, dir: &std::path::Path) -> std::io::Result<Self> {
        let mut files: Vec<_> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.extension()
                    .map(|e| e == "jpg" || e == "jpeg")
                    .unwrap_or(false)
            })
            .collect();
        files.sort();
        Ok(Self {
            cam_id,
            files,
            idx: 0,
            seq: 0,
        })
    }
    pub fn len(&self) -> usize {
        self.files.len()
    }
    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }
}
impl FrameSource for JpegDirSource {
    fn next_frame(&mut self) -> Option<Frame> {
        if self.files.is_empty() {
            return None;
        }
        let path = &self.files[self.idx % self.files.len()];
        self.idx += 1;
        self.seq += 1;
        let img = image::open(path).ok()?.to_rgb8();
        Some(Frame {
            cam_id: self.cam_id,
            seq: self.seq,
            image: img,
        })
    }
}

pub fn encode_jpeg(img: &image::RgbImage, quality: u8) -> Vec<u8> {
    let mut buf = std::io::Cursor::new(Vec::new());
    let enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, quality);
    let _ = img.write_with_encoder(enc);
    buf.into_inner()
}

/// One MJPEG multipart chunk (boundary "frame", as Python server emits).
pub fn mjpeg_chunk(jpeg: &[u8]) -> Vec<u8> {
    let mut out = format!(
        "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n",
        jpeg.len()
    )
    .into_bytes();
    out.extend_from_slice(jpeg);
    out.extend_from_slice(b"\r\n");
    out
}

/// Redact credentials in rtsp://user:pass@host URLs for logs.
pub fn redact_url(url: &str) -> String {
    if let Some(scheme_end) = url.find("://") {
        let rest = &url[scheme_end + 3..];
        if let Some(at) = rest.find('@') {
            return format!("{}://***@{}", &url[..scheme_end], &rest[at + 1..]);
        }
    }
    url.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn synthetic_frames_advance_and_encode() {
        let mut s = SyntheticSource::new(0);
        let f1 = s.next_frame().unwrap();
        let f2 = s.next_frame().unwrap();
        assert_eq!((f1.seq, f2.seq), (1, 2));
        let jpg = encode_jpeg(&f1.image, 80);
        assert_eq!(&jpg[..2], &[0xFF, 0xD8]); // JPEG SOI
        let chunk = mjpeg_chunk(&jpg);
        assert!(chunk.starts_with(b"--frame\r\nContent-Type: image/jpeg"));
    }
    #[test]
    fn redaction() {
        assert_eq!(
            redact_url("rtsp://admin:s3cret@192.168.1.9:554/stream"),
            "rtsp://***@192.168.1.9:554/stream"
        );
        assert_eq!(
            redact_url("rtsp://192.168.1.9/stream"),
            "rtsp://192.168.1.9/stream"
        );
    }
}

pub mod discover;
pub mod hwdec;
pub mod rtsp;
pub mod screen;
pub mod webcam_file;
pub mod ws_phone;

pub use hwdec::{fast_decode_jpeg, fast_encode_jpeg, H264AnnexBEncoder, H264NalPacket};
pub use rtsp::{spawn_rtsp_source, RtspHandle, RtspStats};
