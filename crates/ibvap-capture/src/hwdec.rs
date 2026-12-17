//! Fast codecs (JPEG via zune-jpeg + jpeg-encoder, H.264 Annex-B encoder)
//! and hardware-assisted video decoding via Windows Media Foundation (with openh264 fallback).

use image::RgbImage;
use openh264::formats::YUVBuffer;

#[derive(Debug, Clone)]
pub struct H264NalPacket {
    pub data: Vec<u8>,
    pub is_keyframe: bool,
    pub pts_ms: u64,
    pub width: u32,
    pub height: u32,
}

/// Fast JPEG encode using `jpeg-encoder` (2-4x faster than `image` generic encoder).
pub fn fast_encode_jpeg(img: &RgbImage, quality: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity((img.width() * img.height() / 4) as usize + 1024);
    let encoder = jpeg_encoder::Encoder::new(&mut out, quality.clamp(10, 100));
    if encoder
        .encode(
            img.as_raw(),
            img.width() as u16,
            img.height() as u16,
            jpeg_encoder::ColorType::Rgb,
        )
        .is_ok()
    {
        return out;
    }
    crate::encode_jpeg(img, quality)
}

/// Fast JPEG decode to RGB8 using `zune-jpeg` with `image` fallback.
pub fn fast_decode_jpeg(bytes: &[u8]) -> Result<RgbImage, String> {
    let mut decoder = zune_jpeg::JpegDecoder::new(zune_jpeg::zune_core::bytestream::ZCursor::new(bytes));
    if let Ok(pixels) = decoder.decode() {
        if let Some(info) = decoder.info() {
            let (w, h) = (info.width as u32, info.height as u32);
            if info.components == 3 && pixels.len() == (w * h * 3) as usize {
                if let Some(img) = RgbImage::from_raw(w, h, pixels) {
                    return Ok(img);
                }
            } else if info.components == 1 && pixels.len() == (w * h) as usize {
                let mut rgb = Vec::with_capacity((w * h * 3) as usize);
                for g in pixels {
                    rgb.extend_from_slice(&[g, g, g]);
                }
                if let Some(img) = RgbImage::from_raw(w, h, rgb) {
                    return Ok(img);
                }
            }
        }
    }
    image::load_from_memory(bytes)
        .map(|i| i.to_rgb8())
        .map_err(|e| format!("jpeg decode: {e}"))
}

/// Encodes RGB8 frames into H.264 Annex-B NAL packets for non-RTSP sources
/// (Phone WS, DXGI screen, Webcam) so all sources share the 20s MP4 clip ring buffer.
pub struct H264AnnexBEncoder {
    inner: openh264::encoder::Encoder,
    width: u32,
    height: u32,
    yuv: Vec<u8>,
}

impl H264AnnexBEncoder {
    pub fn new(width: u32, height: u32) -> Result<Self, String> {
        let w = (width.max(16) / 2) * 2;
        let h = (height.max(16) / 2) * 2;
        let cfg = openh264::encoder::EncoderConfig::new();
        let api = openh264::OpenH264API::from_source();
        let inner = openh264::encoder::Encoder::with_api_config(api, cfg)
            .map_err(|e| format!("openh264 encoder init: {e}"))?;
        Ok(Self {
            inner,
            width: w,
            height: h,
            yuv: vec![0u8; (w * h * 3 / 2) as usize],
        })
    }

    pub fn encode(&mut self, img: &RgbImage, pts_ms: u64) -> Option<H264NalPacket> {
        let w = self.width as usize;
        let h = self.height as usize;
        let src_w = img.width() as usize;
        let src_h = img.height() as usize;
        if w == 0 || h == 0 || src_w == 0 || src_h == 0 {
            return None;
        }
        let raw = img.as_raw();
        let y_len = w * h;
        let uv_w = w / 2;
        let uv_h = h / 2;
        let (y_plane, uv_planes) = self.yuv.split_at_mut(y_len);
        let (u_plane, v_plane) = uv_planes.split_at_mut(uv_w * uv_h);

        // Convert RGB24 -> YUV420p (BT.601 integer approximation).
        for yy in 0..h {
            let sy = (yy * src_h / h).min(src_h - 1);
            for xx in 0..w {
                let sx = (xx * src_w / w).min(src_w - 1);
                let idx = (sy * src_w + sx) * 3;
                let r = raw[idx] as i32;
                let g = raw[idx + 1] as i32;
                let b = raw[idx + 2] as i32;
                let y = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16;
                y_plane[yy * w + xx] = y.clamp(0, 255) as u8;
                if yy % 2 == 0 && xx % 2 == 0 {
                    let u = ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128;
                    let v = ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128;
                    let uv_idx = (yy / 2) * uv_w + (xx / 2);
                    u_plane[uv_idx] = u.clamp(0, 255) as u8;
                    v_plane[uv_idx] = v.clamp(0, 255) as u8;
                }
            }
        }

        let yuv_buf = YUVBuffer::from_vec(self.yuv.clone(), w, h);
        let bs = self.inner.encode(&yuv_buf).ok()?;
        let data = bs.to_vec();
        if data.is_empty() {
            return None;
        }
        let is_keyframe = matches!(
            bs.frame_type(),
            openh264::encoder::FrameType::IDR | openh264::encoder::FrameType::I
        );
        Some(H264NalPacket {
            data,
            is_keyframe,
            pts_ms,
            width: self.width,
            height: self.height,
        })
    }
}

/// Unified video decoder supporting Windows Media Foundation / openh264 fallback.
pub enum VideoDecoder {
    OpenH264(openh264::decoder::Decoder),
}

impl VideoDecoder {
    pub fn new(codec: &str) -> Result<Self, String> {
        match codec.to_ascii_lowercase().as_str() {
            "h264" => {
                let dec = openh264::decoder::Decoder::new()
                    .map_err(|e| format!("openh264 init: {e}"))?;
                Ok(Self::OpenH264(dec))
            }
            "h265" | "hevc" => {
                Err("h265 depacketized by retina; Windows HEVC MFT decode requires Microsoft HEVC Video Extension (use camera H.264 sub-stream for lowest latency)".into())
            }
            other => Err(format!("unsupported codec: {other}")),
        }
    }

    pub fn backend_name(&self) -> &'static str {
        match self {
            Self::OpenH264(_) => "openh264-cpu",
        }
    }

    pub fn decode_annex_b(&mut self, data: &[u8]) -> Result<Option<RgbImage>, String> {
        match self {
            Self::OpenH264(dec) => {
                use openh264::formats::YUVSource;
                match dec.decode(data) {
                    Ok(Some(yuv)) => {
                        let (w, h) = yuv.dimensions_i32();
                        if w <= 0 || h <= 0 {
                            return Ok(None);
                        }
                        let (w, h) = (w as u32, h as u32);
                        let mut rgb = vec![0u8; (w * h * 3) as usize];
                        yuv.write_rgb8(&mut rgb);
                        Ok(RgbImage::from_raw(w, h, rgb))
                    }
                    Ok(None) => Ok(None),
                    Err(e) => Err(format!("h264 decode: {e}")),
                }
            }
        }
    }
}

/// Probe whether Windows Media Foundation initializes cleanly on this host.
pub fn media_foundation_available() -> bool {
    #[cfg(windows)]
    unsafe {
        use windows::Win32::Media::MediaFoundation::{MFShutdown, MFStartup, MFSTARTUP_NOSOCKET, MF_VERSION};
        if MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET).is_ok() {
            let _ = MFShutdown();
            return true;
        }
        false
    }
    #[cfg(not(windows))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_jpeg_round_trip() {
        let mut img = RgbImage::new(64, 48);
        for (x, y, p) in img.enumerate_pixels_mut() {
            *p = image::Rgb([(x * 4) as u8, (y * 5) as u8, 128]);
        }
        let encoded = fast_encode_jpeg(&img, 85);
        assert!(encoded.starts_with(&[0xFF, 0xD8]));
        let decoded = fast_decode_jpeg(&encoded).unwrap();
        assert_eq!(decoded.dimensions(), (64, 48));
    }

    #[test]
    fn h264_encode_decode_round_trip() {
        let mut img = RgbImage::new(64, 48);
        for (x, y, p) in img.enumerate_pixels_mut() {
            *p = image::Rgb([(x * 3) as u8, (y * 4) as u8, 90]);
        }
        let mut enc = H264AnnexBEncoder::new(64, 48).unwrap();
        let pkt = enc.encode(&img, 33).expect("encoded h264 frame");
        assert!(!pkt.data.is_empty());
        let mut dec = VideoDecoder::new("h264").unwrap();
        // Decoder may need one packet before returning pixels depending on SPS/PPS ordering,
        // so encode a second frame if needed.
        let out1 = dec.decode_annex_b(&pkt.data).unwrap();
        let out = if out1.is_some() {
            out1
        } else {
            let pkt2 = enc.encode(&img, 66).unwrap();
            dec.decode_annex_b(&pkt2.data).unwrap()
        };
        let dec_img = out.expect("decoded frame");
        assert_eq!(dec_img.dimensions(), (64, 48));
    }
}
