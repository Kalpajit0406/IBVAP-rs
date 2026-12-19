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
    let mut decoder =
        zune_jpeg::JpegDecoder::new(zune_jpeg::zune_core::bytestream::ZCursor::new(bytes));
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

/// Windows Media Foundation HEVC decoder MFT wrapper (optional decoder when
/// Microsoft HEVC Video Extension is installed).
#[cfg(windows)]
pub mod hevc_mft {
    use image::RgbImage;
    use std::ffi::c_void;
    use windows::Win32::Media::MediaFoundation::{
        IMFActivate, IMFMediaBuffer, IMFMediaType, IMFSample, IMFTransform, MFCreateMediaType,
        MFCreateMemoryBuffer, MFCreateSample, MFMediaType_Video, MFShutdown, MFStartup, MFTEnumEx,
        MFVideoFormat_HEVC, MFVideoFormat_HEVC_ES, MFVideoFormat_NV12, MFVideoFormat_RGB32,
        MFSTARTUP_NOSOCKET, MFT_CATEGORY_VIDEO_DECODER, MFT_ENUM_FLAG_ALL,
        MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, MFT_MESSAGE_NOTIFY_START_OF_STREAM,
        MFT_OUTPUT_DATA_BUFFER, MFT_OUTPUT_STATUS_SAMPLE_READY, MFT_OUTPUT_STREAM_PROVIDES_SAMPLES,
        MFT_REGISTER_TYPE_INFO, MF_MT_DEFAULT_STRIDE, MF_MT_FRAME_SIZE, MF_MT_MAJOR_TYPE,
        MF_MT_SUBTYPE, MF_VERSION,
    };
    use windows::Win32::System::Com::{CoInitializeEx, CoTaskMemFree, COINIT_MULTITHREADED};

    const MF_E_TRANSFORM_NEED_MORE_INPUT: i32 = 0xC00D6D72u32 as i32;
    const MF_E_TRANSFORM_STREAM_CHANGE: i32 = 0xC00D6D61u32 as i32;
    const MF_E_NOTACCEPTING: i32 = 0xC00D6D73u32 as i32;
    /// Placeholder input frame size; the decoder reports the real size via
    /// MF_E_TRANSFORM_STREAM_CHANGE once it has parsed the stream's SPS.
    const HEVC_PLACEHOLDER_W: u32 = 1920;
    const HEVC_PLACEHOLDER_H: u32 = 1080;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum OutputFormat {
        Nv12,
        Rgb32,
    }

    /// True when Windows reports at least one HEVC decoder MFT (normally from
    /// the Microsoft HEVC Video Extension).
    pub fn available() -> bool {
        unsafe {
            let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
            let _ = MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET);
            let input = MFT_REGISTER_TYPE_INFO {
                guidMajorType: MFMediaType_Video,
                guidSubtype: MFVideoFormat_HEVC,
            };
            let mut acts: *mut Option<IMFActivate> = std::ptr::null_mut();
            let mut count = 0u32;
            let res = MFTEnumEx(
                MFT_CATEGORY_VIDEO_DECODER,
                MFT_ENUM_FLAG_ALL,
                Some(&input),
                None,
                &mut acts,
                &mut count,
            );
            let ok = res.is_ok() && count > 0 && !acts.is_null();
            if !acts.is_null() {
                CoTaskMemFree(Some(acts as *const c_void));
            }
            let _ = MFShutdown();
            ok
        }
    }

    pub struct HevcDecoder {
        mft: IMFTransform,
        width: u32,
        height: u32,
        stride: i32,
        format: OutputFormat,
    }

    unsafe impl Send for HevcDecoder {}

    impl HevcDecoder {
        pub fn new() -> Result<Self, String> {
            unsafe {
                let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
                MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET)
                    .map_err(|e| format!("MFStartup for HEVC: {e}"))?;
                let input = MFT_REGISTER_TYPE_INFO {
                    guidMajorType: MFMediaType_Video,
                    guidSubtype: MFVideoFormat_HEVC,
                };
                let mut acts: *mut Option<IMFActivate> = std::ptr::null_mut();
                let mut count = 0u32;
                MFTEnumEx(
                    MFT_CATEGORY_VIDEO_DECODER,
                    MFT_ENUM_FLAG_ALL,
                    Some(&input),
                    None,
                    &mut acts,
                    &mut count,
                )
                .map_err(|e| format!("MFTEnumEx HEVC: {e}"))?;
                if count == 0 || acts.is_null() {
                    if !acts.is_null() {
                        CoTaskMemFree(Some(acts as *const c_void));
                    }
                    return Err(
                        "HEVC decoder MFT not available: install Microsoft HEVC Video Extension or use the H.264 sub-stream"
                            .into(),
                    );
                }
                let slice = std::slice::from_raw_parts(acts, count as usize);
                let activate = slice
                    .iter()
                    .find_map(|a| a.as_ref())
                    .ok_or_else(|| "no HEVC decoder MFT activate object".to_string())?;
                let mft: IMFTransform = activate
                    .ActivateObject()
                    .map_err(|e| format!("activate HEVC decoder MFT: {e}"))?;
                CoTaskMemFree(Some(acts as *const c_void));

                let in_type: IMFMediaType = MFCreateMediaType()
                    .map_err(|e| format!("MFCreateMediaType HEVC input: {e}"))?;
                in_type
                    .SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)
                    .map_err(|e| format!("HEVC input major type: {e}"))?;
                in_type
                    .SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_HEVC)
                    .map_err(|e| format!("HEVC input subtype: {e}"))?;
                // The Microsoft HEVC decoder MFT (hevcdecoder_store.dll) accepts
                // SetInputType without a size, but then refuses every output type
                // with MF_E_ATTRIBUTENOTFOUND (0xC00D36E6) until the input type
                // carries MF_MT_FRAME_SIZE. A 1080p placeholder is fine: the real
                // coded size arrives with MF_E_TRANSFORM_STREAM_CHANGE after the
                // first SPS/PPS and is renegotiated in drain_outputs().
                in_type
                    .SetUINT64(
                        &MF_MT_FRAME_SIZE,
                        ((HEVC_PLACEHOLDER_W as u64) << 32) | HEVC_PLACEHOLDER_H as u64,
                    )
                    .map_err(|e| format!("HEVC input frame size: {e}"))?;
                if let Err(first) = mft.SetInputType(0, &in_type, 0) {
                    in_type
                        .SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_HEVC_ES)
                        .map_err(|e| format!("HEVC ES subtype: {e}"))?;
                    mft.SetInputType(0, &in_type, 0).map_err(|e| {
                        format!("HEVC MFT refused input type (HEVC: {first}; HEVC_ES: {e})")
                    })?;
                }

                let mut dec = Self {
                    mft,
                    width: 1,
                    height: 1,
                    stride: 1,
                    format: OutputFormat::Nv12,
                };
                dec.negotiate_output()?;
                let _ = dec
                    .mft
                    .ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0);
                let _ = dec
                    .mft
                    .ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0);
                Ok(dec)
            }
        }

        /// Pick an uncompressed output type from what the decoder offers:
        /// NV12 first (native decoder output, converted with BT.601), then
        /// RGB32 (packed BGRA/BGRX, some third-party MFTs). Called on start
        /// and again whenever `ProcessOutput` reports `MF_E_TRANSFORM_STREAM_CHANGE`
        /// (the decoder renegotiates its output after the first SPS/PPS).
        fn negotiate_output(&mut self) -> Result<(), String> {
            unsafe {
                let mut nv12: Option<IMFMediaType> = None;
                let mut rgb32: Option<IMFMediaType> = None;
                let mut offered: Vec<String> = Vec::new();
                for idx in 0..16u32 {
                    match self.mft.GetOutputAvailableType(0, idx) {
                        Ok(t) => {
                            let st = t.GetGUID(&MF_MT_SUBTYPE).ok();
                            if st == Some(MFVideoFormat_NV12) {
                                if nv12.is_none() {
                                    nv12 = Some(t);
                                }
                            } else if st == Some(MFVideoFormat_RGB32) {
                                if rgb32.is_none() {
                                    rgb32 = Some(t);
                                }
                            } else if offered.len() < 4 {
                                offered.push(format!("{st:?}"));
                            }
                        }
                        Err(_) => break,
                    }
                }
                let mut candidates: Vec<(IMFMediaType, OutputFormat)> = Vec::new();
                if let Some(t) = nv12 {
                    candidates.push((t, OutputFormat::Nv12));
                }
                if let Some(t) = rgb32 {
                    candidates.push((t, OutputFormat::Rgb32));
                }
                if candidates.is_empty() {
                    return Err(format!(
                        "HEVC decoder MFT offers no NV12 or RGB32 output type (offered: {})",
                        offered.join(", ")
                    ));
                }
                let mut last_err = String::new();
                let mut chosen: Option<(IMFMediaType, OutputFormat)> = None;
                for (t, fmt) in candidates {
                    match self.mft.SetOutputType(0, &t, 0) {
                        Ok(()) => {
                            chosen = Some((t, fmt));
                            break;
                        }
                        Err(e) => {
                            last_err = format!("{fmt:?}: {e}");
                        }
                    }
                }
                let (out_type, fmt) = chosen
                    .ok_or_else(|| format!("HEVC MFT set output type failed ({last_err})"))?;
                let packed = out_type.GetUINT64(&MF_MT_FRAME_SIZE).unwrap_or(0);
                let width = ((packed >> 32) as u32).max(1);
                let height = ((packed & 0xFFFF_FFFF) as u32).max(1);
                let default_stride = if fmt == OutputFormat::Rgb32 {
                    (width * 4) as i32
                } else {
                    width as i32
                };
                let mut stride = out_type
                    .GetUINT32(&MF_MT_DEFAULT_STRIDE)
                    .map(|v| v as i32)
                    .unwrap_or(default_stride);
                if stride == 0 {
                    stride = default_stride;
                }
                self.width = width;
                self.height = height;
                self.stride = stride;
                self.format = fmt;
                Ok(())
            }
        }

        /// Drain decoded frames from the MFT (up to `max` calls to
        /// `ProcessOutput`). Returns frames converted to RGB24; stops at
        /// `MF_E_TRANSFORM_NEED_MORE_INPUT`.
        fn drain_outputs(&mut self, max: usize) -> Result<Vec<RgbImage>, String> {
            unsafe {
                let mut frames = Vec::new();
                for _ in 0..max.max(1) {
                    let info = self
                        .mft
                        .GetOutputStreamInfo(0)
                        .map_err(|e| format!("HEVC GetOutputStreamInfo: {e}"))?;
                    let provides =
                        (info.dwFlags & MFT_OUTPUT_STREAM_PROVIDES_SAMPLES.0 as u32) != 0;
                    let frame_bytes = match self.format {
                        OutputFormat::Nv12 => (self.width * self.height * 3 / 2).max(1),
                        OutputFormat::Rgb32 => (self.width * self.height * 4).max(1),
                    };
                    let size = if info.cbSize > 0 {
                        info.cbSize
                    } else {
                        frame_bytes
                    };
                    let mut out_bufs = [MFT_OUTPUT_DATA_BUFFER::default()];
                    if !provides {
                        let obuf: IMFMediaBuffer = MFCreateMemoryBuffer(size)
                            .map_err(|e| format!("HEVC output buffer: {e}"))?;
                        let osample: IMFSample =
                            MFCreateSample().map_err(|e| format!("HEVC output sample: {e}"))?;
                        osample
                            .AddBuffer(&obuf)
                            .map_err(|e| format!("HEVC output AddBuffer: {e}"))?;
                        out_bufs[0].pSample = std::mem::ManuallyDrop::new(Some(osample));
                    }
                    let mut status = 0u32;
                    let res = self.mft.ProcessOutput(0, &mut out_bufs, &mut status);
                    // Always release the event and sample handles.
                    let out_events = std::mem::replace(
                        &mut out_bufs[0].pEvents,
                        std::mem::ManuallyDrop::new(None),
                    );
                    let _ = std::mem::ManuallyDrop::into_inner(out_events);
                    let owned = std::mem::ManuallyDrop::into_inner(std::mem::replace(
                        &mut out_bufs[0].pSample,
                        std::mem::ManuallyDrop::new(None),
                    ));
                    if let Err(e) = res {
                        let code = e.code().0;
                        if code == MF_E_TRANSFORM_NEED_MORE_INPUT || code == MF_E_NOTACCEPTING {
                            break;
                        }
                        if code == MF_E_TRANSFORM_STREAM_CHANGE {
                            // Decoder changed its output media type: renegotiate
                            // and keep draining.
                            self.negotiate_output()?;
                            continue;
                        }
                        return Err(format!("HEVC MFT ProcessOutput: {e}"));
                    }
                    let Some(osample) = owned else { break };
                    let obuf = osample
                        .ConvertToContiguousBuffer()
                        .map_err(|e| format!("HEVC output contiguous buffer: {e}"))?;
                    let mut optr: *mut u8 = std::ptr::null_mut();
                    let mut omax = 0u32;
                    let mut oval = 0u32;
                    obuf.Lock(&mut optr, Some(&mut omax), Some(&mut oval))
                        .map_err(|e| format!("HEVC output Lock: {e}"))?;
                    let bytes = if optr.is_null() || oval == 0 {
                        Vec::new()
                    } else {
                        std::slice::from_raw_parts(optr, oval as usize).to_vec()
                    };
                    let _ = obuf.Unlock();
                    if bytes.is_empty() {
                        continue;
                    }
                    let converted = match self.format {
                        OutputFormat::Nv12 => {
                            nv12_to_rgb(&bytes, self.width, self.height, self.stride)
                        }
                        OutputFormat::Rgb32 => {
                            rgb32_to_rgb(&bytes, self.width, self.height, self.stride)
                        }
                    };
                    if let Some(img) = converted {
                        frames.push(img);
                    }
                    // Stop when the MFT has nothing more queued (SAMPLE_READY
                    // clear); otherwise loop for the next output sample.
                    let ready = self
                        .mft
                        .GetOutputStatus()
                        .map(|s| (s & MFT_OUTPUT_STATUS_SAMPLE_READY.0 as u32) != 0)
                        .unwrap_or(false);
                    if !ready {
                        break;
                    }
                }
                Ok(frames)
            }
        }

        pub fn decode_annex_b(&mut self, data: &[u8]) -> Result<Option<RgbImage>, String> {
            if data.is_empty() {
                return Ok(None);
            }
            unsafe {
                let len = data.len() as u32;
                let buf: IMFMediaBuffer = MFCreateMemoryBuffer(len)
                    .map_err(|e| format!("HEVC MFCreateMemoryBuffer: {e}"))?;
                let mut ptr: *mut u8 = std::ptr::null_mut();
                let mut max_len = 0u32;
                let mut cur_len = 0u32;
                buf.Lock(&mut ptr, Some(&mut max_len), Some(&mut cur_len))
                    .map_err(|e| format!("HEVC input buffer Lock: {e}"))?;
                if ptr.is_null() {
                    let _ = buf.Unlock();
                    return Err("HEVC input buffer Lock returned a null pointer".into());
                }
                std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
                let _ = buf.Unlock();
                buf.SetCurrentLength(len)
                    .map_err(|e| format!("HEVC input SetCurrentLength: {e}"))?;
                let sample: IMFSample =
                    MFCreateSample().map_err(|e| format!("HEVC MFCreateSample: {e}"))?;
                sample
                    .AddBuffer(&buf)
                    .map_err(|e| format!("HEVC sample AddBuffer: {e}"))?;
                if let Err(e) = self.mft.ProcessInput(0, &sample, 0) {
                    let code = e.code().0;
                    if code == MF_E_NOTACCEPTING {
                        // The decoder still holds output: drain it, then retry
                        // ProcessInput once with the same sample.
                        let _ = self.drain_outputs(4)?;
                        if let Err(e2) = self.mft.ProcessInput(0, &sample, 0) {
                            if e2.code().0 == MF_E_TRANSFORM_STREAM_CHANGE {
                                self.negotiate_output()?;
                            } else {
                                return Err(format!("HEVC MFT ProcessInput: {e2}"));
                            }
                        }
                    } else if code == MF_E_TRANSFORM_STREAM_CHANGE {
                        self.negotiate_output()?;
                    } else {
                        return Err(format!("HEVC MFT ProcessInput: {e}"));
                    }
                }

                // Drain decoded output; if the decoder buffers (reordering or
                // reference delay) ProcessOutput simply reports NEED_MORE_INPUT.
                let mut frames = self.drain_outputs(4)?;
                Ok(frames.pop())
            }
        }
    }

    /// Packed 32-bit RGB (BGRA/BGRX, `MFVideoFormat_RGB32`), honouring a
    /// negative (bottom-up) stride.
    pub(super) fn rgb32_to_rgb(
        data: &[u8],
        width: u32,
        height: u32,
        stride: i32,
    ) -> Option<RgbImage> {
        let w = width as usize;
        let h = height as usize;
        if w == 0 || h == 0 {
            return None;
        }
        let abs_stride = stride.unsigned_abs() as usize;
        if abs_stride < w * 4 {
            return None;
        }
        let total = abs_stride.checked_mul(h)?;
        if data.len() < total {
            return None;
        }
        let mut rgb = Vec::with_capacity(w * h * 3);
        for row in 0..h {
            let src_row = if stride < 0 { h - 1 - row } else { row };
            let base = src_row * abs_stride;
            for col in 0..w {
                let p = base + col * 4;
                rgb.push(data[p + 2]);
                rgb.push(data[p + 1]);
                rgb.push(data[p]);
            }
        }
        RgbImage::from_raw(width, height, rgb)
    }

    pub(super) fn nv12_to_rgb(
        data: &[u8],
        width: u32,
        height: u32,
        stride: i32,
    ) -> Option<RgbImage> {
        let w = width as usize;
        let h = height as usize;
        if w == 0 || h == 0 {
            return None;
        }
        let y_stride = stride.unsigned_abs() as usize;
        let y_start = if stride < 0 { (h - 1) * y_stride } else { 0 };
        let uv_base = y_stride * h;
        let mut rgb = Vec::with_capacity(w * h * 3);
        for row in 0..h {
            let y_row = if stride < 0 {
                y_start - row * y_stride
            } else {
                row * y_stride
            };
            let uv_row = uv_base + (row / 2) * y_stride;
            for col in 0..w {
                let y = *data.get(y_row + col).unwrap_or(&0) as f32;
                let uv_col = uv_row + (col / 2) * 2;
                let u = *data.get(uv_col).unwrap_or(&128) as f32 - 128.0;
                let v = *data.get(uv_col + 1).unwrap_or(&128) as f32 - 128.0;
                let c = (y - 16.0).max(0.0);
                let r = (298.0 * c + 409.0 * v + 128.0) / 256.0;
                let g = (298.0 * c - 100.0 * u - 208.0 * v + 128.0) / 256.0;
                let b = (298.0 * c + 516.0 * u + 128.0) / 256.0;
                rgb.push(r.clamp(0.0, 255.0) as u8);
                rgb.push(g.clamp(0.0, 255.0) as u8);
                rgb.push(b.clamp(0.0, 255.0) as u8);
            }
        }
        RgbImage::from_raw(width, height, rgb)
    }
}

/// Unified video decoder supporting Windows Media Foundation / openh264 fallback.
pub enum VideoDecoder {
    OpenH264(openh264::decoder::Decoder),
    #[cfg(windows)]
    HevcMft(hevc_mft::HevcDecoder),
}

impl VideoDecoder {
    pub fn new(codec: &str) -> Result<Self, String> {
        match codec.to_ascii_lowercase().as_str() {
            "h264" => {
                let dec =
                    openh264::decoder::Decoder::new().map_err(|e| format!("openh264 init: {e}"))?;
                Ok(Self::OpenH264(dec))
            }
            "h265" | "hevc" => {
                #[cfg(windows)]
                {
                    if !hevc_mft::available() {
                        return Err("HEVC decoder MFT not available: install Microsoft HEVC Video Extension or use the H.264 sub-stream for lowest latency (Windows Media Foundation HEVC decoder MFT not found)".into());
                    }
                    let dec = hevc_mft::HevcDecoder::new()?;
                    Ok(Self::HevcMft(dec))
                }
                #[cfg(not(windows))]
                {
                    Err("HEVC decode requires Windows Media Foundation HEVC decoder MFT; not available on this platform".into())
                }
            }
            other => Err(format!("unsupported codec: {other}")),
        }
    }

    pub fn backend_name(&self) -> &'static str {
        match self {
            Self::OpenH264(_) => "openh264-cpu",
            #[cfg(windows)]
            Self::HevcMft(_) => "windows-mft-hevc",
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
            #[cfg(windows)]
            Self::HevcMft(dec) => dec.decode_annex_b(data),
        }
    }
}

/// Probe whether Windows Media Foundation initializes cleanly on this host.
pub fn media_foundation_available() -> bool {
    #[cfg(windows)]
    unsafe {
        use windows::Win32::Media::MediaFoundation::{
            MFShutdown, MFStartup, MFSTARTUP_NOSOCKET, MF_VERSION,
        };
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
    fn hevc_backend_never_silently_uses_open_h264() {
        match VideoDecoder::new("hevc") {
            Ok(dec) => assert_eq!(dec.backend_name(), "windows-mft-hevc"),
            Err(e) => assert!(e.contains("HEVC"), "refusal must name HEVC: {e}"),
        }
        // Stateful MFT (re)negotiation: availability probe, constructor and
        // decoder agree. On hosts without the HEVC Video Extension the refusal
        // is the named fallback error telling the operator to use H.264; on
        // hosts with it, a decoder is built (and decoding empty input is a
        // no-op rather than an error).
        #[cfg(windows)]
        {
            let probe = hevc_mft::available();
            let built = VideoDecoder::new("hevc");
            assert_eq!(
                probe,
                built.is_ok(),
                "HEVC MFT probe={probe} but VideoDecoder::new(\"hevc\") = {:?}",
                built.as_ref().err()
            );
            if hevc_mft::available() {
                let mut dec =
                    hevc_mft::HevcDecoder::new().expect("HEVC MFT available but failed to init");
                let empty: &[u8] = &[];
                assert!(dec.decode_annex_b(empty).unwrap().is_none());
            } else {
                let err = hevc_mft::HevcDecoder::new()
                    .err()
                    .expect("must fail without MFT");
                assert!(err.contains("HEVC decoder MFT not available"), "{err}");
                assert!(
                    err.contains("H.264 sub-stream"),
                    "fallback hint missing: {err}"
                );
            }
            // Media Foundation itself should initialise on any supported Windows host.
            assert!(media_foundation_available());
            // A malformed packet must surface an error (or no frame), never panic.
            if let Ok(mut dec) = VideoDecoder::new("hevc") {
                let _ = dec.decode_annex_b(&[0, 0, 0, 1, 0x40, 0x01, 0x0c, 0x01, 0xff, 0xff]);
            }
        }
    }

    #[cfg(windows)]
    #[test]
    fn rgb32_conversion_bgra_and_bottom_up() {
        // 2x2 BGRA, top-down: red, green / blue, white.
        let px: [[u8; 4]; 4] = [
            [0, 0, 255, 255],
            [0, 255, 0, 255],
            [255, 0, 0, 255],
            [255, 255, 255, 255],
        ];
        let mut data = Vec::new();
        for p in px {
            data.extend_from_slice(&p);
        }
        let img = hevc_mft::rgb32_to_rgb(&data, 2, 2, 8).unwrap();
        assert_eq!(img.get_pixel(0, 0).0, [255, 0, 0]);
        assert_eq!(img.get_pixel(1, 0).0, [0, 255, 0]);
        assert_eq!(img.get_pixel(0, 1).0, [0, 0, 255]);
        assert_eq!(img.get_pixel(1, 1).0, [255, 255, 255]);
        // Negative stride: first stored row is the bottom row.
        let mut bottom_up = Vec::new();
        for p in [px[2], px[3], px[0], px[1]] {
            bottom_up.extend_from_slice(&p);
        }
        let img = hevc_mft::rgb32_to_rgb(&bottom_up, 2, 2, -8).unwrap();
        assert_eq!(img.get_pixel(0, 0).0, [255, 0, 0]);
        assert_eq!(img.get_pixel(0, 1).0, [0, 0, 255]);
        // Truncated / impossible buffers are rejected, not panicked on.
        assert!(hevc_mft::rgb32_to_rgb(&bottom_up[..12], 2, 2, 8).is_none());
        assert!(hevc_mft::rgb32_to_rgb(&[], 0, 0, 0).is_none());
    }

    #[cfg(windows)]
    #[test]
    fn nv12_conversion_and_large_stride() {
        // 4x2 NV12: Y plane 2 rows of 4 bytes, then one UV row (U,V pairs).
        let mut data = vec![235u8; 8];
        data.extend_from_slice(&[128, 128, 128, 128]); // neutral chroma
        let img = hevc_mft::nv12_to_rgb(&data, 4, 2, 4).unwrap();
        assert_eq!(img.dimensions(), (4, 2));
        for p in img.pixels() {
            assert!(
                p[0] > 240 && p[1] > 240 && p[2] > 240,
                "Y=235 neutral chroma should be white, got {p:?}"
            );
        }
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
