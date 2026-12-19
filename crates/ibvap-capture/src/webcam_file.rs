//! Local video file, Windows webcam (Media Foundation IMFSourceReader),
//! and optional `yt-dlp` subprocess URL resolution.
use crate::{Frame, FrameSource};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// H.264 (AVC) video-only/compatible format, matching the Python backend.
pub const YT_DLP_FORMAT: &str =
    "bestvideo[vcodec^=avc][height<=720]/bestvideo[height<=720]/best[height<=720]/best";

#[derive(Debug, Clone, Default)]
pub struct YtDlpProbe {
    pub direct_url: String,
    pub width: u32,
    pub height: u32,
    pub fps: Option<f64>,
    pub expires_at: Option<u64>,
    pub title: Option<String>,
    pub is_live: bool,
    pub duration: f64,
}

/// Parse `?expire=<epoch>` or `/expire/<epoch>` from a resolved media URL.
pub fn parse_expiry_epoch(url: &str) -> Option<u64> {
    fn digits_after(s: &str) -> Option<u64> {
        let n: String = s.chars().take_while(|c| c.is_ascii_digit()).collect();
        if n.is_empty() {
            None
        } else {
            n.parse::<u64>().ok()
        }
    }
    if let Some(pos) = url.find("expire=") {
        if let Some(epoch) = digits_after(&url[pos + "expire=".len()..]) {
            return Some(epoch);
        }
    }
    if let Some(pos) = url.find("/expire/") {
        if let Some(epoch) = digits_after(&url[pos + "/expire/".len()..]) {
            return Some(epoch);
        }
    }
    None
}

/// Probe a video URL with `yt-dlp --dump-single-json` and pick the H.264
/// compatible format. Missing binary or non-zero exit is a named error.
pub fn probe_ytdlp(url: &str) -> Result<YtDlpProbe, String> {
    probe_ytdlp_timeout(url, 20.0)
}

/// Probe with a bounded network timeout so a dead link cannot hang the worker.
pub fn probe_ytdlp_timeout(url: &str, timeout_s: f64) -> Result<YtDlpProbe, String> {
    let timeout_arg = timeout_s.clamp(1.0, 300.0).ceil().to_string();
    let out = std::process::Command::new("yt-dlp")
        .args([
            "--no-playlist",
            "--dump-single-json",
            "--socket-timeout",
            &timeout_arg,
            "-f",
            YT_DLP_FORMAT,
            url,
        ])
        .output()
        .map_err(|e| format!("yt-dlp not found or failed: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("yt-dlp exited {}: {}", out.status, err.trim()));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let v: serde_json::Value = serde_json::from_str(text.trim())
        .map_err(|e| format!("yt-dlp returned invalid JSON: {e}"))?;
    let mut direct = v.get("url").and_then(|x| x.as_str()).map(str::to_string);
    if direct.is_none() {
        if let Some(formats) = v.get("requested_formats").and_then(|x| x.as_array()) {
            direct = formats
                .iter()
                .find_map(|f| f.get("url").and_then(|u| u.as_str()).map(str::to_string))
                .or_else(|| {
                    formats
                        .last()
                        .and_then(|f| f.get("url")?.as_str())
                        .map(str::to_string)
                });
        }
    }
    let direct_url = direct
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| "yt-dlp JSON has no playable url".to_string())?;
    let num_field = |key: &str| -> Option<f64> {
        v.get(key).and_then(|x| x.as_f64()).or_else(|| {
            v.get("requested_formats")
                .and_then(|x| x.as_array())
                .and_then(|a| a.iter().find_map(|f| f.get(key).and_then(|x| x.as_f64())))
        })
    };
    let fps = num_field("fps");
    let width = num_field("width").unwrap_or(0.0).clamp(0.0, 16_384.0) as u32;
    let height = num_field("height").unwrap_or(0.0).clamp(0.0, 16_384.0) as u32;
    Ok(YtDlpProbe {
        expires_at: parse_expiry_epoch(&direct_url),
        direct_url,
        width,
        height,
        fps,
        title: v.get("title").and_then(|x| x.as_str()).map(str::to_string),
        is_live: v.get("is_live").and_then(|x| x.as_bool()).unwrap_or(false),
        duration: v.get("duration").and_then(|x| x.as_f64()).unwrap_or(0.0),
    })
}

/// Check whether `yt-dlp` is available on PATH and resolve a direct media URL.
pub fn resolve_ytdlp_url(url: &str) -> Result<String, String> {
    probe_ytdlp(url).map(|p| p.direct_url)
}

#[cfg(windows)]
mod mf_reader {
    use image::RgbImage;
    use windows::core::HSTRING;
    use windows::Win32::Media::MediaFoundation::{
        IMFActivate, IMFAttributes, IMFMediaBuffer, IMFMediaSource, IMFMediaType, IMFSample,
        IMFSourceReader, MFCreateAttributes, MFCreateMediaType,
        MFCreateSourceReaderFromMediaSource, MFCreateSourceReaderFromURL, MFEnumDeviceSources,
        MFMediaType_Video, MFShutdown, MFStartup, MFVideoFormat_RGB32, MFSTARTUP_NOSOCKET,
        MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID,
        MF_MT_DEFAULT_STRIDE, MF_MT_FRAME_SIZE, MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE,
        MF_SOURCE_READER_DISABLE_DXVA,
        MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, MF_SOURCE_READER_FIRST_VIDEO_STREAM, MF_VERSION,
    };
    use windows::Win32::System::Com::{CoInitializeEx, COINIT_MULTITHREADED};

    pub struct MfVideoReader {
        reader: IMFSourceReader,
        width: u32,
        height: u32,
        /// Row pitch in bytes for the RGB32 output (negative = bottom-up).
        stride: i32,
        loop_file: bool,
        url: Option<String>,
    }

    unsafe impl Send for MfVideoReader {}

    fn init_mf() {
        unsafe {
            let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
            let _ = MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET);
        }
    }

    /// Open a Source Reader for a file/URL with the video processor enabled,
    /// so compressed frames (H.264, MPEG-4 Part 2, ...) are converted to the
    /// RGB24 output `set_rgb24_output` asks for. Without
    /// `MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING` the reader only accepts the
    /// decoder's native NV12 output and `SetCurrentMediaType(RGB24)` fails
    /// with `MF_E_INVALIDMEDIATYPE` for every file.
    fn open_url_reader(url: &str) -> Result<IMFSourceReader, String> {
        unsafe {
            let mut attrs: Option<IMFAttributes> = None;
            MFCreateAttributes(&mut attrs, 2).map_err(|e| format!("MFCreateAttributes: {e}"))?;
            let attrs = attrs.ok_or_else(|| "missing IMFAttributes".to_string())?;
            attrs
                .SetUINT32(&MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, 1)
                .map_err(|e| format!("SetUINT32 video processing: {e}"))?;
            attrs
                .SetUINT32(&MF_SOURCE_READER_DISABLE_DXVA, 1)
                .map_err(|e| format!("SetUINT32 disable dxva: {e}"))?;
            let h = HSTRING::from(url);
            MFCreateSourceReaderFromURL(&h, &attrs)
                .map_err(|e| format!("MFCreateSourceReaderFromURL: {e}"))
        }
    }

    /// Ask the reader for top-down RGB32 (BGRA in memory) and return
    /// (width, height, stride). The Source Reader's video processor only
    /// offers RGB32 here: RGB24 is rejected with MF_E_INVALIDMEDIATYPE for
    /// H.264 and MPEG-4 files alike. The returned buffer can be taller than
    /// the picture (e.g. 1080 -> 1088 rows), and stride is negative for
    /// bottom-up buffers, so callers must walk rows by the pitch.
    fn set_rgb32_output(reader: &IMFSourceReader) -> Result<(u32, u32, i32), String> {
        unsafe {
            let mt: IMFMediaType =
                MFCreateMediaType().map_err(|e| format!("MFCreateMediaType: {e}"))?;
            mt.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)
                .map_err(|e| format!("SetGUID major: {e}"))?;
            mt.SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_RGB32)
                .map_err(|e| format!("SetGUID rgb32: {e}"))?;
            reader
                .SetCurrentMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32, None, &mt)
                .map_err(|e| format!("SetCurrentMediaType RGB32: {e}"))?;
            let cur = reader
                .GetCurrentMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32)
                .map_err(|e| format!("GetCurrentMediaType: {e}"))?;
            let packed = cur
                .GetUINT64(&MF_MT_FRAME_SIZE)
                .map_err(|e| format!("GetUINT64 frame_size: {e}"))?;
            let w = ((packed >> 32) as u32).max(1);
            let h = ((packed & 0xFFFF_FFFF) as u32).max(1);
            let stride = cur
                .GetUINT32(&MF_MT_DEFAULT_STRIDE)
                .map(|v| v as i32)
                .ok()
                .filter(|s| s.unsigned_abs() >= w.saturating_mul(4))
                .unwrap_or((w * 4) as i32);
            Ok((w, h, stride))
        }
    }

    impl MfVideoReader {
        pub fn from_url(url: &str, loop_file: bool) -> Result<Self, String> {
            init_mf();
            let reader = open_url_reader(url)?;
            let (width, height, stride) = set_rgb32_output(&reader)?;
            Ok(Self {
                reader,
                width,
                height,
                stride,
                loop_file,
                url: Some(url.to_string()),
            })
        }

        pub fn from_webcam_index(index: usize) -> Result<Self, String> {
            init_mf();
            unsafe {
                let mut attrs: Option<IMFAttributes> = None;
                MFCreateAttributes(&mut attrs, 1)
                    .map_err(|e| format!("MFCreateAttributes: {e}"))?;
                let attrs = attrs.ok_or_else(|| "missing IMFAttributes".to_string())?;
                attrs
                    .SetGUID(
                        &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE,
                        &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID,
                    )
                    .map_err(|e| format!("SetGUID vidcap: {e}"))?;
                let mut devs_ptr: *mut Option<IMFActivate> = std::ptr::null_mut();
                let mut count = 0u32;
                MFEnumDeviceSources(&attrs, &mut devs_ptr, &mut count)
                    .map_err(|e| format!("MFEnumDeviceSources: {e}"))?;
                let slice = if count == 0 || devs_ptr.is_null() {
                    &[]
                } else {
                    std::slice::from_raw_parts(devs_ptr, count as usize)
                };
                let act = slice
                    .get(index)
                    .and_then(|opt| opt.as_ref())
                    .ok_or_else(|| format!("webcam index {index} not found ({count} devices)"))?;
                let source: IMFMediaSource = act
                    .ActivateObject()
                    .map_err(|e| format!("webcam ActivateObject: {e}"))?;
                let reader = MFCreateSourceReaderFromMediaSource(&source, None)
                    .map_err(|e| format!("MFCreateSourceReaderFromMediaSource: {e}"))?;
                let (width, height, stride) = set_rgb32_output(&reader)?;
                Ok(Self {
                    reader,
                    width,
                    height,
                    stride,
                    loop_file: false,
                    url: None,
                })
            }
        }

        pub fn next_rgb(&mut self) -> Result<Option<RgbImage>, String> {
            unsafe {
                for _ in 0..8 {
                    let mut flags = 0u32;
                    let mut sample: Option<IMFSample> = None;
                    let mut actual_stream = 0u32;
                    let mut ts = 0i64;
                    self.reader
                        .ReadSample(
                            MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32,
                            0,
                            Some(&mut actual_stream),
                            Some(&mut flags),
                            Some(&mut ts),
                            Some(&mut sample),
                        )
                        .map_err(|e| format!("ReadSample: {e}"))?;

                    // MF_SOURCE_READERF_ENDOFSTREAM = 0x2
                    if (flags & 0x2) != 0 {
                        if self.loop_file {
                            if let Some(u) = &self.url {
                                if let Ok(r2) = open_url_reader(u) {
                                    if let Ok((w, h2, st)) = set_rgb32_output(&r2) {
                                        self.reader = r2;
                                        self.width = w;
                                        self.height = h2;
                                        self.stride = st;
                                        continue;
                                    }
                                }
                            }
                        }
                        return Ok(None);
                    }
                    let Some(samp) = sample else {
                        continue;
                    };
                    let buf: IMFMediaBuffer = samp
                        .ConvertToContiguousBuffer()
                        .map_err(|e| format!("ConvertToContiguousBuffer: {e}"))?;
                    let mut ptr: *mut u8 = std::ptr::null_mut();
                    let mut max_len = 0u32;
                    let mut cur_len = 0u32;
                    buf.Lock(&mut ptr, Some(&mut max_len), Some(&mut cur_len))
                        .map_err(|e| format!("IMFMediaBuffer::Lock: {e}"))?;
                    let w = self.width as usize;
                    let h = self.height as usize;
                    let stride = self.stride;
                    let pitch = stride.unsigned_abs() as usize;
                    let slice = std::slice::from_raw_parts(ptr, cur_len as usize);
                    // RGB32 is BGRA in memory; a negative stride means the
                    // first row in memory is the bottom row of the picture.
                    let res = if pitch >= w * 4 && cur_len as usize >= pitch * (h - 1) + w * 4 {
                        let mut rgb = Vec::with_capacity(w * h * 3);
                        for row in 0..h {
                            let src_row = if stride < 0 { h - 1 - row } else { row };
                            let start = src_row * pitch;
                            let line = &slice[start..start + w * 4];
                            for px in line.as_chunks::<4>().0 {
                                rgb.push(px[2]);
                                rgb.push(px[1]);
                                rgb.push(px[0]);
                            }
                        }
                        RgbImage::from_raw(self.width, self.height, rgb)
                    } else {
                        None
                    };
                    let _ = buf.Unlock();
                    if let Some(img) = res {
                        return Ok(Some(img));
                    }
                }
                Ok(None)
            }
        }
    }

    impl Drop for MfVideoReader {
        fn drop(&mut self) {
            unsafe {
                let _ = MFShutdown();
            }
        }
    }
}

pub enum VideoSourceKind {
    File(String),
    Webcam(usize),
    YtDlp(String),
}

pub struct MediaFoundationSource {
    pub cam_id: i64,
    #[cfg(windows)]
    reader: Option<mf_reader::MfVideoReader>,
    pub last_error: String,
    page_url: Option<String>,
    direct_url: Option<String>,
    expires_at: Option<u64>,
    fps: Option<f64>,
    next_due: Option<Instant>,
    next_retry: Option<Instant>,
    seq: u64,
}

impl MediaFoundationSource {
    pub fn open_file(cam_id: i64, path: &str, loop_file: bool) -> Self {
        #[cfg(windows)]
        {
            match mf_reader::MfVideoReader::from_url(path, loop_file) {
                Ok(r) => Self {
                    cam_id,
                    reader: Some(r),
                    last_error: String::new(),
                    page_url: None,
                    direct_url: Some(path.to_string()),
                    expires_at: parse_expiry_epoch(path),
                    fps: None,
                    next_due: None,
                    next_retry: None,
                    seq: 0,
                },
                Err(e) => Self {
                    cam_id,
                    reader: None,
                    last_error: e,
                    page_url: None,
                    direct_url: Some(path.to_string()),
                    expires_at: parse_expiry_epoch(path),
                    fps: None,
                    next_due: None,
                    next_retry: None,
                    seq: 0,
                },
            }
        }
        #[cfg(not(windows))]
        {
            let _ = (path, loop_file);
            Self {
                cam_id,
                last_error: "MediaFoundation is Windows-only".into(),
                page_url: None,
                direct_url: None,
                expires_at: None,
                fps: None,
                next_due: None,
                next_retry: None,
                seq: 0,
            }
        }
    }

    pub fn open_webcam(cam_id: i64, index: usize) -> Self {
        #[cfg(windows)]
        {
            match mf_reader::MfVideoReader::from_webcam_index(index) {
                Ok(r) => Self {
                    cam_id,
                    reader: Some(r),
                    last_error: String::new(),
                    page_url: None,
                    direct_url: None,
                    expires_at: None,
                    fps: None,
                    next_due: None,
                    next_retry: None,
                    seq: 0,
                },
                Err(e) => Self {
                    cam_id,
                    reader: None,
                    last_error: e,
                    page_url: None,
                    direct_url: None,
                    expires_at: None,
                    fps: None,
                    next_due: None,
                    next_retry: None,
                    seq: 0,
                },
            }
        }
        #[cfg(not(windows))]
        {
            let _ = index;
            Self {
                cam_id,
                last_error: "MediaFoundation is Windows-only".into(),
                page_url: None,
                direct_url: None,
                expires_at: None,
                fps: None,
                next_due: None,
                next_retry: None,
                seq: 0,
            }
        }
    }

    pub fn open_ytdlp(cam_id: i64, page_url: &str) -> Self {
        match probe_ytdlp(page_url) {
            Ok(probe) => {
                let mut s = Self::open_file(cam_id, &probe.direct_url, true);
                s.page_url = Some(page_url.to_string());
                s.direct_url = Some(probe.direct_url);
                s.expires_at = probe.expires_at;
                s.fps = probe.fps;
                s
            }
            Err(e) => Self {
                cam_id,
                #[cfg(windows)]
                reader: None,
                last_error: e,
                page_url: Some(page_url.to_string()),
                direct_url: None,
                expires_at: None,
                fps: None,
                next_due: None,
                next_retry: None,
                seq: 0,
            },
        }
    }

    /// Stream FPS used by the internal pacer, when yt-dlp reported one.
    pub fn stream_fps(&self) -> Option<f64> {
        self.fps.filter(|f| f.is_finite() && *f > 0.0)
    }

    #[cfg(windows)]
    fn refresh_if_needed(&mut self) {
        let Some(page) = self.page_url.clone() else {
            return;
        };
        let now_epoch = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let expired = self
            .expires_at
            .map(|exp| now_epoch + 60 >= exp)
            .unwrap_or(false);
        // Re-resolve when the media URL is about to expire, or when a previous
        // open/probe failed and there is no reader yet.
        if self.reader.is_some() && !expired {
            return;
        }
        if let Some(retry_at) = self.next_retry {
            if Instant::now() < retry_at {
                return;
            }
        }
        match probe_ytdlp(&page) {
            Ok(probe) => match mf_reader::MfVideoReader::from_url(&probe.direct_url, true) {
                Ok(r) => {
                    self.reader = Some(r);
                    self.direct_url = Some(probe.direct_url);
                    self.expires_at = probe.expires_at;
                    self.fps = probe.fps;
                    self.next_due = None;
                    self.next_retry = None;
                    self.last_error.clear();
                }
                Err(e) => {
                    self.last_error = e;
                    self.next_retry = Some(Instant::now() + Duration::from_secs(30));
                }
            },
            Err(e) => {
                self.last_error = e;
                self.next_retry = Some(Instant::now() + Duration::from_secs(30));
            }
        }
    }
}

impl FrameSource for MediaFoundationSource {
    fn self_paced(&self) -> bool {
        self.page_url.is_some() && self.stream_fps().is_some()
    }

    fn next_frame(&mut self) -> Option<Frame> {
        #[cfg(windows)]
        {
            self.refresh_if_needed();
            self.reader.as_ref()?;
            if let Some(fps) = self.fps {
                if fps.is_finite() && fps > 0.0 {
                    let interval = Duration::from_secs_f64(1.0 / fps.clamp(1.0, 120.0));
                    let now = Instant::now();
                    if let Some(due) = self.next_due {
                        if due > now {
                            std::thread::sleep(due - now);
                        }
                    }
                    let after = Instant::now();
                    self.next_due = Some(match self.next_due {
                        Some(prev) if prev + interval > after => prev + interval,
                        _ => after + interval,
                    });
                }
            }
            let reader = self.reader.as_mut()?;
            match reader.next_rgb() {
                Ok(Some(img)) => {
                    self.seq += 1;
                    Some(Frame {
                        cam_id: self.cam_id,
                        seq: self.seq,
                        image: img,
                    })
                }
                Ok(None) => {
                    if self.page_url.is_some() {
                        self.reader = None;
                        self.next_due = None;
                        self.next_retry = Some(Instant::now() + Duration::from_secs(30));
                    }
                    None
                }
                Err(e) => {
                    self.last_error = e;
                    if self.page_url.is_some() {
                        self.reader = None;
                        self.next_due = None;
                        self.next_retry = Some(Instant::now() + Duration::from_secs(30));
                    }
                    None
                }
            }
        }
        #[cfg(not(windows))]
        {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn youtube_expiry_parses_query_and_path_forms() {
        assert_eq!(
            parse_expiry_epoch("https://rr1.googlevideo.com/videoplayback?expire=1893456000&key=x"),
            Some(1_893_456_000)
        );
        assert_eq!(
            parse_expiry_epoch(
                "https://example.invalid/videoplayback/expire/1893456000/ip/1.2.3.4"
            ),
            Some(1_893_456_000)
        );
        assert_eq!(
            parse_expiry_epoch("https://example.invalid/no-expiry-here"),
            None
        );
        assert!(YT_DLP_FORMAT.contains("vcodec^=avc"));
    }
}
