//! Local video file, Windows webcam (Media Foundation IMFSourceReader),
//! and optional `yt-dlp` subprocess URL resolution.
use crate::{Frame, FrameSource};

/// Check whether `yt-dlp` is available on PATH and resolve a direct media URL.
pub fn resolve_ytdlp_url(url: &str) -> Result<String, String> {
    let out = std::process::Command::new("yt-dlp")
        .args(["--no-playlist", "-f", "best[ext=mp4]/best", "-g", url])
        .output()
        .map_err(|e| format!("yt-dlp not found or failed: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("yt-dlp exited {}: {}", out.status, err.trim()));
    }
    let resolved = String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "yt-dlp returned empty URL".to_string())?;
    Ok(resolved)
}

#[cfg(windows)]
mod mf_reader {
    use image::RgbImage;
    use windows::core::HSTRING;
    use windows::Win32::Media::MediaFoundation::{
        IMFActivate, IMFAttributes, IMFMediaBuffer, IMFMediaSource, IMFMediaType, IMFSample,
        IMFSourceReader, MFCreateAttributes, MFCreateMediaType, MFCreateSourceReaderFromMediaSource,
        MFCreateSourceReaderFromURL, MFEnumDeviceSources, MFShutdown, MFStartup,
        MFVideoFormat_RGB24, MFMediaType_Video, MFSTARTUP_NOSOCKET, MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE,
        MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID, MF_MT_FRAME_SIZE, MF_MT_MAJOR_TYPE,
        MF_MT_SUBTYPE, MF_SOURCE_READER_FIRST_VIDEO_STREAM, MF_VERSION,
    };
    use windows::Win32::System::Com::{CoInitializeEx, COINIT_MULTITHREADED};

    pub struct MfVideoReader {
        reader: IMFSourceReader,
        width: u32,
        height: u32,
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

    fn set_rgb24_output(reader: &IMFSourceReader) -> Result<(u32, u32), String> {
        unsafe {
            let mt: IMFMediaType = MFCreateMediaType().map_err(|e| format!("MFCreateMediaType: {e}"))?;
            mt.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)
                .map_err(|e| format!("SetGUID major: {e}"))?;
            mt.SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_RGB24)
                .map_err(|e| format!("SetGUID rgb24: {e}"))?;
            reader
                .SetCurrentMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32, None, &mt)
                .map_err(|e| format!("SetCurrentMediaType RGB24: {e}"))?;
            let cur = reader
                .GetCurrentMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32)
                .map_err(|e| format!("GetCurrentMediaType: {e}"))?;
            let packed = cur
                .GetUINT64(&MF_MT_FRAME_SIZE)
                .map_err(|e| format!("GetUINT64 frame_size: {e}"))?;
            let w = (packed >> 32) as u32;
            let h = (packed & 0xFFFF_FFFF) as u32;
            Ok((w.max(1), h.max(1)))
        }
    }

    impl MfVideoReader {
        pub fn from_url(url: &str, loop_file: bool) -> Result<Self, String> {
            init_mf();
            unsafe {
                let h = HSTRING::from(url);
                let reader = MFCreateSourceReaderFromURL(&h, None)
                    .map_err(|e| format!("MFCreateSourceReaderFromURL: {e}"))?;
                let (width, height) = set_rgb24_output(&reader)?;
                Ok(Self {
                    reader,
                    width,
                    height,
                    loop_file,
                    url: Some(url.to_string()),
                })
            }
        }

        pub fn from_webcam_index(index: usize) -> Result<Self, String> {
            init_mf();
            unsafe {
                let mut attrs: Option<IMFAttributes> = None;
                MFCreateAttributes(&mut attrs, 1).map_err(|e| format!("MFCreateAttributes: {e}"))?;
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
                let (width, height) = set_rgb24_output(&reader)?;
                Ok(Self {
                    reader,
                    width,
                    height,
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
                                let h = HSTRING::from(u.as_str());
                                if let Ok(r2) = MFCreateSourceReaderFromURL(&h, None) {
                                    if let Ok((w, h2)) = set_rgb24_output(&r2) {
                                        self.reader = r2;
                                        self.width = w;
                                        self.height = h2;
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
                    let expected = (self.width as usize) * (self.height as usize) * 3;
                    let slice = std::slice::from_raw_parts(ptr, cur_len as usize);
                    let res = if slice.len() >= expected {
                        // MF RGB24 is BGR byte order in memory.
                        let mut rgb = Vec::with_capacity(expected);
                        for px in slice[..expected].as_chunks::<3>().0 {
                            rgb.push(px[2]);
                            rgb.push(px[1]);
                            rgb.push(px[0]);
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
                    seq: 0,
                },
                Err(e) => Self {
                    cam_id,
                    reader: None,
                    last_error: e,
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
                    seq: 0,
                },
                Err(e) => Self {
                    cam_id,
                    reader: None,
                    last_error: e,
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
                seq: 0,
            }
        }
    }

    pub fn open_ytdlp(cam_id: i64, page_url: &str) -> Self {
        match resolve_ytdlp_url(page_url) {
            Ok(direct) => Self::open_file(cam_id, &direct, true),
            Err(e) => Self {
                cam_id,
                #[cfg(windows)]
                reader: None,
                last_error: e,
                seq: 0,
            },
        }
    }
}

impl FrameSource for MediaFoundationSource {
    fn next_frame(&mut self) -> Option<Frame> {
        #[cfg(windows)]
        {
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
                Ok(None) => None,
                Err(e) => {
                    self.last_error = e;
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
