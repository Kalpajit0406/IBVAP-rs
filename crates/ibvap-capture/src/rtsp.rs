//! Real RTSP capture (Phase 4).
//!
//! Transport/depacketization: `retina` (pure Rust, ONVIF-camera proven,
//! RTP-over-TCP interleaved, H.264/H.265/MJPEG depacketizers). Chosen
//! over ffmpeg-next/GStreamer because no ffmpeg/GStreamer runtime exists
//! on the target Windows box and bundling one defeats the single-binary
//! goal; retina is a library, not a runtime.
//! Decode: H.264 via `openh264` (Cisco, CPU, labelled — no NVDEC; the
//! GPU stays free for inference and 720p CPU decode is measured in
//! phase-4), MJPEG via `image`. H.265 is depacketized but NOT decoded
//! (named error + stats), never silently dropped.
//!
//! Each source runs on its own thread with a current-thread tokio
//! runtime, reconnects with exponential backoff (0.5s -> 10s cap), and
//! feeds a bounded channel; the pipeline muxer drains newest-frame-wins
//! into its one-deep per-stream slot, so a slow consumer drops frames
//! instead of queueing latency.
use crate::{redact_url, Frame};
use futures::StreamExt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

#[derive(Debug, Default, Clone)]
pub struct RtspStats {
    pub url_redacted: String,
    pub codec: String,
    pub connects: u64,
    pub reconnects: u64,
    pub frames_decoded: u64,
    pub frames_dropped_channel: u64,
    pub decode_errors: u64,
    pub last_error: String,
    pub width: u32,
    pub height: u32,
}

pub struct RtspHandle {
    pub rx: mpsc::Receiver<Frame>,
    pub stats: Arc<Mutex<RtspStats>>,
    stop: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
}
impl RtspHandle {
    pub fn stop(mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(j) = self.join.take() { let _ = j.join(); }
    }
}

/// Parse rtsp://user:pass@host/... into (clean_url, Option<Credentials>).
/// Retina wants credentials out-of-band for digest auth; the URL handed
/// to it must not carry them, and logs only ever see `redact_url`.
fn split_credentials(url: &str) -> (String, Option<retina::client::Credentials>) {
    if let Some(scheme_end) = url.find("://") {
        let rest = &url[scheme_end + 3..];
        if let Some(at) = rest.find('@') {
            let (userinfo, host) = rest.split_at(at);
            let host = &host[1..];
            let (user, pass) = match userinfo.split_once(':') {
                Some((u, p)) => (u.to_string(), p.to_string()),
                None => (userinfo.to_string(), String::new()),
            };
            return (format!("{}://{}", &url[..scheme_end], host),
                    Some(retina::client::Credentials { username: user, password: pass }));
        }
    }
    (url.to_string(), None)
}

async fn run_once(url: &str, cam_id: i64, seq: &mut u64,
                  tx: &mpsc::SyncSender<Frame>,
                  stats: &Arc<Mutex<RtspStats>>,
                  stop: &Arc<AtomicBool>) -> Result<(), String> {
    let (clean_url, creds) = split_credentials(url);
    let parsed: url::Url = clean_url.parse().map_err(|e| format!("bad rtsp url: {e}"))?;
    let options = retina::client::SessionOptions::default().creds(creds);
    let mut session = retina::client::Session::describe(parsed, options).await
        .map_err(|e| format!("DESCRIBE {}: {e}", redact_url(url)))?;
    let stream_i = session.streams().iter().position(|s| s.media() == "video")
        .ok_or_else(|| "no video stream in SDP".to_string())?;
    let codec = session.streams()[stream_i].encoding_name().to_string();
    {
        let mut st = stats.lock().unwrap();
        st.codec = codec.clone();
        st.connects += 1;
    }
    if codec == "h265" {
        return Err("h265 depacketized by retina but no H.265 decoder wired \
                    (openh264 is H.264-only); use camera H.264 sub-stream".into());
    }
    session.setup(stream_i, retina::client::SetupOptions::default()
        .transport(retina::client::Transport::Tcp(
            retina::client::TcpTransportOptions::default()))
        .frame_format(retina::codec::FrameFormat::SIMPLE)).await
        .map_err(|e| format!("SETUP: {e}"))?;
    let playing = session.play(retina::client::PlayOptions::default()).await
        .map_err(|e| format!("PLAY: {e}"))?;
    let mut demuxed = playing.demuxed().map_err(|e| format!("demuxed: {e}"))?;
    let mut decoder = if codec == "h264" {
        Some(openh264::decoder::Decoder::new()
            .map_err(|e| format!("openh264 init: {e}"))?)
    } else { None };
    while !stop.load(Ordering::Relaxed) {
        let item = tokio::time::timeout(Duration::from_secs(10), demuxed.next()).await
            .map_err(|_| "rtsp frame timeout 10s".to_string())?;
        let Some(item) = item else { return Err("rtsp stream ended".into()) };
        let item = item.map_err(|e| format!("rtsp demux: {e}"))?;
        let retina::codec::CodecItem::VideoFrame(vf) = item else { continue };
        let img = match codec.as_str() {
            "jpeg" => match image::load_from_memory(vf.data()) {
                Ok(i) => i.to_rgb8(),
                Err(e) => {
                    let mut st = stats.lock().unwrap();
                    st.decode_errors += 1;
                    st.last_error = format!("mjpeg decode: {e}");
                    continue;
                }
            },
            "h264" => {
                use openh264::formats::YUVSource;
                let dec = decoder.as_mut().expect("h264 decoder");
                match dec.decode(vf.data()) {
                    Ok(Some(yuv)) => {
                        let (w, h) = yuv.dimensions_i32();
                        let (w, h) = (w as u32, h as u32);
                        let mut rgb = vec![0u8; (w * h * 3) as usize];
                        yuv.write_rgb8(&mut rgb);
                        match image::RgbImage::from_raw(w, h, rgb) {
                            Some(i) => i,
                            None => continue,
                        }
                    }
                    Ok(None) => continue, // needs more data / SPS only
                    Err(e) => {
                        let mut st = stats.lock().unwrap();
                        st.decode_errors += 1;
                        st.last_error = format!("h264 decode: {e}");
                        continue;
                    }
                }
            }
            other => return Err(format!("unsupported rtsp codec {other}")),
        };
        *seq += 1;
        {
            let mut st = stats.lock().unwrap();
            st.frames_decoded += 1;
            st.width = img.width();
            st.height = img.height();
        }
        // Bounded channel, drop-oldest semantics approximated by
        // try_send: a full channel means the muxer is behind; dropping
        // the newest is wrong for surveillance, but the muxer slot is
        // one-deep newest-wins and drains every tick, so a full channel
        // only happens when the consumer stalled — count it, never block
        // the RTSP thread (blocking stalls keepalives and kills session).
        match tx.try_send(Frame { cam_id, seq: *seq, image: img }) {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(_)) => {
                stats.lock().unwrap().frames_dropped_channel += 1;
            }
            Err(mpsc::TrySendError::Disconnected(_)) => return Ok(()),
        }
    }
    Ok(())
}

/// Spawn an RTSP source thread with reconnect/backoff. Channel capacity
/// 4: enough to absorb a tick of jitter, small enough to bound latency.
pub fn spawn_rtsp_source(url: &str, cam_id: i64) -> RtspHandle {
    let (tx, rx) = mpsc::sync_channel::<Frame>(4);
    let stats = Arc::new(Mutex::new(RtspStats {
        url_redacted: redact_url(url), ..Default::default()
    }));
    let stop = Arc::new(AtomicBool::new(false));
    let (stats2, stop2, url2) = (stats.clone(), stop.clone(), url.to_string());
    let join = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all().build().expect("tokio rt");
        rt.block_on(async move {
            let mut seq = 0u64;
            let mut backoff = Duration::from_millis(500);
            loop {
                if stop2.load(Ordering::Relaxed) { break; }
                match run_once(&url2, cam_id, &mut seq, &tx, &stats2, &stop2).await {
                    Ok(()) => break, // stopped or consumer gone
                    Err(e) => {
                        {
                            let mut st = stats2.lock().unwrap();
                            st.reconnects += 1;
                            st.last_error = e;
                        }
                        if stop2.load(Ordering::Relaxed) { break; }
                        tokio::time::sleep(backoff).await;
                        backoff = (backoff * 2).min(Duration::from_secs(10));
                    }
                }
                // successful frames reset backoff via connects check:
                if stats2.lock().unwrap().frames_decoded > 0 {
                    backoff = Duration::from_millis(500);
                }
            }
        });
    });
    RtspHandle { rx, stats, stop, join: Some(join) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn credentials_split_and_redacted() {
        let (clean, creds) = split_credentials("rtsp://admin:s3cret@192.168.1.9:554/stream1");
        assert_eq!(clean, "rtsp://192.168.1.9:554/stream1");
        let c = creds.unwrap();
        assert_eq!(c.username, "admin");
        assert_eq!(c.password, "s3cret");
        let (clean2, none) = split_credentials("rtsp://192.168.1.9/stream");
        assert_eq!(clean2, "rtsp://192.168.1.9/stream");
        assert!(none.is_none());
    }
}
