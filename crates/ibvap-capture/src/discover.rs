//! ONVIF WS-Discovery (UDP multicast 239.255.255.250:3702) and live RTSP probe.
use crate::redact_url;
use crate::rtsp::split_credentials;
use serde::{Deserialize, Serialize};
use std::net::{SocketAddr, UdpSocket};
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveredCamera {
    pub ip: String,
    pub xaddrs: String,
    pub suggested_rtsp: String,
    pub scopes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RtspProbeResult {
    pub ok: bool,
    pub url_redacted: String,
    pub codec: String,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub latency_ms: f64,
    pub error: String,
}

/// Extract video dimensions from SDP attributes (`a=framesize`, `a=width`,
/// `a=height`, `a=x-dimensions`). Returns `(0, 0)` when the SDP omits them.
pub fn parse_sdp_dimensions(sdp: &[u8]) -> (u32, u32) {
    let text = String::from_utf8_lossy(sdp);
    let mut width = 0u32;
    let mut height = 0u32;
    for line in text.lines() {
        let l = line.trim();
        if let Some(rest) = l.strip_prefix("a=framesize:") {
            // e.g. a=framesize:96 1920-1080
            if let Some((w_s, h_s)) = rest.split_whitespace().last().unwrap_or("").split_once('-') {
                if let (Ok(w), Ok(h)) = (w_s.parse::<u32>(), h_s.parse::<u32>()) {
                    width = w;
                    height = h;
                }
            }
        } else if let Some(rest) = l.strip_prefix("a=x-dimensions:") {
            if let Some((w_s, h_s)) = rest.split_once(',') {
                if let (Ok(w), Ok(h)) = (w_s.trim().parse::<u32>(), h_s.trim().parse::<u32>()) {
                    width = w;
                    height = h;
                }
            }
        } else if let Some(rest) = l.strip_prefix("a=width:") {
            if let Ok(w) = rest.trim().parse::<u32>() {
                width = w;
            }
        } else if let Some(rest) = l.strip_prefix("a=height:") {
            if let Ok(h) = rest.trim().parse::<u32>() {
                height = h;
            }
        }
    }
    (width, height)
}

const WS_DISCOVERY_PROBE: &str = r#"<?xml version="1.0" encoding="utf-8"?>
<e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope"
            xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing"
            xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery"
            xmlns:dn="http://www.onvif.org/ver10/network/wsdl">
  <e:Header>
    <w:MessageID>uuid:ibvap-rs-probe-0001</w:MessageID>
    <w:To>urn:schemas-xmlsoap-org:ws:2005:04:discovery</w:To>
    <w:Action>http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</w:Action>
  </e:Header>
  <e:Body>
    <d:Probe><d:Types>dn:NetworkVideoTransmitter</d:Types></d:Probe>
  </e:Body>
</e:Envelope>"#;

fn extract_tag(xml: &str, local_name: &str) -> String {
    let open = format!("<{local_name}>");
    let open_ns = format!(":{local_name}>");
    let start = if let Some(p) = xml.find(&open) {
        p + open.len()
    } else if let Some(p) = xml.find(&open_ns) {
        p + open_ns.len()
    } else {
        return String::new();
    };
    let tail = &xml[start..];
    let end = tail.find("</").unwrap_or(tail.len());
    tail[..end].trim().to_string()
}

/// Broadcast an ONVIF WS-Discovery probe on UDP 239.255.255.250:3702 and collect responders.
pub fn discover_onvif(timeout_ms: u64) -> Vec<DiscoveredCamera> {
    let mut found = Vec::new();
    let Ok(sock) = UdpSocket::bind("0.0.0.0:0") else {
        return found;
    };
    let _ = sock.set_read_timeout(Some(Duration::from_millis(timeout_ms.clamp(200, 5000))));
    let target: SocketAddr = "239.255.255.250:3702".parse().unwrap();
    if sock.send_to(WS_DISCOVERY_PROBE.as_bytes(), target).is_err() {
        return found;
    }

    let mut seen_ips = std::collections::HashSet::new();
    let mut buf = [0u8; 8192];
    let deadline = std::time::Instant::now() + Duration::from_millis(timeout_ms.clamp(200, 5000));
    while std::time::Instant::now() < deadline {
        match sock.recv_from(&mut buf) {
            Ok((n, addr)) => {
                let ip = addr.ip().to_string();
                if !seen_ips.insert(ip.clone()) {
                    continue;
                }
                let xml = String::from_utf8_lossy(&buf[..n]);
                let xaddrs = extract_tag(&xml, "XAddrs");
                let scopes = extract_tag(&xml, "Scopes");
                found.push(DiscoveredCamera {
                    suggested_rtsp: format!("rtsp://{ip}:554/stream1"),
                    ip,
                    xaddrs,
                    scopes,
                });
            }
            Err(_) => break,
        }
    }
    found
}

/// Probe an RTSP URL using `retina` DESCRIBE without starting a long-running decoder.
pub async fn probe_rtsp_url(url: &str, timeout_ms: u64) -> RtspProbeResult {
    let redacted = redact_url(url);
    let (clean_url, creds) = split_credentials(url);
    let parsed: url::Url = match clean_url.parse() {
        Ok(u) => u,
        Err(e) => {
            return RtspProbeResult {
                ok: false,
                url_redacted: redacted,
                codec: String::new(),
                width: 0,
                height: 0,
                fps: 0.0,
                latency_ms: 0.0,
                error: format!("invalid rtsp url: {e}"),
            };
        }
    };
    let options = retina::client::SessionOptions::default().creds(creds);
    let dur = Duration::from_millis(timeout_ms.clamp(500, 15000));
    let t0 = std::time::Instant::now();
    match tokio::time::timeout(dur, retina::client::Session::describe(parsed, options)).await {
        Ok(Ok(session)) => {
            let latency_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
            let video = session.streams().iter().find(|s| s.media() == "video");
            let codec = video
                .map(|s| s.encoding_name().to_string())
                .unwrap_or_default();
            let fps = video.and_then(|s| s.framerate()).unwrap_or(0.0) as f64;
            let (width, height) = parse_sdp_dimensions(session.sdp());
            let ok = !codec.is_empty();
            RtspProbeResult {
                ok,
                url_redacted: redacted,
                error: if ok {
                    String::new()
                } else {
                    "RTSP DESCRIBE returned no video stream".into()
                },
                codec,
                width,
                height,
                fps,
                latency_ms,
            }
        }
        Ok(Err(e)) => RtspProbeResult {
            ok: false,
            url_redacted: redacted,
            codec: String::new(),
            width: 0,
            height: 0,
            fps: 0.0,
            latency_ms: (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0,
            error: format!("DESCRIBE failed: {e}"),
        },
        Err(_) => RtspProbeResult {
            ok: false,
            url_redacted: redacted,
            codec: String::new(),
            width: 0,
            height: 0,
            fps: 0.0,
            latency_ms: (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0,
            error: "DESCRIBE timed out".into(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_onvif_xml_tags() {
        let sample = "<Envelope><Body><ProbeMatch><d:XAddrs>http://192.168.1.50/onvif/device_service</d:XAddrs><d:Scopes>onvif://www.onvif.org/type/Network_Video_Transmitter</d:Scopes></ProbeMatch></Body></Envelope>";
        assert_eq!(
            extract_tag(sample, "XAddrs"),
            "http://192.168.1.50/onvif/device_service"
        );
        assert!(extract_tag(sample, "Scopes").contains("Network_Video_Transmitter"));
    }

    #[tokio::test]
    async fn probe_metadata_against_local_mock_rtsp() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let sdp = concat!(
            "v=0\r\n",
            "o=- 0 0 IN IP4 127.0.0.1\r\n",
            "s=Mock Camera\r\n",
            "t=0 0\r\n",
            "a=tool:ibvap-mock\r\n",
            "m=video 0 RTP/AVP 96\r\n",
            "c=IN IP4 127.0.0.1\r\n",
            "a=rtpmap:96 H264/90000\r\n",
            "a=framesize:96 1280-720\r\n",
            "a=framerate:25\r\n",
            "a=control:trackID=0\r\n"
        );
        tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = Vec::new();
                let mut tmp = [0u8; 1024];
                loop {
                    let n = match sock.read(&mut tmp).await {
                        Ok(0) | Err(_) => break,
                        Ok(n) => n,
                    };
                    buf.extend_from_slice(&tmp[..n]);
                    while let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&buf[..pos]).to_string();
                        buf.drain(..pos + 4);
                        let method = head.split_whitespace().next().unwrap_or("");
                        let cseq = head
                            .lines()
                            .find_map(|l| {
                                let (k, v) = l.split_once(':')?;
                                if k.eq_ignore_ascii_case("cseq") {
                                    Some(v.trim().to_string())
                                } else {
                                    None
                                }
                            })
                            .unwrap_or_else(|| "1".into());
                        let resp = if method == "DESCRIBE" {
                            format!(
                                "RTSP/1.0 200 OK\r\nCSeq: {cseq}\r\nContent-Type: application/sdp\r\nContent-Length: {}\r\n\r\n{sdp}",
                                sdp.len()
                            )
                        } else {
                            format!(
                                "RTSP/1.0 200 OK\r\nCSeq: {cseq}\r\nPublic: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN\r\n\r\n"
                            )
                        };
                        if sock.write_all(resp.as_bytes()).await.is_err() {
                            return;
                        }
                        if method == "DESCRIBE" {
                            return;
                        }
                    }
                }
            }
        });
        let url = format!("rtsp://127.0.0.1:{port}/stream");
        let res = probe_rtsp_url(&url, 4000).await;
        assert!(res.ok, "mock probe failed: {}", res.error);
        assert!(
            res.codec.to_ascii_lowercase().contains("h264"),
            "codec: {}",
            res.codec
        );
        assert_eq!((res.width, res.height), (1280, 720));
        assert!((res.fps - 25.0).abs() < 0.5, "fps: {}", res.fps);
        assert!(res.latency_ms >= 0.0);
        assert!(res.url_redacted.contains("127.0.0.1"));
    }

    #[test]
    fn sdp_dimensions_parse_framesize_and_x_dimensions() {
        let sdp = b"v=0\r\nm=video 0 RTP/AVP 96\r\na=framesize:96 1920-1080\r\na=framerate:25\r\n";
        assert_eq!(parse_sdp_dimensions(sdp), (1920, 1080));
        let sdp2 = b"m=video 0 RTP/AVP 96\r\na=x-dimensions:1280,720\r\n";
        assert_eq!(parse_sdp_dimensions(sdp2), (1280, 720));
        assert_eq!(parse_sdp_dimensions(b"m=video 0 RTP/AVP 96\r\n"), (0, 0));
    }
}
