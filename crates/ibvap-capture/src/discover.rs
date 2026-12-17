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
    pub error: String,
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
                error: format!("invalid rtsp url: {e}"),
            };
        }
    };
    let options = retina::client::SessionOptions::default().creds(creds);
    let dur = Duration::from_millis(timeout_ms.clamp(500, 15000));
    match tokio::time::timeout(dur, retina::client::Session::describe(parsed, options)).await {
        Ok(Ok(session)) => {
            let codec = session
                .streams()
                .iter()
                .find(|s| s.media() == "video")
                .map(|s| s.encoding_name().to_string())
                .unwrap_or_default();
            RtspProbeResult {
                ok: !codec.is_empty(),
                url_redacted: redacted,
                codec,
                error: String::new(),
            }
        }
        Ok(Err(e)) => RtspProbeResult {
            ok: false,
            url_redacted: redacted,
            codec: String::new(),
            error: format!("DESCRIBE failed: {e}"),
        },
        Err(_) => RtspProbeResult {
            ok: false,
            url_redacted: redacted,
            codec: String::new(),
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
}
