//! WebSocket routes (`/ws/live`, `/ws/camera/{cam_id}`) and optional TLS `:8443` HTTPS/WSS phone intake server.
use crate::runtime::LiveBroadcast;
use crate::{now_s, AppState};
use axum::{
    extract::ws::{Message, WebSocket, WebSocketUpgrade},
    extract::{Path, Query, State},
    response::IntoResponse,
    Router,
};
use futures::{SinkExt, StreamExt};
use serde_json::json;
use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

pub async fn ws_camera(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
    Path(cam_id): Path<i64>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_phone_socket(socket, state, cam_id))
}

async fn handle_phone_socket(socket: WebSocket, state: AppState, cam_id: i64) {
    let hub = state.runtime.phone_hub.clone();
    hub.set_connected(cam_id, true);
    let (mut sender, mut receiver) = socket.split();

    while let Some(Ok(msg)) = receiver.next().await {
        match msg {
            Message::Text(txt) => {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                    if v.get("type").and_then(|t| t.as_str()) == Some("hello") {
                        let t0 = v.get("t0").cloned().unwrap_or(json!(0));
                        let synced = json!({
                            "type": "synced",
                            "serverTime": (now_s() * 1000.0).round() as u64,
                            "t0": t0
                        });
                        let _ = sender.send(Message::Text(synced.to_string().into())).await;
                        let prof = hub.tuner_snapshot(cam_id);
                        let tune = json!({
                            "type": "tune",
                            "w": prof.width,
                            "h": prof.height,
                            "fps": prof.fps,
                            "q": (prof.jpeg_quality as f32) / 100.0,
                            "label": format!("L{}", prof.level)
                        });
                        let _ = sender.send(Message::Text(tune.to_string().into())).await;
                    }
                }
            }
            Message::Binary(bytes) => {
                // `camera.html` packs `[8-byte LE capture ms | JPEG bytes]`. Accept raw JPEG too.
                let jpeg_slice = if bytes.len() > 10
                    && bytes[0..2] != [0xFF, 0xD8]
                    && bytes[8..10] == [0xFF, 0xD8]
                {
                    &bytes[8..]
                } else {
                    &bytes[..]
                };
                match hub.push_jpeg(cam_id, jpeg_slice) {
                    Ok(prof) => {
                        if let Some(frame) = hub.take_latest(cam_id) {
                            state.runtime.push_frame(cam_id, frame.seq, frame.image);
                        }
                        let _ = sender
                            .send(Message::Text(json!({"type": "ack"}).to_string().into()))
                            .await;
                        if (now_s() as u64).is_multiple_of(5) {
                            let tune = json!({
                                "type": "tune",
                                "w": prof.width,
                                "h": prof.height,
                                "fps": prof.fps,
                                "q": (prof.jpeg_quality as f32) / 100.0,
                                "label": format!("L{}", prof.level)
                            });
                            let _ = sender.send(Message::Text(tune.to_string().into())).await;
                        }
                    }
                    Err(_) => hub.record_decode_error(cam_id),
                }
            }
            Message::Close(_) => break,
            _ => {}
        }
    }
    hub.set_connected(cam_id, false);
}

pub async fn ws_live(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
    Query(q): Query<HashMap<String, String>>,
) -> impl IntoResponse {
    let filter_cam = q.get("cam_id").and_then(|s| s.trim().parse::<i64>().ok());
    ws.on_upgrade(move |socket| handle_live_socket(socket, state, filter_cam))
}

async fn handle_live_socket(mut socket: WebSocket, state: AppState, filter_cam: Option<i64>) {
    let mut rx = state.runtime.live_tx.subscribe();
    while let Ok(msg) = rx.recv().await {
        match msg {
            LiveBroadcast::FrameJpeg { cam_id, jpeg } => {
                if filter_cam.is_some_and(|want| want != cam_id) {
                    continue;
                }
                let mut pkt = Vec::with_capacity(4 + jpeg.len());
                pkt.extend_from_slice(&(cam_id as i32).to_be_bytes());
                pkt.extend_from_slice(&jpeg);
                if socket.send(Message::Binary(pkt.into())).await.is_err() {
                    break;
                }
            }
            LiveBroadcast::MetaJson { cam_id, json } => {
                if filter_cam.is_some_and(|want| want != cam_id) {
                    continue;
                }
                if socket.send(Message::Text(json.into())).await.is_err() {
                    break;
                }
            }
        }
    }
}

/// Ensure self-signed TLS cert exists in `cert_dir`, then run the HTTPS/WSS phone listener.
pub async fn spawn_https_phone_server(
    app: Router,
    https_port: u16,
    cert_dir: PathBuf,
    lan_ip: String,
) {
    let cert_path = cert_dir.join("cert.pem");
    let key_path = cert_dir.join("key.pem");
    if !cert_path.is_file() || !key_path.is_file() {
        let _ = std::fs::create_dir_all(&cert_dir);
        let mut sans = vec!["localhost".to_string(), "127.0.0.1".to_string()];
        if !lan_ip.is_empty() && !sans.contains(&lan_ip) {
            sans.push(lan_ip);
        }
        if let Ok(ck) = rcgen::generate_simple_self_signed(sans) {
            let _ = std::fs::write(&cert_path, ck.cert.pem());
            let _ = std::fs::write(&key_path, ck.key_pair.serialize_pem());
        }
    }

    let Ok(cert_pem) = std::fs::read(&cert_path) else {
        return;
    };
    let Ok(key_pem) = std::fs::read(&key_path) else {
        return;
    };
    let certs: Vec<rustls_pki_types::CertificateDer<'static>> = load_certs_from_pem(&cert_pem);
    let Some(key) = load_private_key_from_pem(&key_pem) else {
        return;
    };
    if certs.is_empty() {
        return;
    }

    #[allow(deprecated)]
    let Ok(tls_cfg) = rustls::ServerConfig::builder()
        .with_no_client_auth()
        .with_single_cert(certs, key)
    else {
        return;
    };
    let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(tls_cfg));
    let addr: SocketAddr = format!("0.0.0.0:{https_port}").parse().unwrap();
    let Ok(listener) = tokio::net::TcpListener::bind(addr).await else {
        eprintln!("ibvap-server: could not bind HTTPS phone intake on {addr}");
        return;
    };
    println!("ibvap-server: HTTPS/WSS phone intake listening on https://{addr}/cam/{{id}}");

    loop {
        let Ok((stream, _peer)) = listener.accept().await else {
            continue;
        };
        let acceptor = acceptor.clone();
        let svc_app = app.clone();
        tokio::spawn(async move {
            let Ok(tls_stream) = acceptor.accept(stream).await else {
                return;
            };
            let io = hyper_util::rt::TokioIo::new(tls_stream);
            let hyper_svc =
                hyper::service::service_fn(move |req: hyper::Request<hyper::body::Incoming>| {
                    let app_clone = svc_app.clone();
                    async move {
                        use tower::ServiceExt;
                        let mapped = req.map(axum::body::Body::new);
                        app_clone.oneshot(mapped).await
                    }
                });
            let _ = hyper::server::conn::http1::Builder::new()
                .serve_connection(io, hyper_svc)
                .with_upgrades()
                .await;
        });
    }
}

fn decode_pem_block(pem: &[u8], begin_marker: &str, end_marker: &str) -> Vec<Vec<u8>> {
    use base64::Engine;
    let text = String::from_utf8_lossy(pem);
    let mut blocks = Vec::new();
    let mut rest = text.as_ref();
    while let Some(s) = rest.find(begin_marker) {
        let after = &rest[s + begin_marker.len()..];
        let Some(e) = after.find(end_marker) else {
            break;
        };
        let body: String = after[..e].lines().map(str::trim).collect();
        if let Ok(der) = base64::engine::general_purpose::STANDARD.decode(body) {
            blocks.push(der);
        }
        rest = &after[e + end_marker.len()..];
    }
    blocks
}

fn load_certs_from_pem(pem: &[u8]) -> Vec<rustls_pki_types::CertificateDer<'static>> {
    decode_pem_block(
        pem,
        "-----BEGIN CERTIFICATE-----",
        "-----END CERTIFICATE-----",
    )
    .into_iter()
    .map(rustls_pki_types::CertificateDer::from)
    .collect()
}

fn load_private_key_from_pem(pem: &[u8]) -> Option<rustls_pki_types::PrivateKeyDer<'static>> {
    if let Some(der) = decode_pem_block(
        pem,
        "-----BEGIN PRIVATE KEY-----",
        "-----END PRIVATE KEY-----",
    )
    .into_iter()
    .next()
    {
        return Some(rustls_pki_types::PrivateKeyDer::Pkcs8(der.into()));
    }
    if let Some(der) = decode_pem_block(
        pem,
        "-----BEGIN RSA PRIVATE KEY-----",
        "-----END RSA PRIVATE KEY-----",
    )
    .into_iter()
    .next()
    {
        return Some(rustls_pki_types::PrivateKeyDer::Pkcs1(der.into()));
    }
    None
}
