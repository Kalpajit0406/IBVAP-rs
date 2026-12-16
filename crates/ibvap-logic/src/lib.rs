
//! Geofence, tripwire, risk scoring, evidence hash chain.
use ibvap_core::{Detection, Fence};
use sha2::{Digest, Sha256};

/// Ray-casting point-in-polygon; points normalised 0..1.
pub fn point_in_polygon(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    if poly.len() < 3 { return false; }
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let (xi, yi) = (poly[i][0], poly[i][1]);
        let (xj, yj) = (poly[j][0], poly[j][1]);
        if (yi > p[1]) != (yj > p[1]) {
            let x = xi + (p[1] - yi) * (xj - xi) / (yj - yi);
            if p[0] < x { inside = !inside; }
        }
        j = i;
    }
    inside
}

fn seg_intersect(a: [f64;2], b: [f64;2], c: [f64;2], d: [f64;2]) -> bool {
    let cross = |o: [f64;2], p: [f64;2], q: [f64;2]|
        (p[0]-o[0])*(q[1]-o[1]) - (p[1]-o[1])*(q[0]-o[0]);
    let (d1, d2) = (cross(c, d, a), cross(c, d, b));
    let (d3, d4) = (cross(a, b, c), cross(a, b, d));
    ((d1 > 0.0) != (d2 > 0.0)) && ((d3 > 0.0) != (d4 > 0.0))
}

/// Did segment prev->cur cross any tripwire segment of the fence?
pub fn crossed_tripwire(prev: [f64;2], cur: [f64;2], fence: &Fence) -> bool {
    fence.points.windows(2).any(|s| seg_intersect(prev, cur, s[0], s[1]))
}

pub fn target_matches(fence: &Fence, det: &Detection) -> bool {
    fence.targets.iter().any(|t| t == "any"
        || (t == "person" && det.class_id == 0)
        || (t == "vehicle" && matches!(det.class_id, 2|3|5|7))
        || t == &det.label)
}

/// Detections (normalised centres) inside enabled polygon fences.
pub fn zone_breaches<'a>(fences: &'a [Fence], dets: &[Detection], frame_w: f32, frame_h: f32)
    -> Vec<(&'a Fence, usize)> {
    let mut out = vec![];
    for f in fences.iter().filter(|f| f.enabled && f.kind == "polygon") {
        for (i, d) in dets.iter().enumerate() {
            if !target_matches(f, d) { continue; }
            let (cx, cy) = d.center();
            let foot = [ (cx / frame_w) as f64, (d.bbox[3] / frame_h) as f64 ];
            let _ = cy;
            if point_in_polygon(foot, &f.points) { out.push((f, i)); }
        }
    }
    out
}

/// Simple risk score 0..1: conf weighted, person > vehicle, breach boost.
pub fn risk_score(det: &Detection, breached: bool) -> f32 {
    let base = match det.class_id { 0 => 0.6, 2|3|5|7 => 0.4, _ => 0.3 };
    (base * det.conf + if breached { 0.35 } else { 0.0 }).clamp(0.0, 1.0)
}

/// Evidence hash chain: entry hash = sha256(prev_hash || payload).
pub fn chain_hash(prev_hex: &str, payload: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(prev_hex.as_bytes());
    h.update(payload);
    format!("{:x}", h.finalize())
}
pub fn verify_chain(entries: &[(String, Vec<u8>)]) -> bool {
    let mut prev = String::new();
    for (hash, payload) in entries {
        if chain_hash(&prev, payload) != *hash { return false; }
        prev = hash.clone();
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fence(kind: &str) -> Fence {
        serde_json::from_value(serde_json::json!({
            "id":"f","cam_id":0,"kind":kind,
            "points":[[0.1,0.5],[0.9,0.5],[0.9,0.95],[0.1,0.95]],
            "targets":["person"],"label":"Gate","enabled":true})).unwrap()
    }
    #[test]
    fn polygon_and_breach() {
        assert!(point_in_polygon([0.5,0.7], &fence("polygon").points));
        assert!(!point_in_polygon([0.5,0.2], &fence("polygon").points));
        let det = Detection { class_id:0, label:"person".into(), conf:0.9,
            bbox:[600.,400.,680.,650.], track_id:Some(1) };
        assert_eq!(zone_breaches(&[fence("polygon")], &[det], 1280., 720.).len(), 1);
    }
    #[test]
    fn tripwire_crossing() {
        let f = fence("line");
        assert!(crossed_tripwire([0.5,0.4],[0.5,0.6],&f));
        assert!(!crossed_tripwire([0.5,0.4],[0.6,0.45],&f));
    }
    #[test]
    fn evidence_chain() {
        let h1 = chain_hash("", b"one");
        let h2 = chain_hash(&h1, b"two");
        assert!(verify_chain(&[(h1.clone(), b"one".to_vec()), (h2, b"two".to_vec())]));
        assert!(!verify_chain(&[(h1, b"tampered".to_vec())]));
    }
    #[test]
    fn risk_bounds() {
        let d = Detection { class_id:0, label:"person".into(), conf:1.0, bbox:[0.;4], track_id:None };
        assert!(risk_score(&d, true) <= 1.0 && risk_score(&d, true) > risk_score(&d, false));
    }
}
