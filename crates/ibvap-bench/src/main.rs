
//! Phase 0 parity harness: freeze golden set (hash manifest of test
//! videos) and diff Rust vs recorded Python detections against the bands
//! stated in PROMPT_IBVAP_RS.md §7 (set before measuring, never widened).
use ibvap_core::{iou, Detection};
use sha2::{Digest, Sha256};
use std::io::Read;

pub const BAND_CLASS_MATCH: f64 = 0.99;
pub const BAND_IOU: f32 = 0.9;
pub const BAND_CONF_DELTA: f32 = 0.02;
pub const BAND_PLATE_EXACT: f64 = 0.98;
pub const BAND_FACE_COSINE: f64 = 0.99;
pub const BAND_TRACK_SWITCH_PCT: f64 = 10.0;

#[derive(Debug, serde::Serialize)]
pub struct GoldenEntry { pub file: String, pub bytes: u64, pub sha256: String }

pub fn freeze(dir: &std::path::Path) -> std::io::Result<Vec<GoldenEntry>> {
    let mut out = vec![];
    let mut entries: Vec<_> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok()).collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let path = e.path();
        if !path.is_file() { continue; }
        let mut f = std::fs::File::open(&path)?;
        let mut h = Sha256::new();
        let mut buf = [0u8; 65536];
        let mut bytes = 0u64;
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 { break; }
            h.update(&buf[..n]); bytes += n as u64;
        }
        out.push(GoldenEntry { file: e.file_name().to_string_lossy().into_owned(),
            bytes, sha256: format!("{:x}", h.finalize()) });
    }
    Ok(out)
}

#[derive(Debug, serde::Serialize)]
pub struct DiffReport {
    pub python_dets: usize, pub rust_dets: usize, pub matched: usize,
    pub class_match_rate: f64, pub max_conf_delta: f32, pub pass: bool,
}

pub fn diff_detections(python: &[Detection], rust: &[Detection]) -> DiffReport {
    let mut used = vec![false; rust.len()];
    let (mut matched, mut max_delta) = (0usize, 0f32);
    for p in python {
        let mut best: Option<(usize, f32)> = None;
        for (i, r) in rust.iter().enumerate() {
            if used[i] || r.class_id != p.class_id { continue; }
            let v = iou(p.bbox, r.bbox);
            if v >= BAND_IOU && best.map(|(_, bv)| v > bv).unwrap_or(true) { best = Some((i, v)); }
        }
        if let Some((i, _)) = best {
            used[i] = true; matched += 1;
            max_delta = max_delta.max((p.conf - rust[i].conf).abs());
        }
    }
    let rate = if python.is_empty() { 1.0 } else { matched as f64 / python.len() as f64 };
    DiffReport { python_dets: python.len(), rust_dets: rust.len(), matched,
        class_match_rate: rate, max_conf_delta: max_delta,
        pass: rate >= BAND_CLASS_MATCH && max_delta <= BAND_CONF_DELTA }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("freeze") => {
            let dir = args.get(2).map(String::as_str).unwrap_or("test_videos");
            match freeze(std::path::Path::new(dir)) {
                Ok(entries) => println!("{}", serde_json::to_string_pretty(&entries).unwrap()),
                Err(e) => { eprintln!("freeze failed: {e}"); std::process::exit(1); }
            }
        }
        Some("bands") => println!("class_match>={BAND_CLASS_MATCH} iou>={BAND_IOU} \
            conf_delta<={BAND_CONF_DELTA} plate_exact>={BAND_PLATE_EXACT} \
            face_cosine>={BAND_FACE_COSINE} track_switch_pct<={BAND_TRACK_SWITCH_PCT}"),
        _ => { eprintln!("usage: ibvap-bench freeze <dir> | bands"); std::process::exit(2); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn det(conf: f32) -> Detection {
        Detection { class_id: 0, label: "person".into(), conf, bbox: [0.,0.,100.,200.], track_id: None }
    }
    #[test]
    fn diff_pass_and_fail() {
        assert!(diff_detections(&[det(0.90)], &[det(0.91)]).pass);
        assert!(!diff_detections(&[det(0.90)], &[det(0.80)]).pass); // conf delta
        assert!(!diff_detections(&[det(0.90)], &[]).pass);          // missing
    }
}
