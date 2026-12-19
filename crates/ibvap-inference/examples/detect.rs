//! Load a YOLO ONNX model, run detection on a synthetic frame, time it.
use std::time::Instant;
fn main() {
    let model = std::env::args()
        .nth(1)
        .expect("usage: detect <model.onnx> [runs]");
    let runs: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(20);
    let mut img = image::RgbImage::new(1280, 720);
    for (x, y, p) in img.enumerate_pixels_mut() {
        *p = image::Rgb([(x % 256) as u8, (y % 256) as u8, 128]);
    }
    let t0 = Instant::now();
    let mut det =
        ibvap_inference::Detector::load(std::path::Path::new(&model)).expect("model load");
    println!("model_load_ms={:.1}", t0.elapsed().as_secs_f64() * 1000.0);
    let mut times = vec![];
    let mut last = vec![];
    for _ in 0..runs {
        let t = Instant::now();
        last = det.detect(&img, None).expect("detect");
        times.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "runs={} median_ms={:.2} min_ms={:.2} max_ms={:.2} detections={}",
        runs,
        times[runs / 2],
        times[0],
        times[runs - 1],
        last.len()
    );
    for d in &last {
        println!("det {} conf={:.3} bbox={:?}", d.label, d.conf, d.bbox);
    }
}
