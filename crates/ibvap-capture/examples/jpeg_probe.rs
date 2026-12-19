//! Scratch timing probe for preview JPEG encoding (delete before commit).
use image::RgbImage;
use std::time::Instant;

fn main() {
    for (w, h) in [(1280u32, 720u32), (1920, 1080)] {
        let img = RgbImage::from_fn(w, h, |x, y| {
            image::Rgb([
                ((x * 7 + y * 3) % 256) as u8,
                ((x ^ y) % 256) as u8,
                ((x + y * 5) % 256) as u8,
            ])
        });
        for q in [80u8, 75, 60] {
            let t = Instant::now();
            let mut total = 0usize;
            for _ in 0..3 {
                total += ibvap_capture::fast_encode_jpeg(&img, q).len();
            }
            println!(
                "{w}x{h} q={q}: {:.1} ms/frame (bytes {})",
                t.elapsed().as_secs_f64() * 1000.0 / 3.0,
                total / 3
            );
        }
        // Parallel: 6 threads encoding copies, like the pipeline tick.
        let t = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..6 {
                let img = &img;
                s.spawn(move || {
                    let _ = ibvap_capture::fast_encode_jpeg(img, 80);
                });
            }
        });
        println!("{w}x{h} 6 threads parallel: {:.1} ms wall", t.elapsed().as_secs_f64() * 1000.0);
    }
}
