//! Scratch probe: decode N frames from each path given on argv via the
//! Media Foundation file source, printing timing / first error and saving
//! the first frame as a PNG next to the probe output for visual checks.
use ibvap_capture::{webcam_file::MediaFoundationSource, FrameSource};
use std::time::Instant;

fn main() {
    let out_dir = std::env::var("PROBE_OUT").unwrap_or_else(|_| ".".into());
    for (i, path) in std::env::args().skip(1).enumerate() {
        let t0 = Instant::now();
        let mut src = MediaFoundationSource::open_file(0, &path, true);
        let mut got = 0usize;
        let mut first = String::new();
        let want: usize = std::env::var("PROBE_N")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        for n in 0..want {
            match src.next_frame() {
                Some(f) => {
                    if got == 0 {
                        first = format!("{}x{}", f.image.width(), f.image.height());
                    }
                    if n == want / 2 {
                        let p = format!("{out_dir}/probe_{i}.png");
                        let _ = f.image.save(&p);
                    }
                    got += 1;
                }
                None => {
                    if !src.last_error.is_empty() && !first.contains("err=") {
                        first = format!("{first} err={}", src.last_error);
                    }
                    break;
                }
            }
        }
        println!(
            "{path}\n   frames={got}/{want} {first} elapsed={:.2}s",
            t0.elapsed().as_secs_f64()
        );
    }
}
