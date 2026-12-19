//! Encode a directory of PNG frames to an H.264 Annex-B stream.
//! Test fixture for the RTSP server: golden videos are MPEG-4 Part 2,
//! cameras speak H.264, so the RTSP test stream is encoded from the
//! frozen golden frames with openh264.
//! Usage: encode_h264 <frames_dir> <out.h264> <repeat>
use std::io::Write;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = &args[1];
    let out_path = &args[2];
    let repeat: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(8);
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().map(|e| e == "png").unwrap_or(false))
        .collect();
    files.sort();
    assert!(!files.is_empty(), "no png frames in {dir}");
    let config = openh264::encoder::EncoderConfig::new()
        .bitrate(openh264::encoder::BitRate::from_bps(4_000_000))
        .max_frame_rate(openh264::encoder::FrameRate::from_hz(24.0))
        .intra_frame_period(openh264::encoder::IntraFramePeriod::from_num_frames(48));
    let mut enc =
        openh264::encoder::Encoder::with_api_config(openh264::OpenH264API::from_source(), config)
            .unwrap();
    let mut out = std::io::BufWriter::new(std::fs::File::create(out_path).unwrap());
    let mut frames = 0usize;
    let mut bytes = 0usize;
    // Interleave frame order per repeat so motion is continuous-ish:
    // same 32 frames cycling is what the muxer simulation used.
    for _ in 0..repeat {
        for f in &files {
            let img = image::open(f).unwrap().to_rgb8();
            let (w, h) = img.dimensions();
            let src = openh264::formats::RgbSliceU8::new(img.as_raw(), (w as usize, h as usize));
            let yuv = openh264::formats::YUVBuffer::from_rgb8_source(src);
            let bs = enc.encode(&yuv).unwrap();
            let data = bs.to_vec();
            bytes += data.len();
            out.write_all(&data).unwrap();
            frames += 1;
        }
    }
    out.flush().unwrap();
    println!("encoded {frames} frames -> {out_path} ({bytes} bytes)");
}
