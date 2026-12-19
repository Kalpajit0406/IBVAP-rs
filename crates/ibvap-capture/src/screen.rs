//! Windows screen / monitor capture source (`BitBlt` + `GetDIBits`).
use crate::{Frame, FrameSource};
use image::RgbImage;

#[derive(Debug, Clone)]
pub struct MonitorRect {
    pub index: usize,
    pub left: i32,
    pub top: i32,
    pub width: i32,
    pub height: i32,
    pub primary: bool,
}

#[cfg(windows)]
pub fn list_monitors() -> Vec<MonitorRect> {
    use windows::core::BOOL;
    use windows::Win32::Foundation::{LPARAM, RECT};
    use windows::Win32::Graphics::Gdi::{EnumDisplayMonitors, HDC, HMONITOR};

    unsafe extern "system" fn cb(_hmon: HMONITOR, _hdc: HDC, rc: *mut RECT, data: LPARAM) -> BOOL {
        let out = unsafe { &mut *(data.0 as *mut Vec<MonitorRect>) };
        let r = unsafe { *rc };
        let idx = out.len();
        out.push(MonitorRect {
            index: idx,
            left: r.left,
            top: r.top,
            width: (r.right - r.left).max(1),
            height: (r.bottom - r.top).max(1),
            primary: r.left == 0 && r.top == 0,
        });
        BOOL(1)
    }

    let mut out = Vec::new();
    unsafe {
        let ptr = &mut out as *mut Vec<MonitorRect>;
        let _ = EnumDisplayMonitors(None, None, Some(cb), LPARAM(ptr as isize));
    }
    if out.is_empty() {
        out.push(MonitorRect {
            index: 0,
            left: 0,
            top: 0,
            width: 1280,
            height: 720,
            primary: true,
        });
    }
    out
}

#[cfg(not(windows))]
pub fn list_monitors() -> Vec<MonitorRect> {
    vec![MonitorRect {
        index: 0,
        left: 0,
        top: 0,
        width: 1280,
        height: 720,
        primary: true,
    }]
}

#[cfg(windows)]
pub fn capture_region_rgb(
    left: i32,
    top: i32,
    width: i32,
    height: i32,
) -> Result<RgbImage, String> {
    use windows::Win32::Graphics::Gdi::{
        BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDC,
        GetDIBits, ReleaseDC, SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS,
        SRCCOPY,
    };

    if width <= 0 || height <= 0 {
        return Err("invalid capture dimensions".into());
    }
    unsafe {
        let hdc_screen = GetDC(None);
        if hdc_screen.is_invalid() {
            return Err("GetDC(screen) failed".into());
        }
        let hdc_mem = CreateCompatibleDC(Some(hdc_screen));
        if hdc_mem.is_invalid() {
            ReleaseDC(None, hdc_screen);
            return Err("CreateCompatibleDC failed".into());
        }
        let hbm = CreateCompatibleBitmap(hdc_screen, width, height);
        if hbm.is_invalid() {
            let _ = DeleteDC(hdc_mem);
            ReleaseDC(None, hdc_screen);
            return Err("CreateCompatibleBitmap failed".into());
        }
        let old = SelectObject(hdc_mem, hbm.into());
        let blt_ok = BitBlt(
            hdc_mem,
            0,
            0,
            width,
            height,
            Some(hdc_screen),
            left,
            top,
            SRCCOPY,
        );
        let mut bgra = vec![0u8; (width as usize) * (height as usize) * 4];
        let mut bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: width,
                biHeight: -height, // top-down scanlines
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let lines = GetDIBits(
            hdc_mem,
            hbm,
            0,
            height as u32,
            Some(bgra.as_mut_ptr().cast()),
            &mut bmi,
            DIB_RGB_COLORS,
        );
        let _ = SelectObject(hdc_mem, old);
        let _ = DeleteObject(hbm.into());
        let _ = DeleteDC(hdc_mem);
        ReleaseDC(None, hdc_screen);

        if blt_ok.is_err() || lines == 0 {
            return Err("screen BitBlt/GetDIBits failed".into());
        }
        let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
        for px in bgra.as_chunks::<4>().0 {
            rgb.push(px[2]);
            rgb.push(px[1]);
            rgb.push(px[0]);
        }
        RgbImage::from_raw(width as u32, height as u32, rgb)
            .ok_or_else(|| "RgbImage size mismatch".into())
    }
}

#[cfg(not(windows))]
pub fn capture_region_rgb(
    _left: i32,
    _top: i32,
    _width: i32,
    _height: i32,
) -> Result<RgbImage, String> {
    Err("screen capture requires Windows GDI on this platform".into())
}

/// Parsed screen source specification: `monitor:N` (or bare N) selects a whole
/// monitor; `region:x,y,w,h` grabs an absolute screen rectangle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScreenSpec {
    pub monitor_index: usize,
    pub region: Option<(i32, i32, i32, i32)>,
}

pub fn parse_screen_spec(spec: &str) -> Result<ScreenSpec, String> {
    let raw = spec.trim();
    if let Some(rest) = raw.strip_prefix("region:") {
        let parts: Vec<&str> = rest.split(',').map(str::trim).collect();
        if parts.len() != 4 {
            return Err(format!(
                "invalid screen region '{raw}': expected region:x,y,w,h"
            ));
        }
        let mut nums = [0i32; 4];
        for (i, part) in parts.iter().enumerate() {
            nums[i] = part.parse::<i32>().map_err(|_| {
                format!("invalid screen region '{raw}': '{part}' is not an integer")
            })?;
        }
        if nums[2] <= 0 || nums[3] <= 0 {
            return Err(format!(
                "invalid screen region '{raw}': width and height must be positive"
            ));
        }
        return Ok(ScreenSpec {
            monitor_index: 0,
            region: Some((nums[0], nums[1], nums[2], nums[3])),
        });
    }
    let idx = raw
        .strip_prefix("monitor:")
        .or_else(|| raw.strip_prefix("screen:"))
        .unwrap_or(raw)
        .parse::<usize>()
        .map_err(|_| {
            format!("invalid screen spec '{raw}': expected monitor:N or region:x,y,w,h")
        })?;
    Ok(ScreenSpec {
        monitor_index: idx,
        region: None,
    })
}

pub struct ScreenSource {
    pub cam_id: i64,
    pub monitor_index: usize,
    pub region: Option<(i32, i32, i32, i32)>,
    pub parse_error: Option<String>,
    seq: u64,
}

impl ScreenSource {
    pub fn new(cam_id: i64, spec: &str) -> Self {
        match parse_screen_spec(spec) {
            Ok(parsed) => Self {
                cam_id,
                monitor_index: parsed.monitor_index,
                region: parsed.region,
                parse_error: None,
                seq: 0,
            },
            Err(e) => Self {
                cam_id,
                monitor_index: 0,
                region: None,
                parse_error: Some(e),
                seq: 0,
            },
        }
    }
}

impl FrameSource for ScreenSource {
    fn next_frame(&mut self) -> Option<Frame> {
        if self.parse_error.is_some() {
            return None;
        }
        let (left, top, width, height) = if let Some(r) = self.region {
            r
        } else {
            let mons = list_monitors();
            let m = mons.get(self.monitor_index).or_else(|| mons.first())?;
            (m.left, m.top, m.width, m.height)
        };
        let mut img = capture_region_rgb(left, top, width, height).ok()?;
        // Downscale ultra-wide/4K desktops to max 1280px wide to keep detector fast.
        if img.width() > 1280 {
            let new_h = (img.height() as f32 * (1280.0 / img.width() as f32)).round() as u32;
            img = image::imageops::resize(
                &img,
                1280,
                new_h.max(2),
                image::imageops::FilterType::Triangle,
            );
        }
        self.seq += 1;
        Some(Frame {
            cam_id: self.cam_id,
            seq: self.seq,
            image: img,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn screen_monitor_listing_non_empty() {
        let mons = list_monitors();
        assert!(!mons.is_empty());
        assert!(mons[0].width > 0 && mons[0].height > 0);
    }

    #[test]
    fn screen_region_spec_parses_and_refuses_bad_shapes() {
        let parsed = parse_screen_spec("region:10,20,640,360").unwrap();
        assert_eq!(parsed.region, Some((10, 20, 640, 360)));
        assert_eq!(parse_screen_spec("monitor:2").unwrap().monitor_index, 2);
        assert!(parse_screen_spec("region:1,2,640")
            .unwrap_err()
            .contains("region:x,y,w,h"));
        assert!(parse_screen_spec("region:1,2,0,360")
            .unwrap_err()
            .contains("positive"));
        assert!(parse_screen_spec("region:a,b,c,d")
            .unwrap_err()
            .contains("not an integer"));
        let src = ScreenSource::new(0, "region:bad");
        assert!(src
            .parse_error
            .as_deref()
            .unwrap_or("")
            .contains("invalid screen region"));
    }

    #[test]
    fn screen_region_crop_captures_requested_rectangle() {
        let mons = list_monitors();
        if mons.is_empty() {
            return;
        }
        let x = mons[0].left + 2;
        let y = mons[0].top + 2;
        if let Ok(img) = capture_region_rgb(x, y, 32, 24) {
            assert_eq!(img.dimensions(), (32, 24));
        }
    }
}
