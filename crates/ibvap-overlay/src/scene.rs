//! Pure detection -> overlay drawing primitives (`screen_watch.py` parity).
//!
//! Kept free of Win32 so the colour rules, coordinate mapping and banner logic
//! are unit-testable; `main.rs` only rasterises a [`Scene`] with GDI onto a
//! colour-key layered window.
use ibvap_core::{Detection, PlateReading, PostureFlags, TrackTrail, WeaponHit};
use std::collections::{HashMap, HashSet};

/// `COLORREF` (`0x00BBGGRR`).
pub const fn rgb(r: u8, g: u8, b: u8) -> u32 {
    (r as u32) | ((g as u32) << 8) | ((b as u32) << 16)
}

pub const C_PERSON: u32 = rgb(0x3c, 0xdc, 0x3c);
pub const C_VEHICLE: u32 = rgb(0xf0, 0xaa, 0x28);
pub const C_OBJECT: u32 = rgb(0xb8, 0xb8, 0xb8);
pub const C_SKELETON: u32 = rgb(0x12, 0xd7, 0xe6);
pub const C_PLATE: u32 = rgb(0x12, 0xd7, 0xe6);
pub const C_ALERT: u32 = rgb(0xff, 0x3b, 0x3b);
pub const C_TRAIL: u32 = rgb(0x38, 0xbd, 0xf8);
pub const C_HUD_BG: u32 = rgb(0x0c, 0x0e, 0x12);
pub const C_HUD_FG: u32 = rgb(0xe2, 0xe8, 0xf0);
pub const C_WHITE: u32 = rgb(0xff, 0xff, 0xff);

/// COCO-17 skeleton edges (matches `ibvap-client/src/live_ws.rs::SKELETON_EDGES`).
pub const SKELETON_EDGES: [(usize, usize); 19] = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 6),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (3, 5),
    (4, 6),
    (0, 5),
];

#[derive(Debug, Clone, PartialEq)]
pub struct RectItem {
    /// x1, y1, x2, y2 in overlay pixels.
    pub rect: [i32; 4],
    pub color: u32,
    pub thickness: i32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LineItem {
    pub a: (i32, i32),
    pub b: (i32, i32),
    pub color: u32,
    pub thickness: i32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DotItem {
    pub at: (i32, i32),
    pub radius: i32,
    pub color: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LabelItem {
    /// Top-left corner in overlay pixels.
    pub at: (i32, i32),
    pub text: String,
    pub color: u32,
    /// Optional opaque background fill behind the text.
    pub bg: Option<u32>,
    /// Font height in pixels; 0 = default (14).
    pub size: i32,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Scene {
    pub rects: Vec<RectItem>,
    pub lines: Vec<LineItem>,
    pub dots: Vec<DotItem>,
    pub labels: Vec<LabelItem>,
    /// Big top-centre warning ("GUN DETECTED" / "ARMED THREAT").
    pub banner: Option<LabelItem>,
    /// Top-left status line.
    pub hud: Option<LabelItem>,
    /// Bottom-left hint.
    pub hint: Option<LabelItem>,
}

pub struct SceneInput<'a> {
    pub detections: &'a [Detection],
    pub trails: &'a [TrackTrail],
    pub postures: &'a HashMap<i64, PostureFlags>,
    pub weapons: &'a [WeaponHit],
    pub plates: &'a [PlateReading],
    /// Size of the frame the pixel coordinates in `detections`/`postures`/
    /// `weapons`/`plates` refer to.
    pub inference_size: (u32, u32),
    /// Size of the region the overlay window covers.
    pub overlay_size: (u32, u32),
    pub hud: Option<String>,
}

fn is_vehicle_label(label: &str) -> bool {
    matches!(
        label.to_ascii_lowercase().as_str(),
        "car" | "motorcycle" | "motorbike" | "bus" | "truck" | "bicycle" | "auto" | "van"
    )
}

fn map_bbox(bbox: [f32; 4], sx: f32, sy: f32) -> [i32; 4] {
    [
        (bbox[0] * sx).round() as i32,
        (bbox[1] * sy).round() as i32,
        (bbox[2] * sx).round() as i32,
        (bbox[3] * sy).round() as i32,
    ]
}

/// Build the draw list for one frame. Coordinates are mapped from the
/// inference frame size onto the overlay region size.
pub fn build_scene(input: &SceneInput<'_>) -> Scene {
    let mut scene = Scene::default();
    let (iw, ih) = (
        input.inference_size.0.max(1) as f32,
        input.inference_size.1.max(1) as f32,
    );
    let (ow, oh) = input.overlay_size;
    let sx = ow as f32 / iw;
    let sy = oh as f32 / ih;
    let px = |x: f32, y: f32| ((x * sx).round() as i32, (y * sy).round() as i32);

    // Track ids with a confirmed weapon hit.
    let armed_tracks: HashSet<i64> = input
        .weapons
        .iter()
        .filter(|w| w.confirmed)
        .map(|w| w.person_track)
        .collect();
    let any_confirmed_weapon = !armed_tracks.is_empty();
    let armed_threat = any_confirmed_weapon && input.postures.values().any(|p| p.any_anomaly());

    // Trails: normalised ground points.
    for tr in input.trails {
        for pair in tr.points.windows(2) {
            let a = (
                (pair[0][0] * ow as f32).round() as i32,
                (pair[0][1] * oh as f32).round() as i32,
            );
            let b = (
                (pair[1][0] * ow as f32).round() as i32,
                (pair[1][1] * oh as f32).round() as i32,
            );
            scene.lines.push(LineItem {
                a,
                b,
                color: C_TRAIL,
                thickness: 2,
            });
        }
    }

    // Boxes: people green, vehicles amber, other objects grey; red for an
    // armed track; labels above each box.
    for det in input.detections {
        let tid = det.track_id.unwrap_or(-1);
        let armed = det.track_id.is_some_and(|t| armed_tracks.contains(&t));
        let label_lc = det.label.to_ascii_lowercase();
        let base = if label_lc == "person" || det.class_id == 0 {
            C_PERSON
        } else if is_vehicle_label(&label_lc) {
            C_VEHICLE
        } else {
            C_OBJECT
        };
        let color = if armed { C_ALERT } else { base };
        let rect = map_bbox(det.bbox, sx, sy);
        scene.rects.push(RectItem {
            rect,
            color,
            thickness: 2,
        });
        let post = input
            .postures
            .get(&tid)
            .map(|p| p.label())
            .unwrap_or_default();
        let mut text = if tid >= 0 {
            format!("#{tid} {} {:.0}%", det.label, det.conf * 100.0)
        } else {
            format!("{} {:.0}%", det.label, det.conf * 100.0)
        };
        if !post.is_empty() {
            text.push_str(&format!(" [{}]", post));
        }
        if armed {
            text.push_str(" [GUN]");
        }
        let ty = (rect[1] - 18).max(0);
        scene.labels.push(LabelItem {
            at: (rect[0].max(0), ty),
            text,
            color,
            bg: Some(C_HUD_BG),
            size: 14,
        });
    }

    // Skeletons: red when the posture is anomalous or the track is armed.
    for pf in input.postures.values() {
        let Some(kp) = pf.keypoints else { continue };
        let alert = pf.any_anomaly() || armed_tracks.contains(&pf.track_id);
        let color = if alert { C_ALERT } else { C_SKELETON };
        for &(a, b) in &SKELETON_EDGES {
            if kp[a][2] > 0.25 && kp[b][2] > 0.25 {
                scene.lines.push(LineItem {
                    a: px(kp[a][0], kp[a][1]),
                    b: px(kp[b][0], kp[b][1]),
                    color,
                    thickness: 2,
                });
            }
        }
        for j in &kp {
            if j[2] > 0.25 {
                scene.dots.push(DotItem {
                    at: px(j[0], j[1]),
                    radius: 3,
                    color,
                });
            }
        }
        if alert {
            let label = pf.label();
            if !label.is_empty() {
                // Anchor the tag at the top-most visible keypoint.
                let top = kp
                    .iter()
                    .filter(|j| j[2] > 0.25)
                    .min_by(|a, b| a[1].total_cmp(&b[1]))
                    .map(|j| px(j[0], j[1]))
                    .unwrap_or((4, 4));
                scene.labels.push(LabelItem {
                    at: (top.0.max(0), (top.1 - 20).max(0)),
                    text: label,
                    color: C_ALERT,
                    bg: Some(C_HUD_BG),
                    size: 14,
                });
            }
        }
    }

    // Weapon boxes: confirmed hits get a thick red frame; unconfirmed a thin one.
    for w in input.weapons {
        let rect = map_bbox(w.bbox, sx, sy);
        scene.rects.push(RectItem {
            rect,
            color: C_ALERT,
            thickness: if w.confirmed { 4 } else { 2 },
        });
        scene.labels.push(LabelItem {
            at: (rect[0].max(0), rect[3] + 3),
            text: format!("{} {:.0}%", w.cls_name, w.conf * 100.0),
            color: C_ALERT,
            bg: Some(C_HUD_BG),
            size: 14,
        });
    }

    // Plates: cyan box with the readout underneath/above.
    for p in input.plates {
        if p.text.trim().is_empty() {
            continue;
        }
        let rect = map_bbox(p.bbox, sx, sy);
        scene.rects.push(RectItem {
            rect,
            color: C_PLATE,
            thickness: 2,
        });
        scene.labels.push(LabelItem {
            at: (rect[0].max(0), (rect[1] - 18).max(0)),
            text: format!("{} ({:.0}%)", p.text.trim(), p.conf * 100.0),
            color: C_PLATE,
            bg: Some(C_HUD_BG),
            size: 14,
        });
    }

    // Top-centre alert banner.
    let banner_text = if armed_threat {
        Some("ARMED THREAT \u{2014} GUN DETECTED")
    } else if any_confirmed_weapon {
        Some("GUN DETECTED")
    } else {
        None
    };
    if let Some(text) = banner_text {
        let size = ((ow / 40).clamp(18, 34)) as i32;
        let approx_w = (text.chars().count() as i32) * (size * 3 / 5 + 2);
        let x = ((ow as i32 - approx_w) / 2).max(4);
        scene.banner = Some(LabelItem {
            at: (x, 10),
            text: text.to_string(),
            color: C_WHITE,
            bg: Some(C_ALERT),
            size,
        });
    }

    if let Some(hud) = &input.hud {
        scene.hud = Some(LabelItem {
            at: (8, 8),
            text: hud.clone(),
            color: C_HUD_FG,
            bg: Some(C_HUD_BG),
            size: 14,
        });
    }
    scene.hint = Some(LabelItem {
        at: (8, oh as i32 - 26),
        text: "Esc to close \u{2022} click-through".into(),
        color: C_HUD_FG,
        bg: Some(C_HUD_BG),
        size: 14,
    });
    scene
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(class_id: i64, label: &str, bbox: [f32; 4], track_id: Option<i64>) -> Detection {
        Detection {
            class_id,
            label: label.into(),
            conf: 0.9,
            bbox,
            track_id,
        }
    }

    fn weapon(person_track: i64, confirmed: bool) -> WeaponHit {
        WeaponHit {
            bbox: [10.0, 20.0, 30.0, 40.0],
            conf: 0.77,
            cls_name: "gun".into(),
            person_track,
            confirmed,
        }
    }

    fn base_scene(
        dets: &[Detection],
        postures: &HashMap<i64, PostureFlags>,
        weapons: &[WeaponHit],
    ) -> Scene {
        build_scene(&SceneInput {
            detections: dets,
            trails: &[],
            postures,
            weapons,
            plates: &[],
            inference_size: (640, 360),
            overlay_size: (1280, 720),
            hud: None,
        })
    }

    #[test]
    fn maps_pixels_between_inference_and_overlay_scale() {
        let s = base_scene(
            &[det(0, "person", [100.0, 50.0, 200.0, 150.0], Some(3))],
            &HashMap::new(),
            &[],
        );
        assert_eq!(s.rects.len(), 1);
        assert_eq!(s.rects[0].rect, [200, 100, 400, 300]);
        assert_eq!(s.rects[0].color, C_PERSON);
        let lbl = &s.labels[0];
        assert!(lbl.text.starts_with("#3 person 90%"), "{}", lbl.text);
        assert_eq!(lbl.at, (200, 82));
    }

    #[test]
    fn class_colours_vehicle_object_and_armed_track_red() {
        let dets = [
            det(0, "person", [10.0, 10.0, 50.0, 90.0], Some(1)),
            det(2, "car", [60.0, 60.0, 160.0, 120.0], Some(2)),
            det(56, "chair", [200.0, 200.0, 240.0, 260.0], None),
            det(0, "person", [300.0, 10.0, 350.0, 110.0], Some(4)),
        ];
        let s = base_scene(&dets, &HashMap::new(), &[weapon(4, true)]);
        let by_rect = |x: i32| s.rects.iter().find(|r| r.rect[0] == x).unwrap();
        assert_eq!(by_rect(20).color, C_PERSON); // 10 * 2
        assert_eq!(by_rect(120).color, C_VEHICLE);
        assert_eq!(by_rect(400).color, C_OBJECT);
        assert_eq!(by_rect(600).color, C_ALERT, "armed track's box turns red");
        assert!(s
            .labels
            .iter()
            .any(|l| l.text.contains("#4 person") && l.text.contains("[GUN]")));
        // Confirmed weapon, no posture anomaly -> "GUN DETECTED".
        let banner = s.banner.as_ref().expect("banner for confirmed weapon");
        assert_eq!(banner.text, "GUN DETECTED");
        assert_eq!(banner.bg, Some(C_ALERT));
    }

    #[test]
    fn unconfirmed_weapon_has_no_banner_and_anomaly_with_weapon_is_armed_threat() {
        let s = base_scene(
            &[det(0, "person", [10.0, 10.0, 50.0, 90.0], Some(1))],
            &HashMap::new(),
            &[weapon(1, false)],
        );
        assert!(s.banner.is_none());
        let w = s
            .rects
            .iter()
            .find(|r| r.rect == [20, 40, 60, 80])
            .expect("weapon box");
        assert_eq!(w.thickness, 2);
        assert_eq!(w.color, C_ALERT);
        // No [GUN] tag on an unconfirmed hit.
        assert!(!s.labels.iter().any(|l| l.text.contains("[GUN]")));

        let mut post = HashMap::new();
        post.insert(
            1,
            PostureFlags {
                track_id: 1,
                keypoints: None,
                lying: false,
                crouching: false,
                vigorous: false,
                arms_up: false,
                chest_aim: true,
            },
        );
        let s = base_scene(
            &[det(0, "person", [10.0, 10.0, 50.0, 90.0], Some(1))],
            &post,
            &[weapon(1, true)],
        );
        assert_eq!(
            s.banner.as_ref().unwrap().text,
            "ARMED THREAT \u{2014} GUN DETECTED"
        );
        assert!(s.labels.iter().any(|l| l.text.contains("[GUN]")));
        assert!(
            s.rects
                .iter()
                .any(|r| r.thickness == 4 && r.color == C_ALERT),
            "confirmed weapon frame is thick"
        );
    }

    #[test]
    fn skeleton_edges_respect_confidence_and_turn_red_on_anomaly() {
        let mut kp = [[0.0f32; 3]; 17];
        // Only nose(0), left eye(1), left ear(3), left shoulder(5) visible.
        kp[0] = [100.0, 100.0, 0.9];
        kp[1] = [110.0, 90.0, 0.8];
        kp[3] = [110.0, 90.0, 0.1]; // below threshold -> edge (1,3) skipped, dot skipped
        kp[5] = [90.0, 150.0, 0.9];
        let mut flags = PostureFlags {
            track_id: 7,
            keypoints: Some(kp),
            lying: false,
            crouching: false,
            vigorous: false,
            arms_up: false,
            chest_aim: false,
        };
        let mut post = HashMap::new();
        post.insert(7, flags.clone());
        let s = base_scene(&[], &post, &[]);
        // Visible edges: (0,1) and (0,5) only; scale x2.
        assert_eq!(s.lines.len(), 2, "{:?}", s.lines);
        assert!(s
            .lines
            .iter()
            .all(|l| l.color == C_SKELETON && l.thickness == 2));
        assert!(s.lines.contains(&LineItem {
            a: (200, 200),
            b: (220, 180),
            color: C_SKELETON,
            thickness: 2
        }));
        assert!(s.lines.contains(&LineItem {
            a: (200, 200),
            b: (180, 300),
            color: C_SKELETON,
            thickness: 2
        }));
        // Dots for the 3 confident joints only.
        assert_eq!(s.dots.len(), 3);
        assert!(s
            .dots
            .iter()
            .all(|d| d.radius == 3 && d.color == C_SKELETON));
        assert!(s.labels.is_empty(), "no posture label for a normal posture");

        flags.lying = true;
        post.insert(7, flags);
        let s = base_scene(&[], &post, &[]);
        assert!(
            s.lines.iter().all(|l| l.color == C_ALERT),
            "anomalous posture skeleton turns red"
        );
        assert!(s.dots.iter().all(|d| d.color == C_ALERT));
        let lbl = s
            .labels
            .iter()
            .find(|l| l.text.to_ascii_lowercase().contains("lying"))
            .expect("posture label");
        assert_eq!(lbl.color, C_ALERT);
        // Top-most confident joint is kp[1] at (110, 90) -> overlay (220, 180);
        // the label sits 20 px above it.
        assert_eq!(
            lbl.at,
            (220, 160),
            "label sits above the top-most confident joint"
        );
    }

    #[test]
    fn plates_trails_hud_and_hint() {
        let trail = TrackTrail {
            track_id: 1,
            points: vec![[0.0, 1.0], [0.5, 0.5], [1.0, 1.0]],
        };
        let plate = PlateReading {
            text: "ka01ab1234".into(),
            conf: 0.91,
            bbox: [50.0, 100.0, 150.0, 130.0],
            cam_id: 0,
            track_id: 2,
            ts: 0.0,
            valid: true,
            reads: 2,
            confirmed: true,
        };
        let empty_plate = PlateReading {
            text: "  ".into(),
            ..plate.clone()
        };
        let s = build_scene(&SceneInput {
            detections: &[],
            trails: &[trail],
            postures: &HashMap::new(),
            weapons: &[],
            plates: &[plate, empty_plate],
            inference_size: (640, 360),
            overlay_size: (1280, 720),
            hud: Some("IBVAP overlay".into()),
        });
        // Trail: 2 segments mapped to overlay pixels.
        assert_eq!(s.lines.len(), 2);
        assert_eq!(s.lines[0].a, (0, 720));
        assert_eq!(s.lines[0].b, (640, 360));
        assert_eq!(s.lines[1].b, (1280, 720));
        assert!(s.lines.iter().all(|l| l.color == C_TRAIL));
        // Plate: scaled box, cyan, one label (blank plate ignored).
        assert_eq!(
            s.rects,
            vec![RectItem {
                rect: [100, 200, 300, 260],
                color: C_PLATE,
                thickness: 2
            }]
        );
        let pl = s
            .labels
            .iter()
            .find(|l| l.text.contains("ka01ab1234"))
            .unwrap();
        assert!(pl.text.contains("91%"));
        assert_eq!(pl.at, (100, 182));
        assert_eq!(pl.color, C_PLATE);
        assert_eq!(
            s.labels.iter().filter(|l| l.text.contains("91%")).count(),
            1
        );
        // HUD + hint.
        let hud = s.hud.as_ref().unwrap();
        assert_eq!(
            (hud.at, hud.text.as_str(), hud.bg),
            ((8, 8), "IBVAP overlay", Some(C_HUD_BG))
        );
        let hint = s.hint.as_ref().unwrap();
        assert_eq!(hint.at, (8, 720 - 26));
        assert!(hint.text.contains("Esc"));
        assert!(s.banner.is_none());
    }

    #[test]
    fn colorref_is_bgr_order() {
        // COLORREF = 0x00BBGGRR: pure red has only the low byte set.
        assert_eq!(rgb(255, 0, 0), 0x0000_00FF);
        assert_eq!(rgb(0, 0, 255), 0x00FF_0000);
        assert_eq!(C_ALERT, 0x003B_3BFF);
    }
}
