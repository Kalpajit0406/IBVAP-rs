//! Small vector icon set for the command shell. The Flutter client draws
//! Material icons; egui ships no icon font, so the same glyphs (navigation
//! rail, header, alarm banner, menus) are painted as strokes here and scale
//! with the caller's rect.
use eframe::egui::{
    self, Color32, CornerRadius, Pos2, Rect, Response, Sense, Stroke, StrokeKind, Ui,
};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(dead_code)]
pub enum Icon {
    /// Brand mark.
    Shield,
    /// Evidence destination / verified.
    ShieldCheck,
    Grid,
    Dashboard,
    Camera,
    CameraOff,
    Models,
    Photos,
    Car,
    Face,
    Settings,
    Bell,
    Sync,
    Terminal,
    Play,
    Stop,
    Server,
    Edit,
    Close,
    Check,
    ChevronDown,
    Warn,
    LinkOff,
    Network,
    Inbox,
    Plus,
    Search,
    Pin,
    Fence,
    Target,
    Undo,
    Trash,
}

/// Allocate `size` x `size` in the current layout and paint `icon`.
pub fn icon(ui: &mut Ui, icon: Icon, size: f32, color: Color32) -> Response {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(size, size), Sense::hover());
    paint(ui, rect, icon, color);
    resp
}

/// Paint `icon` inside `rect` using `color` strokes.
pub fn paint(ui: &Ui, rect: Rect, icon: Icon, color: Color32) {
    let p = ui.painter();
    let s = Stroke::new((rect.width() * 0.085).clamp(1.15, 1.8), color);
    let pt =
        |x: f32, y: f32| -> Pos2 { rect.min + egui::vec2(x * rect.width(), y * rect.height()) };
    let line = |pts: &[(f32, f32)]| {
        let v: Vec<Pos2> = pts.iter().map(|&(x, y)| pt(x, y)).collect();
        if v.len() >= 2 {
            p.add(egui::Shape::line(v, s));
        }
    };
    let poly = |pts: &[(f32, f32)]| {
        let v: Vec<Pos2> = pts.iter().map(|&(x, y)| pt(x, y)).collect();
        if v.len() >= 2 {
            p.add(egui::Shape::closed_line(v, s));
        }
    };
    let dot = |x: f32, y: f32, r: f32| {
        p.circle_filled(pt(x, y), r * rect.width(), color);
    };
    let ring = |x: f32, y: f32, r: f32| {
        p.circle_stroke(pt(x, y), r * rect.width(), s);
    };
    let rrect = |x0: f32, y0: f32, x1: f32, y1: f32| {
        p.rect_stroke(
            Rect::from_two_pos(pt(x0, y0), pt(x1, y1)),
            CornerRadius::same(2),
            s,
            StrokeKind::Inside,
        );
    };
    let arc = |cx: f32, cy: f32, r: f32, a0: f32, a1: f32, n: usize| {
        let pts: Vec<(f32, f32)> = (0..=n)
            .map(|i| {
                let t = i as f32 / n as f32;
                let a = a0 + (a1 - a0) * t;
                (cx + r * a.cos(), cy + r * a.sin())
            })
            .collect();
        line(&pts);
    };
    use std::f32::consts::PI;

    match icon {
        Icon::Shield => poly(&[
            (0.5, 0.08),
            (0.85, 0.2),
            (0.85, 0.5),
            (0.68, 0.76),
            (0.5, 0.92),
            (0.32, 0.76),
            (0.15, 0.5),
            (0.15, 0.2),
        ]),
        Icon::ShieldCheck => {
            poly(&[
                (0.5, 0.08),
                (0.85, 0.2),
                (0.85, 0.5),
                (0.68, 0.76),
                (0.5, 0.92),
                (0.32, 0.76),
                (0.15, 0.5),
                (0.15, 0.2),
            ]);
            line(&[(0.33, 0.5), (0.46, 0.62), (0.68, 0.37)]);
        }
        Icon::Grid => {
            rrect(0.12, 0.12, 0.46, 0.46);
            rrect(0.54, 0.12, 0.88, 0.46);
            rrect(0.12, 0.54, 0.46, 0.88);
            rrect(0.54, 0.54, 0.88, 0.88);
        }
        Icon::Dashboard => {
            rrect(0.12, 0.12, 0.56, 0.88);
            rrect(0.64, 0.12, 0.88, 0.44);
            rrect(0.64, 0.56, 0.88, 0.88);
        }
        Icon::Camera => {
            rrect(0.08, 0.27, 0.64, 0.73);
            poly(&[(0.64, 0.42), (0.9, 0.26), (0.9, 0.74), (0.64, 0.58)]);
        }
        Icon::CameraOff => {
            rrect(0.08, 0.27, 0.64, 0.73);
            poly(&[(0.64, 0.42), (0.9, 0.26), (0.9, 0.74), (0.64, 0.58)]);
            line(&[(0.12, 0.1), (0.88, 0.9)]);
        }
        Icon::Models => {
            ring(0.5, 0.2, 0.1);
            ring(0.2, 0.76, 0.1);
            ring(0.8, 0.76, 0.1);
            line(&[(0.44, 0.29), (0.26, 0.66)]);
            line(&[(0.56, 0.29), (0.74, 0.66)]);
            line(&[(0.3, 0.76), (0.7, 0.76)]);
        }
        Icon::Photos => {
            line(&[
                (0.08, 0.28),
                (0.08, 0.12),
                (0.24, 0.12),
                (0.9, 0.12),
                (0.9, 0.74),
                (0.76, 0.74),
            ]);
            rrect(0.08, 0.28, 0.74, 0.88);
            dot(0.26, 0.44, 0.055);
            poly(&[
                (0.13, 0.8),
                (0.33, 0.56),
                (0.46, 0.7),
                (0.55, 0.62),
                (0.7, 0.8),
            ]);
        }
        Icon::Car => {
            poly(&[
                (0.1, 0.68),
                (0.14, 0.5),
                (0.28, 0.5),
                (0.38, 0.3),
                (0.64, 0.3),
                (0.76, 0.5),
                (0.9, 0.5),
                (0.9, 0.68),
            ]);
            ring(0.3, 0.7, 0.085);
            ring(0.72, 0.7, 0.085);
            line(&[(0.38, 0.6), (0.64, 0.6)]);
        }
        Icon::Face => {
            ring(0.5, 0.5, 0.38);
            dot(0.37, 0.42, 0.045);
            dot(0.63, 0.42, 0.045);
            line(&[(0.34, 0.62), (0.5, 0.71), (0.66, 0.62)]);
        }
        Icon::Settings => {
            ring(0.5, 0.5, 0.19);
            ring(0.5, 0.5, 0.34);
            for i in 0..8 {
                let a = i as f32 * PI / 4.0;
                line(&[
                    (0.5 + 0.34 * a.cos(), 0.5 + 0.34 * a.sin()),
                    (0.5 + 0.44 * a.cos(), 0.5 + 0.44 * a.sin()),
                ]);
            }
        }
        Icon::Bell => {
            poly(&[
                (0.22, 0.7),
                (0.22, 0.5),
                (0.27, 0.32),
                (0.5, 0.18),
                (0.73, 0.32),
                (0.78, 0.5),
                (0.78, 0.7),
            ]);
            line(&[(0.12, 0.7), (0.88, 0.7)]);
            dot(0.5, 0.84, 0.055);
        }
        Icon::Sync => {
            arc(0.5, 0.5, 0.33, -PI * 0.95, -PI * 0.12, 10);
            line(&[(0.72, 0.18), (0.86, 0.30), (0.70, 0.40)]);
            arc(0.5, 0.5, 0.33, PI * 0.05, PI * 0.88, 10);
            line(&[(0.28, 0.82), (0.14, 0.70), (0.30, 0.60)]);
        }
        Icon::Terminal => {
            rrect(0.08, 0.16, 0.92, 0.84);
            line(&[(0.24, 0.36), (0.42, 0.5), (0.24, 0.64)]);
            line(&[(0.5, 0.66), (0.74, 0.66)]);
        }
        Icon::Play => {
            poly(&[(0.28, 0.18), (0.8, 0.5), (0.28, 0.82)]);
        }
        Icon::Stop => {
            rrect(0.24, 0.24, 0.76, 0.76);
        }
        Icon::Server => {
            rrect(0.12, 0.14, 0.88, 0.44);
            rrect(0.12, 0.56, 0.88, 0.86);
            dot(0.26, 0.29, 0.045);
            dot(0.26, 0.71, 0.045);
            line(&[(0.44, 0.29), (0.74, 0.29)]);
            line(&[(0.44, 0.71), (0.74, 0.71)]);
        }
        Icon::Edit => {
            line(&[
                (0.18, 0.82),
                (0.23, 0.65),
                (0.64, 0.22),
                (0.78, 0.36),
                (0.37, 0.79),
                (0.18, 0.82),
            ]);
        }
        Icon::Close => {
            line(&[(0.24, 0.24), (0.76, 0.76)]);
            line(&[(0.76, 0.24), (0.24, 0.76)]);
        }
        Icon::Check => {
            line(&[(0.2, 0.52), (0.42, 0.73), (0.8, 0.28)]);
        }
        Icon::ChevronDown => {
            line(&[(0.24, 0.38), (0.5, 0.66), (0.76, 0.38)]);
        }
        Icon::Warn => {
            poly(&[(0.5, 0.1), (0.92, 0.86), (0.08, 0.86)]);
            line(&[(0.5, 0.38), (0.5, 0.6)]);
            dot(0.5, 0.73, 0.035);
        }
        Icon::LinkOff => {
            line(&[(0.3, 0.66), (0.14, 0.66), (0.14, 0.36), (0.3, 0.36)]);
            line(&[(0.7, 0.66), (0.86, 0.66), (0.86, 0.36), (0.7, 0.36)]);
            line(&[(0.2, 0.2), (0.8, 0.8)]);
        }
        Icon::Network => {
            dot(0.5, 0.8, 0.07);
            arc(0.5, 0.8, 0.24, -PI * 0.86, -PI * 0.14, 8);
            arc(0.5, 0.8, 0.42, -PI * 0.86, -PI * 0.14, 10);
        }
        Icon::Inbox => {
            rrect(0.1, 0.22, 0.9, 0.8);
            line(&[
                (0.1, 0.56),
                (0.32, 0.56),
                (0.4, 0.68),
                (0.6, 0.68),
                (0.68, 0.56),
                (0.9, 0.56),
            ]);
        }
        Icon::Plus => {
            line(&[(0.5, 0.2), (0.5, 0.8)]);
            line(&[(0.2, 0.5), (0.8, 0.5)]);
        }
        Icon::Search => {
            ring(0.44, 0.44, 0.28);
            line(&[(0.64, 0.64), (0.86, 0.86)]);
        }
        Icon::Pin => {
            ring(0.5, 0.38, 0.2);
            line(&[(0.34, 0.52), (0.5, 0.9), (0.66, 0.52)]);
        }
        Icon::Fence => {
            for x in [0.16f32, 0.5, 0.84] {
                line(&[(x, 0.26), (x, 0.88)]);
            }
            line(&[(0.08, 0.44), (0.92, 0.44)]);
            line(&[(0.08, 0.66), (0.92, 0.66)]);
        }
        Icon::Target => {
            ring(0.5, 0.5, 0.28);
            dot(0.5, 0.5, 0.055);
            line(&[(0.5, 0.06), (0.5, 0.2)]);
            line(&[(0.5, 0.8), (0.5, 0.94)]);
            line(&[(0.06, 0.5), (0.2, 0.5)]);
            line(&[(0.8, 0.5), (0.94, 0.5)]);
        }
        Icon::Undo => {
            arc(0.5, 0.55, 0.3, PI * 1.05, PI * 1.9, 8);
            line(&[(0.2, 0.46), (0.2, 0.22), (0.44, 0.28)]);
        }
        Icon::Trash => {
            line(&[(0.14, 0.26), (0.86, 0.26)]);
            poly(&[(0.22, 0.26), (0.28, 0.88), (0.72, 0.88), (0.78, 0.26)]);
            line(&[(0.38, 0.26), (0.4, 0.13), (0.6, 0.13), (0.62, 0.26)]);
            line(&[(0.42, 0.42), (0.42, 0.74)]);
            line(&[(0.58, 0.42), (0.58, 0.74)]);
        }
    }
}
