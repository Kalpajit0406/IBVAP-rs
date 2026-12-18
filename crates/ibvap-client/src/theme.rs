//! IBVAP visual system for egui: palette, dark visuals, and small layout helpers.
use eframe::egui::{self, Color32, CornerRadius, FontId, Frame, Margin, RichText, Stroke, Ui};

pub const BG: Color32 = Color32::from_rgb(6, 8, 11);
pub const SURFACE: Color32 = Color32::from_rgb(12, 16, 22);
pub const RAISED: Color32 = Color32::from_rgb(22, 29, 40);
pub const BORDER: Color32 = Color32::from_rgb(28, 36, 48);
pub const BORDER_STRONG: Color32 = Color32::from_rgb(42, 52, 69);
pub const TEXT: Color32 = Color32::from_rgb(213, 220, 230);
pub const MUTED: Color32 = Color32::from_rgb(106, 118, 135);
pub const GREEN: Color32 = Color32::from_rgb(46, 212, 122);
pub const AMBER: Color32 = Color32::from_rgb(242, 165, 22);
pub const RED: Color32 = Color32::from_rgb(255, 64, 64);
pub const CYAN: Color32 = Color32::from_rgb(60, 196, 230);
pub const PLATE: Color32 = Color32::from_rgb(245, 197, 24);

pub fn severity_color(sev: &str) -> Color32 {
    match sev {
        "Critical" => RED,
        "High" => AMBER,
        "Medium" => PLATE,
        _ => MUTED,
    }
}

/// Header aggregate threat tier (`NOMINAL` / `ELEVATED` / `CRITICAL`).
pub fn threat_color(tier: &str) -> Color32 {
    match tier {
        "CRITICAL" => RED,
        "ELEVATED" => AMBER,
        _ => GREEN,
    }
}

pub fn apply(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = BG;
    visuals.window_fill = SURFACE;
    visuals.window_stroke = Stroke::new(1.0_f32, BORDER_STRONG);
    visuals.extreme_bg_color = BG;
    visuals.faint_bg_color = SURFACE;
    visuals.code_bg_color = SURFACE;
    visuals.override_text_color = Some(TEXT);
    visuals.selection = egui::style::Selection {
        bg_fill: GREEN.gamma_multiply(0.30),
        stroke: Stroke::new(1.0_f32, GREEN),
    };
    visuals.window_corner_radius = CornerRadius::same(3);
    visuals.menu_corner_radius = CornerRadius::same(3);

    let widget =
        |bg: Color32, weak: Color32, border: Color32, fg: Color32| egui::style::WidgetVisuals {
            bg_fill: bg,
            weak_bg_fill: weak,
            bg_stroke: Stroke::new(1.0_f32, border),
            fg_stroke: Stroke::new(1.0_f32, fg),
            corner_radius: CornerRadius::same(3),
            expansion: 0.0,
        };
    visuals.widgets.noninteractive = widget(SURFACE, SURFACE, BORDER, TEXT);
    visuals.widgets.inactive = widget(RAISED, RAISED, BORDER, TEXT);
    visuals.widgets.hovered = widget(RAISED, RAISED, CYAN.gamma_multiply(0.8), TEXT);
    visuals.widgets.active = widget(BG, SURFACE, GREEN, TEXT);
    visuals.widgets.open = widget(SURFACE, SURFACE, BORDER_STRONG, TEXT);

    let mut style = (*ctx.style()).clone();
    style.visuals = visuals;
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.button_padding = egui::vec2(9.0, 4.0);
    style.spacing.interact_size = egui::vec2(0.0, 24.0);
    style.spacing.menu_margin = Margin::same(4);
    style
        .text_styles
        .insert(egui::TextStyle::Heading, FontId::proportional(17.0));
    style
        .text_styles
        .insert(egui::TextStyle::Body, FontId::proportional(12.5));
    style
        .text_styles
        .insert(egui::TextStyle::Button, FontId::proportional(12.5));
    style
        .text_styles
        .insert(egui::TextStyle::Small, FontId::proportional(11.0));
    ctx.set_style(style);
}

pub fn card<R>(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
    Frame::new()
        .fill(SURFACE)
        .stroke(Stroke::new(1.0_f32, BORDER))
        .corner_radius(CornerRadius::same(3))
        .inner_margin(Margin {
            left: 10,
            right: 10,
            top: 8,
            bottom: 8,
        })
        .show(ui, add_contents)
        .inner
}

pub fn field_label(ui: &mut Ui, text: &str) {
    let spaced: String = text
        .to_uppercase()
        .chars()
        .flat_map(|c| [c, '\u{2009}'])
        .collect();
    ui.label(
        RichText::new(spaced.trim_end())
            .size(10.0)
            .color(MUTED)
            .strong(),
    );
}

pub fn mono(ui: &mut Ui, text: impl Into<String>) -> egui::Response {
    ui.label(RichText::new(text.into()).monospace().color(TEXT))
}

pub fn small_mono(ui: &mut Ui, text: impl Into<String>) -> egui::Response {
    ui.label(
        RichText::new(text.into())
            .monospace()
            .size(11.0)
            .color(MUTED),
    )
}

pub fn status_badge(ui: &mut Ui, text: &str, color: Color32) -> egui::Response {
    Frame::new()
        .fill(color.gamma_multiply(0.16))
        .stroke(Stroke::new(1.0_f32, color.gamma_multiply(0.75)))
        .corner_radius(CornerRadius::same(3))
        .inner_margin(Margin {
            left: 6,
            right: 6,
            top: 2,
            bottom: 2,
        })
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(10.5).color(color).strong());
        })
        .response
}

pub fn section_header(ui: &mut Ui, title: &str) {
    ui.horizontal(|ui| {
        let (r, _) = ui.allocate_exact_size(egui::vec2(3.0, 14.0), egui::Sense::hover());
        ui.painter().rect_filled(r, 1.0, GREEN);
        ui.label(
            RichText::new(title.to_uppercase())
                .size(11.5)
                .strong()
                .color(TEXT),
        );
    });
    let (sep, _) =
        ui.allocate_exact_size(egui::vec2(ui.available_width(), 1.0), egui::Sense::hover());
    ui.painter().rect_filled(sep, 0.0, BORDER);
    ui.add_space(2.0);
}

pub fn empty_state(ui: &mut Ui, text: &str) {
    ui.add_space(12.0);
    ui.vertical_centered(|ui| {
        ui.label(RichText::new(text).color(MUTED).size(12.0));
    });
    ui.add_space(12.0);
}

#[allow(dead_code)]
pub fn modal<R>(
    ctx: &egui::Context,
    id: &str,
    title: &str,
    open: &mut bool,
    add_contents: impl FnOnce(&mut Ui) -> R,
) -> Option<R> {
    let mut out = None;
    egui::Window::new(title)
        .id(egui::Id::new(id))
        .open(open)
        .collapsible(false)
        .resizable(true)
        .default_width(620.0)
        .frame(
            Frame::new()
                .fill(SURFACE)
                .stroke(Stroke::new(1.0_f32, BORDER_STRONG))
                .corner_radius(CornerRadius::same(3))
                .inner_margin(Margin::same(12)),
        )
        .show(ctx, |ui| {
            out = Some(add_contents(ui));
        });
    out
}

#[allow(dead_code)]
pub fn kv(ui: &mut Ui, key: &str, value: impl Into<String>) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(key).size(11.0).color(MUTED));
        ui.label(
            RichText::new(value.into())
                .monospace()
                .size(11.5)
                .color(TEXT),
        );
    });
}
