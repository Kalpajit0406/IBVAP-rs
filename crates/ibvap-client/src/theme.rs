//! IBVAP visual system for egui, mirroring the Flutter command client's
//! `theme.dart`: a low-glare tactical console palette (green nominal, amber
//! caution, red critical, cyan informational, nothing decorative saturated),
//! 3px radius everywhere, monospaced operator data and upper-case,
//! letter-spaced labels.
use eframe::egui::{
    self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Frame, Margin,
    Response, RichText, Stroke, TextStyle, Ui,
};
use std::sync::Arc;

// ── palette (`IbvapColors`) ────────────────────────────────────────────────
pub const BG: Color32 = Color32::from_rgb(6, 8, 11); // #06080B
pub const SURFACE: Color32 = Color32::from_rgb(12, 16, 22); // #0C1016
pub const SURFACE_ALT: Color32 = Color32::from_rgb(17, 23, 32); // #111720
pub const RAISED: Color32 = Color32::from_rgb(22, 29, 40); // #161D28 surfaceRaised
pub const BORDER: Color32 = Color32::from_rgb(28, 36, 48); // #1C2430
pub const BORDER_STRONG: Color32 = Color32::from_rgb(42, 52, 69); // #2A3445
pub const TEXT: Color32 = Color32::from_rgb(213, 220, 230); // #D5DCE6
pub const MUTED: Color32 = Color32::from_rgb(106, 118, 135); // #6A7687
pub const FAINT: Color32 = Color32::from_rgb(61, 71, 87); // #3D4757

pub const GREEN: Color32 = Color32::from_rgb(46, 212, 122); // nominal / live / OK
pub const AMBER: Color32 = Color32::from_rgb(242, 165, 22); // caution / High / idle
pub const RED: Color32 = Color32::from_rgb(255, 64, 64); // critical / breach / offline
pub const CYAN: Color32 = Color32::from_rgb(60, 196, 230); // informational / plate
pub const PLATE: Color32 = Color32::from_rgb(245, 197, 24);

/// Input fill (`InputDecorationTheme.fillColor` #090D12).
pub const INPUT_BG: Color32 = Color32::from_rgb(9, 13, 18);
/// Mosaic stage backdrop (#05070A).
pub const STAGE_BG: Color32 = Color32::from_rgb(5, 7, 10);
/// Fence-drawing bar backdrop (#1B140A).
pub const DRAW_BAR: Color32 = Color32::from_rgb(27, 20, 10);

pub const RADIUS: u8 = 3;

/// `IbvapColors.tint(c, a)` - `c` at opacity `a` (0..=1).
pub fn tint(c: Color32, a: f32) -> Color32 {
    Color32::from_rgba_unmultiplied(
        c.r(),
        c.g(),
        c.b(),
        (a.clamp(0.0, 1.0) * 255.0).round() as u8,
    )
}

/// Upper-case label text with the reference's letter-spacing. egui has no
/// tracking, so hair spaces are inserted between glyphs (`IbvapText.label`).
pub fn tracked(s: &str) -> String {
    let up = s.to_uppercase();
    let mut out = String::with_capacity(up.len() * 2);
    for (i, ch) in up.chars().enumerate() {
        if i > 0 {
            out.push('\u{2009}');
        }
        out.push(ch);
    }
    out
}

// ── typography (`IbvapText`: Segoe UI labels, Consolas operator data) ─────
const BOLD_FAMILY: &str = "ibvap-bold";
const MONO_BOLD_FAMILY: &str = "ibvap-mono-bold";

/// Segoe UI Bold - the reference's `FontWeight.w700/w800` label face.
pub fn bold_family() -> FontFamily {
    FontFamily::Name(BOLD_FAMILY.into())
}

/// Consolas Bold - the reference's bold monospaced data (numbers, IDs).
pub fn mono_bold_family() -> FontFamily {
    FontFamily::Name(MONO_BOLD_FAMILY.into())
}

fn system_font(file: &str) -> Option<Vec<u8>> {
    let windir = std::env::var_os("WINDIR")?;
    std::fs::read(std::path::Path::new(&windir).join("Fonts").join(file)).ok()
}

/// Register Segoe UI (proportional), Segoe UI Bold, Consolas and Consolas
/// Bold when the Windows font files are present; otherwise the egui default
/// families stand in for the missing faces.
fn install_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    let default_prop = fonts
        .families
        .get(&FontFamily::Proportional)
        .cloned()
        .unwrap_or_default();
    let default_mono = fonts
        .families
        .get(&FontFamily::Monospace)
        .cloned()
        .unwrap_or_default();

    let mut prop = Vec::new();
    if let Some(bytes) = system_font("segoeui.ttf") {
        fonts
            .font_data
            .insert("ibvap-segoe".into(), Arc::new(FontData::from_owned(bytes)));
        prop.push("ibvap-segoe".to_string());
    }
    prop.extend(default_prop.iter().cloned());
    fonts
        .families
        .insert(FontFamily::Proportional, prop.clone());

    let mut bold = Vec::new();
    if let Some(bytes) = system_font("segoeuib.ttf") {
        fonts.font_data.insert(
            "ibvap-segoe-bold".into(),
            Arc::new(FontData::from_owned(bytes)),
        );
        bold.push("ibvap-segoe-bold".to_string());
    }
    if bold.is_empty() {
        bold = prop;
    }
    fonts
        .families
        .insert(FontFamily::Name(BOLD_FAMILY.into()), bold);

    let mut mono = Vec::new();
    if let Some(bytes) = system_font("consola.ttf") {
        fonts
            .font_data
            .insert("ibvap-consola".into(), Arc::new(FontData::from_owned(bytes)));
        mono.push("ibvap-consola".to_string());
    }
    mono.extend(default_mono.iter().cloned());
    fonts.families.insert(FontFamily::Monospace, mono.clone());

    let mut mono_bold = Vec::new();
    if let Some(bytes) = system_font("consolab.ttf") {
        fonts.font_data.insert(
            "ibvap-consolab".into(),
            Arc::new(FontData::from_owned(bytes)),
        );
        mono_bold.push("ibvap-consolab".to_string());
    }
    for name in &mono {
        if !mono_bold.contains(name) {
            mono_bold.push(name.clone());
        }
    }
    fonts
        .families
        .insert(FontFamily::Name(MONO_BOLD_FAMILY.into()), mono_bold);

    ctx.set_fonts(fonts);
}

/// Colour semantics shared by the panels.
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

/// Apply the reference palette, widget visuals, spacing and type scale.
pub fn apply(ctx: &egui::Context) {
    install_fonts(ctx);
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = BG;
    visuals.window_fill = SURFACE;
    visuals.window_stroke = Stroke::new(1.0_f32, BORDER_STRONG);
    visuals.window_corner_radius = CornerRadius::same(RADIUS);
    visuals.menu_corner_radius = CornerRadius::same(RADIUS);
    visuals.window_shadow = egui::Shadow::NONE;
    visuals.popup_shadow = egui::Shadow::NONE;
    visuals.extreme_bg_color = INPUT_BG;
    visuals.faint_bg_color = SURFACE_ALT;
    visuals.code_bg_color = SURFACE_ALT;
    visuals.override_text_color = None;
    visuals.hyperlink_color = CYAN;
    visuals.selection = egui::style::Selection {
        bg_fill: tint(GREEN, 0.25),
        stroke: Stroke::new(1.0_f32, GREEN),
    };

    // Outlined-by-default controls: transparent fill, 1px border, 3px radius.
    let widget =
        |bg: Color32, weak: Color32, border: Color32, fg: Color32| egui::style::WidgetVisuals {
            bg_fill: bg,
            weak_bg_fill: weak,
            bg_stroke: Stroke::new(1.0_f32, border),
            fg_stroke: Stroke::new(1.0_f32, fg),
            corner_radius: CornerRadius::same(RADIUS),
            expansion: 0.0,
        };
    visuals.widgets.noninteractive = widget(SURFACE, SURFACE, BORDER, TEXT);
    visuals.widgets.inactive = widget(Color32::TRANSPARENT, INPUT_BG, BORDER_STRONG, TEXT);
    visuals.widgets.hovered = widget(tint(Color32::WHITE, 0.05), RAISED, BORDER_STRONG, TEXT);
    visuals.widgets.active = widget(SURFACE_ALT, SURFACE_ALT, GREEN, TEXT);
    visuals.widgets.open = widget(RAISED, RAISED, BORDER_STRONG, TEXT);

    let mut style = (*ctx.style()).clone();
    style.visuals = visuals;
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.button_padding = egui::vec2(10.0, 5.0);
    style.spacing.interact_size = egui::vec2(0.0, 26.0);
    style.spacing.menu_margin = Margin::same(4);
    style
        .text_styles
        .insert(TextStyle::Heading, FontId::new(15.0, bold_family()));
    style
        .text_styles
        .insert(TextStyle::Body, FontId::new(13.0, FontFamily::Proportional));
    style
        .text_styles
        .insert(TextStyle::Button, FontId::new(12.0, bold_family()));
    style
        .text_styles
        .insert(TextStyle::Small, FontId::new(11.0, FontFamily::Proportional));
    style
        .text_styles
        .insert(TextStyle::Monospace, FontId::new(12.0, FontFamily::Monospace));
    ctx.set_style(style);
}

// ── text helpers ───────────────────────────────────────────────────────────
/// Monospaced operator data (`IbvapText.data`).
pub fn data(text: impl Into<String>, size: f32, color: Color32) -> RichText {
    RichText::new(text.into())
        .family(FontFamily::Monospace)
        .size(size)
        .color(color)
}

/// Bold monospaced operator data.
pub fn data_bold(text: impl Into<String>, size: f32, color: Color32) -> RichText {
    RichText::new(text.into())
        .family(mono_bold_family())
        .size(size)
        .color(color)
}

/// Upper-case letter-spaced label (`IbvapText.label`, default 10px muted).
#[allow(dead_code)]
pub fn label_text(text: &str) -> RichText {
    RichText::new(tracked(text))
        .family(bold_family())
        .size(10.0)
        .color(MUTED)
}

/// Uppercase, letter-spaced field label in the muted label face.
pub fn field_label(ui: &mut Ui, text: &str) {
    ui.label(
        RichText::new(tracked(text))
            .family(bold_family())
            .size(9.5)
            .color(MUTED),
    );
}

pub fn mono(ui: &mut Ui, text: impl Into<String>) -> egui::Response {
    ui.label(
        RichText::new(text.into())
            .family(FontFamily::Monospace)
            .size(12.0)
            .color(TEXT),
    )
}

pub fn small_mono(ui: &mut Ui, text: impl Into<String>) -> egui::Response {
    ui.label(
        RichText::new(text.into())
            .family(FontFamily::Monospace)
            .size(11.0)
            .color(MUTED),
    )
}

// ── framed components ──────────────────────────────────────────────────────
/// The reference `Panel`: surface card, 36px header strip (surfaceAlt, 3px
/// accent tick, upper-case title) and 16px inner padding.
pub fn panel<R>(
    ui: &mut Ui,
    title: &str,
    accent: Option<Color32>,
    add_contents: impl FnOnce(&mut Ui) -> R,
) -> R {
    let width = ui.available_width();
    Frame::new()
        .fill(SURFACE)
        .stroke(Stroke::new(1.0_f32, BORDER))
        .corner_radius(CornerRadius::same(RADIUS))
        .show(ui, |ui| {
            ui.set_width((width - 2.0).max(0.0));
            let (rect, _) =
                ui.allocate_exact_size(egui::vec2(ui.available_width(), 36.0), egui::Sense::hover());
            let p = ui.painter();
            p.rect_filled(rect, 0.0, SURFACE_ALT);
            p.rect_filled(
                egui::Rect::from_min_size(rect.min, egui::vec2(3.0, rect.height())),
                0.0,
                accent.unwrap_or(BORDER_STRONG),
            );
            p.hline(rect.x_range(), rect.bottom(), Stroke::new(1.0_f32, BORDER));
            p.text(
                rect.left_center() + egui::vec2(14.0, 0.0),
                egui::Align2::LEFT_CENTER,
                tracked(title),
                FontId::new(10.5, bold_family()),
                TEXT,
            );
            Frame::new()
                .inner_margin(Margin {
                    left: 16,
                    right: 16,
                    top: 14,
                    bottom: 16,
                })
                .show(ui, add_contents)
                .inner
        })
        .inner
}

/// Bordered surface card used inside panels.
pub fn card<R>(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
    Frame::new()
        .fill(SURFACE)
        .stroke(Stroke::new(1.0_f32, BORDER))
        .corner_radius(CornerRadius::same(RADIUS))
        .inner_margin(Margin {
            left: 10,
            right: 10,
            top: 8,
            bottom: 8,
        })
        .show(ui, add_contents)
        .inner
}

/// 1px `dividerColor` rule spanning the available width.
pub fn divider(ui: &mut Ui) {
    let w = ui.available_width();
    let (r, _) = ui.allocate_exact_size(egui::vec2(w, 1.0), egui::Sense::hover());
    ui.painter().rect_filled(r, 0.0, BORDER);
}

/// The Monitor sidebar `SectionHeader`: 32px surfaceAlt strip, 2x12 green
/// tick, upper-case title.
pub fn section_header(ui: &mut Ui, title: &str) {
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(egui::vec2(w, 32.0), egui::Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, 0.0, SURFACE_ALT);
    p.rect_filled(
        egui::Rect::from_min_size(rect.min + egui::vec2(12.0, 10.0), egui::vec2(2.0, 12.0)),
        0.0,
        GREEN,
    );
    p.text(
        rect.left_center() + egui::vec2(22.0, 0.0),
        egui::Align2::LEFT_CENTER,
        tracked(title),
        FontId::new(10.0, bold_family()),
        TEXT,
    );
}

pub fn empty_state(ui: &mut Ui, text: &str) {
    ui.add_space(14.0);
    ui.vertical_centered(|ui| {
        crate::icons::icon(ui, crate::icons::Icon::Inbox, 26.0, MUTED);
        ui.add_space(6.0);
        ui.label(RichText::new(text).color(MUTED).size(12.0));
    });
    ui.add_space(14.0);
}

/// `StatTile`: 9px upper-case label over a 18px bold mono value.
pub fn stat_tile(ui: &mut Ui, label: &str, value: &str, color: Option<Color32>) {
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 0.0;
        ui.label(
            RichText::new(tracked(label))
                .family(bold_family())
                .size(9.0)
                .color(MUTED),
        );
        ui.add_space(3.0);
        ui.label(
            RichText::new(value)
                .family(mono_bold_family())
                .size(18.0)
                .color(color.unwrap_or(TEXT)),
        );
    });
}

// ── small controls ─────────────────────────────────────────────────────────
/// Tinted rounded badge (`status_badge`).
pub fn status_badge(ui: &mut Ui, text: &str, color: Color32) -> Response {
    let body = if text.chars().count() <= 18 {
        tracked(text)
    } else {
        text.to_string()
    };
    Frame::new()
        .fill(tint(color, 0.14))
        .stroke(Stroke::new(1.0_f32, tint(color, 0.55)))
        .corner_radius(CornerRadius::same(RADIUS))
        .inner_margin(Margin {
            left: 6,
            right: 6,
            top: 2,
            bottom: 2,
        })
        .show(ui, |ui| {
            ui.label(
                RichText::new(body)
                    .family(bold_family())
                    .size(9.5)
                    .color(color),
            );
        })
        .response
}

/// Segmented toggle chip (`_seg` in the Monitor layout bar and the Alerts
/// ALL / ALARMS filter).
pub fn seg(ui: &mut Ui, label: &str, on: bool, accent: Color32) -> Response {
    let text = RichText::new(label)
        .family(bold_family())
        .size(10.5)
        .color(if on { Color32::BLACK } else { MUTED });
    let btn = egui::Button::new(text)
        .fill(if on {
            accent
        } else {
            Color32::TRANSPARENT
        })
        .stroke(if on {
            Stroke::NONE
        } else {
            Stroke::new(1.0_f32, BORDER)
        });
    ui.add(btn)
}

/// Text-only button (reference `TextButton`).
pub fn link_button(ui: &mut Ui, label: &str, color: Color32) -> Response {
    let text = RichText::new(tracked(label))
        .family(bold_family())
        .size(10.5)
        .color(color);
    ui.add(egui::Label::new(text).sense(egui::Sense::click()))
        .on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Filled call-to-action button (reference `FilledButton`).
pub fn filled_button(ui: &mut Ui, label: &str, fill: Color32, fg: Color32) -> Response {
    ui.add(
        egui::Button::new(
            RichText::new(label)
                .family(bold_family())
                .size(11.5)
                .color(fg),
        )
        .fill(fill)
        .stroke(Stroke::NONE),
    )
}

/// Outlined secondary button (reference `OutlinedButton`).
pub fn outline_button(ui: &mut Ui, label: &str) -> Response {
    ui.add(
        egui::Button::new(
            RichText::new(label)
                .family(bold_family())
                .size(11.5)
                .color(TEXT),
        )
        .fill(Color32::TRANSPARENT)
        .stroke(Stroke::new(1.0_f32, BORDER_STRONG)),
    )
}

/// Square hover-highlighted icon button (reference `IconButton`).
pub fn icon_button(
    ui: &mut Ui,
    icon: crate::icons::Icon,
    size: f32,
    color: Color32,
    tip: &str,
) -> Response {
    let (rect, resp) =
        ui.allocate_exact_size(egui::vec2(size + 12.0, size + 10.0), egui::Sense::click());
    if resp.hovered() {
        ui.painter()
            .rect_filled(rect, CornerRadius::same(RADIUS), tint(Color32::WHITE, 0.06));
    }
    let glyph = egui::Rect::from_center_size(rect.center(), egui::vec2(size, size));
    crate::icons::paint(ui, glyph, icon, if resp.hovered() { TEXT } else { color });
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text(tip)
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
                .corner_radius(CornerRadius::same(RADIUS))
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
        ui.label(
            RichText::new(tracked(key))
                .family(bold_family())
                .size(9.5)
                .color(MUTED),
        );
        ui.label(
            RichText::new(value.into())
                .family(FontFamily::Monospace)
                .size(11.5)
                .color(TEXT),
        );
    });
}
