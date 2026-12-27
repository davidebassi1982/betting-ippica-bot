//! Grafici vettoriali interattivi `egui::Painter`: Equity Curve €, High-Water Mark, Drawdown e P&L per fold.

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use ippica_contracts::WfoResult;

/// Disegna il pannello grafico superiore (Equity Curve €) e il grafico inferiore commutabile (Drawdown / P&L per Fold).
pub fn render_wfo_charts(ui: &mut egui::Ui, res: &WfoResult, chart_mode: &mut u8) {
    draw_equity_curve(ui, res);
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new("Vista secondaria:").size(12.0).color(Color32::GRAY));
        ui.selectable_value(chart_mode, 0, "Underwater Drawdown €");
        ui.selectable_value(chart_mode, 1, "P&L per Fold €");
    });
    if *chart_mode == 0 {
        draw_drawdown_chart(ui, res);
    } else {
        draw_fold_pnl_bars(ui, res);
    }
}

/// Disegna la curva dei guadagni cumulati con linea €0, High-Water Mark, tacche fold e tooltip hover.
fn draw_equity_curve(ui: &mut egui::Ui, res: &WfoResult) {
    let desired = Vec2::new(ui.available_width().max(320.0), 185.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, Color32::from_rgb(13, 17, 23));
    painter.rect_stroke(rect, 4.0, Stroke::new(1.0_f32, Color32::from_rgb(48, 56, 68)), egui::StrokeKind::Inside);

    let pts = &res.equity_curve;
    if pts.is_empty() {
        painter.text(rect.center(), Align2::CENTER_CENTER, "Nessuna scommessa OOS da tracciare", FontId::proportional(13.0), Color32::GRAY);
        return;
    }

    let pad = 34.0_f32;
    let plot = Rect::from_min_max(Pos2::new(rect.left() + 56.0, rect.top() + 20.0), Pos2::new(rect.right() - 16.0, rect.bottom() - pad + 10.0));
    let mut y_min = 0.0_f64;
    let mut y_max = 0.0_f64;
    for p in pts {
        y_min = y_min.min(p.cum_profit_eur);
        y_max = y_max.max(p.high_water_eur).max(p.cum_profit_eur);
    }
    if (y_max - y_min).abs() < 1e-6 { y_max += 10.0; y_min -= 10.0; }
    let margin = (y_max - y_min) * 0.08;
    y_min -= margin;
    y_max += margin;

    let map_x = |i: usize| -> f32 {
        if pts.len() == 1 { plot.center().x } else { plot.left() + (i as f32 / (pts.len() - 1) as f32) * plot.width() }
    };
    let map_y = |v: f64| -> f32 {
        let t = ((v - y_min) / (y_max - y_min)) as f32;
        plot.bottom() - t * plot.height()
    };

    // Griglia orizzontale e baseline €0
    for step in 0..=4 {
        let val = y_min + (step as f64 / 4.0) * (y_max - y_min);
        let y = map_y(val);
        painter.line_segment([Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)], Stroke::new(0.6_f32, Color32::from_rgb(35, 42, 52)));
        painter.text(Pos2::new(plot.left() - 6.0, y), Align2::RIGHT_CENTER, format!("{val:+.0}€"), FontId::monospace(10.0), Color32::GRAY);
    }
    let y0 = map_y(0.0);
    painter.line_segment([Pos2::new(plot.left(), y0), Pos2::new(plot.right(), y0)], Stroke::new(1.0_f32, Color32::from_rgb(120, 130, 145)));

    // Tacche verticali cambio fold
    let mut prev_fold = pts[0].fold_index;
    for (i, p) in pts.iter().enumerate().skip(1) {
        if p.fold_index != prev_fold {
            let x = map_x(i);
            painter.line_segment([Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())], Stroke::new(0.8_f32, Color32::from_rgba_unmultiplied(100, 160, 230, 80)));
            prev_fold = p.fold_index;
        }
    }

    let eq_line: Vec<Pos2> = pts.iter().enumerate().map(|(i, p)| Pos2::new(map_x(i), map_y(p.cum_profit_eur))).collect();
    let hwm_line: Vec<Pos2> = pts.iter().enumerate().map(|(i, p)| Pos2::new(map_x(i), map_y(p.high_water_eur))).collect();
    let eq_col = if pts.last().unwrap().cum_profit_eur >= 0.0 { Color32::from_rgb(66, 214, 130) } else { Color32::from_rgb(245, 98, 98) };
    painter.add(egui::Shape::line(hwm_line, Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(245, 198, 70, 130))));
    painter.add(egui::Shape::line(eq_line.clone(), Stroke::new(2.0_f32, eq_col)));

    painter.text(Pos2::new(plot.left() + 4.0, rect.top() + 8.0), Align2::LEFT_CENTER, "Equity Curve Cumulata € (verde/rossa) | High-Water Mark (oro)", FontId::proportional(11.0), Color32::LIGHT_GRAY);
    painter.text(Pos2::new(plot.left(), rect.bottom() - 8.0), Align2::LEFT_CENTER, &pts.first().unwrap().date, FontId::monospace(10.0), Color32::GRAY);
    painter.text(Pos2::new(plot.right(), rect.bottom() - 8.0), Align2::RIGHT_CENTER, &pts.last().unwrap().date, FontId::monospace(10.0), Color32::GRAY);

    // Crosshair hover interattivo
    if let Some(pointer) = resp.hover_pos() {
        if plot.contains(pointer) {
            let rel = ((pointer.x - plot.left()) / plot.width().max(1.0)).clamp(0.0, 1.0);
            let idx = ((rel * (pts.len() - 1) as f32).round() as usize).min(pts.len() - 1);
            let p = &pts[idx];
            let px = map_x(idx);
            let py = map_y(p.cum_profit_eur);
            painter.line_segment([Pos2::new(px, plot.top()), Pos2::new(px, plot.bottom())], Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(200, 220, 255, 140)));
            painter.circle_filled(Pos2::new(px, py), 4.0, eq_col);
            let tip = format!(
                "{} (Fold #{})\nCumulato: {:+.2} €\nGiorno: {:+.2} € ({}/{} win)\nDrawdown: -{:.2} €",
                p.date, p.fold_index + 1, p.cum_profit_eur, p.daily_profit_eur, p.daily_wins, p.daily_bets, p.drawdown_eur
            );
            egui::show_tooltip_at_pointer(ui.ctx(), ui.layer_id(), egui::Id::new("eq_tip"), |ui| {
                ui.label(RichText::new(tip).monospace().size(11.0));
            });
        }
    }
}

/// Disegna il grafico Underwater del Drawdown in euro nel tempo.
fn draw_drawdown_chart(ui: &mut egui::Ui, res: &WfoResult) {
    let desired = Vec2::new(ui.available_width().max(320.0), 110.0);
    let (rect, _resp) = ui.allocate_exact_size(desired, Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, Color32::from_rgb(13, 17, 23));
    painter.rect_stroke(rect, 4.0, Stroke::new(1.0_f32, Color32::from_rgb(48, 56, 68)), egui::StrokeKind::Inside);

    let pts = &res.equity_curve;
    if pts.is_empty() { return; }
    let plot = Rect::from_min_max(Pos2::new(rect.left() + 56.0, rect.top() + 14.0), Pos2::new(rect.right() - 16.0, rect.bottom() - 12.0));
    let max_dd = pts.iter().map(|p| p.drawdown_eur).fold(0.0_f64, f64::max).max(10.0);
    let map_x = |i: usize| if pts.len() == 1 { plot.center().x } else { plot.left() + (i as f32 / (pts.len() - 1) as f32) * plot.width() };
    let map_y = |dd: f64| plot.top() + ((dd / max_dd) as f32) * plot.height();

    painter.line_segment([Pos2::new(plot.left(), plot.top()), Pos2::new(plot.right(), plot.top())], Stroke::new(0.8_f32, Color32::GRAY));
    painter.text(Pos2::new(plot.left() - 6.0, plot.top()), Align2::RIGHT_CENTER, "0€", FontId::monospace(10.0), Color32::GRAY);
    painter.text(Pos2::new(plot.left() - 6.0, plot.bottom()), Align2::RIGHT_CENTER, format!("-{max_dd:.0}€"), FontId::monospace(10.0), Color32::from_rgb(240, 120, 120));

    let line: Vec<Pos2> = pts.iter().enumerate().map(|(i, p)| Pos2::new(map_x(i), map_y(p.drawdown_eur))).collect();
    painter.add(egui::Shape::line(line, Stroke::new(1.8_f32, Color32::from_rgb(240, 95, 95))));
}

/// Disegna l'istogramma dei profitti/perdite netti per ciascun fold WFO.
fn draw_fold_pnl_bars(ui: &mut egui::Ui, res: &WfoResult) {
    let desired = Vec2::new(ui.available_width().max(320.0), 115.0);
    let (rect, _resp) = ui.allocate_exact_size(desired, Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, Color32::from_rgb(13, 17, 23));
    painter.rect_stroke(rect, 4.0, Stroke::new(1.0_f32, Color32::from_rgb(48, 56, 68)), egui::StrokeKind::Inside);

    if res.folds.is_empty() { return; }
    let plot = Rect::from_min_max(Pos2::new(rect.left() + 56.0, rect.top() + 14.0), Pos2::new(rect.right() - 16.0, rect.bottom() - 20.0));
    let max_abs = res.folds.iter().map(|f| f.profit_eur.abs()).fold(0.0_f64, f64::max).max(10.0);
    let y0 = plot.center().y;
    painter.line_segment([Pos2::new(plot.left(), y0), Pos2::new(plot.right(), y0)], Stroke::new(1.0_f32, Color32::GRAY));

    let slot_w = plot.width() / res.folds.len() as f32;
    let bar_w = (slot_w * 0.68).max(4.0).min(48.0);
    for (i, f) in res.folds.iter().enumerate() {
        let cx = plot.left() + (i as f32 + 0.5) * slot_w;
        let h = ((f.profit_eur.abs() / max_abs) as f32) * (plot.height() * 0.48);
        let (top, bot, col) = if f.profit_eur >= 0.0 {
            (y0 - h, y0, Color32::from_rgb(66, 214, 130))
        } else {
            (y0, y0 + h, Color32::from_rgb(245, 98, 98))
        };
        let b_rect = Rect::from_min_max(Pos2::new(cx - bar_w * 0.5, top), Pos2::new(cx + bar_w * 0.5, bot));
        painter.rect_filled(b_rect, 2.0, col);
        painter.text(Pos2::new(cx, rect.bottom() - 9.0), Align2::CENTER_CENTER, format!("F{}", f.fold_index + 1), FontId::monospace(9.5), if f.is_today_window { Color32::GOLD } else { Color32::GRAY });
    }
}
