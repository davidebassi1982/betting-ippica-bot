//! Grafici vettoriali interattivi `egui::Painter`: Equity Curve € (unificata, per Paese/Disciplina o per ippodromo),
//! grafico equity per singolo batch coordinato al filtro, High-Water Mark, Drawdown e P&L per fold.

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use ippica_contracts::{
    CalibrationBin, EquityPoint, RealBetPerformanceSummary, WfoFoldBetDetail, WfoResult,
    WfoSegmentSummary,
};

/// Cerca un riepilogo `WfoSegmentSummary` per chiave (segmento `"PAESE|D"` oppure ippodromo `"PAESE|D|TRK"`).
fn find_summary_by_key<'a>(items: &'a [WfoSegmentSummary], key: &str) -> Option<&'a WfoSegmentSummary> {
    for s in items {
        if s.segment_key == key {
            return Some(s);
        }
        for t in &s.tracks {
            if t.segment_key == key {
                return Some(t);
            }
        }
    }
    None
}

/// Disegna il pannello grafico della sezione 2 WFO scalando dinamicamente le altezze dentro `total_height`.
#[allow(clippy::too_many_arguments)]
pub fn render_wfo_charts(
    ui: &mut egui::Ui,
    res: &WfoResult,
    real_summary: &RealBetPerformanceSummary,
    selected_segment: &mut Option<String>,
    chart_mode: &mut u8,
    show_ev_line: &mut bool,
    show_real_line: &mut bool,
    total_height: f32,
) {
    let seg_curve = selected_segment
        .as_deref()
        .and_then(|k| res.segment_equity_curves.get(k));
    let seg_info = selected_segment
        .as_deref()
        .and_then(|k| find_summary_by_key(&res.segment_summaries, k));
    let (pts, title_badge, show_real_here): (&[EquityPoint], Option<String>, bool) = match (seg_curve, seg_info) {
        (Some(curve), Some(info)) => {
            let mdl = if info.model_label.is_empty() {
                if info.has_dedicated_model { "Dedicato" } else { "Fallback" }
            } else {
                info.model_label.as_str()
            };
            let lbl = match info.track_name.as_deref() {
                Some(tn) => format!("{tn} — {} {} ({mdl})", info.country, info.discipline.short_label()),
                None => format!("{} — {} ({mdl})", info.country, info.discipline.label()),
            };
            (curve.as_slice(), Some(lbl), false)
        }
        _ => (res.equity_curve.as_slice(), None, *show_real_line),
    };

    ui.horizontal_wrapped(|ui| {
        if let Some(ref badge) = title_badge {
            ui.label(RichText::new(format!("Filtro grafico: {badge}")).strong().color(Color32::GOLD));
            if ui.button("Torna a Unificato").clicked() {
                *selected_segment = None;
            }
            ui.separator();
        }
        ui.checkbox(show_ev_line, "Mostra linea Atteso (EV)");
        if title_badge.is_none() {
            ui.checkbox(show_real_line, "Mostra Equity Puntate Reali");
        }
        ui.separator();
        ui.label(RichText::new("Vista secondaria:").size(12.0).color(Color32::GRAY));
        ui.selectable_value(chart_mode, 0, "Underwater Drawdown €");
        ui.selectable_value(chart_mode, 1, "P&L per Fold €");
        ui.selectable_value(chart_mode, 2, "Calibrazione (Prob & EV)");
    });

    let plot_budget = (total_height - 34.0).max(120.0);
    let eq_h = (plot_budget * 0.61).clamp(80.0, 380.0);
    let sec_h = (plot_budget - eq_h - 6.0).clamp(50.0, 240.0);

    draw_equity_curve_points(ui, pts, real_summary, *show_ev_line, show_real_here, title_badge.as_deref(), eq_h);
    ui.add_space(4.0);
    if *chart_mode == 0 {
        draw_drawdown_points(ui, pts, sec_h);
    } else if *chart_mode == 1 {
        draw_fold_pnl_bars(ui, res, *show_ev_line, selected_segment.as_deref(), sec_h);
    } else {
        draw_calibration_panel(ui, &res.calibration_bins, sec_h);
    }
}

/// Disegna il pannello diagnostico di calibrazione: curva Reliability (`Prob vs Win%`) e barre `EV ROI vs Reale ROI`.
fn draw_calibration_panel(ui: &mut egui::Ui, bins: &[CalibrationBin], height: f32) {
    let total_w = ui.available_width().max(320.0);
    let half_w = ((total_w - 8.0) * 0.5).max(150.0);
    ui.horizontal(|ui| {
        // 1) Reliability Diagram (Probabilità prevista vs Win Rate reale)
        let (rect_l, resp_l) = ui.allocate_exact_size(Vec2::new(half_w, height), Sense::hover());
        let pl = ui.painter_at(rect_l);
        pl.rect_filled(rect_l, 4.0, Color32::from_rgb(13, 17, 23));
        pl.rect_stroke(rect_l, 4.0, Stroke::new(1.0_f32, Color32::from_rgb(48, 56, 68)), egui::StrokeKind::Inside);
        let plot_l = Rect::from_min_max(Pos2::new(rect_l.left() + 42.0, rect_l.top() + 20.0), Pos2::new(rect_l.right() - 12.0, rect_l.bottom() - 16.0));
        pl.text(Pos2::new(plot_l.left() + 2.0, rect_l.top() + 9.0), Align2::LEFT_CENTER, "Reliability: Prob. Prevista vs Win% Reale", FontId::proportional(10.0), Color32::LIGHT_GRAY);
        pl.line_segment([Pos2::new(plot_l.left(), plot_l.bottom()), Pos2::new(plot_l.right(), plot_l.top())], Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(150, 165, 185, 130)));
        let non_empty: Vec<&CalibrationBin> = bins.iter().filter(|b| b.count > 0).collect();
        if non_empty.is_empty() {
            pl.text(plot_l.center(), Align2::CENTER_CENTER, "Nessun dato calibrazione", FontId::proportional(11.0), Color32::GRAY);
        } else {
            let max_p = non_empty.iter().map(|b| b.avg_pred_prob.max(b.actual_win_rate)).fold(30.0_f64, f64::max).clamp(30.0, 100.0);
            let mx = |v: f64| plot_l.left() + ((v / max_p).clamp(0.0, 1.0) as f32) * plot_l.width();
            let my = |v: f64| plot_l.bottom() - ((v / max_p).clamp(0.0, 1.0) as f32) * plot_l.height();
            let pts: Vec<Pos2> = non_empty.iter().map(|b| Pos2::new(mx(b.avg_pred_prob), my(b.actual_win_rate))).collect();
            if pts.len() >= 2 {
                pl.add(egui::Shape::line(pts.clone(), Stroke::new(2.0_f32, Color32::from_rgb(80, 195, 255))));
            }
            for (b, &pt) in non_empty.iter().zip(pts.iter()) {
                let c = if (b.actual_win_rate - b.avg_pred_prob).abs() <= 3.0 { Color32::LIGHT_GREEN } else { Color32::GOLD };
                pl.circle_filled(pt, 3.6, c);
            }
            pl.text(Pos2::new(plot_l.left() - 5.0, plot_l.top()), Align2::RIGHT_CENTER, format!("{max_p:.0}%"), FontId::monospace(9.0), Color32::GRAY);
            pl.text(Pos2::new(plot_l.left() - 5.0, plot_l.bottom()), Align2::RIGHT_CENTER, "0%", FontId::monospace(9.0), Color32::GRAY);
            if let Some(pointer) = resp_l.hover_pos() {
                if plot_l.contains(pointer) {
                    if let Some((b, _)) = non_empty.iter().zip(pts.iter()).min_by(|(_, p1), (_, p2)| {
                        (p1.x - pointer.x).abs().partial_cmp(&(p2.x - pointer.x).abs()).unwrap_or(std::cmp::Ordering::Equal)
                    }) {
                        let tip = format!(
                            "Bin {:.0}–{:.0}% (n={})\nPrevista: {:.1}% | Reale: {:.1}%",
                            b.bin_low, b.bin_high, b.count, b.avg_pred_prob, b.actual_win_rate
                        );
                        egui::show_tooltip_at_pointer(ui.ctx(), ui.layer_id(), egui::Id::new("cal_rel_tip"), |ui| {
                            ui.label(RichText::new(tip).monospace().size(10.5));
                        });
                    }
                }
            }
        }

        // 2) Confronto EV ROI % vs Reale ROI % per decile con puntate
        let (rect_r, resp_r) = ui.allocate_exact_size(Vec2::new(half_w, height), Sense::hover());
        let pr = ui.painter_at(rect_r);
        pr.rect_filled(rect_r, 4.0, Color32::from_rgb(13, 17, 23));
        pr.rect_stroke(rect_r, 4.0, Stroke::new(1.0_f32, Color32::from_rgb(48, 56, 68)), egui::StrokeKind::Inside);
        let plot_r = Rect::from_min_max(Pos2::new(rect_r.left() + 44.0, rect_r.top() + 20.0), Pos2::new(rect_r.right() - 12.0, rect_r.bottom() - 16.0));
        pr.text(Pos2::new(plot_r.left() + 2.0, rect_r.top() + 9.0), Align2::LEFT_CENTER, "EV ROI% (azzurro) vs Reale ROI% (verde/rosso)", FontId::proportional(10.0), Color32::LIGHT_GRAY);
        let bet_bins: Vec<&CalibrationBin> = bins.iter().filter(|b| b.bet_count > 0).collect();
        if bet_bins.is_empty() {
            pr.text(plot_r.center(), Align2::CENTER_CENTER, "Nessuna scommessa OOS", FontId::proportional(11.0), Color32::GRAY);
        } else {
            let max_abs = bet_bins.iter().map(|b| b.avg_ev_roi_pct.abs().max(b.actual_roi_pct.abs())).fold(20.0_f64, f64::max);
            let y0 = plot_r.center().y;
            pr.line_segment([Pos2::new(plot_r.left(), y0), Pos2::new(plot_r.right(), y0)], Stroke::new(0.9_f32, Color32::GRAY));
            let slot_w = plot_r.width() / bet_bins.len() as f32;
            for (i, b) in bet_bins.iter().enumerate() {
                let cx = plot_r.left() + (i as f32 + 0.5) * slot_w;
                let bw = (slot_w * 0.34).clamp(3.0, 22.0);
                let he = ((b.avg_ev_roi_pct.abs() / max_abs) as f32) * (plot_r.height() * 0.45);
                let (et, eb) = if b.avg_ev_roi_pct >= 0.0 { (y0 - he, y0) } else { (y0, y0 + he) };
                pr.rect_filled(Rect::from_min_max(Pos2::new(cx - bw - 1.0, et), Pos2::new(cx - 1.0, eb)), 1.5, Color32::from_rgb(80, 190, 255));
                let hr = ((b.actual_roi_pct.abs() / max_abs) as f32) * (plot_r.height() * 0.45);
                let (rt, rb, rc) = if b.actual_roi_pct >= 0.0 { (y0 - hr, y0, Color32::from_rgb(66, 214, 130)) } else { (y0, y0 + hr, Color32::from_rgb(245, 98, 98)) };
                pr.rect_filled(Rect::from_min_max(Pos2::new(cx + 1.0, rt), Pos2::new(cx + bw + 1.0, rb)), 1.5, rc);
                pr.text(Pos2::new(cx, rect_r.bottom() - 8.0), Align2::CENTER_CENTER, format!("{:.0}%", b.bin_low), FontId::monospace(8.5), Color32::GRAY);
            }
            if let Some(pointer) = resp_r.hover_pos() {
                if plot_r.contains(pointer) {
                    let idx = (((pointer.x - plot_r.left()) / slot_w).floor() as usize).min(bet_bins.len() - 1);
                    let b = bet_bins[idx];
                    let tip = format!(
                        "Decile {:.0}–{:.0}% ({} bet)\nEV ROI: {:+.1}% | Reale ROI: {:+.1}%",
                        b.bin_low, b.bin_high, b.bet_count, b.avg_ev_roi_pct, b.actual_roi_pct
                    );
                    egui::show_tooltip_at_pointer(ui.ctx(), ui.layer_id(), egui::Id::new("cal_roi_tip"), |ui| {
                        ui.label(RichText::new(tip).monospace().size(10.5));
                    });
                }
            }
        }
    });
}

/// Disegna la curva dei guadagni cumulati per un insieme di `EquityPoint` (unificato, segmento o ippodromo).
fn draw_equity_curve_points(
    ui: &mut egui::Ui,
    pts: &[EquityPoint],
    real_summary: &RealBetPerformanceSummary,
    show_ev: bool,
    show_real: bool,
    segment_badge: Option<&str>,
    height: f32,
) {
    let desired = Vec2::new(ui.available_width().max(320.0), height);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, Color32::from_rgb(13, 17, 23));
    painter.rect_stroke(rect, 4.0, Stroke::new(1.0_f32, Color32::from_rgb(48, 56, 68)), egui::StrokeKind::Inside);

    if pts.is_empty() {
        painter.text(rect.center(), Align2::CENTER_CENTER, "Nessuna scommessa OOS da tracciare", FontId::proportional(13.0), Color32::GRAY);
        return;
    }

    let pad = 34.0_f32;
    let plot = Rect::from_min_max(Pos2::new(rect.left() + 56.0, rect.top() + 20.0), Pos2::new(rect.right() - 16.0, rect.bottom() - pad + 10.0));
    let mut y_min = 0.0_f64;
    let mut y_max = 0.0_f64;
    let real_pts = &real_summary.equity_curve;
    for p in pts {
        y_min = y_min.min(p.cum_profit_eur);
        y_max = y_max.max(p.high_water_eur).max(p.cum_profit_eur);
        if show_ev {
            y_min = y_min.min(p.cum_expected_profit_eur);
            y_max = y_max.max(p.cum_expected_profit_eur);
        }
    }
    if show_real {
        for rp in real_pts {
            y_min = y_min.min(rp.cum_profit_eur);
            y_max = y_max.max(rp.cum_profit_eur);
        }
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

    for step in 0..=4 {
        let val = y_min + (step as f64 / 4.0) * (y_max - y_min);
        let y = map_y(val);
        painter.line_segment([Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)], Stroke::new(0.6_f32, Color32::from_rgb(35, 42, 52)));
        painter.text(Pos2::new(plot.left() - 6.0, y), Align2::RIGHT_CENTER, format!("{val:+.0}€"), FontId::monospace(10.0), Color32::GRAY);
    }
    let y0 = map_y(0.0);
    painter.line_segment([Pos2::new(plot.left(), y0), Pos2::new(plot.right(), y0)], Stroke::new(1.0_f32, Color32::from_rgb(120, 130, 145)));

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
    let exp_col = Color32::from_rgb(80, 190, 255);
    painter.add(egui::Shape::line(hwm_line, Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(245, 198, 70, 130))));
    if show_ev {
        let exp_line: Vec<Pos2> = pts.iter().enumerate().map(|(i, p)| Pos2::new(map_x(i), map_y(p.cum_expected_profit_eur))).collect();
        painter.add(egui::Shape::line(exp_line, Stroke::new(1.8_f32, exp_col)));
    }
    painter.add(egui::Shape::line(eq_line, Stroke::new(2.0_f32, eq_col)));

    let real_col = Color32::from_rgb(255, 165, 50);
    if show_real && !real_pts.is_empty() {
        let mut r_line = Vec::with_capacity(real_pts.len());
        for rp in real_pts {
            let x_idx = pts
                .iter()
                .position(|p| p.date.as_str() >= rp.date.as_str())
                .unwrap_or(pts.len().saturating_sub(1));
            r_line.push(Pos2::new(map_x(x_idx), map_y(rp.cum_profit_eur)));
        }
        if r_line.len() >= 2 {
            painter.add(egui::Shape::line(r_line.clone(), Stroke::new(2.4_f32, real_col)));
        }
        for pos in r_line {
            painter.circle_filled(pos, 3.6, real_col);
        }
    }

    let base_legend = match (show_ev, show_real && !real_pts.is_empty()) {
        (true, true) => "WFO Reale € (verde/rossa) | WFO EV € (azzurro) | Puntate Reali € (arancio) | HWM (oro)",
        (true, false) => "Equity Reale € (verde/rossa) | Atteso EV € (azzurro) | HWM (oro)",
        (false, true) => "WFO Reale € (verde/rossa) | Puntate Reali € (arancio) | HWM (oro)",
        (false, false) => "Equity Reale € (verde/rossa) | HWM (oro)",
    };
    let legend = match segment_badge {
        Some(b) => format!("[{b}] {base_legend}"),
        None => base_legend.to_string(),
    };
    painter.text(Pos2::new(plot.left() + 4.0, rect.top() + 8.0), Align2::LEFT_CENTER, legend, FontId::proportional(11.0), Color32::LIGHT_GRAY);
    painter.text(Pos2::new(plot.left(), rect.bottom() - 8.0), Align2::LEFT_CENTER, &pts.first().unwrap().date, FontId::monospace(10.0), Color32::GRAY);
    painter.text(Pos2::new(plot.right(), rect.bottom() - 8.0), Align2::RIGHT_CENTER, &pts.last().unwrap().date, FontId::monospace(10.0), Color32::GRAY);

    if let Some(pointer) = resp.hover_pos() {
        if plot.contains(pointer) {
            let rel = ((pointer.x - plot.left()) / plot.width().max(1.0)).clamp(0.0, 1.0);
            let idx = ((rel * (pts.len() - 1) as f32).round() as usize).min(pts.len() - 1);
            let p = &pts[idx];
            let px = map_x(idx);
            let py = map_y(p.cum_profit_eur);
            painter.line_segment([Pos2::new(px, plot.top()), Pos2::new(px, plot.bottom())], Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(200, 220, 255, 140)));
            if show_ev {
                let pe = map_y(p.cum_expected_profit_eur);
                painter.circle_filled(Pos2::new(px, pe), 3.5, exp_col);
            }
            painter.circle_filled(Pos2::new(px, py), 4.0, eq_col);
            let tip = if show_ev {
                let delta_cum = p.cum_profit_eur - p.cum_expected_profit_eur;
                format!(
                    "{} (Fold #{})\nCum. Reale: {:+.2} € | Atteso EV: {:+.2} €\nDelta (R-A): {:+.2} €\nGiorno: {:+.2} € | EV: {:+.2} € ({}/{} win)\nDrawdown: -{:.2} €",
                    p.date, p.fold_index + 1, p.cum_profit_eur, p.cum_expected_profit_eur, delta_cum,
                    p.daily_profit_eur, p.daily_expected_profit_eur, p.daily_wins, p.daily_bets, p.drawdown_eur
                )
            } else {
                format!(
                    "{} (Fold #{})\nCum. Reale: {:+.2} €\nGiorno: {:+.2} € ({}/{} win)\nDrawdown: -{:.2} €",
                    p.date, p.fold_index + 1, p.cum_profit_eur,
                    p.daily_profit_eur, p.daily_wins, p.daily_bets, p.drawdown_eur
                )
            };
            egui::show_tooltip_at_pointer(ui.ctx(), ui.layer_id(), egui::Id::new("eq_tip"), |ui| {
                ui.label(RichText::new(tip).monospace().size(11.0));
            });
        }
    }
}

/// Disegna il grafico Underwater del Drawdown in euro per una serie di `EquityPoint`.
fn draw_drawdown_points(ui: &mut egui::Ui, pts: &[EquityPoint], height: f32) {
    let desired = Vec2::new(ui.available_width().max(320.0), height);
    let (rect, _resp) = ui.allocate_exact_size(desired, Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, Color32::from_rgb(13, 17, 23));
    painter.rect_stroke(rect, 4.0, Stroke::new(1.0_f32, Color32::from_rgb(48, 56, 68)), egui::StrokeKind::Inside);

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

/// Disegna l'istogramma dei profitti reali ed EV per ciascun fold WFO (unificato, segmento o ippodromo).
fn draw_fold_pnl_bars(ui: &mut egui::Ui, res: &WfoResult, show_ev: bool, selected_segment: Option<&str>, height: f32) {
    let desired = Vec2::new(ui.available_width().max(320.0), height);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, Color32::from_rgb(13, 17, 23));
    painter.rect_stroke(rect, 4.0, Stroke::new(1.0_f32, Color32::from_rgb(48, 56, 68)), egui::StrokeKind::Inside);

    if res.folds.is_empty() { return; }
    let fold_vals: Vec<(f64, f64, f64, f64)> = res
        .folds
        .iter()
        .map(|f| {
            if let Some(sk) = selected_segment {
                match find_summary_by_key(&f.segment_stats, sk) {
                    Some(s) => (s.profit_eur, s.expected_profit_eur, s.roi_pct, s.expected_roi_pct),
                    None => (0.0, 0.0, 0.0, 0.0),
                }
            } else {
                (f.profit_eur, f.expected_profit_eur, f.roi_pct, f.expected_roi_pct)
            }
        })
        .collect();

    let plot = Rect::from_min_max(Pos2::new(rect.left() + 56.0, rect.top() + 20.0), Pos2::new(rect.right() - 16.0, rect.bottom() - 20.0));
    let max_abs = fold_vals
        .iter()
        .map(|&(prof, ev, _, _)| if show_ev { prof.abs().max(ev.abs()) } else { prof.abs() })
        .fold(0.0_f64, f64::max)
        .max(10.0);
    let y0 = plot.center().y;
    let bar_legend = if show_ev {
        "P&L per Fold: Atteso EV (azzurro) vs Reale (verde/rosso)"
    } else {
        "P&L per Fold: Reale (verde/rosso)"
    };
    painter.text(Pos2::new(plot.left() + 4.0, rect.top() + 9.0), Align2::LEFT_CENTER, bar_legend, FontId::proportional(10.5), Color32::LIGHT_GRAY);
    painter.line_segment([Pos2::new(plot.left(), y0), Pos2::new(plot.right(), y0)], Stroke::new(1.0_f32, Color32::GRAY));

    let slot_w = plot.width() / res.folds.len() as f32;
    for (i, (f, &(prof, ev, _, _))) in res.folds.iter().zip(fold_vals.iter()).enumerate() {
        let cx = plot.left() + (i as f32 + 0.5) * slot_w;
        if show_ev {
            let bar_w = (slot_w * 0.34).max(3.0).min(24.0);
            let gap = 2.0_f32;
            let he = ((ev.abs() / max_abs) as f32) * (plot.height() * 0.48);
            let (etop, ebot, ecol) = if ev >= 0.0 {
                (y0 - he, y0, Color32::from_rgb(80, 190, 255))
            } else {
                (y0, y0 + he, Color32::from_rgb(230, 145, 70))
            };
            painter.rect_filled(Rect::from_min_max(Pos2::new(cx - bar_w - gap * 0.5, etop), Pos2::new(cx - gap * 0.5, ebot)), 2.0, ecol);

            let hr = ((prof.abs() / max_abs) as f32) * (plot.height() * 0.48);
            let (rtop, rbot, rcol) = if prof >= 0.0 {
                (y0 - hr, y0, Color32::from_rgb(66, 214, 130))
            } else {
                (y0, y0 + hr, Color32::from_rgb(245, 98, 98))
            };
            painter.rect_filled(Rect::from_min_max(Pos2::new(cx + gap * 0.5, rtop), Pos2::new(cx + bar_w + gap * 0.5, rbot)), 2.0, rcol);
        } else {
            let bar_w = (slot_w * 0.58).max(4.0).min(42.0);
            let hr = ((prof.abs() / max_abs) as f32) * (plot.height() * 0.48);
            let (rtop, rbot, rcol) = if prof >= 0.0 {
                (y0 - hr, y0, Color32::from_rgb(66, 214, 130))
            } else {
                (y0, y0 + hr, Color32::from_rgb(245, 98, 98))
            };
            painter.rect_filled(Rect::from_min_max(Pos2::new(cx - bar_w * 0.5, rtop), Pos2::new(cx + bar_w * 0.5, rbot)), 2.0, rcol);
        }

        painter.text(Pos2::new(cx, rect.bottom() - 9.0), Align2::CENTER_CENTER, format!("F{}", f.fold_index + 1), FontId::monospace(9.5), if f.is_today_window { Color32::GOLD } else { Color32::GRAY });
    }

    if let Some(pointer) = resp.hover_pos() {
        if plot.contains(pointer) {
            let idx = (((pointer.x - plot.left()) / slot_w).floor() as usize).min(res.folds.len() - 1);
            let f = &res.folds[idx];
            let (prof, ev, roi, ev_roi) = fold_vals[idx];
            let tip = if show_ev {
                format!(
                    "Fold #{} ({} / {})\nAtteso EV: {:+.2} € ({:+.1}%)\nReale: {:+.2} € ({:+.1}%)\nDelta (R-A): {:+.2} €",
                    f.fold_index + 1, f.test_start, f.test_end, ev, ev_roi, prof, roi, prof - ev
                )
            } else {
                format!("Fold #{} ({} / {})\nReale: {:+.2} € ({:+.1}%)", f.fold_index + 1, f.test_start, f.test_end, prof, roi)
            };
            egui::show_tooltip_at_pointer(ui.ctx(), ui.layer_id(), egui::Id::new("fold_tip"), |ui| {
                ui.label(RichText::new(tip).monospace().size(11.0));
            });
        }
    }
}

/// Disegna il grafico compatto dell'equity curve OOS di un singolo batch filtrato (Unificato, Paese/Disc o Ippodromo).
pub fn draw_batch_equity_chart(
    ui: &mut egui::Ui,
    bets: &[&WfoFoldBetDetail],
    fold_index: usize,
    shape_score: f64,
    title_suffix: &str,
    show_ev: bool,
) {
    let desired = Vec2::new(ui.available_width().max(260.0).min(820.0), 128.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, Color32::from_rgb(13, 17, 23));
    painter.rect_stroke(rect, 4.0, Stroke::new(1.0_f32, Color32::from_rgb(48, 56, 68)), egui::StrokeKind::Inside);

    if bets.is_empty() {
        painter.text(rect.center(), Align2::CENTER_CENTER, "Nessuna puntata nel batch per questo filtro", FontId::proportional(11.5), Color32::GRAY);
        return;
    }

    let m = bets.len();
    let mut cum_real = Vec::with_capacity(m + 1);
    let mut cum_ev = Vec::with_capacity(m + 1);
    cum_real.push(0.0_f64);
    cum_ev.push(0.0_f64);
    let (mut cr, mut ce) = (0.0_f64, 0.0_f64);
    let (mut y_min, mut y_max) = (0.0_f64, 0.0_f64);
    for b in bets {
        cr += b.profit_eur;
        ce += b.expected_profit_eur;
        cum_real.push(cr);
        cum_ev.push(ce);
        y_min = y_min.min(cr);
        y_max = y_max.max(cr);
        if show_ev {
            y_min = y_min.min(ce);
            y_max = y_max.max(ce);
        }
    }
    if (y_max - y_min).abs() < 1e-6 { y_max += 10.0; y_min -= 10.0; }
    let margin = (y_max - y_min) * 0.12;
    y_min -= margin;
    y_max += margin;

    let plot = Rect::from_min_max(Pos2::new(rect.left() + 50.0, rect.top() + 20.0), Pos2::new(rect.right() - 12.0, rect.bottom() - 14.0));
    let map_x = |i: usize| plot.left() + (i as f32 / m as f32) * plot.width();
    let map_y = |v: f64| plot.bottom() - (((v - y_min) / (y_max - y_min)) as f32) * plot.height();

    for step in 0..=2 {
        let val = y_min + (step as f64 / 2.0) * (y_max - y_min);
        let y = map_y(val);
        painter.line_segment([Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)], Stroke::new(0.5_f32, Color32::from_rgb(35, 42, 52)));
        painter.text(Pos2::new(plot.left() - 5.0, y), Align2::RIGHT_CENTER, format!("{val:+.0}€"), FontId::monospace(9.5), Color32::GRAY);
    }
    let y0 = map_y(0.0);
    painter.line_segment([Pos2::new(plot.left(), y0), Pos2::new(plot.right(), y0)], Stroke::new(0.9_f32, Color32::from_rgb(120, 130, 145)));
    painter.line_segment(
        [Pos2::new(map_x(0), map_y(0.0)), Pos2::new(map_x(m), map_y(cr))],
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(245, 200, 80, 110)),
    );

    if show_ev {
        let ev_line: Vec<Pos2> = cum_ev.iter().enumerate().map(|(i, &v)| Pos2::new(map_x(i), map_y(v))).collect();
        painter.add(egui::Shape::line(ev_line, Stroke::new(1.5_f32, Color32::from_rgb(80, 190, 255))));
    }
    let eq_col = if cr >= 0.0 { Color32::from_rgb(66, 214, 130) } else { Color32::from_rgb(245, 98, 98) };
    let eq_line: Vec<Pos2> = cum_real.iter().enumerate().map(|(i, &v)| Pos2::new(map_x(i), map_y(v))).collect();
    painter.add(egui::Shape::line(eq_line.clone(), Stroke::new(2.0_f32, eq_col)));
    if m <= 40 {
        for p in eq_line.iter().skip(1) {
            painter.circle_filled(*p, 2.5, eq_col);
        }
    }

    let shape_col = if shape_score >= 0.50 {
        Color32::LIGHT_GREEN
    } else if shape_score >= 0.0 {
        Color32::GOLD
    } else {
        Color32::from_rgb(245, 115, 115)
    };
    let header = if show_ev {
        format!("Equity Batch #{} {title_suffix} ({m} bet) — Reale {:+.2} € | EV {:+.2} €", fold_index + 1, cr, ce)
    } else {
        format!("Equity Batch #{} {title_suffix} ({m} bet) — Reale {:+.2} €", fold_index + 1, cr)
    };
    painter.text(Pos2::new(plot.left() + 4.0, rect.top() + 9.0), Align2::LEFT_CENTER, header, FontId::proportional(10.0), Color32::LIGHT_GRAY);
    painter.text(Pos2::new(plot.right() - 4.0, rect.top() + 9.0), Align2::RIGHT_CENTER, format!("R²: {:+.2}", shape_score), FontId::monospace(10.0), shape_col);

    if let Some(pointer) = resp.hover_pos() {
        if plot.contains(pointer) {
            let rel = ((pointer.x - plot.left()) / plot.width().max(1.0)).clamp(0.0, 1.0);
            let idx = ((rel * m as f32).round() as usize).clamp(1, m);
            let b = bets[idx - 1];
            let px = map_x(idx);
            painter.line_segment([Pos2::new(px, plot.top()), Pos2::new(px, plot.bottom())], Stroke::new(0.8_f32, Color32::from_rgba_unmultiplied(200, 220, 255, 130)));
            painter.circle_filled(Pos2::new(px, map_y(cum_real[idx])), 3.8, eq_col);
            let out_s = if b.won { "WIN 1°" } else { "LOSS" };
            let tip = format!(
                "Bet #{idx}/{m} — {} {} C{}\n{} @ {:.2} ({out_s} {:+.2} €) [{}]\nCum. Reale: {:+.2} € | Cum. EV: {:+.2} €",
                b.race_date, b.track_name, b.race_number, b.horse_name, b.odds, b.profit_eur, b.model_used, cum_real[idx], cum_ev[idx]
            );
            egui::show_tooltip_at_pointer(ui.ctx(), ui.layer_id(), egui::Id::new(("batch_eq_tip", fold_index)), |ui| {
                ui.label(RichText::new(tip).monospace().size(10.5));
            });
        }
    }
}
