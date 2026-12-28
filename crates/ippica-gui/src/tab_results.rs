//! Scheda `Risultati vs Pronostici` in 3 sezioni verticali ridimensionabili.

use eframe::egui::{self, Color32, RichText};
use egui_extras::{Column, TableBuilder};
use ippica_contracts::{EvaluationSummary, GroupMetrics, PredictionOutcome, RacePrediction};

/// Legge da memoria egui l'altezza persistente di una sezione ridimensionabile.
fn load_panel_h(ctx: &egui::Context, id: &str, default_h: f32) -> f32 {
    ctx.data_mut(|d| *d.get_temp_mut_or(egui::Id::new(id), default_h))
}

/// Disegna un divisore orizzontale trascinabile per ridimensionare l'altezza della sezione superiore.
fn v_splitter(ui: &mut egui::Ui, id: &str, height: &mut f32, min_h: f32, max_h: f32) {
    let w = ui.available_width().max(120.0);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, 8.0), egui::Sense::click_and_drag());
    if resp.hovered() || resp.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
    }
    if resp.dragged() {
        *height = (*height + resp.drag_delta().y).clamp(min_h, max_h);
    }
    ui.ctx().data_mut(|d| d.insert_temp(egui::Id::new(id), *height));
    let col = if resp.dragged() || resp.hovered() {
        Color32::from_rgb(96, 178, 255)
    } else {
        Color32::from_rgb(62, 72, 88)
    };
    let y = rect.center().y;
    let p = ui.painter();
    p.line_segment([egui::pos2(rect.left(), y), egui::pos2(rect.right(), y)], egui::Stroke::new(1.5_f32, col));
    p.line_segment([egui::pos2(rect.center().x - 24.0, y), egui::pos2(rect.center().x + 24.0, y)], egui::Stroke::new(3.0_f32, col));
}

/// Disegna la scheda comparativa tra esiti reali e pronostici in 3 sezioni ridimensionabili.
pub fn render_results_tab(
    ui: &mut egui::Ui,
    races: &[&RacePrediction],
    evaluation: Option<&EvaluationSummary>,
) {
    let avail_h = ui.available_height().max(320.0);
    let mut sec1_h = load_panel_h(ui.ctx(), "results_sec1_h", 112.0).clamp(64.0, 260.0);
    let mut sec2_h = load_panel_h(ui.ctx(), "results_sec2_h", (avail_h * 0.45).clamp(160.0, 340.0))
        .clamp(90.0, (avail_h - sec1_h - 100.0).max(120.0));

    // Sezione 1: Card KPI dei 5 gruppi
    ui.allocate_ui(egui::vec2(ui.available_width(), sec1_h), |ui| {
        ui.set_min_height(sec1_h);
        ui.set_max_height(sec1_h);
        egui::ScrollArea::vertical().id_salt("results_sec1_scroll").auto_shrink([false, false]).show(ui, |ui| {
            if let Some(ev) = evaluation {
                ui.horizontal_wrapped(|ui| {
                    for g in [&ev.total, &ev.italia, &ev.estero, &ev.trotto, &ev.galoppo] {
                        render_group_card(ui, g);
                    }
                });
            } else {
                ui.label("Nessuna valutazione disponibile.");
            }
        });
    });

    v_splitter(ui, "results_sec1_h", &mut sec1_h, 64.0, 260.0);

    // Sezione 2: Tabella confronti corse concluse
    ui.allocate_ui(egui::vec2(ui.available_width(), sec2_h), |ui| {
        ui.set_min_height(sec2_h);
        ui.set_max_height(sec2_h);
        if let Some(ev) = evaluation {
            ui.strong(format!("Confronti Corse Concluse ({})", ev.comparisons.len()));
            let th = (sec2_h - 24.0).max(60.0);
            TableBuilder::new(ui)
                .id_salt("results_comparisons_table")
                .striped(true)
                .max_scroll_height(th)
                .column(Column::exact(52.0))
                .column(Column::exact(46.0))
                .column(Column::remainder().at_least(120.0))
                .column(Column::remainder().at_least(120.0))
                .column(Column::exact(68.0))
                .column(Column::remainder().at_least(120.0))
                .column(Column::exact(64.0))
                .column(Column::exact(76.0))
                .header(22.0, |mut h| {
                    for t in ["Ora", "Amb", "Ippodromo", "Favorito #1", "Arr.Fav", "Vincitore", "Quota", "Esito"] {
                        h.col(|ui| { ui.strong(t); });
                    }
                })
                .body(|mut body| {
                    for c in &ev.comparisons {
                        body.row(20.0, |mut row| {
                            row.col(|ui| { ui.label(&c.scheduled_time); });
                            row.col(|ui| { ui.label(if c.is_foreign { "EST" } else { "ITA" }); });
                            row.col(|ui| { ui.label(format!("{} C{}", c.track_name, c.race_number)); });
                            row.col(|ui| { ui.label(format!("{} ({:.0}%)", c.fav_horse_name, c.fav_prob_pct)); });
                            row.col(|ui| { ui.label(&c.fav_actual_finish); });
                            row.col(|ui| { ui.label(format!("{} (#{})", c.winner_horse_name, c.winner_pred_rank.unwrap_or(0))); });
                            row.col(|ui| { ui.label(c.winner_payout.map(|q| format!("{q:.2}")).unwrap_or_else(|| "-".into())); });
                            row.col(|ui| {
                                let (txt, col) = match c.outcome {
                                    PredictionOutcome::HitTop1 => ("[1° OK]", Color32::LIGHT_GREEN),
                                    PredictionOutcome::HitTop3 => ("[TOP3]", Color32::GOLD),
                                    PredictionOutcome::Miss => ("[MISS]", Color32::from_rgb(240, 120, 120)),
                                };
                                ui.label(RichText::new(txt).color(col).strong());
                            });
                        });
                    }
                });
        } else {
            ui.label("Nessun confronto disponibile.");
        }
    });

    v_splitter(ui, "results_sec2_h", &mut sec2_h, 90.0, (avail_h - sec1_h - 80.0).max(120.0));

    // Sezione 3: Selezioni Value Picks (altezza rimanente)
    ui.strong("Selezioni Value Picks (edge >= +10% e probabilità calibrata >= 12%)");
    let mut values = Vec::new();
    for r in races {
        for p in &r.predictions {
            if !p.is_scratched && p.prob_win_final >= 0.12 && p.value_edge_pct.unwrap_or(-999.0) >= 10.0 {
                values.push((r, p));
            }
        }
    }
    values.sort_by(|a, b| b.1.value_edge_pct.unwrap_or(0.0).partial_cmp(&a.1.value_edge_pct.unwrap_or(0.0)).unwrap_or(std::cmp::Ordering::Equal));
    let rem_h = (ui.available_height() - 6.0).max(70.0);
    egui::ScrollArea::vertical().id_salt("value_picks_scroll").max_height(rem_h).auto_shrink([false, false]).show(ui, |ui| {
        if values.is_empty() {
            ui.label("Nessun cavallo value individuato con i filtri attuali.");
        } else {
            for (r, p) in values.iter().take(40) {
                ui.label(format!(
                    "{} {} C{} | {} | P.cal {:.1}% | Quota {} | Edge {:+.1}% | Arr: {}",
                    r.scheduled_time, r.track_name, r.race_number, p.horse_name,
                    p.prob_win_final * 100.0,
                    p.odds_current.map(|q| format!("{q:.2}")).unwrap_or_else(|| "-".into()),
                    p.value_edge_pct.unwrap_or(0.0),
                    p.actual_finish.as_deref().unwrap_or("-")
                ));
            }
        }
    });
}

/// Disegna una card compatta con le metriche accuratezza e ROI di un gruppo.
fn render_group_card(ui: &mut egui::Ui, g: &GroupMetrics) {
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.set_min_width(185.0);
        ui.label(RichText::new(&g.label).strong().color(Color32::from_rgb(130, 195, 255)));
        ui.label(format!("Concluse: {}/{}", g.completed_races, g.total_races));
        ui.label(format!("Fav #1 Win: {:.1}% | Top3: {:.1}%", g.top1_win_pct(), g.top3_win_pct()));
        let brier = g.mean_brier_score().map(|v| format!("{v:.3}")).unwrap_or_else(|| "-".into());
        let roi = g.top1_roi_pct().map(|v| format!("{v:+.1}%")).unwrap_or_else(|| "-".into());
        ui.label(format!("Brier: {brier} | ROI Fav: {roi}"));
    });
}
