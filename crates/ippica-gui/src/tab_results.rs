//! Scheda `Risultati vs Pronostici` con riepilogo KPI giornalieri, confronti e Value Picks.

use eframe::egui::{self, Color32, RichText};
use egui_extras::{Column, TableBuilder};
use ippica_contracts::{EvaluationSummary, GroupMetrics, PredictionOutcome, RacePrediction};

/// Disegna la scheda comparativa tra esiti reali della giornata e pronostici del modello.
pub fn render_results_tab(
    ui: &mut egui::Ui,
    races: &[&RacePrediction],
    evaluation: Option<&EvaluationSummary>,
) {
    if let Some(ev) = evaluation {
        ui.horizontal_wrapped(|ui| {
            for g in [&ev.total, &ev.italia, &ev.estero, &ev.trotto, &ev.galoppo] {
                render_group_card(ui, g);
            }
        });
        ui.separator();
        ui.strong(format!("Confronti Corse Concluse ({})", ev.comparisons.len()));
        let h = (ui.available_height() * 0.55).max(160.0);
        TableBuilder::new(ui)
            .striped(true)
            .max_scroll_height(h)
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
        ui.label("Nessuna valutazione disponibile.");
    }

    ui.separator();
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
    egui::ScrollArea::vertical().id_salt("value_picks_scroll").max_height(180.0).show(ui, |ui| {
        if values.is_empty() {
            ui.label("Nessun cavallo value individuato con i filtri attuali.");
        } else {
            for (r, p) in values.iter().take(25) {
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
