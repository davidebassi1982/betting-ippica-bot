//! Scheda `Corse & Pronostici`: visualizza corse presenti e future evidenziando le puntate consigliate dal modello.

use eframe::egui::{self, Color32, RichText};
use egui_extras::{Column, TableBuilder};
use ippica_contracts::{Discipline, ModelParams, RacePrediction, ScopeKind};

/// Formatta la data ISO `YYYY-MM-DD` in forma compatta `DD/MM` per l'elenco corse.
fn short_date(iso: &str) -> String {
    let parts: Vec<&str> = iso.split('-').collect();
    if parts.len() == 3 {
        format!("{}/{}", parts[2], parts[1])
    } else {
        iso.to_string()
    }
}

/// Disegna la scheda principale delle corse presenti/future con evidenziazione delle puntate del modello.
#[allow(clippy::too_many_arguments)]
pub fn render_races_tab(
    ui: &mut egui::Ui,
    races: &[&RacePrediction],
    active_params: &ModelParams,
    scope: &mut ScopeKind,
    discipline: &mut Option<Discipline>,
    search: &mut String,
    only_recommended: &mut bool,
    show_selected_date_all: &mut bool,
    selected_race_id: &mut Option<i64>,
    selected_date: &str,
) -> Option<(String, String)> {
    let rec_counts: Vec<usize> = races
        .iter()
        .map(|r| r.predictions.iter().filter(|p| active_params.is_recommended_bet(p)).count())
        .collect();
    let total_rec_horses: usize = rec_counts.iter().sum();
    let total_rec_races: usize = rec_counts.iter().filter(|&&c| c > 0).count();

    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(show_selected_date_all, false, "Presenti & Future");
        ui.selectable_value(show_selected_date_all, true, format!("Tutte ({selected_date})"));
        ui.separator();
        ui.selectable_value(scope, ScopeKind::All, "Tutte");
        ui.selectable_value(scope, ScopeKind::Italia, "[ITA]");
        ui.selectable_value(scope, ScopeKind::Estero, "[EST]");
        ui.separator();
        ui.selectable_value(discipline, None, "Tutte disc.");
        ui.selectable_value(discipline, Some(Discipline::Trotto), "Trotto");
        ui.selectable_value(discipline, Some(Discipline::Galoppo), "Galoppo");
        ui.separator();
        ui.checkbox(only_recommended, "Solo corse con puntate modello");
        ui.add(egui::TextEdit::singleline(search).hint_text("Cerca ippodromo/cavallo...").desired_width(180.0));
    });

    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            let banner_col = if total_rec_horses > 0 { Color32::LIGHT_GREEN } else { Color32::LIGHT_GRAY };
            ui.label(
                RichText::new(format!(
                    "★ Puntate consigliate dal modello: {} cavalli in {} corse (su {} visualizzate)",
                    total_rec_horses, total_rec_races, races.len()
                ))
                .strong()
                .color(banner_col),
            );
            ui.separator();
            ui.label(
                RichText::new(format!(
                    "Criteri attivi: P.stat ≥ {:.0}% | Edge ≥ {:+.1}% | Quota ≤ {:.1}",
                    active_params.min_prob * 100.0, active_params.min_edge_pct, active_params.max_odds
                ))
                .size(11.5)
                .color(Color32::GRAY),
            );
        });
    });
    ui.separator();

    let visible: Vec<&RacePrediction> = races
        .iter()
        .zip(rec_counts.iter())
        .filter(|(_, &cnt)| !*only_recommended || cnt > 0)
        .map(|(&r, _)| r)
        .collect();

    if visible.is_empty() {
        ui.add_space(10.0);
        if races.is_empty() {
            ui.label(
                RichText::new("Nessuna corsa presente o futura trovata nel database per i filtri attuali.")
                    .color(Color32::GOLD)
                    .strong(),
            );
            ui.label("Premi \"Aggiorna Live\" nella barra in alto per scaricare le corse di oggi, domani e dichiarati con le quote.");
        } else {
            ui.label("Nessuna corsa soddisfa i criteri di puntata del modello. Disattiva \"Solo corse con puntate modello\" per vederle tutte.");
        }
        return None;
    }

    if !visible.iter().any(|r| Some(r.race_db_id) == *selected_race_id) {
        *selected_race_id = Some(visible[0].race_db_id);
    }

    let mut clicked_horse = None;
    let max_h = ui.available_height().max(260.0);
    ui.horizontal_top(|ui| {
        egui::ScrollArea::vertical()
            .id_salt("race_list_scroll")
            .max_width(355.0)
            .max_height(max_h)
            .show(ui, |ui| {
                ui.set_min_width(340.0);
                for r in &visible {
                    let is_sel = Some(r.race_db_id) == *selected_race_id;
                    let rec_n = r.predictions.iter().filter(|p| active_params.is_recommended_bet(p)).count();
                    let scope_tag = if r.is_foreign { "EST" } else { "ITA" };
                    let time_txt = if r.scheduled_time.is_empty() { "--:--" } else { &r.scheduled_time };
                    let base = format!(
                        "{} {} [{}|{}] {} C{} ({})",
                        short_date(&r.meeting_date), time_txt, scope_tag,
                        r.discipline.short_label(), r.track_name, r.race_number, r.active_runners
                    );
                    let rt = if rec_n > 0 {
                        RichText::new(format!("★ PUNTA ({rec_n}) {base}")).color(Color32::LIGHT_GREEN).strong()
                    } else if r.has_result {
                        RichText::new(format!("[OK] {base}")).color(Color32::GRAY)
                    } else {
                        RichText::new(base).color(Color32::WHITE)
                    };
                    if ui.selectable_label(is_sel, rt).clicked() {
                        *selected_race_id = Some(r.race_db_id);
                    }
                }
            });

        ui.separator();

        if let Some(race) = visible.iter().copied().find(|r| Some(r.race_db_id) == *selected_race_id) {
            ui.vertical(|ui| {
                let tag = if race.is_foreign { "[EST]" } else { "[ITA]" };
                ui.heading(format!(
                    "{tag} {} {} - {} C{} ({})",
                    short_date(&race.meeting_date), race.scheduled_time, race.track_name, race.race_number,
                    if race.has_result { "CONCLUSA" } else { "DA DISPUTARE" }
                ));
                ui.label(format!(
                    "{} | Dist: {}m | Terreno: {} | Partenti: {} | Peso mkt: {:.0}%",
                    race.race_name,
                    race.distance_m.map(|d| d.to_string()).unwrap_or_else(|| "-".into()),
                    race.going.as_deref().unwrap_or("-"),
                    race.active_runners,
                    race.market_weight_used * 100.0,
                ));
                ui.separator();

                let table_h = (ui.available_height() - 8.0).max(180.0);
                TableBuilder::new(ui)
                    .striped(true)
                    .max_scroll_height(table_h)
                    .column(Column::exact(36.0))
                    .column(Column::exact(36.0))
                    .column(Column::exact(74.0))
                    .column(Column::remainder().at_least(150.0))
                    .column(Column::exact(62.0))
                    .column(Column::exact(62.0))
                    .column(Column::exact(58.0))
                    .column(Column::exact(58.0))
                    .column(Column::exact(58.0))
                    .column(Column::exact(54.0))
                    .header(22.0, |mut h| {
                        for title in ["Rk", "N°", "Modello", "Cavallo", "P.Win", "P.Stat", "Quota", "Fair", "Edge", "Arr."] {
                            h.col(|ui| { ui.strong(title); });
                        }
                    })
                    .body(|mut body| {
                        for p in &race.predictions {
                            let is_bet = active_params.is_recommended_bet(p);
                            body.row(22.0, |mut row| {
                                row.col(|ui| { ui.label(p.rank_in_race.map(|v| format!("#{v}")).unwrap_or_else(|| "RT".into())); });
                                row.col(|ui| { ui.label(p.saddle_number.map(|v| v.to_string()).unwrap_or_else(|| "-".into())); });
                                row.col(|ui| {
                                    if is_bet {
                                        ui.label(RichText::new("★ [PUNTA]").color(Color32::LIGHT_GREEN).strong());
                                    } else {
                                        ui.label(RichText::new("-").color(Color32::DARK_GRAY));
                                    }
                                });
                                row.col(|ui| {
                                    let name_rt = if is_bet {
                                        RichText::new(&p.horse_name).color(Color32::LIGHT_GREEN).strong()
                                    } else {
                                        RichText::new(&p.horse_name)
                                    };
                                    if ui.link(name_rt).clicked() {
                                        clicked_horse = Some((p.horse_id.clone(), p.horse_name.clone()));
                                    }
                                });
                                row.col(|ui| { ui.label(format!("{:.1}%", p.prob_win_final * 100.0)); });
                                row.col(|ui| { ui.label(format!("{:.1}%", p.prob_win_stat * 100.0)); });
                                row.col(|ui| {
                                    let q = p.odds_current.or(p.actual_tote_odds).map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into());
                                    ui.label(q);
                                });
                                row.col(|ui| { ui.label(p.fair_odds_stat.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into())); });
                                row.col(|ui| {
                                    let (txt, col) = match p.value_edge_pct {
                                        Some(e) if is_bet => (format!("{e:+.0}%"), Color32::LIGHT_GREEN),
                                        Some(e) if e >= 10.0 => (format!("{e:+.0}%"), Color32::GOLD),
                                        Some(e) if e < 0.0 => (format!("{e:+.0}%"), Color32::from_rgb(240, 120, 120)),
                                        Some(e) => (format!("{e:+.0}%"), Color32::LIGHT_GRAY),
                                        None => ("-".into(), Color32::GRAY),
                                    };
                                    ui.label(RichText::new(txt).color(col).strong());
                                });
                                row.col(|ui| {
                                    let arr = p.actual_finish.as_deref().unwrap_or("-");
                                    let col = if p.actual_finish_pos == Some(1) { Color32::GOLD } else { Color32::WHITE };
                                    ui.label(RichText::new(arr).color(col));
                                });
                            });
                        }
                    });
            });
        }
    });
    clicked_horse
}
