//! Scheda `Corse & Pronostici`: layout verticale con filtro Paese stile `snai.it`, corse e partenti a tutta larghezza.

use eframe::egui::{self, Color32, RichText};
use egui_extras::{Column, TableBuilder};
use ippica_contracts::{
    country_from_track_code, AutobetRequest, AutobetSelection, Discipline, ModelParams,
    RacePrediction,
};

/// Formatta la data ISO `YYYY-MM-DD` in forma compatta `DD/MM` per l'elenco corse.
fn short_date(iso: &str) -> String {
    let parts: Vec<&str> = iso.split('-').collect();
    if parts.len() == 3 {
        format!("{}/{}", parts[2], parts[1])
    } else {
        iso.to_string()
    }
}

/// Disegna la scheda principale delle corse in verticale (elenco sopra, partenti sotto a tutta larghezza).
#[allow(clippy::too_many_arguments)]
pub fn render_races_tab(
    ui: &mut egui::Ui,
    races: &[&RacePrediction],
    available_countries: &[String],
    active_params: &ModelParams,
    stake_eur: &mut f64,
    busy: bool,
    selected_country: &mut Option<String>,
    discipline: &mut Option<Discipline>,
    search: &mut String,
    only_recommended: &mut bool,
    show_selected_date_all: &mut bool,
    selected_race_id: &mut Option<i64>,
    selected_date: &str,
) -> (Option<(String, String)>, Option<AutobetRequest>) {
    let rec_counts: Vec<usize> = races
        .iter()
        .map(|r| r.predictions.iter().filter(|p| active_params.is_recommended_bet(p)).count())
        .collect();
    let total_rec_horses: usize = rec_counts.iter().sum();
    let total_rec_races: usize = rec_counts.iter().filter(|&&c| c > 0).count();
    let mut autobet_req: Option<AutobetRequest> = None;

    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(show_selected_date_all, false, "Presenti & Future");
        ui.selectable_value(show_selected_date_all, true, format!("Tutte ({selected_date})"));
        ui.separator();
        ui.label("Paese:");
        let cur_label = selected_country.as_deref().unwrap_or("Tutti i paesi");
        egui::ComboBox::from_id_salt("races_country_cb")
            .selected_text(cur_label)
            .width(145.0)
            .show_ui(ui, |ui| {
                ui.selectable_value(selected_country, None, "Tutti i paesi");
                for c in available_countries {
                    ui.selectable_value(selected_country, Some(c.clone()), c.as_str());
                }
            });
        ui.separator();
        ui.selectable_value(discipline, None, "Tutte disc.");
        ui.selectable_value(discipline, Some(Discipline::Trotto), "Trotto");
        ui.selectable_value(discipline, Some(Discipline::Galoppo), "Galoppo");
        ui.separator();
        ui.checkbox(only_recommended, "Solo corse con puntate modello");
        ui.add(egui::TextEdit::singleline(search).hint_text("Cerca ippodromo/cavallo...").desired_width(180.0));
    });

    let open_rec_selections: Vec<AutobetSelection> = races
        .iter()
        .filter(|r| !r.has_result)
        .flat_map(|r| {
            r.predictions
                .iter()
                .filter(|p| active_params.is_recommended_bet(p))
                .map(move |p| AutobetSelection {
                    track_name: r.track_name.clone(),
                    discipline: r.discipline,
                    race_number: r.race_number,
                    saddle_number: p.saddle_number,
                    horse_name: p.horse_name.clone(),
                    expected_odds: p.odds_current.or(p.actual_tote_odds),
                })
        })
        .collect();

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
                    "Criteri: P.cal ≥ {:.0}% | Edge ≥ {:+.1}% | Quota ≤ {:.1}",
                    active_params.min_prob * 100.0, active_params.min_edge_pct, active_params.max_odds
                ))
                .size(11.5)
                .color(Color32::GRAY),
            );
            ui.separator();
            ui.label("Stake €:");
            ui.add(egui::DragValue::new(stake_eur).range(1.0..=1000.0).speed(1.0));
            let btn_txt = format!("▶ Apri SNAI & Inserisci Puntate ({})", open_rec_selections.len());
            if ui
                .add_enabled(
                    !busy && !open_rec_selections.is_empty(),
                    egui::Button::new(RichText::new(btn_txt).color(Color32::LIGHT_GREEN).strong()),
                )
                .clicked()
            {
                autobet_req = Some(AutobetRequest {
                    selections: open_rec_selections,
                    stake_eur: stake_eur.max(1.0),
                });
            }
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
        return (None, autobet_req);
    }

    if !visible.iter().any(|r| Some(r.race_db_id) == *selected_race_id) {
        *selected_race_id = visible
            .iter()
            .find(|r| r.predictions.iter().any(|p| active_params.is_recommended_bet(p)))
            .or_else(|| visible.first())
            .map(|r| r.race_db_id);
    }

    let mut clicked_horse = None;
    let total_h = ui.available_height().max(360.0);
    let list_h = (total_h * 0.34).clamp(170.0, 240.0);

    // 1) Sezione superiore: elenco verticale compatto di tutte le corse filtrate
    ui.strong(format!("Corse disponibili ({}) — seleziona una corsa per aprire i partenti", visible.len()));
    egui::Frame::group(ui.style()).show(ui, |ui| {
        TableBuilder::new(ui)
            .id_salt("races_vertical_list")
            .striped(true)
            .max_scroll_height(list_h)
            .column(Column::exact(52.0))
            .column(Column::exact(48.0))
            .column(Column::exact(115.0))
            .column(Column::exact(42.0))
            .column(Column::remainder().at_least(180.0))
            .column(Column::exact(54.0))
            .column(Column::exact(62.0))
            .column(Column::exact(115.0))
            .header(20.0, |mut h| {
                for title in ["Data", "Ora", "Paese", "Disc", "Ippodromo", "Corsa", "Part.", "Modello"] {
                    h.col(|ui| { ui.strong(title); });
                }
            })
            .body(|mut body| {
                for r in &visible {
                    let is_sel = Some(r.race_db_id) == *selected_race_id;
                    let rec_n = r.predictions.iter().filter(|p| active_params.is_recommended_bet(p)).count();
                    let country = country_from_track_code(&r.track_code, r.is_foreign);
                    let time_txt = if r.scheduled_time.is_empty() { "--:--" } else { &r.scheduled_time };
                    body.row(22.0, |mut row| {
                        row.set_selected(is_sel);
                        row.col(|ui| {
                            if ui.selectable_label(is_sel, short_date(&r.meeting_date)).clicked() {
                                *selected_race_id = Some(r.race_db_id);
                            }
                        });
                        row.col(|ui| {
                            if ui.selectable_label(is_sel, time_txt).clicked() {
                                *selected_race_id = Some(r.race_db_id);
                            }
                        });
                        row.col(|ui| {
                            if ui.selectable_label(is_sel, country).clicked() {
                                *selected_race_id = Some(r.race_db_id);
                            }
                        });
                        row.col(|ui| {
                            if ui.selectable_label(is_sel, r.discipline.short_label()).clicked() {
                                *selected_race_id = Some(r.race_db_id);
                            }
                        });
                        row.col(|ui| {
                            let rt = if rec_n > 0 {
                                RichText::new(&r.track_name).color(Color32::LIGHT_GREEN).strong()
                            } else {
                                RichText::new(&r.track_name)
                            };
                            if ui.selectable_label(is_sel, rt).clicked() {
                                *selected_race_id = Some(r.race_db_id);
                            }
                        });
                        row.col(|ui| {
                            if ui.selectable_label(is_sel, format!("C{}", r.race_number)).clicked() {
                                *selected_race_id = Some(r.race_db_id);
                            }
                        });
                        row.col(|ui| { ui.label(format!("{}", r.active_runners)); });
                        row.col(|ui| {
                            let (txt, col) = if rec_n > 0 {
                                (format!("★ PUNTA ({rec_n})"), Color32::LIGHT_GREEN)
                            } else if r.has_result {
                                ("[OK] Conclusa".into(), Color32::GRAY)
                            } else {
                                ("-".into(), Color32::DARK_GRAY)
                            };
                            ui.label(RichText::new(txt).color(col).strong());
                        });
                    });
                }
            });
    });

    ui.add_space(4.0);
    ui.separator();

    // 2) Sezione inferiore: dettaglio e tabella partenti a tutta larghezza
    if let Some(race) = visible.iter().copied().find(|r| Some(r.race_db_id) == *selected_race_id) {
        let country = country_from_track_code(&race.track_code, race.is_foreign);
        ui.heading(format!(
            "[{country}] {} {} - {} ({}) C{} ({})",
            short_date(&race.meeting_date),
            if race.scheduled_time.is_empty() { "--:--" } else { &race.scheduled_time },
            race.track_name,
            race.discipline.label(),
            race.race_number,
            if race.has_result { "CONCLUSA" } else { "DA DISPUTARE" }
        ));
        ui.horizontal_wrapped(|ui| {
            ui.label(format!(
                "{} | Dist: {}m | Terreno: {} | Partenti: {} | Peso mkt: {:.0}%",
                race.race_name,
                race.distance_m.map(|d| d.to_string()).unwrap_or_else(|| "-".into()),
                race.going.as_deref().unwrap_or("-"),
                race.active_runners,
                race.market_weight_used * 100.0,
            ));
            if !race.has_result {
                let race_sels: Vec<AutobetSelection> = {
                    let recs: Vec<AutobetSelection> = race
                        .predictions
                        .iter()
                        .filter(|p| active_params.is_recommended_bet(p))
                        .map(|p| AutobetSelection {
                            track_name: race.track_name.clone(),
                            discipline: race.discipline,
                            race_number: race.race_number,
                            saddle_number: p.saddle_number,
                            horse_name: p.horse_name.clone(),
                            expected_odds: p.odds_current.or(p.actual_tote_odds),
                        })
                        .collect();
                    if !recs.is_empty() {
                        recs
                    } else {
                        race.predictions
                            .iter()
                            .find(|p| !p.is_scratched && p.rank_in_race == Some(1))
                            .map(|p| vec![AutobetSelection {
                                track_name: race.track_name.clone(),
                                discipline: race.discipline,
                                race_number: race.race_number,
                                saddle_number: p.saddle_number,
                                horse_name: p.horse_name.clone(),
                                expected_odds: p.odds_current.or(p.actual_tote_odds),
                            }])
                            .unwrap_or_default()
                    }
                };
                if ui
                    .add_enabled(
                        !busy && !race_sels.is_empty(),
                        egui::Button::new(RichText::new("▶ Apri SNAI (questa corsa)").color(Color32::GOLD).strong()),
                    )
                    .clicked()
                {
                    autobet_req = Some(AutobetRequest {
                        selections: race_sels,
                        stake_eur: stake_eur.max(1.0),
                    });
                }
            }
        });
        ui.separator();

        let table_h = (ui.available_height() - 8.0).max(160.0);
        TableBuilder::new(ui)
            .id_salt("race_runners_full_width")
            .striped(true)
            .max_scroll_height(table_h)
            .column(Column::exact(38.0))
            .column(Column::exact(38.0))
            .column(Column::exact(78.0))
            .column(Column::remainder().at_least(180.0))
            .column(Column::exact(64.0))
            .column(Column::exact(64.0))
            .column(Column::exact(60.0))
            .column(Column::exact(60.0))
            .column(Column::exact(60.0))
            .column(Column::exact(52.0))
            .column(Column::exact(64.0))
            .header(22.0, |mut h| {
                for title in ["Rk", "N°", "Modello", "Cavallo", "P.Win", "P.Stat", "Quota", "Fair", "Edge", "Arr.", "SNAI"] {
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
                        row.col(|ui| {
                            if !race.has_result && !p.is_scratched {
                                if ui.add_enabled(!busy, egui::Button::new("▶ SNAI")).clicked() {
                                    autobet_req = Some(AutobetRequest {
                                        selections: vec![AutobetSelection {
                                            track_name: race.track_name.clone(),
                                            discipline: race.discipline,
                                            race_number: race.race_number,
                                            saddle_number: p.saddle_number,
                                            horse_name: p.horse_name.clone(),
                                            expected_odds: p.odds_current.or(p.actual_tote_odds),
                                        }],
                                        stake_eur: stake_eur.max(1.0),
                                    });
                                }
                            } else {
                                ui.label(RichText::new("-").color(Color32::DARK_GRAY));
                            }
                        });
                    });
                }
            });
    }
    (clicked_horse, autobet_req)
}
