//! Scheda `Corse & Pronostici`: layout verticale con filtro Paese stile `snai.it`, corse e partenti a tutta larghezza.

use eframe::egui::{self, Color32, RichText};
use egui_extras::{Column, TableBuilder};
use ippica_contracts::{
    country_from_track_code, AutobetRequest, AutobetSelection, BetMarketKind, Discipline,
    ModelParams, NewRealBet, RacePrediction, RealBetRecord, RealBetStatus, RunnerPrediction,
};
use std::collections::HashMap;

/// Verifica se un cavallo ha già una puntata reale attiva (non `Void`) salvata in `ippica_real_bets.db`.
fn is_already_real_bet(
    race: &RacePrediction,
    p: &RunnerPrediction,
    saved: &[RealBetRecord],
) -> bool {
    saved.iter().any(|b| {
        if b.status == RealBetStatus::Void {
            return false;
        }
        let same_race = b.race_db_id == Some(race.race_db_id)
            || (b.race_date == race.meeting_date
                && b.track_name.eq_ignore_ascii_case(&race.track_name)
                && b.race_number == race.race_number);
        if !same_race {
            return false;
        }
        b.horse_id == p.horse_id
            || (b.saddle_number.is_some() && b.saddle_number == p.saddle_number)
            || b.horse_name.eq_ignore_ascii_case(&p.horse_name)
    })
}

/// Somma lo stake reale già registrato su un singolo partente (escludendo i rimborsi).
fn saved_stake_for_runner(
    race: &RacePrediction,
    p: &RunnerPrediction,
    saved: &[RealBetRecord],
) -> f64 {
    saved
        .iter()
        .filter(|b| {
            if b.status == RealBetStatus::Void {
                return false;
            }
            let same_race = b.race_db_id == Some(race.race_db_id)
                || (b.race_date == race.meeting_date
                    && b.track_name.eq_ignore_ascii_case(&race.track_name)
                    && b.race_number == race.race_number);
            same_race
                && (b.horse_id == p.horse_id
                    || (b.saddle_number.is_some() && b.saddle_number == p.saddle_number)
                    || b.horse_name.eq_ignore_ascii_case(&p.horse_name))
        })
        .map(|b| b.stake_eur)
        .sum()
}

/// Costruisce un record `NewRealBet` coerente a partire dalla corsa, dal partente, dal mercato e dallo stake scelto.
fn make_real_bet(
    race: &RacePrediction,
    p: &RunnerPrediction,
    stake_eur: f64,
    odds_played: f64,
    bet_market: BetMarketKind,
) -> NewRealBet {
    let (model_prob, model_edge) = match bet_market {
        BetMarketKind::Win => (p.prob_win_final, p.value_edge_pct),
        BetMarketKind::Place => (
            p.prob_place_final,
            (odds_played > 1.0).then_some((p.prob_place_final * odds_played - 1.0) * 100.0),
        ),
    };
    NewRealBet {
        race_db_id: Some(race.race_db_id),
        race_date: race.meeting_date.clone(),
        track_code: race.track_code.clone(),
        track_name: race.track_name.clone(),
        country: country_from_track_code(&race.track_code, race.is_foreign).to_string(),
        discipline: race.discipline,
        race_number: race.race_number,
        horse_id: p.horse_id.clone(),
        horse_name: p.horse_name.clone(),
        saddle_number: p.saddle_number,
        model_prob_win: model_prob,
        model_edge_pct: model_edge,
        odds_played: odds_played.max(1.01),
        stake_eur: stake_eur.max(0.5),
        notes: String::new(),
        bet_market,
    }
}

/// Restituisce la quota predefinita del partente per il mercato attivo (`Place` stimata o `Win` corrente).
fn default_odds_for_runner(
    active_params: &ModelParams,
    _race: &RacePrediction,
    est_place_odds: &[Option<f64>],
    idx: usize,
    p: &RunnerPrediction,
) -> f64 {
    match active_params.bet_market {
        BetMarketKind::Place => est_place_odds
            .get(idx)
            .copied()
            .flatten()
            .or(p.actual_place_payout_eur)
            .unwrap_or(1.5)
            .max(1.01),
        BetMarketKind::Win => p.odds_current.or(p.actual_tote_odds).unwrap_or(2.0).max(1.01),
    }
}

/// Formatta la data ISO `YYYY-MM-DD` in forma compatta `DD/MM` per l'elenco corse.
fn short_date(iso: &str) -> String {
    let parts: Vec<&str> = iso.split('-').collect();
    if parts.len() == 3 {
        format!("{}/{}", parts[2], parts[1])
    } else {
        iso.to_string()
    }
}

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

/// Disegna la scheda principale delle corse in 3 sezioni verticali ridimensionabili.
#[allow(clippy::too_many_arguments)]
pub fn render_races_tab(
    ui: &mut egui::Ui,
    races: &[&RacePrediction],
    available_countries: &[String],
    active_params: &mut ModelParams,
    stake_eur: &mut f64,
    real_drafts: &mut HashMap<(i64, String), (f64, f64)>,
    saved_real_bets: &[RealBetRecord],
    busy: bool,
    selected_country: &mut Option<String>,
    discipline: &mut Option<Discipline>,
    search: &mut String,
    only_recommended: &mut bool,
    show_selected_date_all: &mut bool,
    selected_race_id: &mut Option<i64>,
    selected_date: &str,
) -> (Option<(String, String)>, Option<AutobetRequest>, Option<Vec<NewRealBet>>) {
    let rec_counts: Vec<usize> = races
        .iter()
        .map(|r| active_params.recommended_runners_for_race(r).len())
        .collect();
    let total_rec_horses: usize = rec_counts.iter().sum();
    let total_rec_races: usize = rec_counts.iter().filter(|&&c| c > 0).count();
    let cur_market = active_params.bet_market;
    let mut autobet_req: Option<AutobetRequest> = None;
    let mut save_real_bets: Option<Vec<NewRealBet>> = None;
    let pending_draft_count = real_drafts.values().filter(|(st, _)| *st > 0.0).count();
    let avail_h = ui.available_height().max(360.0);
    let mut sec1_h = load_panel_h(ui.ctx(), "races_sec1_h", 108.0).clamp(64.0, 280.0);
    let mut sec2_h = load_panel_h(ui.ctx(), "races_sec2_h", (avail_h * 0.34).clamp(160.0, 260.0))
        .clamp(90.0, (avail_h - sec1_h - 110.0).max(120.0));

    // 1) Sezione superiore ridimensionabile: filtri, banner criteri e azioni SNAI/Salva
    ui.allocate_ui(egui::vec2(ui.available_width(), sec1_h), |ui| {
        ui.set_min_height(sec1_h);
        ui.set_max_height(sec1_h);
        egui::ScrollArea::vertical().id_salt("races_sec1_scroll").auto_shrink([false, false]).show(ui, |ui| {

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
        ui.label("Mercato:");
        egui::ComboBox::from_id_salt("races_market_cb")
            .selected_text(active_params.bet_market.label())
            .width(86.0)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut active_params.bet_market, BetMarketKind::Win, "Vincente");
                ui.selectable_value(&mut active_params.bet_market, BetMarketKind::Place, "Piazzato");
            });
        ui.separator();
        ui.checkbox(only_recommended, "Solo corse con puntate modello");
        ui.add(egui::TextEdit::singleline(search).hint_text("Cerca ippodromo/cavallo...").desired_width(180.0));
    });

    let open_rec_pairs: Vec<(&RacePrediction, &RunnerPrediction)> = races
        .iter()
        .filter(|r| !r.has_result)
        .flat_map(|r| {
            active_params
                .recommended_runners_for_race(r)
                .into_iter()
                .map(move |p| (*r, p))
        })
        .collect();
    let excluded_already_bet = open_rec_pairs
        .iter()
        .filter(|(r, p)| is_already_real_bet(r, p, saved_real_bets))
        .count();
    let open_rec_unbet: Vec<(&RacePrediction, &RunnerPrediction)> = open_rec_pairs
        .into_iter()
        .filter(|(r, p)| !is_already_real_bet(r, p, saved_real_bets))
        .collect();
    let open_rec_selections: Vec<AutobetSelection> = open_rec_unbet
        .iter()
        .map(|(r, p)| {
            let est_q = active_params.estimated_place_odds_for_race(r);
            let idx = r.predictions.iter().position(|x| x.horse_id == p.horse_id).unwrap_or(0);
            AutobetSelection {
                track_name: r.track_name.clone(),
                discipline: r.discipline,
                race_number: r.race_number,
                saddle_number: p.saddle_number,
                horse_name: p.horse_name.clone(),
                expected_odds: Some(default_odds_for_runner(active_params, r, &est_q, idx, p)),
                bet_market: cur_market,
                place_slots: r.place_slots,
            }
        })
        .collect();

    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            let banner_col = if total_rec_horses > 0 { Color32::LIGHT_GREEN } else { Color32::LIGHT_GRAY };
            let excl_txt = if excluded_already_bet > 0 {
                format!(" ({excluded_already_bet} già giocate escluse)")
            } else {
                String::new()
            };
            ui.label(
                RichText::new(format!(
                    "★ Puntate consigliate ({}): {} cavalli in {} corse{excl_txt}",
                    cur_market.label(),
                    total_rec_horses,
                    total_rec_races
                ))
                .strong()
                .color(banner_col),
            );
            ui.separator();
            ui.label(
                RichText::new(format!(
                    "Criteri: P {:.0}–{:.0}% | Edge {:+.1}–{:.0}% | Q {:.1}–{:.1} | Aggio ≤ {:.0}% | Max {}/corsa",
                    active_params.min_prob * 100.0,
                    active_params.max_prob * 100.0,
                    active_params.min_edge_pct,
                    active_params.max_edge_pct,
                    active_params.min_odds,
                    active_params.max_odds,
                    active_params.max_race_aggio_pct,
                    active_params.max_bets_per_race.max(1)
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
            if !open_rec_unbet.is_empty() {
                let mark_txt = format!("Segna consigliate (€{:.0})", stake_eur.max(1.0));
                if ui
                    .add_enabled(!busy, egui::Button::new(RichText::new(mark_txt).color(Color32::from_rgb(90, 195, 255)).strong()))
                    .clicked()
                {
                    let batch: Vec<NewRealBet> = open_rec_unbet
                        .iter()
                        .map(|(r, p)| {
                            let est_q = active_params.estimated_place_odds_for_race(r);
                            let idx = r.predictions.iter().position(|x| x.horse_id == p.horse_id).unwrap_or(0);
                            let odds = default_odds_for_runner(active_params, r, &est_q, idx, p);
                            make_real_bet(r, p, stake_eur.max(1.0), odds, cur_market)
                        })
                        .collect();
                    if !batch.is_empty() {
                        save_real_bets = Some(batch);
                    }
                }
            }
            if pending_draft_count > 0 {
                ui.separator();
                let save_txt = format!("Salva Puntate Reali ({pending_draft_count})");
                if ui
                    .add_enabled(!busy, egui::Button::new(RichText::new(save_txt).color(Color32::GOLD).strong()))
                    .clicked()
                {
                    let batch = collect_draft_bets(races, real_drafts, cur_market);
                    if !batch.is_empty() {
                        real_drafts.retain(|_, (st, _)| *st <= 0.0);
                        save_real_bets = Some(batch);
                    }
                }
            }
        });
    });
        });
    });

    v_splitter(ui, "races_sec1_h", &mut sec1_h, 64.0, 280.0);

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
        return (None, autobet_req, save_real_bets);
    }

    if !visible.iter().any(|r| Some(r.race_db_id) == *selected_race_id) {
        *selected_race_id = visible
            .iter()
            .find(|r| !active_params.recommended_runners_for_race(r).is_empty())
            .or_else(|| visible.first())
            .map(|r| r.race_db_id);
    }

    let mut clicked_horse = None;

    // 2) Sezione intermedia ridimensionabile: elenco verticale di tutte le corse filtrate
    ui.allocate_ui(egui::vec2(ui.available_width(), sec2_h), |ui| {
        ui.set_min_height(sec2_h);
        ui.set_max_height(sec2_h);
        let list_h = (sec2_h - 30.0).max(56.0);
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
            .column(Column::exact(132.0))
            .header(20.0, |mut h| {
                for title in ["Data", "Ora", "Paese", "Disc", "Ippodromo", "Corsa", "Part.", "Modello", "Reali"] {
                    h.col(|ui| { ui.strong(title); });
                }
            })
            .body(|mut body| {
                for r in &visible {
                    let is_sel = Some(r.race_db_id) == *selected_race_id;
                    let rec_n = active_params.recommended_runners_for_race(r).len();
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
                        row.col(|ui| {
                            let race_real_sum: f64 = r
                                .predictions
                                .iter()
                                .map(|p| saved_stake_for_runner(r, p, saved_real_bets))
                                .sum();
                            let unbet_recs: Vec<&RunnerPrediction> = active_params
                                .recommended_runners_for_race(r)
                                .into_iter()
                                .filter(|p| !is_already_real_bet(r, p, saved_real_bets))
                                .collect();
                            ui.horizontal(|ui| {
                                if race_real_sum > 0.0 {
                                    ui.label(RichText::new(format!("✓€{race_real_sum:.0}")).color(Color32::LIGHT_GREEN).strong());
                                }
                                if !unbet_recs.is_empty() && !r.has_result {
                                    if ui
                                        .add_enabled(!busy, egui::Button::new(format!("Segna €{:.0}", stake_eur.max(1.0))).small())
                                        .on_hover_text("Segna le puntate consigliate non ancora giocate di questa corsa")
                                        .clicked()
                                    {
                                        let est_q = active_params.estimated_place_odds_for_race(r);
                                        let batch: Vec<NewRealBet> = unbet_recs
                                            .iter()
                                            .map(|p| {
                                                let idx = r.predictions.iter().position(|x| x.horse_id == p.horse_id).unwrap_or(0);
                                                let odds = default_odds_for_runner(active_params, r, &est_q, idx, p);
                                                make_real_bet(r, p, stake_eur.max(1.0), odds, cur_market)
                                            })
                                            .collect();
                                        save_real_bets = Some(batch);
                                    }
                                } else if race_real_sum <= 0.0 {
                                    ui.label(RichText::new("-").color(Color32::DARK_GRAY));
                                }
                            });
                        });
                    });
                }
            });
        });
    });

    v_splitter(ui, "races_sec2_h", &mut sec2_h, 90.0, (avail_h - sec1_h - 100.0).max(120.0));

    // 3) Sezione inferiore (altezza rimanente): dettaglio e tabella partenti a tutta larghezza
    if let Some(race) = visible.iter().copied().find(|r| Some(r.race_db_id) == *selected_race_id) {
        let country = country_from_track_code(&race.track_code, race.is_foreign);
        let (_eff_race, model_used) = active_params.effective_for_race(country, race.discipline, &race.track_code);
        let est_place_odds = active_params.estimated_place_odds_for_race(race);
        let is_place = cur_market == BetMarketKind::Place;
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
            let mdl_col = if model_used.contains("Astensione") || model_used.contains("Blacklist") {
                Color32::from_rgb(245, 175, 85)
            } else if model_used.contains("Non addestrato") {
                Color32::GRAY
            } else if model_used.contains("Ippodromo") || model_used.contains("SA16") || model_used.contains("Lin16") {
                Color32::LIGHT_GREEN
            } else if model_used.contains("Paese") {
                Color32::from_rgb(90, 195, 255)
            } else {
                Color32::LIGHT_GRAY
            };
            ui.label(RichText::new(format!("Modello: {model_used}")).color(mdl_col).strong());
            ui.separator();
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
                    let recs: Vec<AutobetSelection> = active_params
                        .recommended_runners_for_race(race)
                        .into_iter()
                        .filter(|p| !is_already_real_bet(race, p, saved_real_bets))
                        .map(|p| {
                            let idx = race.predictions.iter().position(|x| x.horse_id == p.horse_id).unwrap_or(0);
                            AutobetSelection {
                                track_name: race.track_name.clone(),
                                discipline: race.discipline,
                                race_number: race.race_number,
                                saddle_number: p.saddle_number,
                                horse_name: p.horse_name.clone(),
                                expected_odds: Some(default_odds_for_runner(active_params, race, &est_place_odds, idx, p)),
                                bet_market: cur_market,
                                place_slots: race.place_slots,
                            }
                        })
                        .collect();
                    if !recs.is_empty() {
                        recs
                    } else {
                        race.predictions
                            .iter()
                            .enumerate()
                            .find(|(_, p)| !p.is_scratched && p.rank_in_race == Some(1))
                            .map(|(idx, p)| vec![AutobetSelection {
                                track_name: race.track_name.clone(),
                                discipline: race.discipline,
                                race_number: race.race_number,
                                saddle_number: p.saddle_number,
                                horse_name: p.horse_name.clone(),
                                expected_odds: Some(default_odds_for_runner(active_params, race, &est_place_odds, idx, p)),
                                bet_market: cur_market,
                                place_slots: race.place_slots,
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

        let table_h = (ui.available_height() - 8.0).max(80.0);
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
            .column(Column::exact(186.0))
            .header(22.0, |mut h| {
                let cols = if is_place {
                    ["Rk", "N°", "Modello", "Cavallo", "P.Piaz", "P.Win", "Q.Piaz*", "Fair P.", "Edge P.", "Arr.", "SNAI", "Puntata Reale €"]
                } else {
                    ["Rk", "N°", "Modello", "Cavallo", "P.Win", "P.Stat", "Quota", "Fair", "Edge", "Arr.", "SNAI", "Puntata Reale €"]
                };
                for title in cols {
                    h.col(|ui| { ui.strong(title); });
                }
            })
            .body(|mut body| {
                let race_recs = active_params.recommended_runners_for_race(race);
                for (r_idx, p) in race.predictions.iter().enumerate() {
                    let is_bet = race_recs.iter().any(|rp| rp.horse_id == p.horse_id);
                    let q_place = est_place_odds.get(r_idx).copied().flatten();
                    let edge_val = if is_place {
                        q_place.map(|q| (p.prob_place_final * q - 1.0) * 100.0)
                    } else {
                        p.value_edge_pct
                    };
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
                        row.col(|ui| {
                            let pct = if is_place { p.prob_place_final * 100.0 } else { p.prob_win_final * 100.0 };
                            ui.label(format!("{pct:.1}%"));
                        });
                        row.col(|ui| {
                            let pct = if is_place { p.prob_win_final * 100.0 } else { p.prob_win_stat * 100.0 };
                            ui.label(format!("{pct:.1}%"));
                        });
                        row.col(|ui| {
                            let q = if is_place {
                                q_place.or(p.actual_place_payout_eur).map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into())
                            } else {
                                p.odds_current.or(p.actual_tote_odds).map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into())
                            };
                            ui.label(q);
                        });
                        row.col(|ui| {
                            let fair = if is_place {
                                (p.prob_place_final > 1e-6).then_some(1.0 / p.prob_place_final)
                            } else {
                                p.fair_odds_stat
                            };
                            ui.label(fair.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into()));
                        });
                        row.col(|ui| {
                            let (txt, col) = match edge_val {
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
                                            expected_odds: Some(default_odds_for_runner(active_params, race, &est_place_odds, r_idx, p)),
                                            bet_market: cur_market,
                                            place_slots: race.place_slots,
                                        }],
                                        stake_eur: stake_eur.max(1.0),
                                    });
                                }
                            } else {
                                ui.label(RichText::new("-").color(Color32::DARK_GRAY));
                            }
                        });
                        row.col(|ui| {
                            if p.is_scratched {
                                ui.label(RichText::new("-").color(Color32::DARK_GRAY));
                                return;
                            }
                            let key = (race.race_db_id, p.horse_id.clone());
                            let def_odds = default_odds_for_runner(active_params, race, &est_place_odds, r_idx, p);
                            let entry = real_drafts.entry(key).or_insert((0.0, def_odds));
                            let already_sum = saved_stake_for_runner(race, p, saved_real_bets);
                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::DragValue::new(&mut entry.0)
                                        .range(0.0..=5000.0)
                                        .speed(1.0)
                                        .prefix("€"),
                                );
                                if entry.0 > 0.0 && ui.small_button("Salva").clicked() {
                                    let bet = make_real_bet(race, p, entry.0, entry.1, cur_market);
                                    entry.0 = 0.0;
                                    save_real_bets = Some(vec![bet]);
                                } else if already_sum > 0.0 {
                                    ui.label(
                                        RichText::new(format!("✓€{already_sum:.0}"))
                                            .size(10.5)
                                            .color(Color32::LIGHT_GREEN)
                                            .strong(),
                                    );
                                } else if ui
                                    .small_button(format!("✓€{:.0}", stake_eur.max(1.0)))
                                    .on_hover_text("Segna subito come puntata reale con lo stake predefinito")
                                    .clicked()
                                {
                                    save_real_bets = Some(vec![make_real_bet(race, p, stake_eur.max(1.0), def_odds, cur_market)]);
                                }
                            });
                        });
                    });
                }
            });
    }
    (clicked_horse, autobet_req, save_real_bets)
}

/// Converte tutte le bozze con importo `> 0` in record `NewRealBet` pronti per il salvataggio indipendente.
fn collect_draft_bets(
    races: &[&RacePrediction],
    drafts: &HashMap<(i64, String), (f64, f64)>,
    bet_market: BetMarketKind,
) -> Vec<NewRealBet> {
    let mut out = Vec::new();
    for r in races {
        for p in &r.predictions {
            if let Some(&(stake, odds)) = drafts.get(&(r.race_db_id, p.horse_id.clone())) {
                if stake > 0.0 {
                    out.push(make_real_bet(r, p, stake, odds, bet_market));
                }
            }
        }
    }
    out
}
