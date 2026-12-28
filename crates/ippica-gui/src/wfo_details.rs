//! Pannello WFO inferiore affiancato e con filtro reciproco bidirezionale:
//! - Sinistra: statistiche OOS espandibili (`Paese/Disciplina` → `+` singoli ippodromi), filtrabili anche per singolo Fold.
//! - Destra: elenco Fold Walk-Forward **in verticale**, filtrabile per nazione/ippodromo, con pesi specifici per batch.

use eframe::egui::{self, Color32, RichText};
use ippica_contracts::{
    neural_weights_fingerprint, GuiCommand, WfoFoldBetDetail, WfoFoldSummary, WfoResult,
    WfoSegmentSummary, NN_FEATURE_NAMES,
};
use std::collections::HashSet;

/// Snapshot compatto dei pesi e degli iperparametri calibrati per uno specifico batch/filtro.
struct FoldWeightSnapshot {
    model_label: String,
    fit_races: usize,
    weight_hash: u64,
    softmax_temp: f64,
    market_weight: f64,
    min_edge_pct: f64,
    max_edge_pct: f64,
    min_prob: f64,
    max_prob: f64,
    min_odds: f64,
    max_odds: f64,
    max_race_aggio_pct: f64,
    max_bets_per_race: u32,
    has_neural: bool,
    skill_passed: bool,
    cal_ll_gain: f64,
    edge_odds_slope: f64,
    skip_weights: Vec<f32>,
    linear_weights: [f64; 4],
}

/// Restituisce il colore associato allo `shape_score` (R² con segno).
fn shape_color(score: f64) -> Color32 {
    if score >= 0.50 {
        Color32::LIGHT_GREEN
    } else if score >= 0.0 {
        Color32::GOLD
    } else {
        Color32::from_rgb(245, 115, 115)
    }
}

/// Restituisce il colore distintivo per il modello usato (`SA16`/`Lin16`, `Somma`, `Astensione`/`Blacklist`, `Non addestrato`).
fn model_badge_color(label: &str, has_ded: bool) -> Color32 {
    if label.contains("Astensione") || label.contains("Blacklist") {
        Color32::from_rgb(245, 175, 85)
    } else if label.contains("Non addestrato") {
        Color32::GRAY
    } else if label.contains("Somma") {
        Color32::from_rgb(90, 195, 255)
    } else if label.contains("Ippodromo") || label.contains("Ipp.") || label.contains("SA16") || label.contains("Lin16") {
        Color32::LIGHT_GREEN
    } else if has_ded {
        Color32::from_rgb(90, 195, 255)
    } else {
        Color32::GRAY
    }
}

/// Restituisce il colore per il segno di un singolo peso `skip` della rete neurale.
fn weight_val_color(v: f32) -> Color32 {
    if v > 0.005 {
        Color32::LIGHT_GREEN
    } else if v < -0.005 {
        Color32::from_rgb(245, 125, 115)
    } else {
        Color32::LIGHT_GRAY
    }
}

/// Limita una data ISO al massimo alla data finale effettiva (`effective_end`).
fn cap_to_end<'a>(date: &'a str, max_end: &'a str) -> &'a str {
    if date > max_end { max_end } else { date }
}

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

/// Restituisce l'etichetta leggibile del filtro attivo (segmento o singolo ippodromo).
fn filter_display_label(res: &WfoResult, selected_filter: Option<&str>) -> String {
    let Some(key) = selected_filter else {
        return "Unificato (Tutti)".to_string();
    };
    if let Some(info) = find_summary_by_key(&res.segment_summaries, key) {
        if let Some(ref tn) = info.track_name {
            return format!("{tn} ({} — {})", info.country, info.discipline.label());
        }
        return format!("{} — {}", info.country, info.discipline.label());
    }
    key.to_string()
}

/// Filtra le puntate di un singolo fold in base al filtro selezionato (nessuno, `PAESE|D` o `PAESE|D|TRACK`).
fn filter_fold_bets<'a>(
    fold: &'a WfoFoldSummary,
    selected_filter: Option<&str>,
) -> Vec<&'a WfoFoldBetDetail> {
    let Some(key) = selected_filter else {
        return fold.bet_details.iter().collect();
    };
    let parts: Vec<&str> = key.split('|').collect();
    if parts.len() == 3 {
        let (c, d, tc) = (parts[0], parts[1], parts[2]);
        fold.bet_details
            .iter()
            .filter(|b| {
                b.country.eq_ignore_ascii_case(c)
                    && b.discipline.as_code() == d
                    && b.track_code.eq_ignore_ascii_case(tc)
            })
            .collect()
    } else if parts.len() == 2 {
        let (c, d) = (parts[0], parts[1]);
        fold.bet_details
            .iter()
            .filter(|b| b.country.eq_ignore_ascii_case(c) && b.discipline.as_code() == d)
            .collect()
    } else {
        fold.bet_details.iter().collect()
    }
}

/// Estrae lo snapshot dei pesi effettivamente usati dal fold `f` per il filtro attivo.
/// Solo la selezione di un singolo ippodromo (`PAESE|D|TRK`) restituisce pesi specifici; Paese e Unificato
/// rappresentano esclusivamente l'aggregazione algebrica degli ippodromi del batch.
fn resolve_fold_model_weights(f: &WfoFoldSummary, selected_filter: Option<&str>) -> FoldWeightSnapshot {
    if let Some(key) = selected_filter {
        let parts: Vec<&str> = key.split('|').collect();
        if parts.len() == 3 {
            if let Some(s) = f.params.track_models.get(key) {
                let skip = if !s.skip_weights.is_empty() {
                    s.skip_weights.clone()
                } else {
                    s.neural_weights.as_ref().map(|w| w.skip_weights().to_vec()).unwrap_or_default()
                };
                let hash = if s.weight_hash != 0 {
                    s.weight_hash
                } else {
                    s.neural_weights.as_ref().map(neural_weights_fingerprint).unwrap_or(0)
                };
                let label = if !s.model_label.is_empty() {
                    s.model_label.clone()
                } else if s.has_neural {
                    "SA12 Ippodromo".into()
                } else {
                    "Lin. Ippodromo".into()
                };
                let lin = if s.linear_weights.iter().sum::<f64>() > 1e-9 {
                    s.linear_weights
                } else {
                    let (wf, ws, wa, wc) = f.params.normalized_weights();
                    [wf, ws, wa, wc]
                };
                return FoldWeightSnapshot {
                    model_label: label,
                    fit_races: s.fit_races,
                    weight_hash: hash,
                    softmax_temp: s.softmax_temp,
                    market_weight: s.market_weight,
                    min_edge_pct: s.min_edge_pct,
                    max_edge_pct: s.max_edge_pct,
                    min_prob: s.min_prob,
                    max_prob: s.max_prob,
                    min_odds: s.min_odds,
                    max_odds: s.max_odds,
                    max_race_aggio_pct: s.max_race_aggio_pct,
                    max_bets_per_race: s.max_bets_per_race,
                    has_neural: s.has_neural || s.neural_weights.is_some(),
                    skill_passed: s.skill_passed,
                    cal_ll_gain: s.cal_ll_gain,
                    edge_odds_slope: s.edge_odds_slope,
                    skip_weights: skip,
                    linear_weights: lin,
                };
            }
            return FoldWeightSnapshot {
                model_label: "Non addestrato".into(),
                fit_races: 0,
                weight_hash: 0,
                softmax_temp: 0.0,
                market_weight: 0.0,
                min_edge_pct: 0.0,
                max_edge_pct: 100.0,
                min_prob: 0.0,
                max_prob: 1.0,
                min_odds: 0.0,
                max_odds: 0.0,
                max_race_aggio_pct: 0.0,
                max_bets_per_race: f.params.max_bets_per_race,
                has_neural: false,
                skill_passed: false,
                cal_ll_gain: 0.0,
                edge_odds_slope: 0.0,
                skip_weights: Vec::new(),
                linear_weights: [0.0; 4],
            };
        }
        if parts.len() == 2 {
            let (trained_cnt, trk_cnt) = f
                .segment_stats
                .iter()
                .find(|s| s.segment_key == key)
                .map(|s| (s.tracks.iter().filter(|t| t.has_dedicated_model).count(), s.tracks.len()))
                .unwrap_or((0, 0));
            return FoldWeightSnapshot {
                model_label: format!("Somma {trained_cnt}/{trk_cnt} ipp."),
                fit_races: f
                    .segment_stats
                    .iter()
                    .find(|s| s.segment_key == key)
                    .map(|s| s.train_races)
                    .unwrap_or(0),
                weight_hash: 0,
                softmax_temp: 0.0,
                market_weight: 0.0,
                min_edge_pct: 0.0,
                max_edge_pct: 100.0,
                min_prob: 0.0,
                max_prob: 1.0,
                min_odds: 0.0,
                max_odds: 0.0,
                max_race_aggio_pct: 0.0,
                max_bets_per_race: f.params.max_bets_per_race,
                has_neural: f.params.has_compatible_neural(),
                skill_passed: trained_cnt > 0,
                cal_ll_gain: 0.0,
                edge_odds_slope: 0.0,
                skip_weights: Vec::new(),
                linear_weights: [0.0; 4],
            };
        }
    }

    let n_trk = f.params.track_models.len();
    let n_act = f.params.track_models.values().filter(|t| t.skill_passed).count();
    FoldWeightSnapshot {
        model_label: if f.params.has_compatible_neural() {
            format!("SA16 ({n_act}/{n_trk})")
        } else {
            format!("Lin. ({n_act}/{n_trk})")
        },
        fit_races: f.train_races,
        weight_hash: 0,
        softmax_temp: 0.0,
        market_weight: 0.0,
        min_edge_pct: 0.0,
        max_edge_pct: 100.0,
        min_prob: 0.0,
        max_prob: 1.0,
        min_odds: 0.0,
        max_odds: 0.0,
        max_race_aggio_pct: 0.0,
        max_bets_per_race: f.params.max_bets_per_race,
        has_neural: f.params.has_compatible_neural(),
        skill_passed: n_act > 0,
        cal_ll_gain: 0.0,
        edge_odds_slope: 0.0,
        skip_weights: Vec::new(),
        linear_weights: [0.0; 4],
    }
}

/// Formatta un riepilogo testuale dei 16 pesi skip o dei 4 pesi lineari per il tooltip hover del fold.
fn format_weights_tooltip(snap: &FoldWeightSnapshot) -> String {
    if snap.model_label == "Non addestrato" {
        return "Ippodromo non addestrato in questo batch (nessuna puntata di fallback).".to_string();
    }
    if snap.model_label.starts_with("Somma ") || snap.model_label.contains('/') {
        return format!(
            "{} | Fit totale: {} gare\nAggregazione algebrica degli ippodromi attivi nel batch — seleziona un singolo ippodromo a sinistra per vedere i suoi 16 pesi specifici.",
            snap.model_label, snap.fit_races
        );
    }
    let gate_s = if snap.skill_passed { "OK" } else { "BLOCCATO" };
    let mut lines = vec![format!(
        "{} [{gate_s} | ΔLL {:+.4}] | Fit: {} gare | Hash: #{:08x}\nT={:.2} M={:.2} Edge {:.0}–{:.0}%+{:.1}·lnQ P {:.0}–{:.0}% Q {:.1}–{:.1} Agg≤{:.0}% Max {}",
        snap.model_label,
        snap.cal_ll_gain,
        snap.fit_races,
        snap.weight_hash as u32,
        snap.softmax_temp,
        snap.market_weight,
        snap.min_edge_pct,
        snap.max_edge_pct,
        snap.edge_odds_slope,
        snap.min_prob * 100.0,
        snap.max_prob * 100.0,
        snap.min_odds,
        snap.max_odds,
        snap.max_race_aggio_pct,
        snap.max_bets_per_race
    )];
    if snap.skip_weights.len() == NN_FEATURE_NAMES.len() {
        let half = NN_FEATURE_NAMES.len() / 2;
        let row1: Vec<String> = (0..half)
            .map(|i| format!("{}:{:+.3}", NN_FEATURE_NAMES[i], snap.skip_weights[i]))
            .collect();
        let row2: Vec<String> = (half..NN_FEATURE_NAMES.len())
            .map(|i| format!("{}:{:+.3}", NN_FEATURE_NAMES[i], snap.skip_weights[i]))
            .collect();
        lines.push(row1.join("  "));
        lines.push(row2.join("  "));
    } else if !snap.has_neural {
        lines.push(format!(
            "Pesi lin.: F={:.2} S={:.2} A={:.2} C={:.2}",
            snap.linear_weights[0], snap.linear_weights[1], snap.linear_weights[2], snap.linear_weights[3]
        ));
    }
    lines.join("\n")
}

/// Disegna la sezione 3 WFO: Statistiche espandibili (sx) ↔ Fold verticali (dx) con filtro reciproco.
#[allow(clippy::too_many_arguments)]
pub fn render_stats_and_folds_side_by_side(
    ui: &mut egui::Ui,
    res: &WfoResult,
    expanded_segments: &mut HashSet<String>,
    expanded_folds: &mut HashSet<usize>,
    selected_filter: &mut Option<String>,
    selected_fold: &mut Option<usize>,
    show_ev: bool,
    effective_end: &str,
    busy: bool,
    draw_batch_equity: impl Fn(&mut egui::Ui, &[&WfoFoldBetDetail], usize, f64, &str, bool),
) -> Option<GuiCommand> {
    let mut cmd = None;
    let total_w = ui.available_width().max(480.0);
    let total_h = ui.available_height().max(130.0);
    let ratio_id = egui::Id::new("wfo_sec3_split_ratio");
    let mut split_ratio: f32 = ui.ctx().data_mut(|d| *d.get_temp_mut_or(ratio_id, 0.45_f32));
    split_ratio = split_ratio.clamp(0.24, 0.72);
    let left_w = ((total_w - 10.0) * split_ratio).max(200.0);
    let right_w = (total_w - 10.0 - left_w).max(220.0);

    ui.allocate_ui_with_layout(
        egui::vec2(total_w, total_h),
        egui::Layout::left_to_right(egui::Align::Min),
        |ui| {
            // Pannello Sinistro (top_down esplicito!): Statistiche OOS espandibili e filtrabili anche per Fold
            ui.allocate_ui_with_layout(
                egui::vec2(left_w, total_h),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    ui.set_min_width(left_w);
                    ui.set_max_width(left_w);
                    ui.set_min_height(total_h);
                    ui.set_max_height(total_h);
                    render_stats_tree_panel(ui, res, expanded_segments, selected_filter, selected_fold, total_h);
                },
            );

            // Splitter verticale centrale trascinabile
            let (s_rect, s_resp) = ui.allocate_exact_size(egui::vec2(8.0, total_h), egui::Sense::click_and_drag());
            if s_resp.hovered() || s_resp.dragged() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
            }
            if s_resp.dragged() {
                let delta_r = s_resp.drag_delta().x / (total_w - 10.0).max(1.0);
                split_ratio = (split_ratio + delta_r).clamp(0.24, 0.72);
                ui.ctx().data_mut(|d| d.insert_temp(ratio_id, split_ratio));
            }
            let s_col = if s_resp.dragged() || s_resp.hovered() {
                Color32::from_rgb(96, 178, 255)
            } else {
                Color32::from_rgb(62, 72, 88)
            };
            let sx = s_rect.center().x;
            ui.painter().line_segment([egui::pos2(sx, s_rect.top()), egui::pos2(sx, s_rect.bottom())], egui::Stroke::new(1.5_f32, s_col));
            ui.painter().line_segment([egui::pos2(sx, s_rect.center().y - 22.0), egui::pos2(sx, s_rect.center().y + 22.0)], egui::Stroke::new(3.0_f32, s_col));

            // Pannello Destro (top_down esplicito!): Fold Walk-Forward in VERTICALE
            ui.allocate_ui_with_layout(
                egui::vec2(right_w, total_h),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    ui.set_min_width(right_w);
                    ui.set_max_width(right_w);
                    ui.set_min_height(total_h);
                    ui.set_max_height(total_h);
                    cmd = render_coordinated_folds_panel(
                        ui,
                        res,
                        expanded_folds,
                        selected_filter,
                        selected_fold,
                        show_ev,
                        effective_end,
                        busy,
                        total_h,
                        &draw_batch_equity,
                    );
                },
            );
        },
    );
    cmd
}

/// Renderizza il pannello sinistro con albero espandibile `Paese/Disciplina → Ippodromo`, filtrato dal Fold selezionato.
fn render_stats_tree_panel(
    ui: &mut egui::Ui,
    res: &WfoResult,
    expanded_segments: &mut HashSet<String>,
    selected_filter: &mut Option<String>,
    selected_fold: &mut Option<usize>,
    panel_h: f32,
) {
    let active_fold_obj = selected_fold.and_then(|fi| res.folds.iter().find(|f| f.fold_index == fi));
    let (source_stats, title_txt): (&[WfoSegmentSummary], String) = match active_fold_obj {
        Some(f) => (
            f.segment_stats.as_slice(),
            format!("Statistiche — Fold #{} ({} / {})", f.fold_index + 1, f.test_start, f.test_end),
        ),
        None => (res.segment_summaries.as_slice(), "Statistiche OOS (Paese / Ipp.)".to_string()),
    };

    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.strong(RichText::new(title_txt).color(if active_fold_obj.is_some() { Color32::GOLD } else { Color32::WHITE }));
            if ui.selectable_label(selected_filter.is_none(), "Unificato").clicked() {
                *selected_filter = None;
            }
            if active_fold_obj.is_some() && ui.small_button("Tutti i fold").clicked() {
                *selected_fold = None;
            }
        });
        if source_stats.is_empty() {
            ui.label(RichText::new("Nessuna statistica per questa selezione.").color(Color32::GRAY).italics());
            return;
        }
        let scroll_h = (panel_h - 42.0).max(60.0);
        egui::ScrollArea::both()
            .id_salt("wfo_stats_tree_scroll")
            .max_height(scroll_h)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                egui::Grid::new("wfo_stats_tree_grid")
                    .striped(true)
                    .spacing([8.0, 2.0])
                    .show(ui, |ui| {
                        for h in ["+", "Paese / Ippodromo", "Disc.", "Modello", "W/B", "EV €", "Reale €", "ROI R/A", "DD", "R²", "Brier"] {
                            ui.strong(h);
                        }
                        ui.end_row();
                        for s in source_stats {
                            let is_open = expanded_segments.contains(&s.segment_key);
                            let is_sel = selected_filter.as_deref() == Some(s.segment_key.as_str());
                            if !s.tracks.is_empty() {
                                let sign = if is_open { "−" } else { "+" };
                                if ui.small_button(sign).clicked() {
                                    if is_open {
                                        expanded_segments.remove(&s.segment_key);
                                    } else {
                                        expanded_segments.insert(s.segment_key.clone());
                                    }
                                }
                            } else {
                                ui.label(" ");
                            }
                            let lbl = if is_sel { format!("● {}", s.country) } else { s.country.clone() };
                            if ui.selectable_label(is_sel, RichText::new(lbl).strong()).clicked() {
                                *selected_filter = if is_sel { None } else { Some(s.segment_key.clone()) };
                            }
                            ui.label(s.discipline.short_label());
                            let m_lbl = if s.model_label.is_empty() {
                                if s.has_dedicated_model { "Somma ipp." } else { "Non addestrato" }
                            } else {
                                s.model_label.as_str()
                            };
                            ui.label(RichText::new(m_lbl).color(model_badge_color(m_lbl, s.has_dedicated_model)).size(11.0));
                            ui.label(format!("{}/{}", s.wins, s.bets));
                            let e_col = if s.expected_profit_eur >= 0.0 { Color32::from_rgb(90, 195, 255) } else { Color32::from_rgb(245, 145, 95) };
                            let r_col = if s.profit_eur >= 0.0 { Color32::LIGHT_GREEN } else { Color32::from_rgb(245, 110, 110) };
                            ui.label(RichText::new(format!("{:+.1}", s.expected_profit_eur)).color(e_col));
                            ui.label(RichText::new(format!("{:+.1}", s.profit_eur)).color(r_col).strong());
                            ui.label(format!("{:+.0}/{:+.0}%", s.roi_pct, s.expected_roi_pct));
                            ui.label(format!("-{:.0}", s.max_drawdown_eur));
                            ui.label(RichText::new(format!("{:+.2}", s.equity_shape_score)).color(shape_color(s.equity_shape_score)));
                            ui.label(format!("{:.3}", s.oos_brier));
                            ui.end_row();

                            if is_open {
                                for tr in &s.tracks {
                                    let t_sel = selected_filter.as_deref() == Some(tr.segment_key.as_str());
                                    ui.label(" ");
                                    let t_name = tr.track_name.as_deref().unwrap_or(tr.track_code.as_deref().unwrap_or("-"));
                                    let t_lbl = if t_sel { format!("● ↳ {t_name}") } else { format!("  ↳ {t_name}") };
                                    if ui.selectable_label(t_sel, RichText::new(t_lbl).size(11.5)).clicked() {
                                        *selected_filter = if t_sel { None } else { Some(tr.segment_key.clone()) };
                                    }
                                    ui.label(RichText::new(tr.discipline.short_label()).size(11.0).color(Color32::GRAY));
                                    let tm = if tr.model_label.is_empty() {
                                        if tr.has_dedicated_model { "SA12 Ippodromo" } else { "Non addestrato" }
                                    } else {
                                        tr.model_label.as_str()
                                    };
                                    ui.label(RichText::new(tm).color(model_badge_color(tm, tr.has_dedicated_model)).size(10.5));
                                    ui.label(RichText::new(format!("{}/{}", tr.wins, tr.bets)).size(11.0));
                                    let te_c = if tr.expected_profit_eur >= 0.0 { Color32::from_rgb(90, 195, 255) } else { Color32::from_rgb(245, 145, 95) };
                                    let tr_c = if tr.profit_eur >= 0.0 { Color32::LIGHT_GREEN } else { Color32::from_rgb(245, 110, 110) };
                                    ui.label(RichText::new(format!("{:+.1}", tr.expected_profit_eur)).color(te_c).size(11.0));
                                    ui.label(RichText::new(format!("{:+.1}", tr.profit_eur)).color(tr_c).size(11.0));
                                    ui.label(RichText::new(format!("{:+.0}/{:+.0}%", tr.roi_pct, tr.expected_roi_pct)).size(11.0));
                                    ui.label(RichText::new(format!("-{:.0}", tr.max_drawdown_eur)).size(11.0));
                                    ui.label(RichText::new(format!("{:+.2}", tr.equity_shape_score)).color(shape_color(tr.equity_shape_score)).size(11.0));
                                    ui.label(RichText::new(format!("{:.3}", tr.oos_brier)).size(11.0));
                                    ui.end_row();
                                }
                            }
                        }
                    });
            });
    });
}

/// Renderizza il pannello destro con i Fold Walk-Forward disposti rigorosamente **in verticale**, coordinati alle statistiche.
#[allow(clippy::too_many_arguments)]
fn render_coordinated_folds_panel(
    ui: &mut egui::Ui,
    res: &WfoResult,
    expanded_folds: &mut HashSet<usize>,
    selected_filter: &mut Option<String>,
    selected_fold: &mut Option<usize>,
    show_ev: bool,
    effective_end: &str,
    busy: bool,
    panel_h: f32,
    draw_batch_equity: &impl Fn(&mut egui::Ui, &[&WfoFoldBetDetail], usize, f64, &str, bool),
) -> Option<GuiCommand> {
    let mut cmd = None;
    let filter_lbl = filter_display_label(res, selected_filter.as_deref());
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.strong(format!("Fold Walk-Forward — {filter_lbl}"));
            if selected_filter.is_some() && ui.small_button("Tutti i paesi").clicked() {
                *selected_filter = None;
            }
            if selected_fold.is_some() && ui.small_button("Deseleziona fold").clicked() {
                *selected_fold = None;
            }
        });
        let scroll_h = (panel_h - 42.0).max(60.0);
        egui::ScrollArea::both()
            .id_salt("wfo_folds_coord_scroll")
            .max_height(scroll_h)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.vertical(|ui| {
                    let mdl_col_w = if selected_filter.is_some() { 255.0 } else { 126.0 };
                    ui.horizontal(|ui| {
                        ui.add_sized([26.0, 18.0], egui::Label::new(RichText::new("+").strong()));
                        ui.add_sized([54.0, 18.0], egui::Label::new(RichText::new("Fold").strong()));
                        ui.add_sized([156.0, 18.0], egui::Label::new(RichText::new("Test [OOS]").strong()));
                        ui.add_sized([42.0, 18.0], egui::Label::new(RichText::new("Gare").strong()));
                        ui.add_sized([50.0, 18.0], egui::Label::new(RichText::new("W/B").strong()));
                        ui.add_sized([68.0, 18.0], egui::Label::new(RichText::new("EV €").strong()));
                        ui.add_sized([68.0, 18.0], egui::Label::new(RichText::new("Reale €").strong()));
                        ui.add_sized([82.0, 18.0], egui::Label::new(RichText::new("ROI R/A").strong()));
                        ui.add_sized([48.0, 18.0], egui::Label::new(RichText::new("R²").strong()));
                        ui.add_sized([48.0, 18.0], egui::Label::new(RichText::new("Brier").strong()));
                        ui.add_sized([mdl_col_w, 18.0], egui::Label::new(RichText::new(if selected_filter.is_some() { "Modello / Pesi" } else { "Modello" }).strong()));
                        ui.add_sized([102.0, 18.0], egui::Label::new(RichText::new("Aggiorna").strong()));
                    });
                    ui.separator();

                    let mut shown = 0usize;
                    for f in &res.folds {
                        let snap = resolve_fold_model_weights(f, selected_filter.as_deref());
                        let row_opt = match selected_filter.as_deref() {
                            None => Some((
                                f.test_races, f.wins, f.bets, f.expected_profit_eur, f.profit_eur,
                                f.roi_pct, f.expected_roi_pct, f.equity_shape_score, f.oos_brier,
                                snap.model_label.clone(), true,
                            )),
                            Some(key) => find_summary_by_key(&f.segment_stats, key).map(|s| {
                                let short_lbl = if snap.model_label == "Non addestrato" {
                                    "Non addestrato".into()
                                } else if snap.model_label.starts_with("Somma ") || snap.model_label.contains(" ipp.)") {
                                    snap.model_label.clone()
                                } else if !snap.model_label.is_empty() {
                                    let compact = snap.model_label.replace("Ippodromo", "Ipp.");
                                    if snap.weight_hash != 0 {
                                        format!("{compact} | T={:.2} M={:.2} e≥{:.0}% #{:06x}", snap.softmax_temp, snap.market_weight, snap.min_edge_pct, (snap.weight_hash as u32) & 0xFF_FFFF)
                                    } else {
                                        format!("{compact} | T={:.2} M={:.2} e≥{:.0}%", snap.softmax_temp, snap.market_weight, snap.min_edge_pct)
                                    }
                                } else if s.has_dedicated_model {
                                    "Dedicato".into()
                                } else {
                                    "Non addestrato".into()
                                };
                                (
                                    s.test_races, s.wins, s.bets, s.expected_profit_eur, s.profit_eur,
                                    s.roi_pct, s.expected_roi_pct, s.equity_shape_score, s.oos_brier, short_lbl, s.has_dedicated_model,
                                )
                            }),
                        };
                        let Some((g_cnt, wins, bets, ev_eur, prof_eur, roi_r, roi_e, r2, brier, mdl_txt, has_ded)) = row_opt else {
                            continue;
                        };
                        shown += 1;
                        let capped_end = cap_to_end(&f.test_end, effective_end);
                        let is_open = expanded_folds.contains(&f.fold_index);
                        let is_fold_sel = *selected_fold == Some(f.fold_index);
                        let tip_weights = format_weights_tooltip(&snap);
                        ui.horizontal(|ui| {
                            let sign = if is_open { "−" } else { "+" };
                            if ui.add_sized([26.0, 20.0], egui::Button::new(RichText::new(sign).strong())).clicked() {
                                if is_open {
                                    expanded_folds.remove(&f.fold_index);
                                } else {
                                    expanded_folds.insert(f.fold_index);
                                }
                            }
                            let prefix = if is_fold_sel { "● " } else { "" };
                            let txt = if f.is_today_window {
                                format!("{prefix}#{} ★", f.fold_index + 1)
                            } else {
                                format!("{prefix}#{}", f.fold_index + 1)
                            };
                            let f_col = if is_fold_sel || f.is_today_window { Color32::GOLD } else { Color32::WHITE };
                            if ui
                                .add_sized([54.0, 20.0], egui::SelectableLabel::new(is_fold_sel, RichText::new(txt).color(f_col).strong()))
                                .on_hover_text("Clicca per filtrare le statistiche a sinistra su questo fold")
                                .clicked()
                            {
                                *selected_fold = if is_fold_sel { None } else { Some(f.fold_index) };
                            }
                            ui.add_sized([156.0, 20.0], egui::Label::new(format!("{} / {}", f.test_start, f.test_end)));
                            ui.add_sized([42.0, 20.0], egui::Label::new(g_cnt.to_string()));
                            ui.add_sized([50.0, 20.0], egui::Label::new(format!("{wins}/{bets}")));
                            let e_c = if ev_eur >= 0.0 { Color32::from_rgb(90, 195, 255) } else { Color32::from_rgb(245, 145, 95) };
                            let r_c = if prof_eur >= 0.0 { Color32::LIGHT_GREEN } else { Color32::from_rgb(245, 110, 110) };
                            ui.add_sized([68.0, 20.0], egui::Label::new(RichText::new(format!("{ev_eur:+.1}")).color(e_c)));
                            ui.add_sized([68.0, 20.0], egui::Label::new(RichText::new(format!("{prof_eur:+.1}")).color(r_c).strong()));
                            ui.add_sized([82.0, 20.0], egui::Label::new(format!("{roi_r:+.0}/{roi_e:+.0}%")));
                            ui.add_sized([48.0, 20.0], egui::Label::new(RichText::new(format!("{r2:+.2}")).color(shape_color(r2))));
                            ui.add_sized([48.0, 20.0], egui::Label::new(format!("{brier:.3}")));
                            ui.add_sized([mdl_col_w, 20.0], egui::Label::new(RichText::new(&mdl_txt).color(model_badge_color(&mdl_txt, has_ded)).size(10.8)))
                                .on_hover_text(tip_weights);
                            ui.horizontal(|ui| {
                                if ui.add_enabled(!busy, egui::Button::new("↻ BT").small()).clicked() {
                                    cmd = Some(GuiCommand::SyncArchive { from_date: f.train_start.clone(), to_date: f.train_end.clone(), force_from_zero: true, concurrency: 8 });
                                }
                                if ui.add_enabled(!busy, egui::Button::new("↻ Test").small()).clicked() {
                                    cmd = Some(GuiCommand::SyncArchive { from_date: f.test_start.clone(), to_date: capped_end.to_string(), force_from_zero: true, concurrency: 8 });
                                }
                            });
                        });
                        if is_open {
                            let filtered_bets = filter_fold_bets(f, selected_filter.as_deref());
                            render_fold_expanded_inner(ui, f, &snap, &filtered_bets, r2, &filter_lbl, selected_filter.as_deref(), show_ev, draw_batch_equity);
                        }
                        ui.separator();
                    }
                    if shown == 0 {
                        ui.label(RichText::new("Nessun fold contiene dati per il filtro selezionato.").color(Color32::GRAY).italics());
                    }
                });
            });
    });
    cmd
}

/// Disegna il riquadro dedicato ai pesi specifici (12 skip neurali o 4 lineari + soglie) per un singolo ippodromo,
/// oppure un riepilogo informativo per le viste aggregate (`Paese/Disciplina` e `Unificato`).
fn render_fold_weights_card(ui: &mut egui::Ui, fold_index: usize, filter_lbl: &str, snap: &FoldWeightSnapshot) {
    if snap.model_label == "Non addestrato" {
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.label(
                RichText::new(format!(
                    "Batch #{} | {} | Non addestrato (nessuna puntata di fallback)",
                    fold_index + 1, filter_lbl
                ))
                .color(Color32::GRAY)
                .italics(),
            );
        });
        return;
    }
    if snap.model_label.starts_with("Somma ") || snap.model_label.contains(" ipp.)") || (snap.weight_hash == 0 && snap.skip_weights.is_empty() && snap.model_label.contains('/')) {
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.label(
                RichText::new(format!(
                    "Batch #{} | {} | {} | Fit totale: {} gare",
                    fold_index + 1, filter_lbl, snap.model_label, snap.fit_races
                ))
                .strong()
                .color(Color32::from_rgb(90, 195, 255)),
            );
            ui.label(
                RichText::new(format!(
                    "Aggregazione algebrica di {} — seleziona un singolo ippodromo a sinistra per vedere i suoi 16 pesi specifici e l'esito del Skill Gate.",
                    snap.model_label
                ))
                .size(11.0)
                .color(Color32::LIGHT_GRAY)
                .italics(),
            );
        });
        return;
    }
    egui::Frame::group(ui.style()).show(ui, |ui| {
        let hash_txt = if snap.weight_hash != 0 { format!("#{:08x}", snap.weight_hash as u32) } else { "-".into() };
        let gate_txt = if snap.skill_passed { "Skill OK" } else { "BLOCCATO" };
        ui.label(
            RichText::new(format!(
                "Pesi specifici — Batch #{} | {} | {} [{gate_txt} | ΔLL {:+.4}] | Hash: {hash_txt} | Fit: {} gare",
                fold_index + 1, filter_lbl, snap.model_label, snap.cal_ll_gain, snap.fit_races
            ))
            .strong()
            .color(model_badge_color(&snap.model_label, snap.has_neural)),
        );
        ui.label(
            RichText::new(format!(
                "T={:.2} | Mercato={:.2} | Edge {:+.1}–{:.0}%+{:.1}·lnQ | P {:.0}–{:.0}% | Quote {:.1}–{:.1} | Aggio≤{:.0}% | Max {}/corsa",
                snap.softmax_temp, snap.market_weight, snap.min_edge_pct, snap.max_edge_pct, snap.edge_odds_slope,
                snap.min_prob * 100.0, snap.max_prob * 100.0, snap.min_odds, snap.max_odds,
                snap.max_race_aggio_pct, snap.max_bets_per_race.max(1)
            ))
            .size(11.0)
            .color(Color32::LIGHT_GRAY),
        );
        if snap.skip_weights.len() == NN_FEATURE_NAMES.len() {
            let half = NN_FEATURE_NAMES.len() / 2;
            egui::Grid::new(("fold_skip_weights_grid", fold_index))
                .striped(true)
                .spacing([10.0, 1.0])
                .show(ui, |ui| {
                    for name in &NN_FEATURE_NAMES[..half] {
                        ui.label(RichText::new(*name).size(10.5).color(Color32::GRAY).strong());
                    }
                    ui.end_row();
                    for &v in &snap.skip_weights[..half] {
                        ui.label(RichText::new(format!("{v:+.3}")).monospace().size(10.5).color(weight_val_color(v)));
                    }
                    ui.end_row();
                    for name in &NN_FEATURE_NAMES[half..] {
                        ui.label(RichText::new(*name).size(10.5).color(Color32::GRAY).strong());
                    }
                    ui.end_row();
                    for &v in &snap.skip_weights[half..] {
                        ui.label(RichText::new(format!("{v:+.3}")).monospace().size(10.5).color(weight_val_color(v)));
                    }
                    ui.end_row();
                });
        } else if !snap.has_neural {
            ui.label(
                RichText::new(format!(
                    "Pesi lineari -> Form: {:.2} | Speed: {:.2} | Apt: {:.2} | Conn: {:.2}",
                    snap.linear_weights[0], snap.linear_weights[1], snap.linear_weights[2], snap.linear_weights[3]
                ))
                .monospace()
                .size(11.0),
            );
        } else {
            ui.label(
                RichText::new("Run salvato prima dell'estrazione dei 12 pesi skip: riesegui il WFO per popolarli.")
                    .size(10.5)
                    .color(Color32::GRAY)
                    .italics(),
            );
        }
    });
}

/// Disegna l'interno espanso (`+`) di un singolo fold coordinato al filtro attivo.
#[allow(clippy::too_many_arguments)]
fn render_fold_expanded_inner(
    ui: &mut egui::Ui,
    f: &WfoFoldSummary,
    snap: &FoldWeightSnapshot,
    bets: &[&WfoFoldBetDetail],
    shape_r2: f64,
    filter_lbl: &str,
    selected_filter: Option<&str>,
    show_ev: bool,
    draw_batch_equity: &impl Fn(&mut egui::Ui, &[&WfoFoldBetDetail], usize, f64, &str, bool),
) {
    ui.horizontal(|ui| {
        ui.add_space(18.0);
        egui::Frame::group(ui.style()).show(ui, |ui| {
            let agg_note = f.t2_avg_aggio_pct.map(|v| format!(" | Aggio t-2: {v:.1}%")).unwrap_or_default();
            ui.label(RichText::new(format!("Train: {} / {} ({} gare){agg_note}", f.train_start, f.train_end, f.train_races)).size(11.0).color(Color32::GRAY));
            render_fold_weights_card(ui, f.fold_index, filter_lbl, snap);
            ui.add_space(2.0);
            draw_batch_equity(ui, bets, f.fold_index, shape_r2, &format!("[{filter_lbl}]"), show_ev);

            if let Some(key) = selected_filter {
                if let Some(seg) = f.segment_stats.iter().find(|s| s.segment_key == key) {
                    if !seg.tracks.is_empty() {
                        ui.add_space(3.0);
                        ui.strong("Ippodromi nel batch:");
                        egui::Grid::new(("fold_tracks_grid", f.fold_index)).striped(true).spacing([8.0, 2.0]).show(ui, |ui| {
                            for h in ["Ippodromo", "Modello", "W/B", "EV €", "Reale €", "ROI", "R²", "Brier"] { ui.strong(h); }
                            ui.end_row();
                            for t in &seg.tracks {
                                let tn = t.track_name.as_deref().unwrap_or(t.track_code.as_deref().unwrap_or("-"));
                                ui.label(tn);
                                ui.label(RichText::new(&t.model_label).color(model_badge_color(&t.model_label, t.has_dedicated_model)).size(10.5));
                                ui.label(format!("{}/{}", t.wins, t.bets));
                                ui.label(format!("{:+.1}", t.expected_profit_eur));
                                let rc = if t.profit_eur >= 0.0 { Color32::LIGHT_GREEN } else { Color32::from_rgb(245, 110, 110) };
                                ui.label(RichText::new(format!("{:+.1}", t.profit_eur)).color(rc));
                                ui.label(format!("{:+.0}%", t.roi_pct));
                                ui.label(RichText::new(format!("{:+.2}", t.equity_shape_score)).color(shape_color(t.equity_shape_score)));
                                ui.label(format!("{:.3}", t.oos_brier));
                                ui.end_row();
                            }
                        });
                    }
                }
            }

            ui.add_space(3.0);
            ui.strong(format!("Puntate suggerite ({})", bets.len()));
            if bets.is_empty() {
                ui.label(RichText::new("Nessuna puntata nel batch per questo filtro.").color(Color32::GRAY).italics());
                return;
            }
            egui::ScrollArea::vertical().id_salt(("fold_bets_scroll", f.fold_index)).max_height(180.0).show(ui, |ui| {
                egui::Grid::new(("fold_bets_grid", f.fold_index)).striped(true).spacing([8.0, 2.0]).show(ui, |ui| {
                    for h in ["Data", "Ippodromo", "Disc.", "C.", "Cavallo", "Modello", "Q", "Prob%", "Edge%", "EV €", "Esito", "Reale €"] {
                        ui.strong(h);
                    }
                    ui.end_row();
                    for b in bets {
                        let horse_lbl = match b.saddle_number { Some(sn) => format!("#{sn} {}", b.horse_name), None => b.horse_name.clone() };
                        let (out_txt, out_col) = if b.won {
                            ("WIN 1°".to_string(), Color32::LIGHT_GREEN)
                        } else {
                            let p_lbl = b.actual_finish_pos.map(|p| format!("LOSS {p}°")).unwrap_or_else(|| "LOSS NP".into());
                            (p_lbl, Color32::from_rgb(245, 115, 115))
                        };
                        ui.label(&b.race_date);
                        ui.label(&b.track_name);
                        ui.label(b.discipline.short_label());
                        ui.label(format!("C{}", b.race_number));
                        ui.label(horse_lbl);
                        let mu = if b.model_used.is_empty() { "-" } else { b.model_used.as_str() };
                        ui.label(RichText::new(mu).color(model_badge_color(mu, mu.contains("Ipp") || mu.contains("Paese"))).size(10.5));
                        ui.label(format!("{:.2}", b.odds));
                        ui.label(format!("{:.1}%", b.prob_win_pct));
                        ui.label(format!("{:+.1}%", b.edge_pct));
                        ui.label(RichText::new(format!("{:+.2}", b.expected_profit_eur)).color(Color32::from_rgb(90, 195, 255)));
                        ui.label(RichText::new(out_txt).color(out_col).strong());
                        ui.label(RichText::new(format!("{:+.2}", b.profit_eur)).color(out_col).strong());
                        ui.end_row();
                    }
                });
            });
        });
    });
}
