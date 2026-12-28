//! Scheda `Walk-Forward & Grafici` compattata in **3 sezioni verticali ridimensionabili**:
//! 1) Parametri, progresso e KPI | 2) Grafici vettoriali | 3) Statistiche espandibili (sx) ↔ Fold coordinati (dx).

use chrono::NaiveDate;
use eframe::egui::{self, Color32, RichText};
use egui_extras::{Column, DatePickerButton, TableBuilder};
use ippica_contracts::{
    compute_wfo_windows, known_countries, ArchiveOverview, BetMarketKind, Discipline, GuiCommand,
    ModelParams, RealBetPerformanceSummary, ScopeKind, StakingMode, SyncProgress, WfoConfig,
    WfoModelKind, WfoResult, WfoRunRecord,
};
use std::collections::HashSet;

/// Limita una data ISO al massimo alla data finale effettiva (`effective_end`).
fn cap_to_end<'a>(date: &'a str, max_end: &'a str) -> &'a str {
    if date > max_end { max_end } else { date }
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

/// Disegna la scheda Walk-Forward Optimization in 3 sezioni ridimensionabili restituendo `(comando, toggle_pausa, stop)`.
#[allow(clippy::too_many_arguments)]
pub fn render_wfo_tab(
    ui: &mut egui::Ui,
    cfg: &mut WfoConfig,
    start_input: &mut String,
    result: Option<&WfoResult>,
    history: &[WfoRunRecord],
    expanded_segments: &mut HashSet<String>,
    expanded_folds: &mut HashSet<usize>,
    selected_segment: &mut Option<String>,
    selected_fold: &mut Option<usize>,
    real_summary: &RealBetPerformanceSummary,
    ov: &ArchiveOverview,
    active_params: &ModelParams,
    chart_mode: &mut u8,
    show_ev_line: &mut bool,
    show_real_line: &mut bool,
    busy: bool,
    wfo_running: bool,
    wfo_paused: bool,
    progress: Option<&SyncProgress>,
    today_date: &str,
    draw_charts: impl FnOnce(&mut egui::Ui, &WfoResult, &RealBetPerformanceSummary, &mut Option<String>, &mut u8, &mut bool, &mut bool, f32),
    render_stats_and_folds: impl FnOnce(&mut egui::Ui, &WfoResult, &mut HashSet<String>, &mut HashSet<usize>, &mut Option<String>, &mut Option<usize>, bool, &str, bool) -> Option<GuiCommand>,
) -> (Option<GuiCommand>, bool, bool) {
    let mut cmd = None;
    let mut toggle_pause = false;
    let mut stop_req = false;
    let avail_h = ui.available_height().max(420.0);
    let mut sec1_h = load_panel_h(ui.ctx(), "wfo_sec1_h", 215.0).clamp(95.0, 460.0);
    let mut sec2_h = load_panel_h(ui.ctx(), "wfo_sec2_h", (avail_h * 0.36).clamp(210.0, 320.0))
        .clamp(140.0, (avail_h - sec1_h - 140.0).max(160.0));

    let fallback_today = NaiveDate::parse_from_str(today_date, "%Y-%m-%d").unwrap_or_default();
    let effective_end = ov
        .newest_race_date
        .as_deref()
        .filter(|&d| d > today_date)
        .unwrap_or(today_date);

    // ===== SEZIONE 1: Controlli, progresso, motore e KPI =====
    ui.allocate_ui(egui::vec2(ui.available_width(), sec1_h), |ui| {
        ui.set_min_height(sec1_h);
        ui.set_max_height(sec1_h);
        egui::ScrollArea::vertical().id_salt("wfo_sec1_scroll").auto_shrink([false, false]).show(ui, |ui| {
            ui.heading("Walk-Forward Optimization (Modello indipendente per Ippodromo, Shape Equity & Multi-Bet)");
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label("1° giorno WFO:");
                    ui.add(egui::TextEdit::singleline(start_input).desired_width(92.0));
                    let mut s_nd = NaiveDate::parse_from_str(start_input.trim(), "%Y-%m-%d").unwrap_or(fallback_today);
                    if ui.add(DatePickerButton::new(&mut s_nd).id_salt("wfo_start_picker")).changed() {
                        *start_input = s_nd.format("%Y-%m-%d").to_string();
                    }
                    if ui.button("Usa 1° giorno DB").clicked() {
                        if let Some(ref oldest) = ov.oldest_race_date { *start_input = oldest.clone(); }
                    }
                    ui.separator();
                    ui.label("Backtest (gg):");
                    ui.add(egui::DragValue::new(&mut cfg.backtest_window_days).range(1..=1460));
                    ui.label("Previsione (gg):");
                    ui.add(egui::DragValue::new(&mut cfg.prediction_window_days).range(1..=365));
                    ui.label("Stake €:");
                    ui.add(egui::DragValue::new(&mut cfg.stake_eur).range(1.0..=1000.0).speed(1.0));
                    ui.label("Max Bet/Corsa:");
                    ui.add(egui::DragValue::new(&mut cfg.max_bets_per_race).range(1..=10));
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label("Modello:");
                    egui::ComboBox::from_id_salt("wfo_model_kind")
                        .selected_text(match cfg.model_kind {
                            WfoModelKind::NeuralGpu => "Rete Neurale GPU (SA16/Lin16 per Ippodromo)",
                            WfoModelKind::LinearGrid => "Griglia Lineare (CPU per Ippodromo)",
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut cfg.model_kind, WfoModelKind::NeuralGpu, "Rete Neurale GPU (SA16/Lin16 per Ippodromo)");
                            ui.selectable_value(&mut cfg.model_kind, WfoModelKind::LinearGrid, "Griglia Lineare (CPU per Ippodromo)");
                        });
                    if cfg.model_kind == WfoModelKind::NeuralGpu {
                        ui.label("Epoche NN:");
                        ui.add(egui::DragValue::new(&mut cfg.nn_epochs).range(20..=400));
                    }
                    ui.label("Max Mercato:");
                    ui.add(egui::DragValue::new(&mut cfg.max_market_weight).range(0.0..=0.98).speed(0.02).fixed_decimals(2));
                    ui.separator();
                    ui.label("Paese:");
                    let country_lbl = cfg.country.as_deref().unwrap_or("Tutti i paesi");
                    egui::ComboBox::from_id_salt("wfo_country").selected_text(country_lbl).width(134.0).show_ui(ui, |ui| {
                        if ui.selectable_value(&mut cfg.country, None, "Tutti i paesi").clicked() { cfg.scope = ScopeKind::All; }
                        for &c in known_countries() {
                            if ui.selectable_value(&mut cfg.country, Some(c.to_string()), c).clicked() { cfg.scope = ScopeKind::All; }
                        }
                    });
                    ui.label("Disc.:");
                    egui::ComboBox::from_id_salt("wfo_disc")
                        .selected_text(cfg.discipline.map(|d| d.label()).unwrap_or("Tutte"))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut cfg.discipline, None, "Tutte");
                            ui.selectable_value(&mut cfg.discipline, Some(Discipline::Trotto), "Trotto");
                            ui.selectable_value(&mut cfg.discipline, Some(Discipline::Galoppo), "Galoppo");
                        });
                    ui.checkbox(&mut cfg.only_value_bets, "Solo Value");
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label("Mercato:");
                    egui::ComboBox::from_id_salt("wfo_market_kind")
                        .selected_text(cfg.bet_market.label())
                        .width(86.0)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut cfg.bet_market, BetMarketKind::Win, "Vincente");
                            ui.selectable_value(&mut cfg.bet_market, BetMarketKind::Place, "Piazzato");
                        });
                    ui.label("Staking:");
                    egui::ComboBox::from_id_salt("wfo_staking_mode")
                        .selected_text(cfg.staking_mode.label())
                        .width(96.0)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut cfg.staking_mode, StakingMode::Flat, "Fisso");
                            ui.selectable_value(&mut cfg.staking_mode, StakingMode::FractionalKelly, "Kelly Fraz.");
                        });
                    if cfg.staking_mode == StakingMode::FractionalKelly {
                        ui.label("Kelly:");
                        ui.add(egui::DragValue::new(&mut cfg.kelly_fraction).range(0.05..=0.50).speed(0.01).fixed_decimals(2));
                    }
                    ui.label("Slope Q:");
                    ui.add(egui::DragValue::new(&mut cfg.edge_odds_slope).range(0.0..=30.0).speed(0.5).fixed_decimals(1));
                    ui.checkbox(&mut cfg.enable_skill_gate, "Gate Skill");
                    ui.checkbox(&mut cfg.enable_causal_blacklist, "Blacklist OOS");
                    if cfg.bet_market == BetMarketKind::Place {
                        ui.checkbox(&mut cfg.only_real_place_payouts, "Solo payout reali")
                            .on_hover_text("Limita il WFO Piazzato alle sole corse in cui tutti i piazzati hanno il payout ufficiale SNAI (esclude stime sintetiche estere)");
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label("Min gare fit:");
                    ui.add(egui::DragValue::new(&mut cfg.min_fit_races).range(3..=200));
                    let sa_only = cfg.min_fit_races >= 40;
                    let sa_txt = if sa_only { RichText::new("Solo SA16 ✓").color(Color32::LIGHT_GREEN).strong() } else { RichText::new("Solo SA16 (≥40)") };
                    if ui.button(sa_txt).on_hover_text("Alterna tra 40 gare minime (solo SA16) e 5 gare (SA16 + Lin16)").clicked() {
                        cfg.min_fit_races = if sa_only { 5 } else { 40 };
                    }
                    ui.separator();
                    ui.label("Max P%:");
                    ui.add(egui::DragValue::new(&mut cfg.max_prob_pct).range(15.0..=100.0).speed(1.0).fixed_decimals(0).suffix("%"))
                        .on_hover_text("Tetto superiore alla probabilità stimata per evitare puntate overconfident sui favoriti");
                    ui.label("Max Edge%:");
                    ui.add(egui::DragValue::new(&mut cfg.max_edge_pct).range(10.0..=500.0).speed(2.0).fixed_decimals(0).suffix("%"))
                        .on_hover_text("Tetto superiore all'edge stimato per filtrare outlier di modello");
                    ui.separator();
                    if ui.button(RichText::new("Preset Place Top (120/20)").color(Color32::from_rgb(90, 195, 255)).strong())
                        .on_hover_text("Vincitore assoluto sweep (S3_P6_1bet_ep100: +22.68% ROI, H1/H2 +22.7%, Sharpe 2.32): Piazzato, 120/20 gg, Solo SA16 (≥40), 1 bet/corsa, Max P 30%, Max Edge 80%, Slope Q 6.0, Max Mercato 0.90, Fisso, Gate Skill ON, Blacklist OOS OFF, 100 epoche")
                        .clicked()
                    {
                        cfg.bet_market = BetMarketKind::Place;
                        cfg.backtest_window_days = 120;
                        cfg.prediction_window_days = 20;
                        cfg.min_fit_races = 40;
                        cfg.max_bets_per_race = 1;
                        cfg.max_prob_pct = 30.0;
                        cfg.max_edge_pct = 80.0;
                        cfg.edge_odds_slope = 6.0;
                        cfg.max_market_weight = 0.90;
                        cfg.staking_mode = StakingMode::Flat;
                        cfg.enable_skill_gate = true;
                        cfg.enable_causal_blacklist = false;
                        cfg.nn_epochs = 100;
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    if ui.add_enabled(!busy, egui::Button::new("Esegui Walk-Forward Optimization")).clicked() {
                        cfg.today_date = today_date.to_string();
                        cfg.start_date = (!start_input.trim().is_empty()).then(|| start_input.trim().to_string());
                        cmd = Some(GuiCommand::RunWfo { config: cfg.clone() });
                    }
                    if let Some(res) = result {
                        if ui.add_enabled(!busy, egui::Button::new("Applica Parametri Ottimali a Oggi")).clicked() {
                            cmd = Some(GuiCommand::ApplyParamsToToday {
                                params: res.recommended_today_params.clone(),
                                date: today_date.to_string(),
                            });
                        }
                    }
                    if ui.add_enabled(!busy, egui::Button::new(RichText::new("Reset WFO").color(Color32::from_rgb(245, 160, 90)).strong())).clicked() {
                        cmd = Some(GuiCommand::ResetWfo);
                    }
                    if wfo_running {
                        let (p_lbl, p_col) = if wfo_paused { ("Riprendi WFO", Color32::LIGHT_GREEN) } else { ("Pausa WFO", Color32::GOLD) };
                        if ui.button(RichText::new(p_lbl).color(p_col).strong()).clicked() { toggle_pause = true; }
                    }
                    if ui.add_enabled(busy, egui::Button::new(RichText::new("STOP").color(Color32::RED).strong())).clicked() { stop_req = true; }
                });
                if wfo_running || progress.map(|p| p.stage == "wfo").unwrap_or(false) {
                    let (frac, text) = match progress.filter(|p| p.stage == "wfo") {
                        Some(p) => {
                            let f = if p.total > 0 { p.done as f32 / p.total as f32 } else { 0.0 };
                            let prefix = if wfo_paused { "[IN PAUSA] " } else { "" };
                            (f.clamp(0.0, 1.0), format!("{prefix}{}", p.message))
                        }
                        None => (0.0, if wfo_paused { "WFO in pausa...".into() } else { "Preparazione WFO...".into() }),
                    };
                    ui.add_space(2.0);
                    ui.add(egui::ProgressBar::new(frac).desired_width((ui.available_width() - 8.0).max(240.0)).show_percentage().animate(wfo_running && !wfo_paused).text(text));
                }
                let mode_badge = if active_params.has_compatible_neural() {
                    "[SA16/Lin16 GPU per Ippodromo]"
                } else {
                    "[Modello Lineare per Ippodromo]"
                };
                let active_trks = active_params.track_models.values().filter(|t| t.skill_passed).count();
                ui.label(RichText::new(format!(
                    "{mode_badge} Ippodromi attivi: {active_trks}/{} | {} / {} | Max {}/corsa",
                    active_params.track_models.len(),
                    cfg.bet_market.label(),
                    cfg.staking_mode.label(),
                    active_params.max_bets_per_race.max(1),
                )).size(11.0).color(Color32::GRAY));
            });

            if let Some(res) = result {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(format!(
                        "Finestre: {} / {} | Ultimo BT [{} / {}] -> Test [{} / {}] | Fold: {} | Ippodromi addestrati: {}",
                        res.data_start_date.as_deref().unwrap_or("-"), today_date,
                        res.today_backtest_start, res.today_backtest_end,
                        res.today_prediction_start, res.today_prediction_end,
                        res.folds.len(),
                        res.recommended_today_params.track_models.len(),
                    )).strong().color(Color32::from_rgb(120, 210, 255)).size(11.5));
                    if let (Some(first), Some(last)) = (res.folds.first(), res.folds.last()) {
                        if ui.add_enabled(!busy, egui::Button::new("Aggiorna Tutti i Batch").small()).clicked() {
                            cmd = Some(GuiCommand::SyncArchive {
                                from_date: first.train_start.clone(),
                                to_date: cap_to_end(&last.test_end, effective_end).to_string(),
                                force_from_zero: true, concurrency: 8,
                            });
                        }
                    }
                    if !res.compute_device.is_empty() {
                        ui.label(RichText::new(&res.compute_device).color(Color32::LIGHT_GREEN).size(11.0));
                    }
                });

                let m = &res.metrics;
                let p_col = if m.net_profit_eur >= 0.0 { Color32::LIGHT_GREEN } else { Color32::from_rgb(245, 110, 110) };
                let e_col = if m.expected_profit_eur >= 0.0 { Color32::from_rgb(90, 195, 255) } else { Color32::from_rgb(245, 145, 95) };
                let delta = m.net_profit_eur - m.expected_profit_eur;
                let d_col = if delta >= 0.0 { Color32::LIGHT_GREEN } else { Color32::from_rgb(245, 160, 90) };
                let s_col = if m.equity_shape_score >= 0.50 { Color32::LIGHT_GREEN } else if m.equity_shape_score >= 0.0 { Color32::GOLD } else { Color32::from_rgb(245, 115, 115) };
                ui.horizontal_wrapped(|ui| {
                    kpi_card(ui, "Profitto Reale", &format!("{:+.2} €", m.net_profit_eur), p_col);
                    kpi_card(ui, "Profitto Atteso (EV)", &format!("{:+.2} €", m.expected_profit_eur), e_col);
                    kpi_card(ui, "Scostamento (R−A)", &format!("{:+.2} €", delta), d_col);
                    kpi_card(ui, "ROI Reale / Atteso", &format!("{:+.2}% / {:+.2}%", m.roi_pct, m.expected_roi_pct), p_col);
                    kpi_card(ui, "Shape Equity (R²)", &format!("{:+.2}", m.equity_shape_score), s_col);
                    kpi_card(ui, "Profit Factor", &m.profit_factor.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into()), Color32::WHITE);
                    kpi_card(ui, "Sharpe / Sortino", &format!("{} / {}", m.sharpe_annualized.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into()), m.sortino_annualized.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into())), Color32::WHITE);
                    kpi_card(ui, "Max Drawdown", &format!("-{:.2} € ({:.1}%)", m.max_drawdown_eur, m.max_drawdown_pct), Color32::from_rgb(245, 130, 130));
                    kpi_card(ui, "Win Rate", &format!("{:.1}% ({}/{})", m.win_rate_pct, m.total_wins, m.total_bets), Color32::GOLD);
                    kpi_card(ui, "Brier / LogLoss", &format!("{} / {}", m.oos_brier_score.map(|v| format!("{v:.3}")).unwrap_or_else(|| "-".into()), m.oos_log_loss.map(|v| format!("{v:.3}")).unwrap_or_else(|| "-".into())), Color32::LIGHT_BLUE);
                });
            }
        });
    });

    v_splitter(ui, "wfo_sec1_h", &mut sec1_h, 95.0, 460.0);

    let Some(res) = result else {
        let start_ref = if !start_input.trim().is_empty() { start_input.trim() } else { ov.oldest_race_date.as_deref().unwrap_or(today_date) };
        let preview_windows = compute_wfo_windows(start_ref, effective_end, cfg.backtest_window_days, cfg.prediction_window_days);
        ui.label("Anteprima Batch WFO in avanti (puoi aggiornare i dati dei singoli batch prima di eseguire):");
        if let (Some(first), Some(last)) = (preview_windows.first(), preview_windows.last()) {
            if ui.add_enabled(!busy, egui::Button::new("Aggiorna Dati di Tutti i Batch")).clicked() {
                cmd = Some(GuiCommand::SyncArchive {
                    from_date: first.train_start.clone(),
                    to_date: cap_to_end(&last.test_end, effective_end).to_string(),
                    force_from_zero: true, concurrency: 8,
                });
            }
        }
        let preview_h = (ui.available_height() - 28.0).max(100.0);
        TableBuilder::new(ui)
            .id_salt("wfo_preview_table")
            .striped(true)
            .max_scroll_height(preview_h)
            .column(Column::exact(52.0)).column(Column::exact(195.0)).column(Column::exact(195.0)).column(Column::remainder().at_least(170.0))
            .header(22.0, |mut h| {
                for t in ["Batch", "Backtest [Train]", "Test [OOS]", "Aggiorna dati"] { h.col(|ui| { ui.strong(t); }); }
            })
            .body(|mut body| {
                for w in &preview_windows {
                    let capped_end = cap_to_end(&w.test_end, effective_end);
                    body.row(22.0, |mut row| {
                        row.col(|ui| { ui.label(if w.contains_today { format!("#{} ★", w.index + 1) } else { format!("#{}", w.index + 1) }); });
                        row.col(|ui| { ui.label(format!("{} / {}", w.train_start, w.train_end)); });
                        row.col(|ui| { ui.label(format!("{} / {}", w.test_start, capped_end)); });
                        row.col(|ui| {
                            ui.horizontal(|ui| {
                                if ui.add_enabled(!busy, egui::Button::new("↻ BT")).clicked() {
                                    cmd = Some(GuiCommand::SyncArchive { from_date: w.train_start.clone(), to_date: w.train_end.clone(), force_from_zero: true, concurrency: 8 });
                                }
                                if ui.add_enabled(!busy, egui::Button::new("↻ Test")).clicked() {
                                    cmd = Some(GuiCommand::SyncArchive { from_date: w.test_start.clone(), to_date: capped_end.to_string(), force_from_zero: true, concurrency: 8 });
                                }
                            });
                        });
                    });
                }
            });
        if !history.is_empty() {
            ui.label(format!("Storico run WFO salvati: {}", history.len()));
        }
        return (cmd, toggle_pause, stop_req);
    };

    // ===== SEZIONE 2: Grafici vettoriali (ridimensionabile) =====
    ui.allocate_ui(egui::vec2(ui.available_width(), sec2_h), |ui| {
        ui.set_min_height(sec2_h);
        ui.set_max_height(sec2_h);
        draw_charts(ui, res, real_summary, selected_segment, chart_mode, show_ev_line, show_real_line, sec2_h);
    });

    v_splitter(ui, "wfo_sec2_h", &mut sec2_h, 140.0, (avail_h - sec1_h - 120.0).max(160.0));

    // ===== SEZIONE 3: Statistiche espandibili (sx) ↔ Fold coordinati (dx) =====
    if let Some(c) = render_stats_and_folds(
        ui, res, expanded_segments, expanded_folds, selected_segment, selected_fold, *show_ev_line, effective_end, busy,
    ) {
        cmd = Some(c);
    }

    (cmd, toggle_pause, stop_req)
}

/// Riquadro compatto di un indicatore tecnico di profittabilità.
fn kpi_card(ui: &mut egui::Ui, label: &str, value: &str, color: Color32) {
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.set_min_width(114.0);
        ui.label(RichText::new(label).size(10.0).color(Color32::GRAY));
        ui.label(RichText::new(value).size(12.5).strong().color(color));
    });
}
