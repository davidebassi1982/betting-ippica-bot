//! Scheda `Walk-Forward & Grafici`: rete neurale GPU (`wgpu`), selettore data, reset WFO e update batch.

use chrono::NaiveDate;
use eframe::egui::{self, Color32, RichText};
use egui_extras::{Column, DatePickerButton, TableBuilder};
use ippica_contracts::{
    compute_wfo_windows, known_countries, ArchiveOverview, Discipline, GuiCommand, ModelParams,
    RealBetPerformanceSummary, ScopeKind, SyncProgress, WfoConfig, WfoModelKind, WfoResult,
    WfoRunRecord,
};

/// Limita una data ISO al massimo alla data odierna.
fn cap_to_today<'a>(date: &'a str, today: &'a str) -> &'a str {
    if date > today { today } else { date }
}

/// Disegna la scheda Walk-Forward Optimization restituendo `(comando, toggle_pausa, richiesta_stop)`.
#[allow(clippy::too_many_arguments)]
pub fn render_wfo_tab(
    ui: &mut egui::Ui,
    cfg: &mut WfoConfig,
    start_input: &mut String,
    result: Option<&WfoResult>,
    history: &[WfoRunRecord],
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
    draw_charts: impl FnOnce(&mut egui::Ui, &WfoResult, &RealBetPerformanceSummary, &mut u8, &mut bool, &mut bool),
) -> (Option<GuiCommand>, bool, bool) {
    let mut cmd = None;
    let mut toggle_pause = false;
    let mut stop_req = false;
    ui.heading("Walk-Forward Optimization (Avanzamento in Avanti & Rete Neurale GPU)");

    let fallback_today = NaiveDate::parse_from_str(today_date, "%Y-%m-%d").unwrap_or_default();
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label("1° giorno WFO:");
            ui.add(egui::TextEdit::singleline(start_input).desired_width(92.0));
            let mut s_nd = NaiveDate::parse_from_str(start_input.trim(), "%Y-%m-%d").unwrap_or(fallback_today);
            if ui.add(DatePickerButton::new(&mut s_nd).id_salt("wfo_start_picker")).changed() {
                *start_input = s_nd.format("%Y-%m-%d").to_string();
            }
            if ui.button("Usa 1° giorno DB").clicked() {
                if let Some(ref oldest) = ov.oldest_race_date {
                    *start_input = oldest.clone();
                }
            }
            ui.separator();
            ui.label("Backtest (gg):");
            ui.add(egui::DragValue::new(&mut cfg.backtest_window_days).range(1..=1460));
            ui.label("Previsione (gg):");
            ui.add(egui::DragValue::new(&mut cfg.prediction_window_days).range(1..=365));
            ui.label("Stake €:");
            ui.add(egui::DragValue::new(&mut cfg.stake_eur).range(1.0..=1000.0).speed(1.0));
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Modello:");
            egui::ComboBox::from_id_salt("wfo_model_kind")
                .selected_text(match cfg.model_kind {
                    WfoModelKind::NeuralGpu => "Rete Neurale GPU (MLP)",
                    WfoModelKind::LinearGrid => "Griglia Lineare (CPU)",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut cfg.model_kind, WfoModelKind::NeuralGpu, "Rete Neurale GPU (MLP 8→32→1)");
                    ui.selectable_value(&mut cfg.model_kind, WfoModelKind::LinearGrid, "Griglia Lineare (CPU)");
                });
            if cfg.model_kind == WfoModelKind::NeuralGpu {
                ui.label("Epoche NN:");
                ui.add(egui::DragValue::new(&mut cfg.nn_epochs).range(20..=400));
            }
            ui.separator();
            ui.label("Paese:");
            let country_lbl = cfg.country.as_deref().unwrap_or("Tutti i paesi");
            egui::ComboBox::from_id_salt("wfo_country").selected_text(country_lbl).width(138.0).show_ui(ui, |ui| {
                if ui.selectable_value(&mut cfg.country, None, "Tutti i paesi").clicked() {
                    cfg.scope = ScopeKind::All;
                }
                for &c in known_countries() {
                    if ui.selectable_value(&mut cfg.country, Some(c.to_string()), c).clicked() {
                        cfg.scope = ScopeKind::All;
                    }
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
                let (p_lbl, p_col) = if wfo_paused {
                    ("Riprendi WFO", Color32::LIGHT_GREEN)
                } else {
                    ("Pausa WFO", Color32::GOLD)
                };
                if ui.button(RichText::new(p_lbl).color(p_col).strong()).clicked() {
                    toggle_pause = true;
                }
            }
            if ui.add_enabled(busy, egui::Button::new(RichText::new("STOP").color(Color32::RED).strong())).clicked() {
                stop_req = true;
            }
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
            ui.add_space(3.0);
            ui.add(
                egui::ProgressBar::new(frac)
                    .desired_width((ui.available_width() - 8.0).max(240.0))
                    .show_percentage()
                    .animate(wfo_running && !wfo_paused)
                    .text(text),
            );
        }
        let mode_badge = if active_params.neural_weights.is_some() {
            "[Rete Neurale GPU attiva]"
        } else {
            "[Modello Lineare attivo]"
        };
        ui.label(RichText::new(format!(
            "{mode_badge} Attivi oggi -> P.cal≥{:.0}% Edge≥{:+.1}% Q≤{:.1} | T={:.2} M={:.2} | Pesi lin.: F {:.2} S {:.2} A {:.2} C {:.2}",
            active_params.min_prob * 100.0, active_params.min_edge_pct, active_params.max_odds,
            active_params.softmax_temp, active_params.market_weight,
            active_params.w_form, active_params.w_speed_class, active_params.w_aptitude,
            active_params.w_connections
        )).size(11.0).color(Color32::GRAY));
    });

    let start_ref = if !start_input.trim().is_empty() { start_input.trim() } else { ov.oldest_race_date.as_deref().unwrap_or(today_date) };
    let preview_windows = compute_wfo_windows(start_ref, today_date, cfg.backtest_window_days, cfg.prediction_window_days);

    let Some(res) = result else {
        ui.add_space(6.0);
        ui.label("Anteprima Batch WFO in avanti (puoi aggiornare i dati dei singoli batch prima di eseguire):");
        if let (Some(first), Some(last)) = (preview_windows.first(), preview_windows.last()) {
            if ui.add_enabled(!busy, egui::Button::new("Aggiorna Dati di Tutti i Batch")).clicked() {
                cmd = Some(GuiCommand::SyncArchive {
                    from_date: first.train_start.clone(),
                    to_date: cap_to_today(&last.test_end, today_date).to_string(),
                    force_from_zero: true,
                    concurrency: 8,
                });
            }
        }
        TableBuilder::new(ui)
            .id_salt("wfo_preview_table")
            .striped(true)
            .max_scroll_height(260.0)
            .column(Column::exact(52.0)).column(Column::exact(195.0)).column(Column::exact(195.0)).column(Column::remainder().at_least(170.0))
            .header(22.0, |mut h| {
                for t in ["Batch", "Backtest [Train]", "Test [OOS]", "Aggiorna dati"] { h.col(|ui| { ui.strong(t); }); }
            })
            .body(|mut body| {
                for w in &preview_windows {
                    let capped_end = cap_to_today(&w.test_end, today_date);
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
            ui.separator();
            ui.label(format!("Storico run WFO salvati: {}", history.len()));
        }
        return (cmd, toggle_pause, stop_req);
    };

    ui.add_space(4.0);
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(format!(
                "Finestre in avanti da {} fino a {}: Ultimo Backtest [{} / {}] -> Test [{} / {}] | Fold: {}",
                res.data_start_date.as_deref().unwrap_or("-"), today_date,
                res.today_backtest_start, res.today_backtest_end,
                res.today_prediction_start, res.today_prediction_end, res.folds.len(),
            )).strong().color(Color32::from_rgb(120, 210, 255)));
            if let (Some(first), Some(last)) = (res.folds.first(), res.folds.last()) {
                if ui.add_enabled(!busy, egui::Button::new("Aggiorna Dati di Tutti i Batch")).clicked() {
                    cmd = Some(GuiCommand::SyncArchive {
                        from_date: first.train_start.clone(),
                        to_date: cap_to_today(&last.test_end, today_date).to_string(),
                        force_from_zero: true,
                        concurrency: 8,
                    });
                }
            }
        });
        if !res.compute_device.is_empty() {
            ui.label(RichText::new(format!("Motore di calcolo: {}", res.compute_device)).color(Color32::LIGHT_GREEN).strong().size(11.5));
        }
    });

    let m = &res.metrics;
    let p_col = if m.net_profit_eur >= 0.0 { Color32::LIGHT_GREEN } else { Color32::from_rgb(245, 110, 110) };
    let e_col = if m.expected_profit_eur >= 0.0 { Color32::from_rgb(90, 195, 255) } else { Color32::from_rgb(245, 145, 95) };
    let delta = m.net_profit_eur - m.expected_profit_eur;
    let d_col = if delta >= 0.0 { Color32::LIGHT_GREEN } else { Color32::from_rgb(245, 160, 90) };
    ui.horizontal_wrapped(|ui| {
        kpi_card(ui, "Profitto Reale", &format!("{:+.2} €", m.net_profit_eur), p_col);
        kpi_card(ui, "Profitto Atteso (EV)", &format!("{:+.2} €", m.expected_profit_eur), e_col);
        kpi_card(ui, "Scostamento (R−A)", &format!("{:+.2} €", delta), d_col);
        kpi_card(ui, "ROI Reale / Atteso", &format!("{:+.2}% / {:+.2}%", m.roi_pct, m.expected_roi_pct), p_col);
        kpi_card(ui, "Profit Factor", &m.profit_factor.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into()), Color32::WHITE);
        kpi_card(ui, "Sharpe (ann.)", &m.sharpe_annualized.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into()), Color32::WHITE);
        kpi_card(ui, "Sortino (ann.)", &m.sortino_annualized.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into()), Color32::WHITE);
        kpi_card(ui, "Max Drawdown", &format!("-{:.2} € ({:.1}%)", m.max_drawdown_eur, m.max_drawdown_pct), Color32::from_rgb(245, 130, 130));
        kpi_card(ui, "Calmar / Rec.", &m.calmar_ratio.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into()), Color32::WHITE);
        kpi_card(ui, "Win Rate", &format!("{:.1}% ({}/{})", m.win_rate_pct, m.total_wins, m.total_bets), Color32::GOLD);
        kpi_card(ui, "Expectancy/Bet", &format!("{:+.2} €", m.expectancy_per_bet_eur), p_col);
        kpi_card(ui, "Brier / LogLoss", &format!("{} / {}", m.oos_brier_score.map(|v| format!("{v:.3}")).unwrap_or_else(|| "-".into()), m.oos_log_loss.map(|v| format!("{v:.3}")).unwrap_or_else(|| "-".into())), Color32::LIGHT_BLUE);
    });

    ui.add_space(4.0);
    egui::Frame::group(ui.style()).show(ui, |ui| {
        let rm = &real_summary.metrics;
        ui.strong("Confronto diretto: Backtesting WFO (OOS) vs Puntate Reali (ippica_real_bets.db)");
        egui::Grid::new("wfo_vs_real_grid").striped(true).spacing([18.0, 3.0]).show(ui, |ui| {
            ui.strong("Metrica");
            ui.strong("Backtest WFO");
            ui.strong("Puntate Reali");
            ui.end_row();
            ui.label("Scommesse liquidate");
            ui.label(format!("{} ({} win)", m.total_bets, m.total_wins));
            ui.label(format!("{} ({} win, {} in attesa)", rm.settled_bets, rm.won_bets, rm.pending_bets));
            ui.end_row();
            ui.label("Stake €");
            ui.label(format!("{:.2} €", m.total_stake_eur));
            ui.label(format!("{:.2} €", rm.settled_stake_eur));
            ui.end_row();
            ui.label("Profitto Reale / EV");
            ui.label(format!("{:+.2} € / {:+.2} €", m.net_profit_eur, m.expected_profit_eur));
            ui.label(format!("{:+.2} € / {:+.2} €", rm.net_profit_eur, rm.expected_profit_eur));
            ui.end_row();
            ui.label("ROI Reale / Atteso");
            ui.label(format!("{:+.2}% / {:+.2}%", m.roi_pct, m.expected_roi_pct));
            ui.label(format!("{:+.2}% / {:+.2}%", rm.roi_pct, rm.expected_roi_pct));
            ui.end_row();
            ui.label("Profit Factor / Max DD");
            ui.label(format!("{} / -{:.2} €", m.profit_factor.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into()), m.max_drawdown_eur));
            ui.label(format!("{} / -{:.2} €", rm.profit_factor.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into()), rm.max_drawdown_eur));
            ui.end_row();
        });
    });

    ui.add_space(4.0);
    draw_charts(ui, res, real_summary, chart_mode, show_ev_line, show_real_line);

    ui.separator();
    ui.strong("Dettaglio Fold Walk-Forward (in avanti dal 1° giorno alla finestra odierna)");
    let table_h = (ui.available_height() - 8.0).max(145.0);
    TableBuilder::new(ui)
        .id_salt("wfo_folds_table")
        .striped(true)
        .max_scroll_height(table_h)
        .column(Column::exact(46.0)).column(Column::exact(168.0)).column(Column::exact(168.0))
        .column(Column::exact(44.0)).column(Column::exact(56.0)).column(Column::exact(78.0))
        .column(Column::exact(78.0)).column(Column::exact(94.0)).column(Column::exact(54.0)).column(Column::exact(112.0))
        .column(Column::remainder().at_least(108.0))
        .header(22.0, |mut h| {
            for t in ["Fold", "Backtest [Train]", "Test [OOS]", "Gare", "Bets", "Atteso (EV)", "Reale", "ROI R/A", "Brier", "Modello", "Aggiorna"] { h.col(|ui| { ui.strong(t); }); }
        })
        .body(|mut body| {
            for f in &res.folds {
                let capped_end = cap_to_today(&f.test_end, today_date);
                body.row(22.0, |mut row| {
                    row.col(|ui| {
                        let txt = if f.is_today_window { format!("#{} ★", f.fold_index + 1) } else { format!("#{}", f.fold_index + 1) };
                        ui.label(RichText::new(txt).color(if f.is_today_window { Color32::GOLD } else { Color32::WHITE }));
                    });
                    row.col(|ui| { ui.label(format!("{} / {}", f.train_start, f.train_end)); });
                    row.col(|ui| { ui.label(format!("{} / {}", f.test_start, f.test_end)); });
                    row.col(|ui| { ui.label(f.test_races.to_string()); });
                    row.col(|ui| { ui.label(format!("{}/{}", f.wins, f.bets)); });
                    row.col(|ui| {
                        let c = if f.expected_profit_eur >= 0.0 { Color32::from_rgb(90, 195, 255) } else { Color32::from_rgb(245, 145, 95) };
                        ui.label(RichText::new(format!("{:+.2} €", f.expected_profit_eur)).color(c));
                    });
                    row.col(|ui| {
                        let c = if f.profit_eur >= 0.0 { Color32::LIGHT_GREEN } else { Color32::from_rgb(245, 110, 110) };
                        ui.label(RichText::new(format!("{:+.2} €", f.profit_eur)).color(c));
                    });
                    row.col(|ui| { ui.label(format!("{:+.1}/{:+.1}%", f.roi_pct, f.expected_roi_pct)); });
                    row.col(|ui| { ui.label(format!("{:.3}", f.oos_brier)); });
                    row.col(|ui| {
                        if f.params.neural_weights.is_some() {
                            ui.label(RichText::new(format!("NN T={:.2} M={:.2} e≥{:.0}%", f.params.softmax_temp, f.params.market_weight, f.params.min_edge_pct)).color(Color32::LIGHT_GREEN));
                        } else {
                            ui.label(format!("{:.2}/{:.2}/{:.2}/{:.2}", f.params.w_form, f.params.w_speed_class, f.params.w_aptitude, f.params.w_connections));
                        }
                    });
                    row.col(|ui| {
                        ui.horizontal(|ui| {
                            if ui.add_enabled(!busy, egui::Button::new("↻ BT")).clicked() {
                                cmd = Some(GuiCommand::SyncArchive { from_date: f.train_start.clone(), to_date: f.train_end.clone(), force_from_zero: true, concurrency: 8 });
                            }
                            if ui.add_enabled(!busy, egui::Button::new("↻ Test")).clicked() {
                                cmd = Some(GuiCommand::SyncArchive { from_date: f.test_start.clone(), to_date: capped_end.to_string(), force_from_zero: true, concurrency: 8 });
                            }
                        });
                    });
                });
            }
        });
    (cmd, toggle_pause, stop_req)
}

/// Riquadro compatto di un indicatore tecnico di profittabilità.
fn kpi_card(ui: &mut egui::Ui, label: &str, value: &str, color: Color32) {
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.set_min_width(120.0);
        ui.label(RichText::new(label).size(10.5).color(Color32::GRAY));
        ui.label(RichText::new(value).size(13.0).strong().color(color));
    });
}
