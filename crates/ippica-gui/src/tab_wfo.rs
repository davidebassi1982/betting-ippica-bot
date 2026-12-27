//! Scheda `Walk-Forward & Grafici` con finestre in avanti dal 1° giorno di dati e tasti di update batch.

use eframe::egui::{self, Color32, RichText};
use egui_extras::{Column, TableBuilder};
use ippica_contracts::{
    compute_wfo_windows, ArchiveOverview, Discipline, GuiCommand, ModelParams, ScopeKind,
    WfoConfig, WfoResult, WfoRunRecord,
};

/// Limita una data ISO al massimo alla data odierna.
fn cap_to_today<'a>(date: &'a str, today: &'a str) -> &'a str {
    if date > today { today } else { date }
}

/// Disegna la scheda Walk-Forward Optimization restituendo `(comando, richiesta_stop)`.
#[allow(clippy::too_many_arguments)]
pub fn render_wfo_tab(
    ui: &mut egui::Ui,
    cfg: &mut WfoConfig,
    start_input: &mut String,
    result: Option<&WfoResult>,
    history: &[WfoRunRecord],
    ov: &ArchiveOverview,
    active_params: &ModelParams,
    chart_mode: &mut u8,
    busy: bool,
    today_date: &str,
    draw_charts: impl FnOnce(&mut egui::Ui, &WfoResult, &mut u8),
) -> (Option<GuiCommand>, bool) {
    let mut cmd = None;
    let mut stop_req = false;
    ui.heading("Walk-Forward Optimization (Avanzamento in Avanti dal 1° Giorno di Dati)");

    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label("1° giorno WFO:");
            ui.add(egui::TextEdit::singleline(start_input).desired_width(96.0));
            if ui.button("Usa 1° giorno DB").clicked() {
                if let Some(ref oldest) = ov.oldest_race_date {
                    *start_input = oldest.clone();
                }
            }
            ui.separator();
            ui.label("Finestra Backtest (gg):");
            ui.add(egui::DragValue::new(&mut cfg.backtest_window_days).range(1..=1460));
            ui.label("Finestra Previsione (gg):");
            ui.add(egui::DragValue::new(&mut cfg.prediction_window_days).range(1..=365));
            ui.label("Stake €:");
            ui.add(egui::DragValue::new(&mut cfg.stake_eur).range(1.0..=1000.0).speed(1.0));
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Ambito:");
            egui::ComboBox::from_id_salt("wfo_scope").selected_text(format!("{:?}", cfg.scope)).show_ui(ui, |ui| {
                ui.selectable_value(&mut cfg.scope, ScopeKind::All, "Tutte");
                ui.selectable_value(&mut cfg.scope, ScopeKind::Italia, "Italia");
                ui.selectable_value(&mut cfg.scope, ScopeKind::Estero, "Estero");
            });
            ui.label("Disciplina:");
            egui::ComboBox::from_id_salt("wfo_disc")
                .selected_text(cfg.discipline.map(|d| d.label()).unwrap_or("Tutte"))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut cfg.discipline, None, "Tutte");
                    ui.selectable_value(&mut cfg.discipline, Some(Discipline::Trotto), "Trotto");
                    ui.selectable_value(&mut cfg.discipline, Some(Discipline::Galoppo), "Galoppo");
                });
            ui.checkbox(&mut cfg.only_value_bets, "Solo Value Bets");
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
            if ui.add_enabled(busy, egui::Button::new(RichText::new("STOP Sync").color(Color32::RED).strong())).clicked() {
                stop_req = true;
            }
        });
        ui.label(RichText::new(format!(
            "Attivi oggi -> Form {:.2} | Speed {:.2} | Apt {:.2} | Conn {:.2} | Mkt {:.2} | Temp {:.2} | P.stat≥{:.0}% Edge≥{:+.1}% Q≤{:.1}",
            active_params.w_form, active_params.w_speed_class, active_params.w_aptitude,
            active_params.w_connections, active_params.market_weight, active_params.softmax_temp,
            active_params.min_prob * 100.0, active_params.min_edge_pct, active_params.max_odds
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
            .column(Column::exact(52.0))
            .column(Column::exact(175.0))
            .column(Column::exact(175.0))
            .column(Column::remainder().at_least(170.0))
            .header(22.0, |mut h| {
                for t in ["Batch", "Backtest [Train]", "Test [OOS]", "Aggiorna dati"] { h.col(|ui| { ui.strong(t); }); }
            })
            .body(|mut body| {
                for w in &preview_windows {
                    let capped_end = cap_to_today(&w.test_end, today_date);
                    body.row(22.0, |mut row| {
                        row.col(|ui| { ui.label(if w.contains_today { format!("#{} ★", w.index + 1) } else { format!("#{}", w.index + 1) }); });
                        row.col(|ui| { ui.label(format!("{}..{}", w.train_start, w.train_end)); });
                        row.col(|ui| { ui.label(format!("{}..{}", w.test_start, capped_end)); });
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
        return (cmd, stop_req);
    };

    ui.add_space(4.0);
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(format!(
                "Finestre in avanti da {} fino a {}: Ultimo Backtest [{} .. {}] -> Test [{} .. {}] | Fold: {}",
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
    });

    let m = &res.metrics;
    let p_col = if m.net_profit_eur >= 0.0 { Color32::LIGHT_GREEN } else { Color32::from_rgb(245, 110, 110) };
    ui.horizontal_wrapped(|ui| {
        kpi_card(ui, "Profitto Netto", &format!("{:+.2} €", m.net_profit_eur), p_col);
        kpi_card(ui, "ROI %", &format!("{:+.2}%", m.roi_pct), p_col);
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
    draw_charts(ui, res, chart_mode);

    ui.separator();
    ui.strong("Dettaglio Fold Walk-Forward (in avanti dal 1° giorno alla finestra odierna)");
    let table_h = (ui.available_height() - 8.0).max(145.0);
    TableBuilder::new(ui)
        .id_salt("wfo_folds_table")
        .striped(true)
        .max_scroll_height(table_h)
        .column(Column::exact(46.0)).column(Column::exact(158.0)).column(Column::exact(158.0))
        .column(Column::exact(48.0)).column(Column::exact(56.0)).column(Column::exact(72.0))
        .column(Column::exact(58.0)).column(Column::exact(54.0)).column(Column::exact(118.0))
        .column(Column::remainder().at_least(108.0))
        .header(22.0, |mut h| {
            for t in ["Fold", "Backtest [Train]", "Test [OOS]", "Gare", "Bets", "Profitto", "ROI %", "Brier", "Pesi (F/S/A/C)", "Aggiorna"] { h.col(|ui| { ui.strong(t); }); }
        })
        .body(|mut body| {
            for f in &res.folds {
                let capped_end = cap_to_today(&f.test_end, today_date);
                body.row(22.0, |mut row| {
                    row.col(|ui| {
                        let txt = if f.is_today_window { format!("#{} ★", f.fold_index + 1) } else { format!("#{}", f.fold_index + 1) };
                        ui.label(RichText::new(txt).color(if f.is_today_window { Color32::GOLD } else { Color32::WHITE }));
                    });
                    row.col(|ui| { ui.label(format!("{}..{}", f.train_start, f.train_end)); });
                    row.col(|ui| { ui.label(format!("{}..{}", f.test_start, f.test_end)); });
                    row.col(|ui| { ui.label(f.test_races.to_string()); });
                    row.col(|ui| { ui.label(format!("{}/{}", f.wins, f.bets)); });
                    row.col(|ui| {
                        let c = if f.profit_eur >= 0.0 { Color32::LIGHT_GREEN } else { Color32::from_rgb(245, 110, 110) };
                        ui.label(RichText::new(format!("{:+.2} €", f.profit_eur)).color(c));
                    });
                    row.col(|ui| { ui.label(format!("{:+.1}%", f.roi_pct)); });
                    row.col(|ui| { ui.label(format!("{:.3}", f.oos_brier)); });
                    row.col(|ui| { ui.label(format!("{:.2}/{:.2}/{:.2}/{:.2}", f.params.w_form, f.params.w_speed_class, f.params.w_aptitude, f.params.w_connections)); });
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
    (cmd, stop_req)
}

/// Riquadro compatto di un indicatore tecnico di profittabilità.
fn kpi_card(ui: &mut egui::Ui, label: &str, value: &str, color: Color32) {
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.set_min_width(120.0);
        ui.label(RichText::new(label).size(10.5).color(Color32::GRAY));
        ui.label(RichText::new(value).size(13.0).strong().color(color));
    });
}
