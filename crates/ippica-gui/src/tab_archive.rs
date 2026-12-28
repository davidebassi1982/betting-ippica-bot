//! Scheda `Archivio Storico` in 3 sezioni verticali ridimensionabili: controlli, batch WFO e giornate.

use chrono::{Duration, NaiveDate};
use eframe::egui::{self, Color32, RichText};
use egui_extras::{Column, DatePickerButton, TableBuilder};
use ippica_contracts::{compute_wfo_windows, ArchiveOverview, GuiCommand, SyncProgress, WfoConfig};
use std::collections::HashSet;

/// Conta quanti giorni dell'intervallo `[from / to]` sono presenti nel set `synced`.
fn range_coverage(synced: &HashSet<&str>, from: &str, to: &str) -> (usize, usize) {
    let (Ok(s), Ok(e)) = (NaiveDate::parse_from_str(from, "%Y-%m-%d"), NaiveDate::parse_from_str(to, "%Y-%m-%d")) else {
        return (0, 0);
    };
    if s > e { return (0, 0); }
    let (mut ok, mut tot, mut cur) = (0usize, 0usize, s);
    while cur <= e {
        tot += 1;
        if synced.contains(cur.format("%Y-%m-%d").to_string().as_str()) { ok += 1; }
        cur += Duration::days(1);
    }
    (ok, tot)
}

/// Ritorna il minimo tra `date` e `today` in formato ISO `YYYY-MM-DD`.
fn cap_to_today<'a>(date: &'a str, today: &'a str) -> &'a str {
    if date > today { today } else { date }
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

/// Disegna la gestione completa dell'archivio storico in 3 sezioni ridimensionabili.
#[allow(clippy::too_many_arguments)]
pub fn render_archive_tab(
    ui: &mut egui::Ui,
    ov: &ArchiveOverview,
    from_date: &mut String,
    to_date: &mut String,
    force_from_zero: &mut bool,
    reset_armed: &mut bool,
    wfo_cfg: &WfoConfig,
    wfo_start_input: &str,
    today_date: &str,
    busy: bool,
    progress: Option<&SyncProgress>,
) -> (Option<GuiCommand>, bool) {
    let mut cmd = None;
    let mut stop_req = false;
    let avail_h = ui.available_height().max(360.0);
    let mut sec1_h = load_panel_h(ui.ctx(), "archive_sec1_h", 265.0).clamp(110.0, 480.0);
    let mut sec2_h = load_panel_h(ui.ctx(), "archive_sec2_h", 190.0).clamp(90.0, (avail_h - sec1_h - 100.0).max(120.0));

    let fallback_today = NaiveDate::parse_from_str(today_date, "%Y-%m-%d").unwrap_or_default();

    // Sezione 1: KPI, controlli intervallo, sync e reset DB
    ui.allocate_ui(egui::vec2(ui.available_width(), sec1_h), |ui| {
        ui.set_min_height(sec1_h);
        ui.set_max_height(sec1_h);
        egui::ScrollArea::vertical().id_salt("archive_sec1_scroll").auto_shrink([false, false]).show(ui, |ui| {
            ui.heading("Archivio Storico (Quote ed Esiti Ufficiali)");
            ui.label(format!(
                "Intervallo attivo: {} / {} ({} gg) | Sincronizzati: {}/{} (OK: {}, Vuoti: {}, Errori: {}) | Direzione: da Al (oggi) a ritroso verso Dal",
                ov.target_start_date, ov.target_end_date, ov.target_days,
                ov.synced_days, ov.target_days, ov.ok_days, ov.empty_days, ov.error_days
            ));
            let frac = if ov.target_days > 0 { ov.synced_days as f32 / ov.target_days as f32 } else { 0.0 };
            ui.add(egui::ProgressBar::new(frac.clamp(0.0, 1.0)).show_percentage().desired_width(540.0));

            ui.horizontal_wrapped(|ui| {
                kpi_box(ui, "Corse Salvate", &ov.total_races.to_string(), Color32::WHITE);
                kpi_box(ui, "Corse Concluse", &ov.completed_races.to_string(), Color32::LIGHT_GREEN);
                kpi_box(ui, "Partenti con Quota", &ov.runners_with_odds.to_string(), Color32::GOLD);
                kpi_box(ui, "Intervallo DB", &format!("{} / {}", ov.oldest_race_date.as_deref().unwrap_or("-"), ov.newest_race_date.as_deref().unwrap_or("-")), Color32::from_rgb(130, 195, 255));
            });

            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label("Dal:");
                    ui.add(egui::TextEdit::singleline(from_date).desired_width(92.0));
                    let mut from_nd = NaiveDate::parse_from_str(from_date.trim(), "%Y-%m-%d").unwrap_or(fallback_today);
                    if ui.add(DatePickerButton::new(&mut from_nd).id_salt("arch_from_picker")).changed() {
                        *from_date = from_nd.format("%Y-%m-%d").to_string();
                        cmd = Some(GuiCommand::RefreshArchiveOverview { from_date: from_date.clone(), to_date: to_date.clone() });
                    }
                    ui.label("Al:");
                    ui.add(egui::TextEdit::singleline(to_date).desired_width(92.0));
                    let mut to_nd = NaiveDate::parse_from_str(to_date.trim(), "%Y-%m-%d").unwrap_or(fallback_today);
                    if ui.add(DatePickerButton::new(&mut to_nd).id_salt("arch_to_picker")).changed() {
                        *to_date = to_nd.format("%Y-%m-%d").to_string();
                        cmd = Some(GuiCommand::RefreshArchiveOverview { from_date: from_date.clone(), to_date: to_date.clone() });
                    }
                    ui.separator();
                    ui.label("Preset:");
                    for (lbl, days) in [("30gg", 29), ("90gg", 89), ("180gg", 179), ("1 Anno", 364), ("5 Anni", 1826)] {
                        if ui.button(lbl).clicked() {
                            if let Ok(t) = NaiveDate::parse_from_str(today_date, "%Y-%m-%d") {
                                *from_date = (t - Duration::days(days)).format("%Y-%m-%d").to_string();
                                *to_date = today_date.to_string();
                                cmd = Some(GuiCommand::RefreshArchiveOverview { from_date: from_date.clone(), to_date: to_date.clone() });
                            }
                        }
                    }
                    ui.checkbox(force_from_zero, "Forza da zero");
                });
                ui.horizontal_wrapped(|ui| {
                    if ui.add_enabled(!busy, egui::Button::new("Avvia / Riprendi (da Al a ritroso)")).clicked() {
                        cmd = Some(GuiCommand::SyncArchive {
                            from_date: from_date.trim().to_string(),
                            to_date: to_date.trim().to_string(),
                            force_from_zero: *force_from_zero,
                            concurrency: 8,
                        });
                    }
                    if ui.add_enabled(!busy, egui::Button::new("Riscarica Intervallo da Zero")).clicked() {
                        cmd = Some(GuiCommand::SyncArchive {
                            from_date: from_date.trim().to_string(),
                            to_date: to_date.trim().to_string(),
                            force_from_zero: true,
                            concurrency: 8,
                        });
                    }
                    if ui.add_enabled(busy, egui::Button::new(RichText::new("STOP Sync").color(Color32::RED).strong())).clicked() {
                        stop_req = true;
                    }
                    if ui.button("Aggiorna Stato").clicked() {
                        cmd = Some(GuiCommand::RefreshArchiveOverview { from_date: from_date.trim().to_string(), to_date: to_date.trim().to_string() });
                    }
                });
                if let Some(p) = progress {
                    ui.label(RichText::new(format!("[{}] {}/{} - {}", p.stage, p.done, p.total, p.message)).color(Color32::LIGHT_BLUE));
                }
            });

            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Zona Pericolo:").color(Color32::from_rgb(245, 130, 130)).strong());
                    if !*reset_armed {
                        if ui.add_enabled(!busy, egui::Button::new("Reset Database da Zero")).clicked() { *reset_armed = true; }
                    } else {
                        ui.label(RichText::new("Confermi la cancellazione totale del DB?").color(Color32::RED));
                        if ui.button(RichText::new("CONFERMA RESET TOTALE").color(Color32::RED).strong()).clicked() {
                            *reset_armed = false;
                            cmd = Some(GuiCommand::ResetDatabase { from_date: from_date.trim().to_string(), to_date: to_date.trim().to_string() });
                        }
                        if ui.button("Annulla").clicked() { *reset_armed = false; }
                    }
                });
            });
        });
    });

    v_splitter(ui, "archive_sec1_h", &mut sec1_h, 110.0, 480.0);

    // Sezione 2: Batch Backtest / Test
    ui.allocate_ui(egui::vec2(ui.available_width(), sec2_h), |ui| {
        ui.set_min_height(sec2_h);
        ui.set_max_height(sec2_h);
        egui::Frame::group(ui.style()).show(ui, |ui| {
            let wfo_start = if !wfo_start_input.trim().is_empty() {
                wfo_start_input.trim()
            } else {
                ov.oldest_race_date.as_deref().unwrap_or(from_date.as_str())
            };
            let windows = compute_wfo_windows(wfo_start, today_date, wfo_cfg.backtest_window_days, wfo_cfg.prediction_window_days);
            ui.horizontal_wrapped(|ui| {
                ui.strong(format!("Batch Backtest / Test (WFO in avanti da {wfo_start} | {} gg BT / {} gg Test)", wfo_cfg.backtest_window_days, wfo_cfg.prediction_window_days));
                if let (Some(first), Some(last)) = (windows.first(), windows.last()) {
                    if ui.add_enabled(!busy, egui::Button::new("Aggiorna Tutti i Batch")).clicked() {
                        cmd = Some(GuiCommand::SyncArchive {
                            from_date: first.train_start.clone(),
                            to_date: cap_to_today(&last.test_end, today_date).to_string(),
                            force_from_zero: true,
                            concurrency: 8,
                        });
                    }
                }
            });
            if windows.is_empty() {
                ui.label("Nessuna finestra calcolabile: verifica Data Inizio WFO e dimensione finestra nella scheda Walk-Forward.");
            } else {
                let synced_set: HashSet<&str> = ov.synced_dates.iter().map(String::as_str).collect();
                let th = (sec2_h - 46.0).max(50.0);
                TableBuilder::new(ui)
                    .id_salt("archive_batch_table")
                    .striped(true)
                    .max_scroll_height(th)
                    .column(Column::exact(46.0))
                    .column(Column::exact(220.0))
                    .column(Column::exact(220.0))
                    .column(Column::remainder().at_least(210.0))
                    .header(20.0, |mut h| {
                        for t in ["Batch", "Backtest [copertura]", "Test [copertura]", "Aggiorna dati"] { h.col(|ui| { ui.strong(t); }); }
                    })
                    .body(|mut body| {
                        for w in &windows {
                            let (bt_ok, bt_tot) = range_coverage(&synced_set, &w.train_start, &w.train_end);
                            let capped_test_end = cap_to_today(&w.test_end, today_date);
                            let (ts_ok, ts_tot) = range_coverage(&synced_set, &w.test_start, capped_test_end);
                            body.row(22.0, |mut row| {
                                row.col(|ui| {
                                    let lbl = if w.contains_today { format!("#{} ★", w.index + 1) } else { format!("#{}", w.index + 1) };
                                    ui.label(RichText::new(lbl).color(if w.contains_today { Color32::GOLD } else { Color32::WHITE }));
                                });
                                row.col(|ui| { ui.label(format!("{} / {} ({bt_ok}/{bt_tot})", w.train_start, w.train_end)); });
                                row.col(|ui| { ui.label(format!("{} / {} ({ts_ok}/{ts_tot})", w.test_start, capped_test_end)); });
                                row.col(|ui| {
                                    ui.horizontal(|ui| {
                                        if ui.add_enabled(!busy, egui::Button::new("↻ Backtest")).clicked() {
                                            cmd = Some(GuiCommand::SyncArchive { from_date: w.train_start.clone(), to_date: w.train_end.clone(), force_from_zero: true, concurrency: 8 });
                                        }
                                        if ui.add_enabled(!busy, egui::Button::new("↻ Test")).clicked() {
                                            cmd = Some(GuiCommand::SyncArchive { from_date: w.test_start.clone(), to_date: capped_test_end.to_string(), force_from_zero: true, concurrency: 8 });
                                        }
                                        if ui.add_enabled(!busy, egui::Button::new("↻ Batch")).clicked() {
                                            cmd = Some(GuiCommand::SyncArchive { from_date: w.train_start.clone(), to_date: capped_test_end.to_string(), force_from_zero: true, concurrency: 8 });
                                        }
                                    });
                                });
                            });
                        }
                    });
            }
        });
    });

    v_splitter(ui, "archive_sec2_h", &mut sec2_h, 90.0, (avail_h - sec1_h - 80.0).max(120.0));

    // Sezione 3: Tutte le giornate sincronizzate (altezza rimanente)
    ui.strong(format!("Tutte le giornate sincronizzate nell'archivio ({})", ov.recent_days.len()));
    let table_h = (ui.available_height() - 8.0).max(70.0);
    TableBuilder::new(ui)
        .id_salt("archive_days_table")
        .striped(true)
        .max_scroll_height(table_h)
        .column(Column::exact(96.0)).column(Column::exact(68.0)).column(Column::exact(76.0))
        .column(Column::exact(72.0)).column(Column::exact(78.0)).column(Column::exact(72.0))
        .column(Column::remainder().at_least(150.0))
        .header(22.0, |mut h| {
            for t in ["Data", "Stato", "Riunioni", "Corse", "Concluse", "Quote", "Sincronizzato"] { h.col(|ui| { ui.strong(t); }); }
        })
        .body(|body| {
            body.rows(20.0, ov.recent_days.len(), |mut row| {
                let d = &ov.recent_days[row.index()];
                row.col(|ui| { ui.label(&d.day_date); });
                row.col(|ui| {
                    let c = match d.status.as_str() { "ok" => Color32::LIGHT_GREEN, "empty" => Color32::GRAY, _ => Color32::from_rgb(245, 120, 120) };
                    ui.label(RichText::new(&d.status).color(c));
                });
                row.col(|ui| { ui.label(d.meetings_count.to_string()); });
                row.col(|ui| { ui.label(d.races_count.to_string()); });
                row.col(|ui| { ui.label(d.completed_count.to_string()); });
                row.col(|ui| { ui.label(d.quotes_count.to_string()); });
                row.col(|ui| { ui.label(&d.synced_at); });
            });
        });
    (cmd, stop_req)
}

/// Disegna un riquadro sintetico di metrica per l'archivio.
fn kpi_box(ui: &mut egui::Ui, label: &str, value: &str, color: Color32) {
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.set_min_width(140.0);
        ui.label(RichText::new(label).size(11.0).color(Color32::GRAY));
        ui.label(RichText::new(value).size(15.0).strong().color(color));
    });
}
