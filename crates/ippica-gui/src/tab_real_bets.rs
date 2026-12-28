//! Scheda `Puntate Reali`: registro indipendente (`ippica_real_bets.db`) e confronto con il backtesting WFO.

use eframe::egui::{self, Color32, RichText};
use egui_extras::{Column, TableBuilder};
use ippica_contracts::{
    known_countries, BetMarketKind, Discipline, GuiCommand, NewRealBet, RealBetPerformanceSummary,
    RealBetStatus, WfoResult,
};

/// Stato del modulo di inserimento manuale rapido nella scheda `Puntate Reali`.
pub struct ManualBetDraft {
    pub open: bool,
    pub date: String,
    pub country: String,
    pub track_name: String,
    pub discipline: Discipline,
    pub race_number: u32,
    pub horse_name: String,
    pub saddle_number: u32,
    pub odds_played: f64,
    pub stake_eur: f64,
    pub notes: String,
    pub bet_market: BetMarketKind,
}

impl ManualBetDraft {
    /// Crea una bozza vuota inizializzata alla data odierna.
    pub fn new(today: &str) -> Self {
        Self {
            open: false,
            date: today.to_string(),
            country: "ITALIA".into(),
            track_name: String::new(),
            discipline: Discipline::Galoppo,
            race_number: 1,
            horse_name: String::new(),
            saddle_number: 1,
            odds_played: 3.0,
            stake_eur: 10.0,
            notes: String::new(),
            bet_market: BetMarketKind::Win,
        }
    }
}

/// Riquadro KPI sintetico riutilizzato nel confronto Live vs Backtesting.
fn kpi_box(ui: &mut egui::Ui, label: &str, value: &str, color: Color32) {
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.set_min_width(126.0);
        ui.label(RichText::new(label).size(10.5).color(Color32::GRAY));
        ui.label(RichText::new(value).size(13.0).strong().color(color));
    });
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

/// Disegna la scheda `Puntate Reali` in 2 sezioni verticali ridimensionabili.
pub fn render_real_bets_tab(
    ui: &mut egui::Ui,
    summary: &RealBetPerformanceSummary,
    wfo_result: Option<&WfoResult>,
    draft: &mut ManualBetDraft,
    busy: bool,
) -> Option<GuiCommand> {
    let mut cmd = None;
    let rm = &summary.metrics;
    let avail_h = ui.available_height().max(260.0);
    let mut top_h = load_panel_h(ui.ctx(), "real_bets_sec1_h", (avail_h * 0.36).clamp(180.0, 260.0))
        .clamp(90.0, (avail_h - 110.0).max(120.0));

    // Sezione 1: KPI Live/WFO e inserimento manuale
    ui.allocate_ui(egui::vec2(ui.available_width(), top_h), |ui| {
        ui.set_min_height(top_h);
        ui.set_max_height(top_h);
        egui::ScrollArea::vertical().id_salt("real_bets_sec1_scroll").auto_shrink([false, false]).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.heading("Puntate Reali (Database Indipendente: ippica_real_bets.db)");
                ui.separator();
                ui.label(
                    RichText::new("Protetto da Reset Archivio e Reset WFO")
                        .size(11.0)
                        .color(Color32::LIGHT_GREEN),
                );
            });

    // Confronto diretto KPI Live vs Backtesting WFO
    let r_col = if rm.net_profit_eur >= 0.0 { Color32::LIGHT_GREEN } else { Color32::from_rgb(245, 110, 110) };
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.strong("Performance Reali (puntate liquidate)");
        ui.horizontal_wrapped(|ui| {
            kpi_box(ui, "Profitto Reale", &format!("{:+.2} €", rm.net_profit_eur), r_col);
            kpi_box(ui, "EV Atteso (Giocato)", &format!("{:+.2} €", rm.expected_profit_eur), Color32::from_rgb(90, 195, 255));
            kpi_box(ui, "ROI Reale / Atteso", &format!("{:+.2}% / {:+.2}%", rm.roi_pct, rm.expected_roi_pct), r_col);
            kpi_box(ui, "Win Rate", &format!("{:.1}% ({}/{})", rm.win_rate_pct, rm.won_bets, rm.settled_bets), Color32::GOLD);
            kpi_box(ui, "Profit Factor", &rm.profit_factor.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into()), Color32::WHITE);
            kpi_box(ui, "Max Drawdown", &format!("-{:.2} €", rm.max_drawdown_eur), Color32::from_rgb(245, 130, 130));
            kpi_box(ui, "Expectancy / Bet", &format!("{:+.2} €", rm.expectancy_per_bet_eur), r_col);
            kpi_box(ui, "In attesa / Rimborsi", &format!("{} / {}", rm.pending_bets, rm.void_bets), Color32::LIGHT_GRAY);
        });
        if let Some(wfo) = wfo_result {
            let wm = &wfo.metrics;
            let w_col = if wm.net_profit_eur >= 0.0 { Color32::LIGHT_GREEN } else { Color32::from_rgb(245, 110, 110) };
            ui.add_space(4.0);
            ui.strong("Backtesting WFO (OOS) affiancato");
            ui.horizontal_wrapped(|ui| {
                kpi_box(ui, "WFO Profitto Reale", &format!("{:+.2} €", wm.net_profit_eur), w_col);
                kpi_box(ui, "WFO EV Atteso", &format!("{:+.2} €", wm.expected_profit_eur), Color32::from_rgb(90, 195, 255));
                kpi_box(ui, "WFO ROI R/A", &format!("{:+.2}% / {:+.2}%", wm.roi_pct, wm.expected_roi_pct), w_col);
                kpi_box(ui, "WFO Win Rate", &format!("{:.1}% ({}/{})", wm.win_rate_pct, wm.total_wins, wm.total_bets), Color32::GOLD);
                kpi_box(ui, "WFO Profit Factor", &wm.profit_factor.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into()), Color32::WHITE);
                kpi_box(ui, "WFO Max Drawdown", &format!("-{:.2} €", wm.max_drawdown_eur), Color32::from_rgb(245, 130, 130));
                kpi_box(ui, "WFO Expectancy", &format!("{:+.2} €", wm.expectancy_per_bet_eur), w_col);
                kpi_box(ui, "Delta ROI (Live−WFO)", &format!("{:+.2}%", rm.roi_pct - wm.roi_pct), Color32::LIGHT_BLUE);
            });
        }
    });

    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        if ui.add_enabled(!busy, egui::Button::new("Aggiorna Esiti dal DB")).clicked() {
            cmd = Some(GuiCommand::SettleRealBets);
        }
        let toggle_lbl = if draft.open { "Chiudi Inserimento Manuale" } else { "+ Nuova Puntata Manuale" };
        if ui.button(toggle_lbl).clicked() {
            draft.open = !draft.open;
        }
        ui.separator();
        ui.label(
            RichText::new(format!(
                "Totale registrate: {} | Stake totale: {:.2} € (liquidato: {:.2} €)",
                rm.total_bets, rm.total_stake_eur, rm.settled_stake_eur
            ))
            .color(Color32::GRAY)
            .size(11.5),
        );
    });

    if draft.open {
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label("Data:");
                ui.add(egui::TextEdit::singleline(&mut draft.date).desired_width(86.0));
                ui.label("Paese:");
                egui::ComboBox::from_id_salt("manual_bet_country")
                    .selected_text(&draft.country)
                    .width(120.0)
                    .show_ui(ui, |ui| {
                        for &c in known_countries() {
                            ui.selectable_value(&mut draft.country, c.to_string(), c);
                        }
                    });
                ui.label("Ippodromo:");
                ui.add(egui::TextEdit::singleline(&mut draft.track_name).desired_width(120.0));
                ui.label("Disc.:");
                egui::ComboBox::from_id_salt("manual_bet_disc")
                    .selected_text(draft.discipline.short_label())
                    .width(48.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut draft.discipline, Discipline::Galoppo, "GL");
                        ui.selectable_value(&mut draft.discipline, Discipline::Trotto, "TR");
                    });
                ui.label("C#:");
                ui.add(egui::DragValue::new(&mut draft.race_number).range(1..=30));
                ui.label("Mercato:");
                egui::ComboBox::from_id_salt("manual_bet_market")
                    .selected_text(draft.bet_market.label())
                    .width(86.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut draft.bet_market, BetMarketKind::Win, "Vincente");
                        ui.selectable_value(&mut draft.bet_market, BetMarketKind::Place, "Piazzato");
                    });
            });
            ui.horizontal_wrapped(|ui| {
                ui.label("Cavallo:");
                ui.add(egui::TextEdit::singleline(&mut draft.horse_name).desired_width(160.0));
                ui.label("N°:");
                ui.add(egui::DragValue::new(&mut draft.saddle_number).range(1..=40));
                ui.label("Quota:");
                ui.add(egui::DragValue::new(&mut draft.odds_played).range(1.01..=500.0).speed(0.1));
                ui.label("Stake €:");
                ui.add(egui::DragValue::new(&mut draft.stake_eur).range(0.5..=10000.0).speed(1.0));
                ui.label("Note:");
                ui.add(egui::TextEdit::singleline(&mut draft.notes).desired_width(130.0));
                let valid = !draft.track_name.trim().is_empty() && !draft.horse_name.trim().is_empty() && draft.stake_eur > 0.0;
                if ui.add_enabled(!busy && valid, egui::Button::new(RichText::new("Salva Puntata").color(Color32::LIGHT_GREEN).strong())).clicked() {
                    let h = draft.horse_name.trim().to_string();
                    cmd = Some(GuiCommand::SaveRealBets {
                        bets: vec![NewRealBet {
                            race_db_id: None,
                            race_date: draft.date.trim().to_string(),
                            track_code: draft.country.chars().take(2).collect(),
                            track_name: draft.track_name.trim().to_string(),
                            country: draft.country.clone(),
                            discipline: draft.discipline,
                            race_number: draft.race_number,
                            horse_id: format!("man_{}", h.to_ascii_lowercase().replace(' ', "_")),
                            horse_name: h,
                            saddle_number: Some(draft.saddle_number),
                            model_prob_win: 0.0,
                            model_edge_pct: None,
                            odds_played: draft.odds_played,
                            stake_eur: draft.stake_eur,
                            notes: draft.notes.trim().to_string(),
                            bet_market: draft.bet_market,
                        }],
                    });
                    draft.horse_name.clear();
                    draft.notes.clear();
                }
            });
        });
    }
        });
    });

    v_splitter(ui, "real_bets_sec1_h", &mut top_h, 90.0, (avail_h - 100.0).max(120.0));

    // Sezione 2: registro completo puntate reali
    if summary.records.is_empty() {
        ui.label("Nessuna puntata reale registrata. Inseriscile dalla colonna 'Puntata Reale €' in 'Corse & Pronostici', dal riepilogo SNAI oppure con '+ Nuova Puntata Manuale'.");
        return cmd;
    }

    let table_h = (ui.available_height() - 8.0).max(100.0);
    TableBuilder::new(ui)
        .id_salt("real_bets_ledger")
        .striped(true)
        .max_scroll_height(table_h)
        .column(Column::exact(80.0))
        .column(Column::exact(96.0))
        .column(Column::exact(125.0))
        .column(Column::exact(36.0))
        .column(Column::exact(48.0))
        .column(Column::remainder().at_least(145.0))
        .column(Column::exact(52.0))
        .column(Column::exact(62.0))
        .column(Column::exact(66.0))
        .column(Column::exact(74.0))
        .column(Column::exact(68.0))
        .column(Column::exact(72.0))
        .column(Column::exact(118.0))
        .header(22.0, |mut h| {
            for title in ["Data", "Paese", "Ippodromo", "C#", "Merc.", "Cavallo", "Quota", "Stake €", "EV €", "Esito", "Vincita €", "P&L €", "Azioni"] {
                h.col(|ui| { ui.strong(title); });
            }
        })
        .body(|mut body| {
            for r in &summary.records {
                body.row(22.0, |mut row| {
                    row.col(|ui| { ui.label(&r.race_date); });
                    row.col(|ui| { ui.label(&r.country); });
                    row.col(|ui| { ui.label(&r.track_name); });
                    row.col(|ui| { ui.label(format!("C{}", r.race_number)); });
                    row.col(|ui| {
                        let m_lbl = if r.bet_market == BetMarketKind::Place { "Piaz." } else { "Vinc." };
                        ui.label(m_lbl);
                    });
                    row.col(|ui| { ui.label(&r.horse_name); });
                    row.col(|ui| { ui.label(format!("{:.2}", r.odds_played)); });
                    row.col(|ui| { ui.label(format!("{:.2}", r.stake_eur)); });
                    row.col(|ui| {
                        let ev_col = if r.expected_profit_eur >= 0.0 { Color32::from_rgb(90, 195, 255) } else { Color32::from_rgb(245, 145, 95) };
                        ui.label(RichText::new(format!("{:+.2}", r.expected_profit_eur)).color(ev_col));
                    });
                    row.col(|ui| {
                        let st_col = match r.status {
                            RealBetStatus::Won => Color32::LIGHT_GREEN,
                            RealBetStatus::Lost => Color32::from_rgb(245, 110, 110),
                            RealBetStatus::Void => Color32::GOLD,
                            RealBetStatus::Pending => Color32::LIGHT_GRAY,
                        };
                        ui.label(RichText::new(r.status.label()).color(st_col).strong());
                    });
                    row.col(|ui| {
                        ui.label(r.payout_eur.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into()));
                    });
                    row.col(|ui| {
                        let c = if r.net_profit_eur > 0.0 {
                            Color32::LIGHT_GREEN
                        } else if r.net_profit_eur < 0.0 {
                            Color32::from_rgb(245, 110, 110)
                        } else {
                            Color32::GRAY
                        };
                        ui.label(RichText::new(format!("{:+.2}", r.net_profit_eur)).color(c).strong());
                    });
                    row.col(|ui| {
                        ui.horizontal(|ui| {
                            if ui.small_button("V").on_hover_text("Segna Vinta").clicked() {
                                cmd = Some(GuiCommand::UpdateRealBetStatus { id: r.id, status: RealBetStatus::Won, payout_eur: None });
                            }
                            if ui.small_button("P").on_hover_text("Segna Persa").clicked() {
                                cmd = Some(GuiCommand::UpdateRealBetStatus { id: r.id, status: RealBetStatus::Lost, payout_eur: Some(0.0) });
                            }
                            if ui.small_button("R").on_hover_text("Segna Rimborso").clicked() {
                                cmd = Some(GuiCommand::UpdateRealBetStatus { id: r.id, status: RealBetStatus::Void, payout_eur: None });
                            }
                            if ui.small_button("X").on_hover_text("Elimina puntata").clicked() {
                                cmd = Some(GuiCommand::DeleteRealBet { id: r.id });
                            }
                        });
                    });
                });
            }
        });
    cmd
}
