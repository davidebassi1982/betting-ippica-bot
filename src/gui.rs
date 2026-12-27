use crate::cli::{FilterArgs, GiornoArg, GuiArgs, ScrapeArgs};
use crate::db::Database;
use crate::display;
use crate::evaluation;
use crate::models::{
    Discipline, EvaluationSummary, PastPerformanceRow, PredictionOutcome, RacePrediction,
    RunnerPrediction,
};
use crate::pipeline::{self, ProgressCb, SyncProgress};
use anyhow::Result;
use chrono::{Local, Utc};
use eframe::egui::{self, Color32, RichText, Stroke, Vec2};
use egui_extras::{Column, TableBuilder};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveTab {
    Races,
    Comparison,
    Highlights,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScopeFilter {
    All,
    Italia,
    Estero,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DiscFilter {
    All,
    Trotto,
    Galoppo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StatusFilter {
    All,
    Completed,
    Upcoming,
}

enum WorkerCmd {
    LoadDate {
        date: String,
        market_weight: f64,
    },
    SyncFast {
        giorno: GiornoArg,
        market_weight: f64,
    },
    SyncFull {
        giorno: GiornoArg,
        market_weight: f64,
    },
    LoadHorseHistory {
        horse_id: String,
        before_date: String,
    },
}

enum WorkerMsg {
    DataLoaded {
        date: String,
        dates: Vec<String>,
        races: Vec<RacePrediction>,
    },
    Progress(SyncProgress),
    SyncFinished {
        date: String,
        dates: Vec<String>,
        races: Vec<RacePrediction>,
        message: String,
        timestamp: String,
    },
    SyncError(String),
    HorseHistory {
        horse_id: String,
        rows: Vec<PastPerformanceRow>,
    },
}

pub fn run_gui(db_path: PathBuf, args: GuiArgs) -> Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("SNAI Ippica Bot - Probabilità & Risultati Live (Italia + Estero)")
            .with_inner_size([1380.0, 860.0])
            .with_min_inner_size([960.0, 620.0]),
        ..Default::default()
    };

    eframe::run_native(
        "betting-ippica-bot",
        options,
        Box::new(move |cc| {
            setup_visuals(&cc.egui_ctx);
            Ok(Box::new(IppicaApp::new(
                cc.egui_ctx.clone(),
                db_path,
                args,
            )))
        }),
    )
    .map_err(|e| anyhow::anyhow!("Errore avvio GUI eframe: {e}"))?;
    Ok(())
}

fn setup_visuals(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = Color32::from_rgb(18, 22, 28);
    visuals.panel_fill = Color32::from_rgb(22, 27, 34);
    visuals.faint_bg_color = Color32::from_rgb(28, 34, 43);
    visuals.extreme_bg_color = Color32::from_rgb(13, 17, 23);
    visuals.selection.bg_fill = Color32::from_rgb(38, 102, 168);
    visuals.selection.stroke = Stroke::new(1.0_f32, Color32::from_rgb(110, 180, 250));
    ctx.set_visuals(visuals);
}

struct IppicaApp {
    db_path: PathBuf,
    cmd_tx: Sender<WorkerCmd>,
    msg_rx: Receiver<WorkerMsg>,
    cancel_flag: Arc<AtomicBool>,

    // Stato dati
    selected_date: String,
    available_dates: Vec<String>,
    selected_giorno: GiornoArg,
    all_races: Vec<RacePrediction>,
    filtered_indices: Vec<usize>,
    eval_summary: EvaluationSummary,

    // Selezione UI
    active_tab: ActiveTab,
    selected_race_id: Option<i64>,
    selected_horse: Option<(String, String)>, // (horse_id, horse_name)
    selected_horse_history: Vec<PastPerformanceRow>,
    highlights_only_upcoming: bool,

    // Filtri & Modello
    scope_filter: ScopeFilter,
    disc_filter: DiscFilter,
    status_filter: StatusFilter,
    search_query: String,
    market_weight_pct: f32,

    // Stato sincronizzazione & auto-refresh
    is_syncing: bool,
    progress_done: usize,
    progress_total: usize,
    status_text: String,
    last_error: Option<String>,
    last_updated: Option<String>,
    toast_text: Option<(String, Instant)>,

    auto_refresh_enabled: bool,
    auto_refresh_mins: u64,
    next_auto_refresh: Option<Instant>,

    // Smoke test
    exit_after_frames: Option<u32>,
    rendered_frames: u32,
}

impl IppicaApp {
    fn new(ctx: egui::Context, db_path: PathBuf, args: GuiArgs) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
        let (msg_tx, msg_rx) = mpsc::channel::<WorkerMsg>();
        let cancel_flag = Arc::new(AtomicBool::new(false));

        // Lettura iniziale istantanea (Frame 1 pieno!)
        let today = Utc::now().format("%Y-%m-%d").to_string();
        let (initial_dates, initial_date, initial_races, today_meetings) =
            match Database::open(&db_path) {
                Ok(mut db) => {
                    let dates = db.available_dates().unwrap_or_default();
                    let target = dates
                        .first()
                        .cloned()
                        .unwrap_or_else(|| today.clone());
                    let races = pipeline::compute_and_store_predictions(
                        &mut db,
                        &target,
                        &FilterArgs::default(),
                        0.30,
                    )
                    .unwrap_or_default();
                    let t_meetings = db.count_meetings_for_date(&today).unwrap_or(0);
                    (dates, target, races, t_meetings)
                }
                Err(_) => (Vec::new(), today.clone(), Vec::new(), 0),
            };

        // Thread worker con tokio Runtime + connessione SQLite dedicata
        let w_db_path = db_path.clone();
        let w_cancel = cancel_flag.clone();
        let w_ctx = ctx.clone();
        thread::spawn(move || {
            let rt = match tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
            {
                Ok(r) => r,
                Err(e) => {
                    let _ = msg_tx.send(WorkerMsg::SyncError(format!("Tokio runtime error: {e}")));
                    w_ctx.request_repaint();
                    return;
                }
            };

            let mut db = match Database::open(&w_db_path) {
                Ok(d) => d,
                Err(e) => {
                    let _ = msg_tx.send(WorkerMsg::SyncError(format!("DB error: {e}")));
                    w_ctx.request_repaint();
                    return;
                }
            };

            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    WorkerCmd::LoadDate {
                        date,
                        market_weight,
                    } => {
                        match pipeline::compute_and_store_predictions(
                            &mut db,
                            &date,
                            &FilterArgs::default(),
                            market_weight,
                        ) {
                            Ok(races) => {
                                let dates = db.available_dates().unwrap_or_default();
                                let _ = msg_tx.send(WorkerMsg::DataLoaded { date, dates, races });
                            }
                            Err(e) => {
                                let _ = msg_tx.send(WorkerMsg::SyncError(format!("{e}")));
                            }
                        }
                        w_ctx.request_repaint();
                    }
                    WorkerCmd::LoadHorseHistory {
                        horse_id,
                        before_date,
                    } => {
                        let rows = db
                            .load_horse_recent_performances(&horse_id, &before_date, 10)
                            .unwrap_or_default();
                        let _ = msg_tx.send(WorkerMsg::HorseHistory { horse_id, rows });
                        w_ctx.request_repaint();
                    }
                    WorkerCmd::SyncFast {
                        giorno,
                        market_weight,
                    } => {
                        w_cancel.store(false, Ordering::Relaxed);
                        let tx_cb = msg_tx.clone();
                        let ctx_cb = w_ctx.clone();
                        let cb: ProgressCb = Arc::new(move |p: SyncProgress| {
                            let _ = tx_cb.send(WorkerMsg::Progress(p));
                            ctx_cb.request_repaint();
                        });
                        let res = rt.block_on(pipeline::sync_results_and_odds_fast(
                            &mut db,
                            giorno,
                            10,
                            35,
                            &FilterArgs::default(),
                            market_weight,
                            Some(cb),
                            Some(w_cancel.clone()),
                        ));
                        match res {
                            Ok((date, _)) => {
                                let races = pipeline::compute_and_store_predictions(
                                    &mut db,
                                    &date,
                                    &FilterArgs::default(),
                                    market_weight,
                                )
                                .unwrap_or_default();
                                let dates = db.available_dates().unwrap_or_default();
                                let ts = Local::now().format("%H:%M:%S").to_string();
                                let _ = msg_tx.send(WorkerMsg::SyncFinished {
                                    date,
                                    dates,
                                    races,
                                    message: "Risultati e quote aggiornati!".into(),
                                    timestamp: ts,
                                });
                            }
                            Err(e) => {
                                let _ = msg_tx.send(WorkerMsg::SyncError(format!("{e}")));
                            }
                        }
                        w_ctx.request_repaint();
                    }
                    WorkerCmd::SyncFull {
                        giorno,
                        market_weight,
                    } => {
                        w_cancel.store(false, Ordering::Relaxed);
                        let tx_cb = msg_tx.clone();
                        let ctx_cb = w_ctx.clone();
                        let cb: ProgressCb = Arc::new(move |p: SyncProgress| {
                            let _ = tx_cb.send(WorkerMsg::Progress(p));
                            ctx_cb.request_repaint();
                        });
                        let scrape = ScrapeArgs {
                            giorno,
                            concurrency: 10,
                            delay_ms: 35,
                            quick: false,
                            refresh: false,
                        };
                        let res = rt.block_on(pipeline::sync_day(
                            &mut db,
                            &scrape,
                            &FilterArgs::default(),
                            market_weight,
                            Some(cb),
                            Some(w_cancel.clone()),
                        ));
                        match res {
                            Ok(date) => {
                                let races = pipeline::compute_and_store_predictions(
                                    &mut db,
                                    &date,
                                    &FilterArgs::default(),
                                    market_weight,
                                )
                                .unwrap_or_default();
                                let dates = db.available_dates().unwrap_or_default();
                                let ts = Local::now().format("%H:%M:%S").to_string();
                                let _ = msg_tx.send(WorkerMsg::SyncFinished {
                                    date,
                                    dates,
                                    races,
                                    message: "Sincronizzazione globale completata!".into(),
                                    timestamp: ts,
                                });
                            }
                            Err(e) => {
                                let _ = msg_tx.send(WorkerMsg::SyncError(format!("{e}")));
                            }
                        }
                        w_ctx.request_repaint();
                    }
                }
            }
        });

        let eval_summary = evaluation::evaluate_predictions(&initial_races);
        let auto_refresh_enabled = args.auto_refresh_mins > 0;
        let auto_refresh_mins = args.auto_refresh_mins.max(1);
        let next_auto_refresh = if auto_refresh_enabled {
            Some(Instant::now() + Duration::from_secs(auto_refresh_mins * 60))
        } else {
            None
        };

        let mut app = Self {
            db_path,
            cmd_tx,
            msg_rx,
            cancel_flag,
            selected_date: initial_date,
            available_dates: initial_dates,
            selected_giorno: GiornoArg::Oggi,
            all_races: initial_races,
            filtered_indices: Vec::new(),
            eval_summary,
            active_tab: ActiveTab::Races,
            selected_race_id: None,
            selected_horse: None,
            selected_horse_history: Vec::new(),
            highlights_only_upcoming: false,
            scope_filter: ScopeFilter::All,
            disc_filter: DiscFilter::All,
            status_filter: StatusFilter::All,
            search_query: String::new(),
            market_weight_pct: 30.0,
            is_syncing: false,
            progress_done: 0,
            progress_total: 0,
            status_text: "Pronto".into(),
            last_error: None,
            last_updated: None,
            toast_text: None,
            auto_refresh_enabled,
            auto_refresh_mins,
            next_auto_refresh,
            exit_after_frames: args.exit_after_frames,
            rendered_frames: 0,
        };
        app.recompute_filters();
        if let Some(&first_idx) = app.filtered_indices.first() {
            app.selected_race_id = Some(app.all_races[first_idx].race_db_id);
        }

        // Auto-sync iniziale (salvo --no-initial-sync o smoke test)
        if !args.no_initial_sync && args.exit_after_frames.is_none() {
            if today_meetings < 5 {
                app.trigger_sync_full();
            } else {
                app.trigger_sync_fast();
            }
        }

        app
    }

    fn market_weight(&self) -> f64 {
        (self.market_weight_pct / 100.0).clamp(0.0, 1.0) as f64
    }

    fn trigger_sync_fast(&mut self) {
        if self.is_syncing {
            return;
        }
        self.is_syncing = true;
        self.last_error = None;
        self.progress_done = 0;
        self.progress_total = 1;
        self.status_text = "Avvio aggiornamento rapido quote e risultati...".into();
        let _ = self.cmd_tx.send(WorkerCmd::SyncFast {
            giorno: self.selected_giorno,
            market_weight: self.market_weight(),
        });
    }

    fn trigger_sync_full(&mut self) {
        if self.is_syncing {
            return;
        }
        self.is_syncing = true;
        self.last_error = None;
        self.progress_done = 0;
        self.progress_total = 1;
        self.status_text = "Avvio sincronizzazione globale (Italia + Estero)...".into();
        let _ = self.cmd_tx.send(WorkerCmd::SyncFull {
            giorno: self.selected_giorno,
            market_weight: self.market_weight(),
        });
    }

    fn trigger_reload_date(&mut self, date: String) {
        let _ = self.cmd_tx.send(WorkerCmd::LoadDate {
            date,
            market_weight: self.market_weight(),
        });
    }

    fn poll_worker(&mut self) {
        let mut need_refresh_view = false;
        while let Ok(msg) = self.msg_rx.try_recv() {
            match msg {
                WorkerMsg::DataLoaded { date, dates, races } => {
                    self.selected_date = date;
                    self.available_dates = dates;
                    self.all_races = races;
                    self.recompute_filters();
                }
                WorkerMsg::Progress(p) => {
                    self.progress_done = p.done;
                    self.progress_total = p.total.max(1);
                    self.status_text = p.message;
                    if p.refresh_predictions {
                        need_refresh_view = true;
                    }
                }
                WorkerMsg::SyncFinished {
                    date,
                    dates,
                    races,
                    message,
                    timestamp,
                } => {
                    self.is_syncing = false;
                    self.progress_done = 1;
                    self.progress_total = 1;
                    self.selected_date = date;
                    self.available_dates = dates;
                    self.all_races = races;
                    self.status_text = message.clone();
                    self.last_updated = Some(timestamp);
                    self.toast_text = Some((message, Instant::now()));
                    if self.auto_refresh_enabled {
                        self.next_auto_refresh =
                            Some(Instant::now() + Duration::from_secs(self.auto_refresh_mins * 60));
                    }
                    self.recompute_filters();
                }
                WorkerMsg::SyncError(err) => {
                    self.is_syncing = false;
                    self.last_error = Some(err.clone());
                    self.status_text = format!("Errore: {err}");
                }
                WorkerMsg::HorseHistory { horse_id, rows } => {
                    if self
                        .selected_horse
                        .as_ref()
                        .map(|(id, _)| id == &horse_id)
                        .unwrap_or(false)
                    {
                        self.selected_horse_history = rows;
                    }
                }
            }
        }
        if need_refresh_view && self.is_syncing {
            if let Ok(mut db) = Database::open(&self.db_path) {
                if let Ok(races) = pipeline::compute_and_store_predictions(
                    &mut db,
                    &self.selected_date,
                    &FilterArgs::default(),
                    self.market_weight(),
                ) {
                    self.all_races = races;
                    self.available_dates = db.available_dates().unwrap_or_default();
                    self.recompute_filters();
                }
            }
        }
    }

    fn recompute_filters(&mut self) {
        let q = self.search_query.trim().to_ascii_lowercase();
        let mut idxs = Vec::new();
        for (i, rp) in self.all_races.iter().enumerate() {
            let scope_ok = match self.scope_filter {
                ScopeFilter::All => true,
                ScopeFilter::Italia => !rp.is_foreign,
                ScopeFilter::Estero => rp.is_foreign,
            };
            if !scope_ok {
                continue;
            }
            let disc_ok = match self.disc_filter {
                DiscFilter::All => true,
                DiscFilter::Trotto => rp.discipline == Discipline::Trotto,
                DiscFilter::Galoppo => rp.discipline == Discipline::Galoppo,
            };
            if !disc_ok {
                continue;
            }
            let status_ok = match self.status_filter {
                StatusFilter::All => true,
                StatusFilter::Completed => rp.has_result,
                StatusFilter::Upcoming => !rp.has_result,
            };
            if !status_ok {
                continue;
            }
            if !q.is_empty() {
                let hit_track = rp.track_name.to_ascii_lowercase().contains(&q)
                    || rp.track_code.to_ascii_lowercase().contains(&q)
                    || rp.race_name.to_ascii_lowercase().contains(&q);
                let hit_horse = rp
                    .predictions
                    .iter()
                    .any(|p| p.horse_name.to_ascii_lowercase().contains(&q));
                if !hit_track && !hit_horse {
                    continue;
                }
            }
            idxs.push(i);
        }

        // Valutazione sull'intera giornata (per scorecard globale Italia + Estero)
        self.eval_summary = evaluation::evaluate_predictions(&self.all_races);
        self.filtered_indices = idxs;

        // Mantieni selezionata la corsa se ancora visibile
        let still_visible = self.selected_race_id.is_some_and(|sid| {
            self.filtered_indices
                .iter()
                .any(|&i| self.all_races[i].race_db_id == sid)
        });
        if !still_visible {
            self.selected_race_id = self
                .filtered_indices
                .first()
                .map(|&i| self.all_races[i].race_db_id);
        }
    }

    fn export_filtered(&mut self, is_csv: bool) {
        let races: Vec<RacePrediction> = self
            .filtered_indices
            .iter()
            .map(|&i| self.all_races[i].clone())
            .collect();
        let ext = if is_csv { "csv" } else { "json" };
        let path = PathBuf::from(format!("corse_{}.{}", self.selected_date, ext));
        let res = if is_csv {
            display::export_csv(&races, &path)
        } else {
            display::export_json(&races, &path)
        };
        match res {
            Ok(()) => {
                self.toast_text = Some((format!("Esportato: {}", path.display()), Instant::now()));
            }
            Err(e) => {
                self.last_error = Some(format!("Errore export: {e}"));
            }
        }
    }
}

impl eframe::App for IppicaApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_worker();

        // Auto-refresh periodico
        if self.auto_refresh_enabled && !self.is_syncing {
            if let Some(next_at) = self.next_auto_refresh {
                if Instant::now() >= next_at {
                    self.trigger_sync_fast();
                    self.next_auto_refresh =
                        Some(Instant::now() + Duration::from_secs(self.auto_refresh_mins * 60));
                } else {
                    ctx.request_repaint_after(Duration::from_secs(1));
                }
            }
        }

        // Top Panel: comandi di sincronizzazione + scorecard KPI + filtri + tab
        egui::TopBottomPanel::top("top_panel")
            .resizable(false)
            .show(ctx, |ui| {
                ui.add_space(4.0);
                self.render_header_controls(ui);
                ui.separator();
                self.render_kpi_cards(ui);
                ui.separator();
                self.render_filter_bar(ui);
                ui.add_space(2.0);
                self.render_tab_bar(ui);
                ui.add_space(2.0);
            });

        // Main content
        egui::CentralPanel::default().show(ctx, |ui| match self.active_tab {
            ActiveTab::Races => self.render_races_tab(ui),
            ActiveTab::Comparison => self.render_comparison_tab(ui),
            ActiveTab::Highlights => self.render_highlights_tab(ui),
        });

        // Gestione chiusura automatica per smoke test
        if let Some(limit) = self.exit_after_frames {
            self.rendered_frames += 1;
            if self.rendered_frames >= limit {
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            } else {
                ctx.request_repaint();
            }
        }
    }
}

impl IppicaApp {
    fn render_header_controls(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.heading(
                RichText::new("SNAI Ippica Bot")
                    .color(Color32::from_rgb(100, 190, 255))
                    .strong(),
            );
            ui.separator();

            // Selettore data
            let mut date_changed = None;
            egui::ComboBox::from_id_salt("date_combo")
                .selected_text(&self.selected_date)
                .width(105.0)
                .show_ui(ui, |ui| {
                    for d in &self.available_dates {
                        if ui
                            .selectable_label(self.selected_date == *d, d)
                            .clicked()
                        {
                            date_changed = Some(d.clone());
                        }
                    }
                });
            if let Some(new_date) = date_changed {
                self.trigger_reload_date(new_date);
            }

            // Oggi / Domani
            ui.selectable_value(&mut self.selected_giorno, GiornoArg::Oggi, "Oggi");
            ui.selectable_value(&mut self.selected_giorno, GiornoArg::Domani, "Domani");
            ui.separator();

            if ui
                .add_enabled(
                    !self.is_syncing,
                    egui::Button::new("Sincronizza Tutto (IT + EST)"),
                )
                .clicked()
            {
                self.trigger_sync_full();
            }
            if ui
                .add_enabled(
                    !self.is_syncing,
                    egui::Button::new("Aggiorna Risultati & Quote"),
                )
                .clicked()
            {
                self.trigger_sync_fast();
            }
            if self.is_syncing && ui.button("Stop").clicked() {
                self.cancel_flag.store(true, Ordering::Relaxed);
                self.status_text = "Interruzione richiesta...".into();
            }

            ui.separator();
            if ui
                .checkbox(&mut self.auto_refresh_enabled, "Auto-aggiorna")
                .changed()
            {
                self.next_auto_refresh = if self.auto_refresh_enabled {
                    Some(Instant::now() + Duration::from_secs(self.auto_refresh_mins * 60))
                } else {
                    None
                };
            }
            let mut mins = self.auto_refresh_mins;
            if ui
                .add_enabled(
                    self.auto_refresh_enabled,
                    egui::DragValue::new(&mut mins).range(1..=30).suffix(" min"),
                )
                .changed()
            {
                self.auto_refresh_mins = mins;
                self.next_auto_refresh =
                    Some(Instant::now() + Duration::from_secs(self.auto_refresh_mins * 60));
            }
            if self.auto_refresh_enabled && !self.is_syncing {
                if let Some(next_at) = self.next_auto_refresh {
                    let secs = next_at.saturating_duration_since(Instant::now()).as_secs();
                    ui.label(
                        RichText::new(format!("({}:{:02})", secs / 60, secs % 60))
                            .weak()
                            .small(),
                    );
                }
            }
            if let Some(ref ts) = self.last_updated {
                ui.label(RichText::new(format!("Ult. agg.: {ts}")).weak().small());
            }
        });

        // Barra progresso / toast / errori
        if self.is_syncing {
            ui.horizontal(|ui| {
                let frac = (self.progress_done as f32 / self.progress_total.max(1) as f32)
                    .clamp(0.0, 1.0);
                ui.add(
                    egui::ProgressBar::new(frac)
                        .desired_width(240.0)
                        .animate(true)
                        .text(format!("{:.0}%", frac * 100.0)),
                );
                ui.label(RichText::new(&self.status_text).color(Color32::from_rgb(245, 205, 90)));
            });
        } else if let Some(ref err) = self.last_error {
            ui.label(RichText::new(format!("Errore: {err}")).color(Color32::from_rgb(255, 110, 110)));
        } else if let Some((ref msg, when)) = self.toast_text {
            if when.elapsed() < Duration::from_secs(8) {
                ui.label(RichText::new(msg).color(Color32::from_rgb(100, 220, 140)));
            }
        }
    }

    fn render_kpi_cards(&self, ui: &mut egui::Ui) {
        let ev = &self.eval_summary;
        let tot = &ev.total;
        let brier = tot
            .mean_brier_score()
            .map(|b| format!("{b:.3}"))
            .unwrap_or_else(|| "-".into());
        let roi = tot
            .top1_roi_pct()
            .map(|r| format!("{:+.1}%", r))
            .unwrap_or_else(|| "-".into());

        ui.horizontal_wrapped(|ui| {
            kpi_card(
                ui,
                "Riunioni / Corse",
                &format!("IT: {} | EST: {}", ev.italia.total_races, ev.estero.total_races),
                &format!("Totale: {} corse", tot.total_races),
                Color32::from_rgb(120, 185, 255),
            );
            kpi_card(
                ui,
                "Stato Giornata",
                &format!("{} / {}", tot.completed_races, tot.total_races),
                &format!("Da disputare: {}", tot.upcoming_races),
                Color32::from_rgb(235, 195, 90),
            );
            kpi_card(
                ui,
                "Top-1 Vincente",
                &format!("{:.1}%", tot.top1_win_pct()),
                &format!("{}/{} (ROI {})", tot.top1_wins, tot.completed_races, roi),
                Color32::from_rgb(95, 220, 130),
            );
            kpi_card(
                ui,
                "Vincitore nei Top-3",
                &format!("{:.1}%", tot.top3_win_pct()),
                &format!("{}/{} corse", tot.top3_wins, tot.completed_races),
                Color32::from_rgb(110, 210, 225),
            );
            kpi_card(
                ui,
                "Top-1 Piazzato",
                &format!("{:.1}%", tot.top1_place_pct()),
                &format!("{}/{} corse", tot.top1_placed, tot.completed_races),
                Color32::from_rgb(190, 165, 250),
            );
            kpi_card(
                ui,
                "Brier Score",
                &brier,
                "Minore = migliore",
                Color32::from_rgb(200, 208, 220),
            );
        });
    }

    fn render_filter_bar(&mut self, ui: &mut egui::Ui) {
        let mut changed = false;
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Ambito:").weak());
            changed |= ui
                .selectable_value(&mut self.scope_filter, ScopeFilter::All, "Tutti (IT+EST)")
                .changed();
            changed |= ui
                .selectable_value(&mut self.scope_filter, ScopeFilter::Italia, "Italia")
                .changed();
            changed |= ui
                .selectable_value(&mut self.scope_filter, ScopeFilter::Estero, "Estero")
                .changed();
            ui.separator();

            ui.label(RichText::new("Disc.:").weak());
            changed |= ui
                .selectable_value(&mut self.disc_filter, DiscFilter::All, "Tutte")
                .changed();
            changed |= ui
                .selectable_value(&mut self.disc_filter, DiscFilter::Trotto, "Trotto")
                .changed();
            changed |= ui
                .selectable_value(&mut self.disc_filter, DiscFilter::Galoppo, "Galoppo")
                .changed();
            ui.separator();

            ui.label(RichText::new("Stato:").weak());
            changed |= ui
                .selectable_value(&mut self.status_filter, StatusFilter::All, "Tutte")
                .changed();
            changed |= ui
                .selectable_value(&mut self.status_filter, StatusFilter::Completed, "Con Risultato")
                .changed();
            changed |= ui
                .selectable_value(&mut self.status_filter, StatusFilter::Upcoming, "Da Disputare")
                .changed();
            ui.separator();

            if ui
                .add(
                    egui::TextEdit::singleline(&mut self.search_query)
                        .hint_text("Cerca ippodromo o cavallo...")
                        .desired_width(175.0),
                )
                .changed()
            {
                changed = true;
            }
            ui.separator();

            ui.label(RichText::new("Peso Mercato:").weak());
            let sl = ui.add(
                egui::Slider::new(&mut self.market_weight_pct, 0.0..=100.0)
                    .suffix("%")
                    .step_by(5.0),
            );
            if sl.drag_stopped() || (sl.lost_focus() && sl.changed()) {
                self.trigger_reload_date(self.selected_date.clone());
            }
            ui.separator();

            if ui.button("CSV").clicked() {
                self.export_filtered(true);
            }
            if ui.button("JSON").clicked() {
                self.export_filtered(false);
            }
        });
        if changed {
            self.recompute_filters();
        }
    }

    fn render_tab_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.selectable_value(
                &mut self.active_tab,
                ActiveTab::Races,
                RichText::new(format!("Corse & Pronostici ({})", self.filtered_indices.len()))
                    .strong(),
            );
            ui.selectable_value(
                &mut self.active_tab,
                ActiveTab::Comparison,
                RichText::new(format!(
                    "Risultati vs Pronostici ({})",
                    self.eval_summary.total.completed_races
                ))
                .strong(),
            );
            ui.selectable_value(
                &mut self.active_tab,
                ActiveTab::Highlights,
                RichText::new("Top Favoriti & Value Picks").strong(),
            );
        });
    }

    fn render_races_tab(&mut self, ui: &mut egui::Ui) {
        egui::SidePanel::left("meetings_sidebar")
            .resizable(true)
            .default_width(275.0)
            .width_range(210.0..=400.0)
            .show_inside(ui, |ui| {
                ui.label(RichText::new("Riunioni della giornata").strong());
                ui.separator();

                // Raggruppa per (is_foreign, track_name, discipline)
                let mut groups: BTreeMap<(u8, String, String), Vec<usize>> = BTreeMap::new();
                for &idx in &self.filtered_indices {
                    let rp = &self.all_races[idx];
                    groups
                        .entry((
                            if rp.is_foreign { 1 } else { 0 },
                            rp.track_name.clone(),
                            rp.discipline.short_label().to_string(),
                        ))
                        .or_default()
                        .push(idx);
                }

                egui::ScrollArea::vertical().show(ui, |ui| {
                    if groups.is_empty() {
                        ui.label(RichText::new("Nessuna corsa con questi filtri.").weak());
                        return;
                    }
                    for ((is_for, track, disc), idxs) in groups {
                        let done = idxs.iter().filter(|&&i| self.all_races[i].has_result).count();
                        let tag = if is_for == 0 { "ITA" } else { "EST" };
                        let tag_col = if is_for == 0 {
                            Color32::from_rgb(95, 210, 130)
                        } else {
                            Color32::from_rgb(130, 185, 255)
                        };
                        let header_label = format!("[{tag}] {track} ({disc})  {done}/{}", idxs.len());
                        let default_open = is_for == 0
                            || idxs
                                .iter()
                                .any(|&i| Some(self.all_races[i].race_db_id) == self.selected_race_id);

                        egui::CollapsingHeader::new(RichText::new(header_label).color(tag_col).strong())
                            .default_open(default_open)
                            .show(ui, |ui| {
                                for &i in &idxs {
                                    let rp = &self.all_races[i];
                                    let selected = Some(rp.race_db_id) == self.selected_race_id;
                                    let badge = if rp.has_result {
                                        let w_rank = rp
                                            .predictions
                                            .iter()
                                            .find(|p| p.actual_finish_pos == Some(1))
                                            .and_then(|p| p.rank_in_race);
                                        match w_rank {
                                            Some(1) => "[1° OK]",
                                            Some(2..=3) => "[TOP3]",
                                            _ => "[FIN]",
                                        }
                                    } else {
                                        "[...]"
                                    };
                                    let tqq = if rp.is_tqq { " TQQ" } else { "" };
                                    let label = format!(
                                        "C{} {} {}{} ",
                                        rp.race_number, rp.scheduled_time, badge, tqq
                                    );
                                    let col = if rp.has_result {
                                        let w_rank = rp
                                            .predictions
                                            .iter()
                                            .find(|p| p.actual_finish_pos == Some(1))
                                            .and_then(|p| p.rank_in_race);
                                        match w_rank {
                                            Some(1) => Color32::from_rgb(95, 225, 130),
                                            Some(2..=3) => Color32::from_rgb(245, 205, 90),
                                            _ => Color32::from_rgb(220, 145, 145),
                                        }
                                    } else {
                                        Color32::from_rgb(210, 218, 228)
                                    };

                                    if ui
                                        .selectable_label(
                                            selected,
                                            RichText::new(label).color(col).monospace(),
                                        )
                                        .clicked()
                                    {
                                        self.selected_race_id = Some(rp.race_db_id);
                                        self.selected_horse = None;
                                        self.selected_horse_history.clear();
                                    }
                                }
                            });
                    }
                });
            });

        // Pannello principale destra: dettagli corsa + tabella cavalli + dettaglio storico
        let Some(race_id) = self.selected_race_id else {
            ui.centered_and_justified(|ui| {
                ui.label("Seleziona una corsa dalla colonna di sinistra.");
            });
            return;
        };
        let Some(rp) = self
            .all_races
            .iter()
            .find(|r| r.race_db_id == race_id)
            .cloned()
        else {
            return;
        };

        let scope_txt = if rp.is_foreign { "ESTERO" } else { "ITALIA" };
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new(format!(
                    "{} {} [{}] - Corsa {} ({}) - {}",
                    rp.track_name,
                    rp.discipline.label().to_uppercase(),
                    scope_txt,
                    rp.race_number,
                    rp.scheduled_time,
                    rp.race_name
                ))
                .size(18.0)
                .strong()
                .color(Color32::WHITE),
            );
            if rp.is_tqq {
                ui.label(
                    RichText::new(" TQQ ")
                        .background_color(Color32::from_rgb(40, 125, 65))
                        .color(Color32::WHITE)
                        .strong(),
                );
            }
        });
        ui.label(
            RichText::new(format!(
                "Data: {}  |  Cat: {}  |  Dist: {}  |  Premio: {}  |  Terreno: {}  |  Attivi: {} (Piazz. top {})  |  Peso mercato: {:.0}%",
                rp.meeting_date,
                rp.race_category.as_deref().unwrap_or("-"),
                rp.distance_m
                    .map(|d| format!("{d}m"))
                    .unwrap_or_else(|| "n/d".into()),
                rp.prize_eur
                    .map(|p| format!("€{p:.0}"))
                    .unwrap_or_else(|| "n/d".into()),
                rp.going.as_deref().unwrap_or("n/d"),
                rp.active_runners,
                rp.place_slots,
                rp.market_weight_used * 100.0
            ))
            .weak(),
        );

        // Banner Esito Reale & Quote Pagate se la corsa è conclusa
        if rp.has_result {
            self.render_result_banner(ui, &rp);
        }

        ui.add_space(4.0);

        let avail_h = if self.selected_horse.is_some() {
            (ui.available_height() - 190.0).max(180.0)
        } else {
            ui.available_height()
        };

        let mut clicked_horse: Option<(String, String)> = None;
        let metric_hdr = if rp.discipline == Discipline::Trotto {
            "km/s"
        } else {
            "Rat"
        };

        egui::ScrollArea::horizontal().show(ui, |ui| {
            TableBuilder::new(ui)
                .id_salt("race_runners_table")
                .striped(true)
                .resizable(true)
                .max_scroll_height(avail_h)
                .cell_layout(egui::Layout::left_to_right(egui::Align::Center))
                .column(Column::initial(40.0).at_least(35.0)) // Rank
                .column(Column::initial(54.0).at_least(46.0)) // Arrivo
                .column(Column::initial(48.0).at_least(40.0)) // #
                .column(Column::initial(175.0).at_least(130.0)) // Cavallo
                .column(Column::initial(64.0)) // Forma
                .column(Column::initial(130.0)) // Guida/Fantino
                .column(Column::initial(115.0)) // Allenatore
                .column(Column::initial(50.0)) // km/s o Rat
                .column(Column::initial(60.0)) // P(Stat)
                .column(Column::initial(58.0)) // P(Mkt)
                .column(Column::initial(112.0)) // P(Fin) bar
                .column(Column::initial(58.0)) // P(Piaz)
                .column(Column::initial(52.0)) // Q.Fair
                .column(Column::initial(54.0)) // Q.SNAI
                .column(Column::initial(52.0)) // Q.Tot
                .column(Column::initial(62.0)) // Edge%
                .header(22.0, |mut header| {
                    for h in [
                        "Rk",
                        "Arrivo",
                        "#",
                        "Cavallo",
                        "Forma",
                        "Guida/Fantino",
                        "Allenatore",
                        metric_hdr,
                        "P(Stat)",
                        "P(Mkt)",
                        "P(Finale)",
                        "P(Piaz)",
                        "Q.Fair",
                        "Q.SNAI",
                        "Q.Tot",
                        "Edge%",
                    ] {
                        header.col(|ui| {
                            ui.strong(h);
                        });
                    }
                })
                .body(|mut body| {
                    for p in &rp.predictions {
                        body.row(23.0, |mut row| {
                            // Rank
                            row.col(|ui| {
                                let txt = p
                                    .rank_in_race
                                    .map(|r| format!("#{r}"))
                                    .unwrap_or_else(|| "-".into());
                                ui.label(txt);
                            });
                            // Arrivo reale
                            row.col(|ui| {
                                if let Some(ref fin) = p.actual_finish {
                                    let (txt, col) = finish_badge_style(fin);
                                    ui.label(RichText::new(txt).color(col).strong());
                                } else {
                                    ui.label(RichText::new("-").weak());
                                }
                            });
                            // # / steccato
                            row.col(|ui| {
                                let num = if p.is_scratched {
                                    "RT".into()
                                } else {
                                    match (p.saddle_number, p.draw_stall) {
                                        (Some(s), Some(st))
                                            if rp.discipline == Discipline::Galoppo =>
                                        {
                                            format!("{s}({st})")
                                        }
                                        (Some(s), _) => s.to_string(),
                                        _ => "-".into(),
                                    }
                                };
                                ui.label(num);
                            });
                            // Cavallo (cliccabile!)
                            row.col(|ui| {
                                let is_sel = self
                                    .selected_horse
                                    .as_ref()
                                    .map(|(id, _)| id == &p.horse_id)
                                    .unwrap_or(false);
                                let name = if p.is_scratched {
                                    format!("{} [RT]", p.horse_name)
                                } else {
                                    p.horse_name.clone()
                                };
                                let col = if p.is_scratched {
                                    Color32::from_rgb(130, 130, 140)
                                } else if p.actual_finish_pos == Some(1) {
                                    Color32::from_rgb(100, 235, 135)
                                } else {
                                    Color32::from_rgb(235, 240, 248)
                                };
                                if ui
                                    .selectable_label(is_sel, RichText::new(name).color(col))
                                    .clicked()
                                {
                                    clicked_horse =
                                        Some((p.horse_id.clone(), p.horse_name.clone()));
                                }
                            });
                            // Forma
                            row.col(|ui| {
                                ui.label(p.recent_form_code.as_deref().unwrap_or("-"));
                            });
                            // Guida/Fantino
                            row.col(|ui| {
                                ui.label(
                                    p.driver_jockey_name
                                        .as_deref()
                                        .map(|s| shorten(s, 17))
                                        .unwrap_or_else(|| "-".into()),
                                );
                            });
                            // Allenatore
                            row.col(|ui| {
                                ui.label(
                                    p.trainer_name
                                        .as_deref()
                                        .map(|s| shorten(s, 15))
                                        .unwrap_or_else(|| "-".into()),
                                );
                            });
                            // km/s o Rat
                            row.col(|ui| {
                                let mv = if rp.discipline == Discipline::Trotto {
                                    p.features
                                        .est_km_sec
                                        .map(format_km_time)
                                        .unwrap_or_else(|| "-".into())
                                } else {
                                    p.features
                                        .eff_rating
                                        .map(|r| format!("{r:.0}"))
                                        .or_else(|| p.rating_current.map(|r| format!("{r:.0}")))
                                        .unwrap_or_else(|| "-".into())
                                };
                                ui.label(mv);
                            });
                            // P(Stat)
                            row.col(|ui| {
                                ui.label(format!("{:.1}%", p.prob_win_stat * 100.0));
                            });
                            // P(Mkt)
                            row.col(|ui| {
                                ui.label(
                                    p.prob_win_market
                                        .map(|m| format!("{:.1}%", m * 100.0))
                                        .unwrap_or_else(|| "-".into()),
                                );
                            });
                            // P(Finale) con barra inline
                            row.col(|ui| {
                                if p.is_scratched {
                                    ui.label("0.0%");
                                } else {
                                    let pct = p.prob_win_final as f32;
                                    ui.add(
                                        egui::ProgressBar::new(pct.clamp(0.0, 1.0))
                                            .desired_width(102.0)
                                            .fill(prob_bar_color(pct))
                                            .text(format!("{:.1}%", pct * 100.0)),
                                    );
                                }
                            });
                            // P(Piaz)
                            row.col(|ui| {
                                ui.label(format!("{:.1}%", p.prob_place_final * 100.0));
                            });
                            // Q.Fair
                            row.col(|ui| {
                                ui.label(
                                    p.fair_odds_final
                                        .map(|q| format!("{q:.2}"))
                                        .unwrap_or_else(|| "-".into()),
                                );
                            });
                            // Q.SNAI
                            row.col(|ui| {
                                ui.label(
                                    p.odds_current
                                        .map(|q| format!("{q:.2}"))
                                        .unwrap_or_else(|| "-".into()),
                                );
                            });
                            // Q.Tot
                            row.col(|ui| {
                                ui.label(
                                    p.actual_tote_odds
                                        .map(|q| format!("{q:.2}"))
                                        .unwrap_or_else(|| "-".into()),
                                );
                            });
                            // Edge%
                            row.col(|ui| {
                                if let Some(e) = p.value_edge_pct {
                                    let col = if e >= 15.0 {
                                        Color32::from_rgb(95, 230, 130)
                                    } else if e >= 0.0 {
                                        Color32::from_rgb(200, 230, 160)
                                    } else {
                                        Color32::from_rgb(215, 135, 135)
                                    };
                                    ui.label(RichText::new(format!("{e:+.1}%")).color(col));
                                } else {
                                    ui.label("-");
                                }
                            });
                        });
                    }
                });
        });

        if let Some((hid, hname)) = clicked_horse {
            self.selected_horse = Some((hid.clone(), hname));
            self.selected_horse_history.clear();
            let _ = self.cmd_tx.send(WorkerCmd::LoadHorseHistory {
                horse_id: hid,
                before_date: rp.meeting_date.clone(),
            });
        }

        // Pannello dettaglio cavallo selezionato
        if let Some((ref hid, ref hname)) = self.selected_horse.clone() {
            if let Some(pred) = rp.predictions.iter().find(|p| &p.horse_id == hid) {
                ui.separator();
                self.render_horse_detail_panel(ui, pred, hname);
            }
        }
    }

    fn render_result_banner(&self, ui: &mut egui::Ui, rp: &RacePrediction) {
        let mut podium: Vec<&RunnerPrediction> = rp
            .predictions
            .iter()
            .filter(|p| matches!(p.actual_finish_pos, Some(1..=3)))
            .collect();
        podium.sort_by_key(|p| p.actual_finish_pos.unwrap_or(99));

        let winner = podium.iter().find(|p| p.actual_finish_pos == Some(1)).copied();
        let (verdict_txt, verdict_col) = match winner.and_then(|w| w.rank_in_race) {
            Some(1) => (
                "PRONOSTICO CENTRATO: #1 VINCENTE",
                Color32::from_rgb(95, 230, 130),
            ),
            Some(r @ 2..=3) => (
                match r {
                    2 => "VINCITORE NEI TOP-3 (nostro #2)",
                    _ => "VINCITORE NEI TOP-3 (nostro #3)",
                },
                Color32::from_rgb(245, 205, 90),
            ),
            Some(_) => ("SORPRESA FUORI TOP-3", Color32::from_rgb(245, 115, 115)),
            None => ("RISULTATO REGISTRATO", Color32::from_rgb(180, 190, 205)),
        };

        egui::Frame::new()
            .fill(Color32::from_rgb(28, 36, 46))
            .stroke(Stroke::new(1.0_f32, verdict_col))
            .inner_margin(8.0)
            .corner_radius(6.0)
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(verdict_txt).color(verdict_col).strong());
                    ui.separator();
                    let pod_txt: Vec<String> = podium
                        .iter()
                        .map(|p| {
                            format!(
                                "{}° {} (n.{})",
                                p.actual_finish_pos.unwrap_or(0),
                                p.horse_name,
                                p.saddle_number.map(|s| s.to_string()).unwrap_or_else(|| "?".into())
                            )
                        })
                        .collect();
                    ui.label(RichText::new(pod_txt.join("  |  ")).strong());
                });
                let mut payouts = Vec::new();
                if let Some(v) = rp.win_payout_eur {
                    payouts.push(format!("V. €{v:.2}"));
                }
                if let Some(ref pt) = rp.place_payouts_text {
                    payouts.push(format!("P. {pt}"));
                }
                if let Some(acc) = rp.exacta_payout_eur {
                    payouts.push(format!("Acc. €{acc:.2}"));
                }
                if let Some(trio) = rp.trio_payout_eur {
                    payouts.push(format!("T. €{trio:.2}"));
                }
                if !payouts.is_empty() {
                    ui.label(RichText::new(format!("Quote pagate: {}", payouts.join("   "))).weak());
                }
            });
    }

    fn render_horse_detail_panel(&mut self, ui: &mut egui::Ui, p: &RunnerPrediction, name: &str) {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(format!("Dettaglio: {name} ({})", p.horse_id))
                    .strong()
                    .color(Color32::from_rgb(130, 200, 255)),
            );
            ui.label(format!(
                "z-score -> Forma: {:+.2}  |  Velocità/Classe: {:+.2}  |  Attitudine: {:+.2}  |  Connessioni: {:+.2}  |  Corse storico usate: {}  |  Stop: {} gg",
                p.features.form_z,
                p.features.speed_class_z,
                p.features.aptitude_z,
                p.features.connections_z,
                p.features.history_runs_used,
                p.features.layoff_days.map(|d| d.to_string()).unwrap_or_else(|| "-".into())
            ));
            if ui.small_button("Chiudi").clicked() {
                self.selected_horse = None;
                self.selected_horse_history.clear();
            }
        });

        if self.selected_horse_history.is_empty() {
            ui.label(
                RichText::new("Nessuna prestazione precedente nel database (premi 'Sincronizza Tutto' per scaricare gli storici).").weak(),
            );
            return;
        }

        egui::ScrollArea::horizontal().show(ui, |ui| {
            TableBuilder::new(ui)
                .id_salt("horse_history_table")
                .striped(true)
                .max_scroll_height(130.0)
                .column(Column::initial(85.0)) // Data
                .column(Column::initial(65.0)) // Arrivo
                .column(Column::initial(120.0)) // Ippodromo
                .column(Column::initial(70.0)) // Distanza
                .column(Column::initial(80.0)) // Terreno
                .column(Column::initial(105.0)) // Cat
                .column(Column::initial(65.0)) // Tempo/Dist
                .column(Column::initial(60.0)) // Quota
                .column(Column::initial(130.0)) // Guida/Fantino
                .header(19.0, |mut h| {
                    for lbl in [
                        "Data",
                        "Arr.",
                        "Ippodromo",
                        "Dist.",
                        "Terreno",
                        "Categoria",
                        "Tempo",
                        "Quota",
                        "Guida/Fantino",
                    ] {
                        h.col(|ui| {
                            ui.strong(lbl);
                        });
                    }
                })
                .body(|mut body| {
                    for r in &self.selected_horse_history {
                        body.row(19.0, |mut row| {
                            row.col(|ui| {
                                ui.label(
                                    r.perf_date
                                        .as_deref()
                                        .or(r.perf_date_raw.as_deref())
                                        .unwrap_or("-"),
                                );
                            });
                            row.col(|ui| {
                                let arr = match (r.finish_raw.as_deref(), r.starters) {
                                    (Some(f), Some(st)) => format!("{f}/{st}"),
                                    (Some(f), None) => f.to_string(),
                                    _ => "-".into(),
                                };
                                ui.label(arr);
                            });
                            row.col(|ui| {
                                ui.label(r.track_name.as_deref().unwrap_or("-"));
                            });
                            row.col(|ui| {
                                ui.label(
                                    r.distance_m
                                        .map(|d| format!("{d}m"))
                                        .unwrap_or_else(|| "-".into()),
                                );
                            });
                            row.col(|ui| {
                                ui.label(r.going.as_deref().unwrap_or("-"));
                            });
                            row.col(|ui| {
                                ui.label(
                                    r.race_category
                                        .as_deref()
                                        .map(|s| shorten(s, 14))
                                        .unwrap_or_else(|| "-".into()),
                                );
                            });
                            row.col(|ui| {
                                let tm = r
                                    .km_time_sec
                                    .map(format_km_time)
                                    .or_else(|| r.margin_text.clone())
                                    .unwrap_or_else(|| "-".into());
                                ui.label(tm);
                            });
                            row.col(|ui| {
                                ui.label(
                                    r.tote_odds
                                        .map(|q| format!("{q:.2}"))
                                        .unwrap_or_else(|| "-".into()),
                                );
                            });
                            row.col(|ui| {
                                ui.label(
                                    r.driver_jockey_name
                                        .as_deref()
                                        .map(|s| shorten(s, 18))
                                        .unwrap_or_else(|| "-".into()),
                                );
                            });
                        });
                    }
                });
        });
    }

    fn render_comparison_tab(&mut self, ui: &mut egui::Ui) {
        let ev = &self.eval_summary;
        ui.label(
            RichText::new("Accuratezza Pronostici vs Risultati Reali (Zero Data Leakage)")
                .size(16.0)
                .strong(),
        );
        ui.add_space(4.0);

        TableBuilder::new(ui)
            .id_salt("segment_summary_table")
            .striped(true)
            .max_scroll_height(155.0)
            .column(Column::initial(140.0))
            .column(Column::initial(110.0))
            .column(Column::initial(130.0))
            .column(Column::initial(130.0))
            .column(Column::initial(130.0))
            .column(Column::initial(85.0))
            .column(Column::initial(150.0))
            .column(Column::initial(150.0))
            .header(22.0, |mut h| {
                for lbl in [
                    "Segmento",
                    "Concluse / Tot",
                    "Top-1 Vincente",
                    "Vinc. nei Top-3",
                    "Top-1 Piazzato",
                    "Brier",
                    "ROI €1 Top-1",
                    "ROI €1 Value",
                ] {
                    h.col(|ui| {
                        ui.strong(lbl);
                    });
                }
            })
            .body(|mut body| {
                for g in [&ev.total, &ev.italia, &ev.estero, &ev.trotto, &ev.galoppo] {
                    body.row(22.0, |mut row| {
                        row.col(|ui| {
                            ui.strong(&g.label);
                        });
                        row.col(|ui| {
                            ui.label(format!("{} / {}", g.completed_races, g.total_races));
                        });
                        row.col(|ui| {
                            ui.label(format!(
                                "{}/{} ({:.1}%)",
                                g.top1_wins,
                                g.completed_races,
                                g.top1_win_pct()
                            ));
                        });
                        row.col(|ui| {
                            ui.label(format!(
                                "{}/{} ({:.1}%)",
                                g.top3_wins,
                                g.completed_races,
                                g.top3_win_pct()
                            ));
                        });
                        row.col(|ui| {
                            ui.label(format!(
                                "{}/{} ({:.1}%)",
                                g.top1_placed,
                                g.completed_races,
                                g.top1_place_pct()
                            ));
                        });
                        row.col(|ui| {
                            ui.label(
                                g.mean_brier_score()
                                    .map(|b| format!("{b:.4}"))
                                    .unwrap_or_else(|| "-".into()),
                            );
                        });
                        row.col(|ui| {
                            if let Some(roi) = g.top1_roi_pct() {
                                let col = if roi >= 0.0 {
                                    Color32::from_rgb(95, 230, 130)
                                } else {
                                    Color32::from_rgb(235, 135, 135)
                                };
                                ui.label(
                                    RichText::new(format!(
                                        "{:+.1}% (€{:+.2})",
                                        roi, g.top1_roi_profit_eur
                                    ))
                                    .color(col),
                                );
                            } else {
                                ui.label("-");
                            }
                        });
                        row.col(|ui| {
                            if let Some(roi) = g.value_roi_pct() {
                                let col = if roi >= 0.0 {
                                    Color32::from_rgb(95, 230, 130)
                                } else {
                                    Color32::from_rgb(235, 135, 135)
                                };
                                ui.label(
                                    RichText::new(format!(
                                        "{:+.1}% ({}/{})",
                                        roi, g.value_wins, g.value_bets
                                    ))
                                    .color(col),
                                );
                            } else {
                                ui.label("-");
                            }
                        });
                    });
                }
            });

        ui.add_space(10.0);
        ui.label(RichText::new("Corse Concluse - Confronto Diretto").size(15.0).strong());
        ui.add_space(3.0);

        let allowed_ids: std::collections::HashSet<i64> = self
            .filtered_indices
            .iter()
            .map(|&i| self.all_races[i].race_db_id)
            .collect();
        let filtered_comps: Vec<_> = ev
            .comparisons
            .iter()
            .filter(|c| allowed_ids.contains(&c.race_db_id))
            .cloned()
            .collect();

        let mut jump_to_race = None;
        let comp_max_h = ui.available_height();
        egui::ScrollArea::horizontal().show(ui, |ui| {
            TableBuilder::new(ui)
                .id_salt("completed_comparison_table")
                .striped(true)
                .resizable(true)
                .max_scroll_height(comp_max_h)
                .column(Column::initial(52.0)) // Ora
                .column(Column::initial(135.0)) // Ippodromo
                .column(Column::initial(42.0)) // Amb
                .column(Column::initial(42.0)) // Disc
                .column(Column::initial(42.0)) // Corsa
                .column(Column::initial(185.0)) // 1° Pronosticato
                .column(Column::initial(60.0)) // Arr Fav
                .column(Column::initial(175.0)) // Vincitore Reale
                .column(Column::initial(58.0)) // Rank Pron Vinc
                .column(Column::initial(68.0)) // P(Fin) Vinc
                .column(Column::initial(58.0)) // Quota
                .column(Column::initial(85.0)) // Esito
                .header(22.0, |mut h| {
                    for lbl in [
                        "Ora",
                        "Ippodromo",
                        "Amb.",
                        "Disc.",
                        "Corsa",
                        "1° Pronosticato (P%)",
                        "Arr.Fav",
                        "Vincitore Reale",
                        "Rk Vinc.",
                        "P(Fin) V.",
                        "Quota",
                        "Esito",
                    ] {
                        h.col(|ui| {
                            ui.strong(lbl);
                        });
                    }
                })
                .body(|mut body| {
                    for c in &filtered_comps {
                        body.row(22.0, |mut row| {
                            row.col(|ui| {
                                ui.label(&c.scheduled_time);
                            });
                            row.col(|ui| {
                                if ui.link(shorten(&c.track_name, 18)).clicked() {
                                    jump_to_race = Some(c.race_db_id);
                                }
                            });
                            row.col(|ui| {
                                ui.label(if c.is_foreign { "EST" } else { "ITA" });
                            });
                            row.col(|ui| {
                                ui.label(c.discipline.short_label());
                            });
                            row.col(|ui| {
                                ui.label(format!("C{}", c.race_number));
                            });
                            row.col(|ui| {
                                ui.label(format!(
                                    "{} ({:.1}%)",
                                    shorten(&c.fav_horse_name, 16),
                                    c.fav_prob_pct
                                ));
                            });
                            row.col(|ui| {
                                let (txt, col) = finish_badge_style(&c.fav_actual_finish);
                                ui.label(RichText::new(txt).color(col));
                            });
                            row.col(|ui| {
                                ui.label(format!(
                                    "{}{}",
                                    shorten(&c.winner_horse_name, 17),
                                    c.winner_saddle
                                        .map(|s| format!(" (#{s})"))
                                        .unwrap_or_default()
                                ));
                            });
                            row.col(|ui| {
                                ui.label(
                                    c.winner_pred_rank
                                        .map(|r| format!("#{r}"))
                                        .unwrap_or_else(|| "-".into()),
                                );
                            });
                            row.col(|ui| {
                                ui.label(format!("{:.1}%", c.winner_prob_pct));
                            });
                            row.col(|ui| {
                                ui.label(
                                    c.winner_payout
                                        .map(|q| format!("{q:.2}"))
                                        .unwrap_or_else(|| "-".into()),
                                );
                            });
                            row.col(|ui| {
                                let (txt, col) = match c.outcome {
                                    PredictionOutcome::HitTop1 => {
                                        ("[✓ TOP-1]", Color32::from_rgb(95, 230, 130))
                                    }
                                    PredictionOutcome::HitTop3 => {
                                        ("[★ TOP-3]", Color32::from_rgb(245, 205, 90))
                                    }
                                    PredictionOutcome::Miss => {
                                        ("[✗ MISS]", Color32::from_rgb(245, 115, 115))
                                    }
                                };
                                ui.label(RichText::new(txt).color(col).strong());
                            });
                        });
                    }
                });
        });

        if let Some(rid) = jump_to_race {
            self.selected_race_id = Some(rid);
            self.active_tab = ActiveTab::Races;
        }
    }

    fn render_highlights_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.checkbox(
                &mut self.highlights_only_upcoming,
                "Mostra solo corse ancora da disputare",
            );
        });
        ui.add_space(4.0);

        let mut favorites: Vec<RunnerPrediction> = Vec::new();
        let mut values: Vec<RunnerPrediction> = Vec::new();

        for &idx in &self.filtered_indices {
            let rp = &self.all_races[idx];
            if self.highlights_only_upcoming && rp.has_result {
                continue;
            }
            if rp.active_runners < 3 {
                continue;
            }
            if let Some(f) = rp
                .predictions
                .iter()
                .find(|p| !p.is_scratched && p.rank_in_race == Some(1))
            {
                favorites.push(f.clone());
            }
            for p in &rp.predictions {
                if !p.is_scratched
                    && p.features.history_runs_used >= 2
                    && p.prob_win_stat >= 0.12
                    && p.value_edge_pct.unwrap_or(-999.0) >= 10.0
                {
                    values.push(p.clone());
                }
            }
        }

        favorites.sort_by(|a, b| {
            b.prob_win_final
                .partial_cmp(&a.prob_win_final)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        values.sort_by(|a, b| {
            b.value_edge_pct
                .unwrap_or(-999.0)
                .partial_cmp(&a.value_edge_pct.unwrap_or(-999.0))
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut jump_race = None;
        let col_max_h = (ui.available_height() - 28.0).max(200.0);
        ui.columns(2, |cols| {
            cols[0].label(RichText::new("Top Favoriti (Probabilità Finale)").size(15.0).strong());
            TableBuilder::new(&mut cols[0])
                .id_salt("fav_highlights_table")
                .striped(true)
                .max_scroll_height(col_max_h)
                .column(Column::initial(110.0))
                .column(Column::initial(65.0))
                .column(Column::initial(145.0))
                .column(Column::initial(60.0))
                .column(Column::initial(60.0))
                .column(Column::initial(55.0))
                .column(Column::initial(52.0))
                .header(22.0, |mut h| {
                    for lbl in ["Ippodromo", "Corsa", "Cavallo", "P(Fin)", "P(Piaz)", "Q.SNAI", "Arr."] {
                        h.col(|ui| {
                            ui.strong(lbl);
                        });
                    }
                })
                .body(|mut body| {
                    for f in favorites.iter().take(40) {
                        body.row(21.0, |mut row| {
                            row.col(|ui| {
                                if ui.link(shorten(&f.track_name, 14)).clicked() {
                                    jump_race = Some(f.race_db_id);
                                }
                            });
                            row.col(|ui| {
                                ui.label(format!("C{} {}", f.race_number, f.scheduled_time));
                            });
                            row.col(|ui| {
                                ui.label(shorten(&f.horse_name, 18));
                            });
                            row.col(|ui| {
                                ui.label(format!("{:.1}%", f.prob_win_final * 100.0));
                            });
                            row.col(|ui| {
                                ui.label(format!("{:.1}%", f.prob_place_final * 100.0));
                            });
                            row.col(|ui| {
                                ui.label(
                                    f.odds_current
                                        .map(|q| format!("{q:.2}"))
                                        .unwrap_or_else(|| "-".into()),
                                );
                            });
                            row.col(|ui| {
                                if let Some(ref fin) = f.actual_finish {
                                    let (txt, col) = finish_badge_style(fin);
                                    ui.label(RichText::new(txt).color(col).strong());
                                } else {
                                    ui.label("-");
                                }
                            });
                        });
                    }
                });

            cols[1].label(
                RichText::new("Segnalazioni Value (P(Stat) >= 12%, Edge >= +10%)")
                    .size(15.0)
                    .strong(),
            );
            TableBuilder::new(&mut cols[1])
                .id_salt("val_highlights_table")
                .striped(true)
                .max_scroll_height(col_max_h)
                .column(Column::initial(110.0))
                .column(Column::initial(65.0))
                .column(Column::initial(145.0))
                .column(Column::initial(58.0))
                .column(Column::initial(54.0))
                .column(Column::initial(54.0))
                .column(Column::initial(62.0))
                .column(Column::initial(52.0))
                .header(22.0, |mut h| {
                    for lbl in [
                        "Ippodromo",
                        "Corsa",
                        "Cavallo",
                        "P(Stat)",
                        "Q.Fair",
                        "Q.SNAI",
                        "Edge%",
                        "Arr.",
                    ] {
                        h.col(|ui| {
                            ui.strong(lbl);
                        });
                    }
                })
                .body(|mut body| {
                    for v in values.iter().take(40) {
                        body.row(21.0, |mut row| {
                            row.col(|ui| {
                                if ui.link(shorten(&v.track_name, 14)).clicked() {
                                    jump_race = Some(v.race_db_id);
                                }
                            });
                            row.col(|ui| {
                                ui.label(format!("C{} {}", v.race_number, v.scheduled_time));
                            });
                            row.col(|ui| {
                                ui.label(shorten(&v.horse_name, 18));
                            });
                            row.col(|ui| {
                                ui.label(format!("{:.1}%", v.prob_win_stat * 100.0));
                            });
                            row.col(|ui| {
                                ui.label(
                                    v.fair_odds_stat
                                        .map(|q| format!("{q:.2}"))
                                        .unwrap_or_else(|| "-".into()),
                                );
                            });
                            row.col(|ui| {
                                ui.label(
                                    v.odds_current
                                        .map(|q| format!("{q:.2}"))
                                        .unwrap_or_else(|| "-".into()),
                                );
                            });
                            row.col(|ui| {
                                let e = v.value_edge_pct.unwrap_or(0.0);
                                ui.label(
                                    RichText::new(format!("{e:+.1}%"))
                                        .color(Color32::from_rgb(95, 230, 130)),
                                );
                            });
                            row.col(|ui| {
                                if let Some(ref fin) = v.actual_finish {
                                    let (txt, col) = finish_badge_style(fin);
                                    ui.label(RichText::new(txt).color(col).strong());
                                } else {
                                    ui.label("-");
                                }
                            });
                        });
                    }
                });
        });

        if let Some(rid) = jump_race {
            self.selected_race_id = Some(rid);
            self.active_tab = ActiveTab::Races;
        }
    }
}

fn kpi_card(ui: &mut egui::Ui, title: &str, value: &str, subtitle: &str, accent: Color32) {
    egui::Frame::new()
        .fill(Color32::from_rgb(28, 34, 43))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(48, 56, 68)))
        .corner_radius(6.0)
        .inner_margin(Vec2::new(10.0, 6.0))
        .show(ui, |ui| {
            ui.set_min_width(135.0);
            ui.vertical(|ui| {
                ui.label(RichText::new(title).small().weak());
                ui.label(RichText::new(value).size(16.0).strong().color(accent));
                ui.label(RichText::new(subtitle).small().color(Color32::from_rgb(175, 185, 200)));
            });
        });
}

fn finish_badge_style(fin: &str) -> (String, Color32) {
    match fin.trim().to_ascii_uppercase().as_str() {
        "1" => ("1°".into(), Color32::from_rgb(95, 235, 130)),
        "2" => ("2°".into(), Color32::from_rgb(245, 210, 95)),
        "3" => ("3°".into(), Color32::from_rgb(235, 165, 100)),
        "RT" | "RC" => (fin.to_string(), Color32::from_rgb(140, 145, 155)),
        "RP" | "RA" | "FE" => (fin.to_string(), Color32::from_rgb(245, 120, 120)),
        other => {
            if other.parse::<u32>().is_ok() {
                (format!("{other}°"), Color32::from_rgb(195, 205, 218))
            } else {
                (other.to_string(), Color32::from_rgb(170, 178, 190))
            }
        }
    }
}

fn prob_bar_color(pct: f32) -> Color32 {
    if pct >= 35.0 {
        Color32::from_rgb(46, 155, 92)
    } else if pct >= 18.0 {
        Color32::from_rgb(42, 118, 175)
    } else {
        Color32::from_rgb(76, 92, 115)
    }
}

fn format_km_time(sec: f64) -> String {
    let mins = (sec / 60.0).floor() as u32;
    let rem = sec - (mins as f64 * 60.0);
    format!("{mins}.{rem:04.1}")
}

fn shorten(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}


