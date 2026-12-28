//! Esportazione C-ABI e shell principale della GUI nativa in `ippica_gui.dll`.

mod charts;
mod tab_archive;
mod tab_races;
mod tab_real_bets;
mod tab_results;
mod tab_wfo;
mod wfo_details;

use chrono::{Duration, NaiveDate};
use eframe::egui::{self, Color32, RichText, Stroke};
use ippica_contracts::{
    country_from_track_code, ArchiveOverview, AutobetOutcome, AutobetRequest, Discipline,
    EvaluationSummary, GuiCommand, GuiEvent, GuiHostBridge, ModelParams, NewRealBet,
    PastPerformanceRow, RacePrediction, RealBetPerformanceSummary, SyncProgress, WfoConfig,
    WfoResult, WfoRunRecord, WfoUiSettings,
};
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration as StdDuration, Instant};

/// Scheda attiva dell'interfaccia grafica.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveTab {
    Races,
    RealBets,
    Results,
    Archive,
    Wfo,
}

/// Stato completo della finestra desktop.
struct IppicaGuiApp {
    cmd_tx: Sender<GuiCommand>,
    evt_rx: Receiver<GuiEvent>,
    pause_flag: Arc<AtomicBool>,
    stop_flag: Arc<AtomicBool>,
    wfo_running: bool,
    today_date: String,
    selected_date: String,
    dates: Vec<String>,
    active_tab: ActiveTab,
    selected_country: Option<String>,
    discipline: Option<Discipline>,
    search: String,
    only_recommended_bets: bool,
    show_selected_date_all: bool,
    auto_refresh_mins: u64,
    last_refresh: Option<Instant>,
    busy: bool,
    progress: Option<SyncProgress>,
    status_msg: String,
    active_params: ModelParams,
    races: Vec<RacePrediction>,
    upcoming: Vec<RacePrediction>,
    evaluation: Option<EvaluationSummary>,
    selected_race_id: Option<i64>,
    horse_modal: Option<(String, String, Vec<PastPerformanceRow>)>,
    archive_from: String,
    archive_to: String,
    archive_force_zero: bool,
    archive_reset_armed: bool,
    archive_overview: ArchiveOverview,
    wfo_config: WfoConfig,
    wfo_start_input: String,
    wfo_start_initialized: bool,
    wfo_result: Option<WfoResult>,
    wfo_history: Vec<WfoRunRecord>,
    expanded_wfo_segments: HashSet<String>,
    expanded_wfo_folds: HashSet<usize>,
    selected_wfo_segment: Option<String>,
    selected_wfo_fold: Option<usize>,
    chart_mode: u8,
    show_ev_line: bool,
    show_real_line: bool,
    real_bets: RealBetPerformanceSummary,
    real_drafts: HashMap<(i64, String), (f64, f64)>,
    manual_bet_draft: tab_real_bets::ManualBetDraft,
    last_autobet_request: Option<AutobetRequest>,
    last_saved_wfo_settings: Option<WfoUiSettings>,
    settings_dirty_since: Option<Instant>,
    autobet_modal: Option<AutobetOutcome>,
    frames_rendered: u32,
    exit_after_frames: Option<u32>,
}

/// Individua la data di inizio della serie continua più recente in `synced_dates`.
fn detect_contiguous_start(synced_dates: &[String]) -> Option<String> {
    if synced_dates.is_empty() {
        return None;
    }
    let mut parsed: Vec<NaiveDate> = synced_dates
        .iter()
        .filter_map(|s| NaiveDate::parse_from_str(s, "%Y-%m-%d").ok())
        .collect();
    if parsed.is_empty() {
        return None;
    }
    parsed.sort();
    let mut cur = *parsed.last().unwrap();
    for d in parsed.iter().rev().skip(1) {
        if (cur - *d).num_days() <= 7 {
            cur = *d;
        } else {
            break;
        }
    }
    Some(cur.format("%Y-%m-%d").to_string())
}

impl IppicaGuiApp {
    /// Inizializza lo stato della GUI e richiede i dati iniziali al worker host.
    fn new(_ctx: egui::Context, bridge: GuiHostBridge) -> Self {
        let today = bridge.config.today_date.clone();
        let default_from = NaiveDate::parse_from_str(&today, "%Y-%m-%d")
            .map(|d| (d - Duration::days(89)).format("%Y-%m-%d").to_string())
            .unwrap_or_else(|_| today.clone());
        let active_tab = match bridge.config.initial_tab.as_deref() {
            Some("real_bets") | Some("puntate") => ActiveTab::RealBets,
            Some("results") => ActiveTab::Results,
            Some("archive") => ActiveTab::Archive,
            Some("wfo") => ActiveTab::Wfo,
            _ => ActiveTab::Races,
        };
        let wfo_config = WfoConfig {
            today_date: today.clone(),
            ..Default::default()
        };
        let app = Self {
            cmd_tx: bridge.cmd_tx,
            evt_rx: bridge.evt_rx,
            pause_flag: bridge.pause_flag,
            stop_flag: bridge.stop_flag,
            wfo_running: false,
            today_date: today.clone(),
            selected_date: today.clone(),
            dates: Vec::new(),
            active_tab,
            selected_country: None,
            discipline: None,
            search: String::new(),
            only_recommended_bets: false,
            show_selected_date_all: false,
            auto_refresh_mins: bridge.config.auto_refresh_mins,
            last_refresh: None,
            busy: false,
            progress: None,
            status_msg: "Pronto".into(),
            active_params: ModelParams::default(),
            races: Vec::new(),
            upcoming: Vec::new(),
            evaluation: None,
            selected_race_id: None,
            horse_modal: None,
            archive_from: default_from.clone(),
            archive_to: today.clone(),
            archive_force_zero: false,
            archive_reset_armed: false,
            archive_overview: ArchiveOverview::default(),
            wfo_config,
            wfo_start_input: String::new(),
            wfo_start_initialized: false,
            wfo_result: None,
            wfo_history: Vec::new(),
            expanded_wfo_segments: HashSet::new(),
            expanded_wfo_folds: HashSet::new(),
            selected_wfo_segment: None,
            selected_wfo_fold: None,
            chart_mode: 0,
            show_ev_line: true,
            show_real_line: true,
            real_bets: RealBetPerformanceSummary::default(),
            real_drafts: HashMap::new(),
            manual_bet_draft: tab_real_bets::ManualBetDraft::new(&today),
            last_autobet_request: None,
            last_saved_wfo_settings: None,
            settings_dirty_since: None,
            autobet_modal: None,
            frames_rendered: 0,
            exit_after_frames: bridge.config.exit_after_frames,
        };
        let _ = app.cmd_tx.send(GuiCommand::LoadDate {
            date: today.clone(),
            params: app.active_params.clone(),
        });
        let _ = app.cmd_tx.send(GuiCommand::RefreshArchiveOverview {
            from_date: default_from,
            to_date: today,
        });
        if !bridge.config.no_initial_sync {
            let _ = app.cmd_tx.send(GuiCommand::SyncFast {
                giorno: "oggi".into(),
                params: app.active_params.clone(),
            });
        }
        app
    }

    /// Richiede l'arresto immediato della sincronizzazione o della WFO tramite flag atomico.
    fn trigger_stop(&mut self) {
        self.pause_flag.store(false, Ordering::SeqCst);
        self.stop_flag.store(true, Ordering::SeqCst);
        self.status_msg = "Arresto operazione in corso...".into();
    }

    /// Alterna lo stato di pausa / ripresa del motore Walk-Forward Optimization.
    fn toggle_wfo_pause(&mut self) {
        let now_paused = !self.pause_flag.load(Ordering::SeqCst);
        self.pause_flag.store(now_paused, Ordering::SeqCst);
        self.status_msg = if now_paused {
            "WFO in pausa — premi Riprendi per continuare.".into()
        } else {
            "Ripresa Walk-Forward Optimization in corso...".into()
        };
    }

    /// Elabora tutti gli eventi asincroni ricevuti dal thread orchestratore host.
    fn drain_events(&mut self) {
        while let Ok(evt) = self.evt_rx.try_recv() {
            match evt {
                GuiEvent::DataLoaded { date, dates, races, upcoming, evaluation, active_params } => {
                    self.selected_date = date;
                    self.dates = dates;
                    self.races = races;
                    self.upcoming = upcoming;
                    self.evaluation = Some(evaluation);
                    self.active_params = active_params;
                    self.busy = false;
                    self.progress = None;
                }
                GuiEvent::Progress(p) => {
                    self.status_msg = p.message.clone();
                    self.progress = Some(p);
                    self.busy = true;
                }
                GuiEvent::SyncFinished { date, dates, races, upcoming, evaluation, message, timestamp } => {
                    self.selected_date = date;
                    self.dates = dates;
                    self.races = races;
                    self.upcoming = upcoming;
                    self.evaluation = Some(evaluation);
                    self.busy = false;
                    self.progress = None;
                    self.last_refresh = Some(Instant::now());
                    self.status_msg = format!("{message} ({timestamp})");
                }
                GuiEvent::ArchiveOverview(ov) => {
                    if !self.wfo_start_initialized {
                        let start = detect_contiguous_start(&ov.synced_dates)
                            .or_else(|| ov.oldest_race_date.clone());
                        if let Some(s) = start {
                            self.wfo_start_input = s.clone();
                            self.wfo_config.start_date = Some(s);
                            self.wfo_start_initialized = true;
                        }
                    }
                    self.archive_overview = ov;
                }
                GuiEvent::ArchiveFinished { overview, message } => {
                    self.archive_overview = overview;
                    self.busy = false;
                    self.progress = None;
                    self.stop_flag.store(false, Ordering::SeqCst);
                    self.status_msg = message;
                }
                GuiEvent::WfoFinished { result, history } => {
                    self.wfo_result = Some(result);
                    self.wfo_history = history;
                    self.expanded_wfo_segments.clear();
                    self.expanded_wfo_folds.clear();
                    self.selected_wfo_segment = None;
                    self.selected_wfo_fold = None;
                    self.wfo_running = false;
                    self.pause_flag.store(false, Ordering::SeqCst);
                    self.stop_flag.store(false, Ordering::SeqCst);
                    self.busy = false;
                    self.progress = None;
                    self.status_msg = "Walk-Forward Optimization completato.".into();
                }
                GuiEvent::WfoHistoryLoaded { history, latest, active_params, saved_settings } => {
                    self.wfo_history = history;
                    if self.wfo_result.is_none() { self.wfo_result = latest; }
                    self.active_params = active_params;
                    if let Some(s) = saved_settings {
                        s.apply_to_config(&mut self.wfo_config);
                        self.show_ev_line = s.show_ev_line;
                        if let Some(ref sd) = s.start_date {
                            self.wfo_start_input = sd.clone();
                            self.wfo_start_initialized = true;
                        }
                        self.last_saved_wfo_settings = Some(s);
                    }
                }
                GuiEvent::AutobetFinished { outcome } => {
                    self.busy = false;
                    self.progress = None;
                    self.status_msg = outcome.message.clone();
                    self.autobet_modal = Some(outcome);
                }
                GuiEvent::RealBetsLoaded { summary, message } => {
                    self.real_bets = summary;
                    self.busy = false;
                    self.progress = None;
                    if let Some(m) = message {
                        self.status_msg = m;
                    }
                }
                GuiEvent::WfoReset { active_params, message } => {
                    self.wfo_result = None;
                    self.wfo_history.clear();
                    self.expanded_wfo_segments.clear();
                    self.expanded_wfo_folds.clear();
                    self.selected_wfo_segment = None;
                    self.selected_wfo_fold = None;
                    self.wfo_config = WfoConfig {
                        today_date: self.today_date.clone(),
                        start_date: detect_contiguous_start(&self.archive_overview.synced_dates)
                            .or_else(|| self.archive_overview.oldest_race_date.clone()),
                        ..Default::default()
                    };
                    self.wfo_start_input = self.wfo_config.start_date.clone().unwrap_or_default();
                    self.show_ev_line = true;
                    self.last_saved_wfo_settings = None;
                    self.settings_dirty_since = None;
                    self.active_params = active_params;
                    self.wfo_running = false;
                    self.pause_flag.store(false, Ordering::SeqCst);
                    self.stop_flag.store(false, Ordering::SeqCst);
                    self.busy = false;
                    self.progress = None;
                    self.status_msg = message;
                }
                GuiEvent::DatabaseReset { overview, message } => {
                    self.archive_overview = overview;
                    self.races.clear();
                    self.upcoming.clear();
                    self.evaluation = None;
                    self.wfo_result = None;
                    self.wfo_history.clear();
                    self.expanded_wfo_segments.clear();
                    self.selected_wfo_segment = None;
                    self.selected_wfo_fold = None;
                    self.selected_race_id = None;
                    self.archive_reset_armed = false;
                    self.wfo_start_initialized = false;
                    self.wfo_start_input.clear();
                    self.wfo_config.start_date = None;
                    self.busy = false;
                    self.progress = None;
                    self.status_msg = message;
                }
                GuiEvent::HorseHistory { horse_id, rows } => {
                    if let Some(ref mut m) = self.horse_modal {
                        if m.0 == horse_id { m.2 = rows; }
                    }
                }
                GuiEvent::Error(e) => {
                    self.wfo_running = false;
                    self.pause_flag.store(false, Ordering::SeqCst);
                    self.stop_flag.store(false, Ordering::SeqCst);
                    self.busy = false;
                    self.progress = None;
                    self.status_msg = format!("Errore: {e}");
                }
            }
        }
    }

    /// Restituisce i paesi disponibili nelle corse fornite (`ITALIA` per primo, poi ordine alfabetico).
    fn available_countries(source: &[RacePrediction]) -> Vec<String> {
        let mut countries: Vec<String> = source
            .iter()
            .map(|r| country_from_track_code(&r.track_code, r.is_foreign).to_string())
            .collect();
        countries.sort();
        countries.dedup();
        if let Some(pos) = countries.iter().position(|c| c == "ITALIA") {
            let it = countries.remove(pos);
            countries.insert(0, it);
        }
        countries
    }

    /// Filtra un elenco di corse secondo paese, disciplina e ricerca testuale.
    fn apply_filters<'a>(&self, source: &'a [RacePrediction]) -> Vec<&'a RacePrediction> {
        let q = self.search.trim().to_ascii_lowercase();
        source
            .iter()
            .filter(|r| match self.selected_country.as_deref() {
                Some(c) if !c.is_empty() => country_from_track_code(&r.track_code, r.is_foreign).eq_ignore_ascii_case(c),
                _ => true,
            })
            .filter(|r| self.discipline.map(|d| r.discipline == d).unwrap_or(true))
            .filter(|r| {
                q.is_empty()
                    || r.track_name.to_ascii_lowercase().contains(&q)
                    || r.race_name.to_ascii_lowercase().contains(&q)
                    || r.predictions.iter().any(|p| p.horse_name.to_ascii_lowercase().contains(&q))
            })
            .collect()
    }

    /// Mostra la barra superiore con titolo, selettore data, pulsanti sync, STOP e tab.
    fn render_top_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("SNAI Ippica Bot").strong().size(18.0).color(Color32::from_rgb(96, 178, 255)));
            ui.separator();
            egui::ComboBox::from_id_salt("date_sel")
                .selected_text(&self.selected_date)
                .show_ui(ui, |ui| {
                    for d in self.dates.clone() {
                        if ui.selectable_label(self.selected_date == d, &d).clicked() {
                            self.selected_date = d.clone();
                            let _ = self.cmd_tx.send(GuiCommand::LoadDate { date: d, params: self.active_params.clone() });
                        }
                    }
                });
            let mut top_date = NaiveDate::parse_from_str(&self.selected_date, "%Y-%m-%d")
                .unwrap_or_else(|_| NaiveDate::parse_from_str(&self.today_date, "%Y-%m-%d").unwrap_or_default());
            if ui.add(egui_extras::DatePickerButton::new(&mut top_date).id_salt("top_date_picker")).changed() {
                let iso = top_date.format("%Y-%m-%d").to_string();
                self.selected_date = iso.clone();
                let _ = self.cmd_tx.send(GuiCommand::LoadDate { date: iso, params: self.active_params.clone() });
            }
            if ui.add_enabled(!self.busy, egui::Button::new("Aggiorna Live")).clicked() {
                self.busy = true;
                let _ = self.cmd_tx.send(GuiCommand::SyncFast { giorno: "oggi".into(), params: self.active_params.clone() });
            }
            if ui.add_enabled(!self.busy, egui::Button::new("Sync Completo")).clicked() {
                self.busy = true;
                let _ = self.cmd_tx.send(GuiCommand::SyncFull { giorno: "tutti".into(), params: self.active_params.clone() });
            }
            if self.wfo_running {
                let paused = self.pause_flag.load(Ordering::SeqCst);
                let (lbl, col) = if paused {
                    ("Riprendi WFO", Color32::LIGHT_GREEN)
                } else {
                    ("Pausa WFO", Color32::GOLD)
                };
                if ui.button(RichText::new(lbl).color(col).strong()).clicked() {
                    self.toggle_wfo_pause();
                }
            }
            if self.busy && ui.button(RichText::new("STOP").color(Color32::RED).strong()).clicked() {
                self.trigger_stop();
            }
            ui.separator();
            ui.selectable_value(&mut self.active_tab, ActiveTab::Races, "Corse & Pronostici");
            ui.selectable_value(&mut self.active_tab, ActiveTab::RealBets, "Puntate Reali");
            ui.selectable_value(&mut self.active_tab, ActiveTab::Results, "Risultati vs Pronostici");
            ui.selectable_value(&mut self.active_tab, ActiveTab::Archive, "Archivio Storico");
            ui.selectable_value(&mut self.active_tab, ActiveTab::Wfo, "Walk-Forward & Grafici");
        });
        ui.separator();
        ui.horizontal(|ui| {
            ui.label(RichText::new(&self.status_msg).color(Color32::LIGHT_GRAY).size(12.0));
            if let Some(ref p) = self.progress {
                let frac = if p.total > 0 { p.done as f32 / p.total as f32 } else { 0.0 };
                ui.add(egui::ProgressBar::new(frac.clamp(0.0, 1.0)).desired_width(180.0).show_percentage());
            }
        });
    }

    /// Inoltra un comando dalla tab verso il thread worker gestendo flag di pausa, stop e busy.
    fn dispatch_cmd(&mut self, cmd: GuiCommand) {
        if matches!(cmd, GuiCommand::SyncArchive { .. } | GuiCommand::RunWfo { .. }) {
            self.pause_flag.store(false, Ordering::SeqCst);
            self.stop_flag.store(false, Ordering::SeqCst);
        }
        if matches!(cmd, GuiCommand::RunWfo { .. }) {
            self.wfo_running = true;
            let settings = WfoUiSettings::from_config(&self.wfo_config, self.show_ev_line);
            let _ = self.cmd_tx.send(GuiCommand::SaveWfoSettings { settings: settings.clone() });
            self.last_saved_wfo_settings = Some(settings);
            self.settings_dirty_since = None;
        }
        if !matches!(cmd, GuiCommand::RefreshArchiveOverview { .. } | GuiCommand::SaveWfoSettings { .. }) {
            self.busy = true;
        }
        let _ = self.cmd_tx.send(cmd);
    }

    /// Salva automaticamente in SQLite gli iperparametri WFO (Backtest, Test, Stake, Epoche, EV) dopo un breve debounce.
    fn maybe_persist_wfo_settings(&mut self) {
        let current = WfoUiSettings::from_config(&self.wfo_config, self.show_ev_line);
        if self.last_saved_wfo_settings.as_ref() == Some(&current) {
            self.settings_dirty_since = None;
            return;
        }
        let dirty_since = *self.settings_dirty_since.get_or_insert_with(Instant::now);
        if dirty_since.elapsed() >= StdDuration::from_millis(350) {
            let _ = self.cmd_tx.send(GuiCommand::SaveWfoSettings { settings: current.clone() });
            self.last_saved_wfo_settings = Some(current);
            self.settings_dirty_since = None;
        }
    }
}

impl eframe::App for IppicaGuiApp {
    /// Ciclo di rendering principale eseguito da `eframe`.
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.drain_events();
        if self.auto_refresh_mins > 0 && !self.busy {
            if let Some(last) = self.last_refresh {
                if last.elapsed() >= StdDuration::from_secs(self.auto_refresh_mins * 60) {
                    self.busy = true;
                    let _ = self.cmd_tx.send(GuiCommand::SyncFast { giorno: "oggi".into(), params: self.active_params.clone() });
                }
            }
        }

        egui::TopBottomPanel::top("top_panel").show(ctx, |ui| self.render_top_bar(ui));
        egui::CentralPanel::default().show(ctx, |ui| match self.active_tab {
            ActiveTab::Races => {
                let src = if self.show_selected_date_all { &self.races } else { &self.upcoming };
                let countries = Self::available_countries(src);
                let filtered = self.apply_filters(src);
                let (mut country, mut disc, mut search) = (self.selected_country.clone(), self.discipline, self.search.clone());
                let (clicked, autobet_req, save_real) = tab_races::render_races_tab(
                    ui, &filtered, &countries, &mut self.active_params, &mut self.wfo_config.stake_eur,
                    &mut self.real_drafts, &self.real_bets.records, self.busy,
                    &mut country, &mut disc, &mut search,
                    &mut self.only_recommended_bets, &mut self.show_selected_date_all,
                    &mut self.selected_race_id, &self.selected_date,
                );
                self.selected_country = country;
                self.discipline = disc;
                self.search = search;
                if let Some((hid, hname)) = clicked {
                    self.horse_modal = Some((hid.clone(), hname, Vec::new()));
                    let _ = self.cmd_tx.send(GuiCommand::LoadHorseHistory { horse_id: hid, before_date: self.selected_date.clone() });
                }
                if let Some(bets) = save_real {
                    self.dispatch_cmd(GuiCommand::SaveRealBets { bets });
                }
                if let Some(request) = autobet_req {
                    self.last_autobet_request = Some(request.clone());
                    self.dispatch_cmd(GuiCommand::LaunchSnaiAutobet { request });
                }
            }
            ActiveTab::RealBets => {
                if let Some(cmd) = tab_real_bets::render_real_bets_tab(
                    ui, &self.real_bets, self.wfo_result.as_ref(), &mut self.manual_bet_draft, self.busy,
                ) {
                    self.dispatch_cmd(cmd);
                }
            }
            ActiveTab::Results => {
                let filtered = self.apply_filters(&self.races);
                tab_results::render_results_tab(ui, &filtered, self.evaluation.as_ref());
            }
            ActiveTab::Archive => {
                let (action, stop) = tab_archive::render_archive_tab(
                    ui, &self.archive_overview, &mut self.archive_from, &mut self.archive_to,
                    &mut self.archive_force_zero, &mut self.archive_reset_armed,
                    &self.wfo_config, &self.wfo_start_input, &self.today_date,
                    self.busy, self.progress.as_ref(),
                );
                if stop { self.trigger_stop(); }
                if let Some(cmd) = action { self.dispatch_cmd(cmd); }
            }
            ActiveTab::Wfo => {
                let wfo_paused = self.pause_flag.load(Ordering::SeqCst);
                let (action, toggle_pause, stop) = tab_wfo::render_wfo_tab(
                    ui, &mut self.wfo_config, &mut self.wfo_start_input,
                    self.wfo_result.as_ref(), &self.wfo_history,
                    &mut self.expanded_wfo_segments, &mut self.expanded_wfo_folds,
                    &mut self.selected_wfo_segment, &mut self.selected_wfo_fold, &self.real_bets, &self.archive_overview,
                    &self.active_params, &mut self.chart_mode, &mut self.show_ev_line, &mut self.show_real_line, self.busy,
                    self.wfo_running, wfo_paused, self.progress.as_ref(), &self.today_date,
                    |u, res, real_sum, sel_seg, mode, show_ev, show_real, chart_h| {
                        charts::render_wfo_charts(u, res, real_sum, sel_seg, mode, show_ev, show_real, chart_h)
                    },
                    |u, res, exp_segs, exp_folds, sel_filter, sel_fold, ev, eff_end, is_busy| {
                        wfo_details::render_stats_and_folds_side_by_side(
                            u, res, exp_segs, exp_folds, sel_filter, sel_fold, ev, eff_end, is_busy,
                            charts::draw_batch_equity_chart,
                        )
                    },
                );
                self.wfo_config.start_date = (!self.wfo_start_input.trim().is_empty())
                    .then(|| self.wfo_start_input.trim().to_string());
                if toggle_pause { self.toggle_wfo_pause(); }
                if stop { self.trigger_stop(); }
                if let Some(cmd) = action { self.dispatch_cmd(cmd); }
            }
        });
        self.maybe_persist_wfo_settings();

        if let Some(outcome) = self.autobet_modal.clone() {
            let mut open = true;
            let mut close_after_save = false;
            egui::Window::new("Esito Inserimento Schedina snai.it/ippica")
                .open(&mut open)
                .default_width(600.0)
                .show(ctx, |ui| {
                    ui.label(RichText::new(&outcome.message).strong().color(
                        if outcome.inserted_count > 0 { Color32::LIGHT_GREEN } else { Color32::GOLD }
                    ));
                    ui.label(RichText::new(format!("Browser: {} | Inserite: {}/{}", outcome.browser_used, outcome.inserted_count, outcome.total_count)).size(11.5).color(Color32::GRAY));
                    ui.separator();
                    egui::ScrollArea::vertical().max_height(260.0).show(ui, |ui| {
                        for item in &outcome.items {
                            let (mark, col) = if item.inserted { ("[OK]", Color32::LIGHT_GREEN) } else { ("[NO]", Color32::from_rgb(245, 135, 110)) };
                            ui.label(RichText::new(format!(
                                "{mark} {} C{} — {} | {}",
                                item.track_name, item.race_number, item.horse_name, item.detail
                            )).color(col));
                        }
                    });
                    ui.separator();
                    ui.label(RichText::new("Nessuna scommessa è stata inviata: effettua Accedi e premi Scommetti manualmente nel browser aperto.").size(11.5).color(Color32::GOLD));
                    if outcome.inserted_count > 0 {
                        if ui.button(RichText::new("Salva inserite come Puntate Reali").color(Color32::LIGHT_GREEN).strong()).clicked() {
                            if let Some(ref req) = self.last_autobet_request {
                                let bets: Vec<NewRealBet> = outcome
                                    .items
                                    .iter()
                                    .filter(|it| it.inserted)
                                    .filter_map(|it| {
                                        let sel = req.selections.iter().find(|s| s.track_name == it.track_name && s.race_number == it.race_number && s.horse_name == it.horse_name)?;
                                        Some(NewRealBet {
                                            race_db_id: None,
                                            race_date: self.today_date.clone(),
                                            track_code: String::new(),
                                            track_name: sel.track_name.clone(),
                                            country: "ALTRO".into(),
                                            discipline: sel.discipline,
                                            race_number: sel.race_number,
                                            horse_id: format!("snai_{}", sel.horse_name.to_ascii_lowercase().replace(' ', "_")),
                                            horse_name: sel.horse_name.clone(),
                                            saddle_number: sel.saddle_number,
                                            model_prob_win: 0.0,
                                            model_edge_pct: None,
                                            odds_played: sel.expected_odds.unwrap_or(2.0).max(1.01),
                                            stake_eur: req.stake_eur.max(1.0),
                                            notes: "Inserita da SNAI autobet".into(),
                                            bet_market: sel.bet_market,
                                        })
                                    })
                                    .collect();
                                if !bets.is_empty() {
                                    self.dispatch_cmd(GuiCommand::SaveRealBets { bets });
                                }
                            }
                            close_after_save = true;
                        }
                    }
                });
            if !open || close_after_save { self.autobet_modal = None; }
        }

        if let Some((hid, hname, rows)) = self.horse_modal.clone() {
            let mut open = true;
            egui::Window::new(format!("Storico: {hname} ({hid})"))
                .open(&mut open)
                .default_width(680.0)
                .show(ctx, |ui| {
                    if rows.is_empty() {
                        ui.label("Nessuna prestazione storica salvata per questa data.");
                    } else {
                        for p in rows.iter().take(15) {
                            ui.label(format!(
                                "{} | {} | Arr: {} | Dist: {}m | Quota: {}",
                                p.perf_date.as_deref().unwrap_or("-"),
                                p.track_name.as_deref().unwrap_or("-"),
                                p.finish_raw.as_deref().unwrap_or("-"),
                                p.distance_m.map(|d| d.to_string()).unwrap_or_else(|| "-".into()),
                                p.tote_odds.map(|q| format!("{q:.2}")).unwrap_or_else(|| "-".into())
                            ));
                        }
                    }
                });
            if !open { self.horse_modal = None; }
        }

        self.frames_rendered += 1;
        if let Some(limit) = self.exit_after_frames {
            if self.frames_rendered >= limit {
                let _ = self.cmd_tx.send(GuiCommand::Shutdown);
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
        ctx.request_repaint_after(StdDuration::from_millis(120));
    }
}

/// Configura il tema scuro ad alta leggibilità della GUI.
fn setup_visuals(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = Color32::from_rgb(18, 22, 28);
    visuals.panel_fill = Color32::from_rgb(22, 27, 34);
    visuals.faint_bg_color = Color32::from_rgb(28, 34, 43);
    visuals.extreme_bg_color = Color32::from_rgb(13, 17, 23);
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(48, 56, 68));
    ctx.set_visuals(visuals);
}

/// Entrypoint C-ABI della DLL `ippica_gui.dll` che apre la finestra nativa eframe.
///
/// # Safety
/// `bridge_ptr` deve essere un puntatore valido allocato tramite `Box::into_raw(Box::new(GuiHostBridge))`.
#[no_mangle]
pub unsafe extern "C" fn ippica_gui_run(bridge_ptr: *mut c_void) -> i32 {
    if bridge_ptr.is_null() {
        return 1;
    }
    let bridge = unsafe { *Box::from_raw(bridge_ptr as *mut GuiHostBridge) };
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("SNAI Ippica Bot - Archivio Storico, WFO & Grafici")
            .with_inner_size([1420.0, 900.0])
            .with_min_inner_size([960.0, 620.0]),
        ..Default::default()
    };
    let res = eframe::run_native(
        "betting-ippica-bot",
        options,
        Box::new(move |cc| {
            setup_visuals(&cc.egui_ctx);
            Ok(Box::new(IppicaGuiApp::new(cc.egui_ctx.clone(), bridge)))
        }),
    );
    if res.is_ok() { 0 } else { 2 }
}
