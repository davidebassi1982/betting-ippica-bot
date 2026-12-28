//! Entrypoint host sincrono di `betting-ippica-bot.exe`: carica le DLL e coordina CLI e GUI.

mod cli;
mod cli_display;
mod dll_loader;
mod gui_host;
mod orchestrator;

use anyhow::Result;
use chrono::Local;
use clap::Parser;
use cli::{Cli, Commands, GuiArgs};
use ippica_contracts::{
    BackendDllApi, DbFilter, GuiCommand, GuiEvent, GuiLaunchConfig, ModelParams, WfoConfig,
    WfoModelKind,
};
use serde_json::json;
use std::sync::Arc;
use tracing_subscriber::EnvFilter;

/// Inizializza il logging, carica le 4 DLL backend e avvia il sottocomando richiesto.
fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env())
        .init();

    let cli = Cli::parse();
    let api: Arc<dyn BackendDllApi> = Arc::new(dll_loader::LoadedBackends::load_and_open(&cli.db)?);
    let today = Local::now().format("%Y-%m-%d").to_string();

    let cmd = cli.command.unwrap_or(Commands::Gui(GuiArgs {
        auto_refresh_mins: 3,
        no_initial_sync: false,
        exit_after_frames: None,
        tab: None,
    }));

    match cmd {
        Commands::Gui(g) => {
            let api_bg = Arc::clone(&api);
            let today_bg = today.clone();
            let bridge = gui_host::spawn_gui_bridge(
                GuiLaunchConfig {
                    auto_refresh_mins: g.auto_refresh_mins,
                    no_initial_sync: g.no_initial_sync,
                    exit_after_frames: g.exit_after_frames,
                    today_date: today,
                    initial_tab: g.tab,
                },
                move |command, pause_flag, stop_flag, evt_tx| {
                    let send_prog = |p| { let _ = evt_tx.send(GuiEvent::Progress(p)); };
                    let send_ov = |ov| { let _ = evt_tx.send(GuiEvent::ArchiveOverview(ov)); };
                    let res: Result<()> = (|| match command {
                        GuiCommand::LoadDate { date, params } => {
                            let (dates, races, evaluation) = orchestrator::load_date_predictions(api_bg.as_ref(), &date, &DbFilter::default(), &params)?;
                            let upcoming = orchestrator::load_upcoming_predictions(api_bg.as_ref(), &today_bg, &DbFilter::default(), &params)?;
                            let _ = evt_tx.send(GuiEvent::DataLoaded { date, dates, races, upcoming, evaluation, active_params: params });
                            let (history, latest, active_params, saved_settings) = orchestrator::load_wfo_state(api_bg.as_ref());
                            let _ = evt_tx.send(GuiEvent::WfoHistoryLoaded { history, latest, active_params, saved_settings });
                            if let Ok((summary, _)) = orchestrator::settle_and_load_real_bets(api_bg.as_ref()) {
                                let _ = evt_tx.send(GuiEvent::RealBetsLoaded { summary, message: None });
                            }
                            Ok(())
                        }
                        GuiCommand::SyncFast { params, .. } => {
                            let (d, msg) = orchestrator::sync_results_fast(api_bg.as_ref(), 10, 40, &send_prog)?;
                            let (dates, races, evaluation) = orchestrator::load_date_predictions(api_bg.as_ref(), &d, &DbFilter::default(), &params)?;
                            let upcoming = orchestrator::load_upcoming_predictions(api_bg.as_ref(), &today_bg, &DbFilter::default(), &params)?;
                            let _ = evt_tx.send(GuiEvent::SyncFinished { date: d, dates, races, upcoming, evaluation, message: msg, timestamp: Local::now().format("%H:%M:%S").to_string() });
                            if let Ok((summary, settled)) = orchestrator::settle_and_load_real_bets(api_bg.as_ref()) {
                                let note = (settled > 0).then(|| format!("Liquidate automaticamente {settled} puntate reali."));
                                let _ = evt_tx.send(GuiEvent::RealBetsLoaded { summary, message: note });
                            }
                            Ok(())
                        }
                        GuiCommand::SyncFull { giorno, params } => {
                            let (d, msg) = orchestrator::sync_live_day(api_bg.as_ref(), &giorno, false, false, 10, 40, &send_prog)?;
                            let (dates, races, evaluation) = orchestrator::load_date_predictions(api_bg.as_ref(), &d, &DbFilter::default(), &params)?;
                            let upcoming = orchestrator::load_upcoming_predictions(api_bg.as_ref(), &today_bg, &DbFilter::default(), &params)?;
                            let _ = evt_tx.send(GuiEvent::SyncFinished { date: d, dates, races, upcoming, evaluation, message: msg, timestamp: Local::now().format("%H:%M:%S").to_string() });
                            if let Ok((summary, settled)) = orchestrator::settle_and_load_real_bets(api_bg.as_ref()) {
                                let note = (settled > 0).then(|| format!("Liquidate automaticamente {settled} puntate reali."));
                                let _ = evt_tx.send(GuiEvent::RealBetsLoaded { summary, message: note });
                            }
                            Ok(())
                        }
                        GuiCommand::SyncArchive { from_date, to_date, force_from_zero, concurrency } => {
                            let (overview, message) = orchestrator::sync_archive_range(
                                api_bg.as_ref(), &from_date, &to_date,
                                force_from_zero, concurrency, stop_flag.as_ref(), &send_ov, &send_prog,
                            )?;
                            let _ = evt_tx.send(GuiEvent::ArchiveFinished { overview, message });
                            Ok(())
                        }
                        GuiCommand::ResetDatabase { from_date, to_date } => {
                            api_bg.storage_call("reset_database", json!({}))?;
                            let overview = api_bg.storage_archive_overview(&from_date, &to_date)?;
                            let _ = evt_tx.send(GuiEvent::DatabaseReset { overview, message: "Database azzerato completamente.".into() });
                            Ok(())
                        }
                        GuiCommand::RefreshArchiveOverview { from_date, to_date } => {
                            let ov = api_bg.storage_archive_overview(&from_date, &to_date)?;
                            let _ = evt_tx.send(GuiEvent::ArchiveOverview(ov));
                            Ok(())
                        }
                        GuiCommand::RunWfo { config } => {
                            let (result, history) = orchestrator::run_wfo_and_persist(
                                api_bg.as_ref(), &config, false, pause_flag.as_ref(), stop_flag.as_ref(), &send_prog,
                            )?;
                            let _ = evt_tx.send(GuiEvent::WfoFinished { result, history });
                            Ok(())
                        }
                        GuiCommand::SaveWfoSettings { settings } => {
                            orchestrator::save_wfo_settings(api_bg.as_ref(), &settings)?;
                            Ok(())
                        }
                        GuiCommand::LaunchSnaiAutobet { request } => {
                            let outcome = match orchestrator::launch_snai_autobet(api_bg.as_ref(), &request, &send_prog) {
                                Ok(o) => o,
                                Err(e) => {
                                    let msg = format!("Errore comunicazione browser/CDP: {e:#}");
                                    let items = request
                                        .selections
                                        .iter()
                                        .map(|s| ippica_contracts::AutobetItemResult {
                                            track_name: s.track_name.clone(),
                                            race_number: s.race_number,
                                            horse_name: s.horse_name.clone(),
                                            inserted: false,
                                            detail: msg.clone(),
                                        })
                                        .collect();
                                    ippica_contracts::AutobetOutcome {
                                        browser_used: "chrome/edge".into(),
                                        inserted_count: 0,
                                        total_count: request.selections.len(),
                                        items,
                                        message: msg,
                                    }
                                }
                            };
                            let _ = evt_tx.send(GuiEvent::AutobetFinished { outcome });
                            Ok(())
                        }
                        GuiCommand::SaveRealBets { bets } => {
                            let (summary, inserted, settled) = orchestrator::save_real_bets_and_settle(api_bg.as_ref(), &bets)?;
                            let msg = if settled > 0 {
                                format!("Salvate {inserted} puntate reali (liquidate subito: {settled}) in ippica_real_bets.db.")
                            } else {
                                format!("Salvate {inserted} puntate reali in ippica_real_bets.db.")
                            };
                            let _ = evt_tx.send(GuiEvent::RealBetsLoaded { summary, message: Some(msg) });
                            Ok(())
                        }
                        GuiCommand::UpdateRealBetStatus { id, status, payout_eur } => {
                            let summary = orchestrator::update_real_bet_and_reload(api_bg.as_ref(), id, status, payout_eur)?;
                            let _ = evt_tx.send(GuiEvent::RealBetsLoaded { summary, message: Some("Stato puntata reale aggiornato.".into()) });
                            Ok(())
                        }
                        GuiCommand::DeleteRealBet { id } => {
                            let summary = orchestrator::delete_real_bet_and_reload(api_bg.as_ref(), id)?;
                            let _ = evt_tx.send(GuiEvent::RealBetsLoaded { summary, message: Some("Puntata reale eliminata.".into()) });
                            Ok(())
                        }
                        GuiCommand::SettleRealBets => {
                            let (summary, settled) = orchestrator::settle_and_load_real_bets(api_bg.as_ref())?;
                            let _ = evt_tx.send(GuiEvent::RealBetsLoaded { summary, message: Some(format!("Verifica esiti completata: {settled} puntate liquidate.")) });
                            Ok(())
                        }
                        GuiCommand::LoadRealBets => {
                            let summary = orchestrator::load_real_bets_summary(api_bg.as_ref())?;
                            let _ = evt_tx.send(GuiEvent::RealBetsLoaded { summary, message: None });
                            Ok(())
                        }
                        GuiCommand::ResetWfo => {
                            api_bg.storage_call("reset_wfo", json!({}))?;
                            let active_params = ModelParams::default();
                            let _ = evt_tx.send(GuiEvent::WfoReset {
                                active_params: active_params.clone(),
                                message: "Walk-Forward e parametri modello ripristinati ai valori predefiniti.".into(),
                            });
                            let (dates, races, evaluation) = orchestrator::load_date_predictions(api_bg.as_ref(), &today_bg, &DbFilter::default(), &active_params)?;
                            let upcoming = orchestrator::load_upcoming_predictions(api_bg.as_ref(), &today_bg, &DbFilter::default(), &active_params)?;
                            let _ = evt_tx.send(GuiEvent::DataLoaded { date: today_bg.clone(), dates, races, upcoming, evaluation, active_params });
                            Ok(())
                        }
                        GuiCommand::ApplyParamsToToday { params, date } => {
                            orchestrator::save_active_params(api_bg.as_ref(), &params)?;
                            let (dates, races, evaluation) = orchestrator::load_date_predictions(api_bg.as_ref(), &date, &DbFilter::default(), &params)?;
                            let upcoming = orchestrator::load_upcoming_predictions(api_bg.as_ref(), &today_bg, &DbFilter::default(), &params)?;
                            let _ = evt_tx.send(GuiEvent::DataLoaded { date, dates, races, upcoming, evaluation, active_params: params });
                            Ok(())
                        }
                        GuiCommand::LoadHorseHistory { horse_id, before_date } => {
                            let v = api_bg.storage_call("load_horse_recent_performances", json!({ "horse_id": horse_id, "before_date": before_date, "limit": 20 }))?;
                            let rows = serde_json::from_value(v)?;
                            let _ = evt_tx.send(GuiEvent::HorseHistory { horse_id, rows });
                            Ok(())
                        }
                        GuiCommand::Shutdown => Ok(()),
                    })();
                    if let Err(e) = res {
                        let _ = evt_tx.send(GuiEvent::Error(format!("{e:#}")));
                    }
                },
            );
            dll_loader::launch_gui_dll(bridge)?;
        }
        Commands::Run(a) => {
            let prog = |p: ippica_contracts::SyncProgress| println!("[{}] {}/{} - {}", p.stage, p.done, p.total, p.message);
            let (date, msg) = orchestrator::sync_live_day(api.as_ref(), &a.giorno, a.quick, a.refresh, a.concurrency, a.delay_ms, &prog)?;
            println!("{msg}");
            let params = orchestrator::load_active_params(api.as_ref());
            let filter = DbFilter { scope: a.scope.to_scope(), discipline: a.disciplina.to_disc(), track_query: None };
            let (_, races, eval) = orchestrator::load_date_predictions(api.as_ref(), &date, &filter, &params)?;
            cli_display::print_races_summary(&races, &eval);
            if let Some(p) = a.export_csv { cli_display::export_csv(&p, &races)?; }
            if let Some(p) = a.export_json { cli_display::export_json(&p, &races)?; }
        }
        Commands::Results(a) => {
            let prog = |p: ippica_contracts::SyncProgress| println!("[{}] {}/{} - {}", p.stage, p.done, p.total, p.message);
            let (date, msg) = orchestrator::sync_results_fast(api.as_ref(), a.concurrency, a.delay_ms, &prog)?;
            println!("{msg}");
            let params = orchestrator::load_active_params(api.as_ref());
            let filter = DbFilter { scope: a.scope.to_scope(), discipline: a.disciplina.to_disc(), track_query: None };
            let (_, races, eval) = orchestrator::load_date_predictions(api.as_ref(), &date, &filter, &params)?;
            cli_display::print_races_summary(&races, &eval);
        }
        Commands::Archive(a) => {
            if a.reset {
                api.storage_call("reset_database", json!({}))?;
                println!("Database azzerato prima della sincronizzazione archivio.");
            }
            let today_d = Local::now().date_naive();
            let to_str = a.to.clone().unwrap_or_else(|| today_d.format("%Y-%m-%d").to_string());
            let from_str = if let Some(f) = a.from.clone() {
                f
            } else if let Some(d) = a.days {
                (today_d - chrono::Duration::days(d.saturating_sub(1) as i64)).format("%Y-%m-%d").to_string()
            } else {
                ippica_contracts::subtract_years(today_d, a.years.max(1)).format("%Y-%m-%d").to_string()
            };
            let stop = std::sync::atomic::AtomicBool::new(false);
            let prog = |p: ippica_contracts::SyncProgress| println!("[{}] {}/{} - {}", p.stage, p.done, p.total, p.message);
            let noop_ov = |_ov: ippica_contracts::ArchiveOverview| {};
            let (ov, msg) = orchestrator::sync_archive_range(
                api.as_ref(), &from_str, &to_str, a.reset, a.concurrency, &stop, &noop_ov, &prog,
            )?;
            println!("{msg}");
            println!("Copertura archivio: {}/{} giorni | Corse: {} ({} concluse) | Quote: {}", ov.synced_days, ov.target_days, ov.total_races, ov.completed_races, ov.runners_with_odds);
        }
        Commands::Wfo(a) => {
            let cfg = WfoConfig {
                backtest_window_days: a.backtest_days,
                prediction_window_days: a.prediction_days,
                stake_eur: a.stake,
                today_date: today,
                scope: a.scope.to_scope(),
                country: None,
                discipline: a.disciplina.to_disc(),
                use_tote_odds_if_missing: true,
                only_value_bets: a.only_value_bets,
                start_date: a.start_date,
                model_kind: if a.linear { WfoModelKind::LinearGrid } else { WfoModelKind::NeuralGpu },
                nn_epochs: a.nn_epochs,
                nn_learning_rate: 0.015,
                max_market_weight: a.max_market_weight.clamp(0.0, 0.98),
                max_bets_per_race: a.max_bets_per_race.clamp(1, 10),
                bet_market: a.market.to_market(),
                staking_mode: a.staking.to_staking(),
                kelly_fraction: a.kelly_fraction.clamp(0.05, 0.50),
                edge_odds_slope: a.edge_odds_slope.clamp(0.0, 30.0),
                enable_skill_gate: !a.no_skill_gate,
                enable_causal_blacklist: a.causal_blacklist,
                min_fit_races: a.min_fit_races.clamp(3, 200),
                max_prob_pct: a.max_prob_pct.clamp(15.0, 100.0),
                max_edge_pct: a.max_edge_pct.clamp(10.0, 500.0),
                only_real_place_payouts: a.only_real_place_payouts,
            };
            let pause = std::sync::atomic::AtomicBool::new(false);
            let stop = std::sync::atomic::AtomicBool::new(false);
            let prog = |p: ippica_contracts::SyncProgress| println!("[{}] {}/{} - {}", p.stage, p.done, p.total, p.message);
            let (res, _) = orchestrator::run_wfo_and_persist(api.as_ref(), &cfg, a.apply, &pause, &stop, &prog)?;
            cli_display::print_wfo_report(&res);
            if a.apply { println!("Parametri ottimali della finestra odierna applicati e salvati."); }
        }
        Commands::Report(a) => {
            let date = match a.date {
                Some(d) => d,
                None => api.storage_call("latest_race_date", json!({}))?.as_str().map(str::to_string).unwrap_or(today),
            };
            let params = orchestrator::load_active_params(api.as_ref());
            let filter = DbFilter { scope: a.scope.to_scope(), discipline: a.disciplina.to_disc(), track_query: a.ippodromo };
            let (_, races, eval) = orchestrator::load_date_predictions(api.as_ref(), &date, &filter, &params)?;
            cli_display::print_races_summary(&races, &eval);
            if let Some(p) = a.export_csv { cli_display::export_csv(&p, &races)?; }
            if let Some(p) = a.export_json { cli_display::export_json(&p, &races)?; }
        }
        Commands::Stats => {
            let s = api.storage_stats_summary()?;
            cli_display::print_db_stats(&s);
        }
        Commands::Reset => {
            api.storage_call("reset_database", json!({}))?;
            println!("Database SQLite azzerato completamente.");
        }
    }
    Ok(())
}
