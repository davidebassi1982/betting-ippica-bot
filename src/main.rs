mod cli;
mod client;
mod db;
mod display;
mod evaluation;
mod gui;
mod models;
mod parser;
mod pipeline;
mod probability;

use anyhow::{bail, Result};
use chrono::Utc;
use clap::Parser;
use cli::{Cli, Commands, GiornoArg, GuiArgs};
use db::Database;
use tracing::info;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> Result<()> {
    let filter_env =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt()
        .with_env_filter(filter_env)
        .with_writer(std::io::stderr)
        .with_target(false)
        .init();

    let cli = Cli::parse();
    let command = cli.command.unwrap_or(Commands::Gui(GuiArgs::default()));

    match command {
        Commands::Gui(gui_args) => {
            // Inizializza/migra lo schema prima dell'avvio GUI
            {
                let _ = Database::open(&cli.db)?;
            }
            gui::run_gui(cli.db, gui_args)?;
        }
        Commands::Run(args) => {
            let mut database = Database::open(&cli.db)?;
            let w_mkt = args.model.effective_market_weight();
            let date = pipeline::sync_day(
                &mut database,
                &args.scrape,
                &args.filter,
                w_mkt,
                None,
                None,
            )
            .await?;
            let predictions =
                pipeline::compute_and_store_predictions(&mut database, &date, &args.filter, w_mkt)?;
            display::print_predictions(&predictions);

            if let Some(ref csv_path) = args.model.export_csv {
                display::export_csv(&predictions, csv_path)?;
                info!(path = %csv_path.display(), "Esportazione CSV completata");
            }
            if let Some(ref json_path) = args.model.export_json {
                display::export_json(&predictions, json_path)?;
                info!(path = %json_path.display(), "Esportazione JSON completata");
            }
        }
        Commands::Results(args) => {
            let mut database = Database::open(&cli.db)?;
            let w_mkt = args.model.effective_market_weight();
            let (date, _) = pipeline::sync_results_and_odds_fast(
                &mut database,
                GiornoArg::Oggi,
                args.concurrency,
                args.delay_ms,
                &args.filter,
                w_mkt,
                None,
                None,
            )
            .await?;
            let predictions =
                pipeline::compute_and_store_predictions(&mut database, &date, &args.filter, w_mkt)?;
            display::print_results_vs_predictions(&predictions);

            if let Some(ref csv_path) = args.model.export_csv {
                display::export_csv(&predictions, csv_path)?;
                info!(path = %csv_path.display(), "Esportazione CSV completata");
            }
            if let Some(ref json_path) = args.model.export_json {
                display::export_json(&predictions, json_path)?;
                info!(path = %json_path.display(), "Esportazione JSON completata");
            }
        }
        Commands::Sync(args) => {
            let mut database = Database::open(&cli.db)?;
            let date = pipeline::sync_day(
                &mut database,
                &args.scrape,
                &args.filter,
                0.30,
                None,
                None,
            )
            .await?;
            let summary = database.stats_summary()?;
            info!(date = %date, "Sincronizzazione completata");
            display::print_db_stats(&summary, &cli.db);
        }
        Commands::Report(args) => {
            let mut database = Database::open(&cli.db)?;
            let date = match args.date {
                Some(d) => d,
                None => database
                    .latest_race_date()?
                    .unwrap_or_else(|| Utc::now().format("%Y-%m-%d").to_string()),
            };
            let w_mkt = args.model.effective_market_weight();
            let predictions =
                pipeline::compute_and_store_predictions(&mut database, &date, &args.filter, w_mkt)?;
            if predictions.is_empty() {
                bail!("Nessuna corsa nel database per la data {date}. Esegui prima `run`, `results` o la GUI.");
            }
            display::print_predictions(&predictions);

            if let Some(ref csv_path) = args.model.export_csv {
                display::export_csv(&predictions, csv_path)?;
                info!(path = %csv_path.display(), "Esportazione CSV completata");
            }
            if let Some(ref json_path) = args.model.export_json {
                display::export_json(&predictions, json_path)?;
                info!(path = %json_path.display(), "Esportazione JSON completata");
            }
        }
        Commands::Stats => {
            let database = Database::open(&cli.db)?;
            let summary = database.stats_summary()?;
            display::print_db_stats(&summary, &cli.db);
        }
    }

    Ok(())
}
