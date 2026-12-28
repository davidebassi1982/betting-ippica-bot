//! Definizione degli argomenti da riga di comando per `betting-ippica-bot`.

use clap::{Args, Parser, Subcommand, ValueEnum};
use ippica_contracts::{Discipline, ScopeKind};
use std::path::PathBuf;

/// Ambito geografico delle corse da filtrare via CLI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ScopeArg {
    Italia,
    Esteri,
    Tutte,
}

impl ScopeArg {
    /// Converte l'argomento CLI nel tipo di contratto `ScopeKind`.
    pub fn to_scope(self) -> ScopeKind {
        match self {
            ScopeArg::Italia => ScopeKind::Italia,
            ScopeArg::Esteri => ScopeKind::Estero,
            ScopeArg::Tutte => ScopeKind::All,
        }
    }
}

/// Filtro di disciplina da riga di comando.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum DisciplinaArg {
    Tutte,
    Trotto,
    Galoppo,
}

impl DisciplinaArg {
    /// Converte l'argomento CLI in `Option<Discipline>`.
    pub fn to_disc(self) -> Option<Discipline> {
        match self {
            DisciplinaArg::Trotto => Some(Discipline::Trotto),
            DisciplinaArg::Galoppo => Some(Discipline::Galoppo),
            DisciplinaArg::Tutte => None,
        }
    }
}

/// Parametri per la modalità interfaccia grafica desktop.
#[derive(Debug, Clone, Args)]
pub struct GuiArgs {
    #[arg(long, default_value_t = 3)]
    pub auto_refresh_mins: u64,
    #[arg(long, default_value_t = false)]
    pub no_initial_sync: bool,
    #[arg(long, hide = true)]
    pub exit_after_frames: Option<u32>,
    #[arg(long, hide = true)]
    pub tab: Option<String>,
}

/// Parametri per scraping completo partenti + statistiche + risultati.
#[derive(Debug, Clone, Args)]
pub struct RunArgs {
    #[arg(long, default_value = "oggi")]
    pub giorno: String,
    #[arg(long, default_value_t = 10)]
    pub concurrency: usize,
    #[arg(long, default_value_t = 40)]
    pub delay_ms: u64,
    #[arg(long, default_value_t = false)]
    pub quick: bool,
    #[arg(long, default_value_t = false)]
    pub refresh: bool,
    #[arg(long, value_enum, default_value_t = ScopeArg::Tutte)]
    pub scope: ScopeArg,
    #[arg(long, value_enum, default_value_t = DisciplinaArg::Tutte)]
    pub disciplina: DisciplinaArg,
    #[arg(long)]
    pub export_csv: Option<PathBuf>,
    #[arg(long)]
    pub export_json: Option<PathBuf>,
}

/// Parametri per aggiornamento rapido quote e risultati reali di oggi.
#[derive(Debug, Clone, Args)]
pub struct ResultsArgs {
    #[arg(long, default_value_t = 10)]
    pub concurrency: usize,
    #[arg(long, default_value_t = 40)]
    pub delay_ms: u64,
    #[arg(long, value_enum, default_value_t = ScopeArg::Tutte)]
    pub scope: ScopeArg,
    #[arg(long, value_enum, default_value_t = DisciplinaArg::Tutte)]
    pub disciplina: DisciplinaArg,
}

/// Parametri per sincronizzazione archivio storico (default 5 anni).
#[derive(Debug, Clone, Args)]
pub struct ArchiveArgs {
    #[arg(long, default_value_t = 5)]
    pub years: u32,
    #[arg(long)]
    pub days: Option<u32>,
    #[arg(long)]
    pub from: Option<String>,
    #[arg(long)]
    pub to: Option<String>,
    #[arg(long, default_value_t = false)]
    pub reset: bool,
    #[arg(long, default_value_t = 8)]
    pub concurrency: usize,
}

/// Parametri per esecuzione Walk-Forward Optimization.
#[derive(Debug, Clone, Args)]
pub struct WfoArgs {
    #[arg(long, default_value_t = 90)]
    pub backtest_days: u32,
    #[arg(long, default_value_t = 30)]
    pub prediction_days: u32,
    #[arg(long, default_value_t = 10.0)]
    pub stake: f64,
    #[arg(long, value_enum, default_value_t = ScopeArg::Tutte)]
    pub scope: ScopeArg,
    #[arg(long, value_enum, default_value_t = DisciplinaArg::Tutte)]
    pub disciplina: DisciplinaArg,
    #[arg(long, default_value_t = false)]
    pub apply: bool,
    #[arg(long, default_value_t = true)]
    pub only_value_bets: bool,
    #[arg(long)]
    pub start_date: Option<String>,
    /// Usa la griglia lineare CPU invece della rete neurale su GPU.
    #[arg(long, default_value_t = false)]
    pub linear: bool,
    /// Numero di epoche di addestramento per la rete neurale GPU.
    #[arg(long, default_value_t = 120)]
    pub nn_epochs: u32,
    /// Peso massimo assegnabile al mercato nel blending residuo (`0.0..=0.95`).
    #[arg(long, default_value_t = 0.70)]
    pub max_market_weight: f64,
    /// Numero massimo di puntate consentite per singola corsa (`1..=10`).
    #[arg(long, default_value_t = 3)]
    pub max_bets_per_race: u32,
}

/// Parametri per report offline da database SQLite.
#[derive(Debug, Clone, Args)]
pub struct ReportArgs {
    #[arg(long)]
    pub date: Option<String>,
    #[arg(long, value_enum, default_value_t = ScopeArg::Tutte)]
    pub scope: ScopeArg,
    #[arg(long, value_enum, default_value_t = DisciplinaArg::Tutte)]
    pub disciplina: DisciplinaArg,
    #[arg(long)]
    pub ippodromo: Option<String>,
    #[arg(long)]
    pub export_csv: Option<PathBuf>,
    #[arg(long)]
    pub export_json: Option<PathBuf>,
}

/// Comandi disponibili sull'eseguibile host `betting-ippica-bot`.
#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Avvia l'interfaccia grafica desktop (predefinito).
    Gui(GuiArgs),
    /// Sincronizza partenti, statistiche e risultati della giornata e mostra le probabilità.
    Run(RunArgs),
    /// Aggiornamento rapido di quote, ritiri e risultati reali di oggi vs pronostici.
    Results(ResultsArgs),
    /// Sincronizza incrementalmente o da zero l'archivio storico SNAI fino a 5 anni indietro.
    Archive(ArchiveArgs),
    /// Esegue il motore Walk-Forward Optimization con indicatori tecnici e finestra odierna.
    Wfo(WfoArgs),
    /// Stampa i pronostici offline leggendo dal database SQLite.
    Report(ReportArgs),
    /// Mostra le statistiche globali del database SQLite.
    Stats,
    /// Azzera completamente il database SQLite.
    Reset,
}

/// Struttura principale del parser CLI `clap`.
#[derive(Debug, Parser)]
#[command(
    name = "betting-ippica-bot",
    version,
    about = "Host modulare a DLL dinamiche per SNAI Ippica: archivio 5 anni, WFO e GUI"
)]
pub struct Cli {
    #[arg(long, global = true, default_value = "ippica.db")]
    pub db: PathBuf,
    #[command(subcommand)]
    pub command: Option<Commands>,
}
