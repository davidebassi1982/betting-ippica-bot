//! Definizione degli argomenti da riga di comando per `betting-ippica-bot`.

use clap::{Args, Parser, Subcommand, ValueEnum};
use ippica_contracts::{BetMarketKind, Discipline, ScopeKind, StakingMode};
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

/// Parametro CLI per scegliere il mercato simulato nella WFO (`win` o `place`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum MarketArg {
    Win,
    Place,
}

impl MarketArg {
    /// Converte l'argomento CLI in `BetMarketKind`.
    pub fn to_market(self) -> BetMarketKind {
        match self {
            MarketArg::Win => BetMarketKind::Win,
            MarketArg::Place => BetMarketKind::Place,
        }
    }
}

/// Parametro CLI per scegliere la strategia di staking (`flat` o `kelly`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum StakingArg {
    Flat,
    Kelly,
}

impl StakingArg {
    /// Converte l'argomento CLI in `StakingMode`.
    pub fn to_staking(self) -> StakingMode {
        match self {
            StakingArg::Flat => StakingMode::Flat,
            StakingArg::Kelly => StakingMode::FractionalKelly,
        }
    }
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
    /// Peso massimo assegnabile al mercato nel blending residuo (`0.0..=0.98`).
    #[arg(long, default_value_t = 0.85)]
    pub max_market_weight: f64,
    /// Numero massimo di puntate consentite per singola corsa (`1..=10`).
    #[arg(long, default_value_t = 3)]
    pub max_bets_per_race: u32,
    /// Mercato scommessa simulato (`win` o `place`).
    #[arg(long, value_enum, default_value_t = MarketArg::Win)]
    pub market: MarketArg,
    /// Strategia di staking (`flat` o `kelly`).
    #[arg(long, value_enum, default_value_t = StakingArg::Flat)]
    pub staking: StakingArg,
    /// Frazione di Kelly quando `--staking kelly` (`0.05..=0.50`).
    #[arg(long, default_value_t = 0.15)]
    pub kelly_fraction: f64,
    /// Incremento dell'edge minimo percentuale per unità di `ln(quota)`.
    #[arg(long, default_value_t = 4.0)]
    pub edge_odds_slope: f64,
    /// Disabilita il Skill & Abstention Gate per singolo ippodromo.
    #[arg(long, default_value_t = false)]
    pub no_skill_gate: bool,
    /// Abilita la Blacklist OOS causale sugli ippodromi in perdita (`< -15%` su `>= 10` bet nei fold precedenti).
    #[arg(long, default_value_t = false)]
    pub causal_blacklist: bool,
    /// Numero minimo di gare di fit richieste per addestrare un singolo ippodromo (`3..=200`).
    #[arg(long, default_value_t = 5)]
    pub min_fit_races: u32,
    /// Probabilità massima percentuale per le puntate (`15.0..=100.0`).
    #[arg(long, default_value_t = 100.0)]
    pub max_prob_pct: f64,
    /// Edge massimo percentuale per le puntate (`10.0..=500.0`).
    #[arg(long, default_value_t = 100.0)]
    pub max_edge_pct: f64,
    /// Nel mercato Piazzato valuta solo le corse con payout ufficiali reali su tutti i piazzati.
    #[arg(long, default_value_t = false)]
    pub only_real_place_payouts: bool,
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
