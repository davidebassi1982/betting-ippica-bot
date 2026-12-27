use clap::{Args, Parser, Subcommand, ValueEnum};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum GiornoArg {
    Oggi,
    Domani,
}

impl GiornoArg {
    pub fn as_str(self) -> &'static str {
        match self {
            GiornoArg::Oggi => "oggi",
            GiornoArg::Domani => "domani",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ScopeArg {
    Italia,
    Esteri,
    Tutte,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum DisciplinaArg {
    Tutte,
    Trotto,
    Galoppo,
}

#[derive(Debug, Clone, Args)]
pub struct FilterArgs {
    /// Filtro ambito riunioni (italia, esteri, tutte)
    #[arg(long, value_enum, default_value_t = ScopeArg::Tutte)]
    pub scope: ScopeArg,

    /// Scorciatoia equivalente a --scope italia
    #[arg(long, default_value_t = false)]
    pub only_italia: bool,

    /// Filtro case-insensitive sul nome dell'ippodromo (es. Roma, Napoli, Hereford)
    #[arg(long)]
    pub ippodromo: Option<String>,

    /// Filtro sulla disciplina (tutte, trotto, galoppo)
    #[arg(long, value_enum, default_value_t = DisciplinaArg::Tutte)]
    pub disciplina: DisciplinaArg,
}

impl Default for FilterArgs {
    fn default() -> Self {
        Self {
            scope: ScopeArg::Tutte,
            only_italia: false,
            ippodromo: None,
            disciplina: DisciplinaArg::Tutte,
        }
    }
}

impl FilterArgs {
    pub fn effective_scope(&self) -> ScopeArg {
        if self.only_italia {
            ScopeArg::Italia
        } else {
            self.scope
        }
    }
}

#[derive(Debug, Clone, Args)]
pub struct ModelArgs {
    /// Peso assegnato alle quote SNAI normalizzate (0.0 = solo statistiche, 1.0 = solo mercato)
    #[arg(long, default_value_t = 0.30)]
    pub market_weight: f64,

    /// Usa esclusivamente le statistiche storiche (--market-weight 0.0)
    #[arg(long, default_value_t = false)]
    pub pure_stats: bool,

    /// Percorso file CSV per esportare le probabilità calcolate
    #[arg(long)]
    pub export_csv: Option<PathBuf>,

    /// Percorso file JSON per esportare le probabilità calcolate
    #[arg(long)]
    pub export_json: Option<PathBuf>,
}

impl Default for ModelArgs {
    fn default() -> Self {
        Self {
            market_weight: 0.30,
            pure_stats: false,
            export_csv: None,
            export_json: None,
        }
    }
}

impl ModelArgs {
    pub fn effective_market_weight(&self) -> f64 {
        if self.pure_stats {
            0.0
        } else {
            self.market_weight.clamp(0.0, 1.0)
        }
    }
}

#[derive(Debug, Clone, Args)]
pub struct ScrapeArgs {
    /// Giornata da analizzare su https://ippica.snai.it/partenti
    #[arg(long, value_enum, default_value_t = GiornoArg::Oggi)]
    pub giorno: GiornoArg,

    /// Numero massimo di richieste HTTP concorrenti
    #[arg(long, default_value_t = 10)]
    pub concurrency: usize,

    /// Pausa in millisecondi tra richieste dello stesso worker
    #[arg(long, default_value_t = 40)]
    pub delay_ms: u64,

    /// Modalità rapida: salta il download di /prestazioni/ e /statistiche/ (usa solo cache DB + partenti + risultati)
    #[arg(long, default_value_t = false)]
    pub quick: bool,

    /// Forza il ri-scaricamento di /prestazioni/ e /statistiche/ anche se già aggiornati oggi
    #[arg(long, default_value_t = false)]
    pub refresh: bool,
}

impl Default for ScrapeArgs {
    fn default() -> Self {
        Self {
            giorno: GiornoArg::Oggi,
            concurrency: 10,
            delay_ms: 40,
            quick: false,
            refresh: false,
        }
    }
}

#[derive(Debug, Clone, Args)]
pub struct GuiArgs {
    /// Intervallo di auto-aggiornamento risultati e quote in minuti (0 = disattivato)
    #[arg(long, default_value_t = 3)]
    pub auto_refresh_mins: u64,

    /// Non avviare la sincronizzazione automatica all'apertura della finestra
    #[arg(long, default_value_t = false)]
    pub no_initial_sync: bool,

    /// Uso interno: chiude automaticamente la GUI dopo N frame renderizzati (smoke test)
    #[arg(long, hide = true)]
    pub exit_after_frames: Option<u32>,
}

impl Default for GuiArgs {
    fn default() -> Self {
        Self {
            auto_refresh_mins: 3,
            no_initial_sync: false,
            exit_after_frames: None,
        }
    }
}

#[derive(Debug, Clone, Args)]
pub struct RunArgs {
    #[command(flatten)]
    pub scrape: ScrapeArgs,
    #[command(flatten)]
    pub filter: FilterArgs,
    #[command(flatten)]
    pub model: ModelArgs,
}

#[derive(Debug, Clone, Args)]
pub struct ResultsArgs {
    #[command(flatten)]
    pub filter: FilterArgs,
    #[command(flatten)]
    pub model: ModelArgs,
    /// Numero massimo di richieste HTTP concorrenti
    #[arg(long, default_value_t = 10)]
    pub concurrency: usize,
    /// Pausa in millisecondi tra richieste
    #[arg(long, default_value_t = 40)]
    pub delay_ms: u64,
}

#[derive(Debug, Clone, Args)]
pub struct SyncArgs {
    #[command(flatten)]
    pub scrape: ScrapeArgs,
    #[command(flatten)]
    pub filter: FilterArgs,
}

#[derive(Debug, Clone, Args)]
pub struct ReportArgs {
    /// Data corse YYYY-MM-DD (default: ultima data presente nel database o oggi)
    #[arg(long)]
    pub date: Option<String>,
    #[command(flatten)]
    pub filter: FilterArgs,
    #[command(flatten)]
    pub model: ModelArgs,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Avvia l'interfaccia grafica desktop (comportamento predefinito senza argomenti)
    Gui(GuiArgs),
    /// Scarica tutte le corse (Italia + Estero), risultati e statistiche in SQLite e mostra le probabilità
    Run(RunArgs),
    /// Aggiornamento rapido (~5-8s) di quote, ritiri e risultati reali di oggi vs pronostici
    Results(ResultsArgs),
    /// Scarica e aggiorna soltanto il database SQLite senza stampare tutte le tabelle
    Sync(SyncArgs),
    /// Calcola e mostra le probabilità offline leggendo dal database SQLite
    Report(ReportArgs),
    /// Mostra il riepilogo del database SQLite e le metriche di calibrazione post-corsa
    Stats,
}

#[derive(Debug, Parser)]
#[command(
    name = "betting-ippica-bot",
    version,
    about = "Analizzatore statistico in Rust per https://ippica.snai.it/ con database SQLite, risultati live e GUI"
)]
pub struct Cli {
    /// Percorso del database SQLite
    #[arg(long, global = true, default_value = "ippica.db")]
    pub db: PathBuf,

    #[command(subcommand)]
    pub command: Option<Commands>,
}
