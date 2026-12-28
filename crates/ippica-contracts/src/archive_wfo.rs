//! Contratti per l'archivio storico a 5 anni, il motore Walk-Forward Optimization e i grafici.

use crate::domain::{Discipline, ScopeKind};
use crate::prediction::ModelParams;
use chrono::{Duration, NaiveDate};
use serde::{Deserialize, Serialize};

/// Avanzamento generico delle operazioni di sincronizzazione.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyncProgress {
    pub stage: String,
    pub done: usize,
    pub total: usize,
    pub message: String,
}

/// Stato di sincronizzazione di un singolo giorno nell'archivio storico.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchiveDayStatus {
    pub day_date: String,
    pub status: String,
    pub meetings_count: i64,
    pub races_count: i64,
    pub completed_count: i64,
    pub quotes_count: i64,
    pub synced_at: String,
}

/// Riepilogo aggregato dello stato dell'archivio storico 5 anni.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ArchiveOverview {
    pub target_start_date: String,
    pub target_end_date: String,
    pub target_days: usize,
    pub synced_days: usize,
    pub ok_days: usize,
    pub empty_days: usize,
    pub error_days: usize,
    pub total_races: i64,
    pub completed_races: i64,
    pub runners_with_odds: i64,
    pub oldest_race_date: Option<String>,
    pub newest_race_date: Option<String>,
    pub recent_days: Vec<ArchiveDayStatus>,
    #[serde(default)]
    pub synced_dates: Vec<String>,
}

/// Dati storici di un singolo partente caricati per il backtest Walk-Forward.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistoricalRunnerRecord {
    pub horse_id: String,
    pub horse_name: String,
    pub saddle_number: Option<u32>,
    pub draw_stall: Option<u32>,
    pub is_scratched: bool,
    pub entry_distance_m: Option<u32>,
    pub weight_kg: Option<f64>,
    pub rating_current: Option<f64>,
    pub odds_pre_race: Option<f64>,
    #[serde(default)]
    pub odds_opening: Option<f64>,
    pub actual_tote_odds: Option<f64>,
    #[serde(default)]
    pub actual_place_payout_eur: Option<f64>,
    pub actual_finish_pos: Option<u32>,
    #[serde(default)]
    pub actual_time_or_margin: Option<String>,
    pub driver_jockey_key: Option<String>,
    pub trainer_key: Option<String>,
    pub recent_form_code: Option<String>,
    #[serde(default)]
    pub age: Option<u32>,
    #[serde(default)]
    pub sex: Option<String>,
    #[serde(default)]
    pub equipment: Option<String>,
}

/// Dati storici essenziali di una singola corsa conclusa per il motore WFO.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistoricalRaceRecord {
    pub race_db_id: i64,
    pub meeting_date: String,
    pub track_code: String,
    pub track_name: String,
    pub discipline: Discipline,
    pub is_foreign: bool,
    pub race_number: u32,
    pub prize_eur: Option<f64>,
    pub distance_m: Option<u32>,
    #[serde(default)]
    pub track_type: Option<String>,
    pub going: Option<String>,
    pub win_payout_eur: Option<f64>,
    pub runners: Vec<HistoricalRunnerRecord>,
}

/// Mercato scommessa simulato dal motore WFO.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum BetMarketKind {
    #[default]
    Win,
    Place,
}

impl BetMarketKind {
    /// Restituisce l'etichetta italiana del mercato.
    pub fn label(self) -> &'static str {
        match self {
            BetMarketKind::Win => "Vincente",
            BetMarketKind::Place => "Piazzato",
        }
    }

    /// Restituisce la rappresentazione testuale salvata in SQLite o passata al payload JS.
    pub fn as_str(self) -> &'static str {
        match self {
            BetMarketKind::Win => "win",
            BetMarketKind::Place => "place",
        }
    }

    /// Converte una stringa SQLite nel tipo `BetMarketKind`.
    pub fn from_db_str(s: &str) -> Self {
        if s.trim().eq_ignore_ascii_case("place") {
            BetMarketKind::Place
        } else {
            BetMarketKind::Win
        }
    }
}

/// Strategia di dimensionamento dello stake nel WFO.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum StakingMode {
    #[default]
    Flat,
    FractionalKelly,
}

impl StakingMode {
    /// Restituisce l'etichetta italiana della strategia di staking.
    pub fn label(self) -> &'static str {
        match self {
            StakingMode::Flat => "Fisso",
            StakingMode::FractionalKelly => "Kelly Fraz.",
        }
    }
}

/// Decile di calibrazione probabilistica (`reliability`) e confronto EV vs ROI reale.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CalibrationBin {
    pub bin_low: f64,
    pub bin_high: f64,
    pub count: usize,
    pub avg_pred_prob: f64,
    pub actual_win_rate: f64,
    pub bet_count: usize,
    pub avg_ev_roi_pct: f64,
    pub actual_roi_pct: f64,
}

/// Tipo di modello addestrato dal motore Walk-Forward Optimization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum WfoModelKind {
    #[default]
    NeuralGpu,
    LinearGrid,
}

/// Configurazione e iperparametri del motore Walk-Forward Optimization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WfoConfig {
    pub backtest_window_days: u32,
    pub prediction_window_days: u32,
    pub stake_eur: f64,
    pub today_date: String,
    pub scope: ScopeKind,
    #[serde(default)]
    pub country: Option<String>,
    pub discipline: Option<Discipline>,
    pub use_tote_odds_if_missing: bool,
    pub only_value_bets: bool,
    #[serde(default)]
    pub start_date: Option<String>,
    #[serde(default)]
    pub model_kind: WfoModelKind,
    #[serde(default = "default_nn_epochs")]
    pub nn_epochs: u32,
    #[serde(default = "default_nn_lr")]
    pub nn_learning_rate: f32,
    #[serde(default = "default_max_market_weight")]
    pub max_market_weight: f64,
    #[serde(default = "default_max_bets_per_race_cfg")]
    pub max_bets_per_race: u32,
    #[serde(default)]
    pub bet_market: BetMarketKind,
    #[serde(default)]
    pub staking_mode: StakingMode,
    #[serde(default = "default_kelly_fraction")]
    pub kelly_fraction: f64,
    #[serde(default = "default_edge_odds_slope")]
    pub edge_odds_slope: f64,
    #[serde(default = "default_true")]
    pub enable_skill_gate: bool,
    #[serde(default)]
    pub enable_causal_blacklist: bool,
    #[serde(default = "default_min_fit_races")]
    pub min_fit_races: u32,
    #[serde(default = "default_max_prob_pct")]
    pub max_prob_pct: f64,
    #[serde(default = "default_max_edge_pct")]
    pub max_edge_pct: f64,
    #[serde(default)]
    pub only_real_place_payouts: bool,
}

/// Epoche predefinite di addestramento per la rete neurale GPU.
fn default_nn_epochs() -> u32 {
    120
}

/// Learning rate predefinito per l'ottimizzatore Adam della rete neurale GPU.
fn default_nn_lr() -> f32 {
    0.015
}

/// Limite superiore predefinito per il peso del mercato nel blending residuo.
fn default_max_market_weight() -> f64 {
    0.85
}

/// Numero massimo predefinito di puntate consentite per singola corsa.
fn default_max_bets_per_race_cfg() -> u32 {
    3
}

/// Frazione di Kelly predefinita quando `staking_mode = FractionalKelly`.
fn default_kelly_fraction() -> f64 {
    0.15
}

/// Incremento percentuale minimo dell'edge per unità di `ln(quota)`.
fn default_edge_odds_slope() -> f64 {
    4.0
}

/// Numero minimo predefinito di gare di fit richieste per addestrare un singolo ippodromo.
fn default_min_fit_races() -> u32 {
    5
}

/// Limite superiore percentuale predefinito per la probabilità stimata delle puntate.
fn default_max_prob_pct() -> f64 {
    100.0
}

/// Limite superiore percentuale predefinito per l'edge stimato delle puntate.
fn default_max_edge_pct() -> f64 {
    100.0
}

/// Numero predefinito di posti pagati per una selezione autobet.
fn default_place_slots_sel() -> u32 {
    1
}

impl Default for WfoConfig {
    /// Restituisce una configurazione WFO equilibrata centrata sulla data odierna.
    fn default() -> Self {
        Self {
            backtest_window_days: 90,
            prediction_window_days: 30,
            stake_eur: 10.0,
            today_date: chrono::Local::now().format("%Y-%m-%d").to_string(),
            scope: ScopeKind::All,
            country: None,
            discipline: None,
            use_tote_odds_if_missing: true,
            only_value_bets: true,
            start_date: None,
            model_kind: WfoModelKind::NeuralGpu,
            nn_epochs: default_nn_epochs(),
            nn_learning_rate: default_nn_lr(),
            max_market_weight: default_max_market_weight(),
            max_bets_per_race: default_max_bets_per_race_cfg(),
            bet_market: BetMarketKind::Win,
            staking_mode: StakingMode::Flat,
            kelly_fraction: default_kelly_fraction(),
            edge_odds_slope: default_edge_odds_slope(),
            enable_skill_gate: true,
            enable_causal_blacklist: false,
            min_fit_races: default_min_fit_races(),
            max_prob_pct: default_max_prob_pct(),
            max_edge_pct: default_max_edge_pct(),
            only_real_place_payouts: false,
        }
    }
}

/// Singola finestra temporale Backtest -> Test del Walk-Forward.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WfoWindow {
    pub index: usize,
    pub train_start: String,
    pub train_end: String,
    pub test_start: String,
    pub test_end: String,
    pub contains_today: bool,
}

/// Calcola le finestre WFO procedendo IN AVANTI dal primo giorno `start` fino alla finestra di test che contiene `today`.
pub fn compute_wfo_windows(start: &str, today: &str, backtest_days: u32, prediction_days: u32) -> Vec<WfoWindow> {
    let fmt = |d: NaiveDate| d.format("%Y-%m-%d").to_string();
    let (Ok(s), Ok(t)) = (
        NaiveDate::parse_from_str(start.trim(), "%Y-%m-%d"),
        NaiveDate::parse_from_str(today.trim(), "%Y-%m-%d"),
    ) else {
        return Vec::new();
    };
    let b = backtest_days.max(1) as i64;
    let p = prediction_days.max(1) as i64;
    let mut out = Vec::new();
    let mut k = 0i64;
    while k < 50_000 {
        let train_start = s + Duration::days(k * p);
        let test_start = train_start + Duration::days(b);
        if test_start > t {
            break;
        }
        let test_end = test_start + Duration::days(p - 1);
        let contains_today = t <= test_end;
        out.push(WfoWindow {
            index: k as usize,
            train_start: fmt(train_start),
            train_end: fmt(test_start - Duration::days(1)),
            test_start: fmt(test_start),
            test_end: fmt(test_end),
            contains_today,
        });
        if contains_today {
            break;
        }
        k += 1;
    }
    out
}

/// Dettaglio di una singola puntata suggerita e valutata nel periodo OOS di un batch WFO.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WfoFoldBetDetail {
    pub race_date: String,
    #[serde(default)]
    pub track_code: String,
    pub track_name: String,
    pub country: String,
    pub discipline: Discipline,
    pub race_number: u32,
    pub horse_name: String,
    pub saddle_number: Option<u32>,
    pub odds: f64,
    pub prob_win_pct: f64,
    pub edge_pct: f64,
    pub stake_eur: f64,
    pub expected_profit_eur: f64,
    pub profit_eur: f64,
    pub won: bool,
    pub actual_finish_pos: Option<u32>,
    #[serde(default)]
    pub model_used: String,
    #[serde(default)]
    pub bet_market: BetMarketKind,
}

/// Statistiche OOS separate per uno specifico segmento `(Paese, Disciplina)` o singolo ippodromo.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WfoSegmentSummary {
    pub segment_key: String,
    pub country: String,
    pub discipline: Discipline,
    #[serde(default)]
    pub track_code: Option<String>,
    #[serde(default)]
    pub track_name: Option<String>,
    pub has_dedicated_model: bool,
    #[serde(default)]
    pub model_label: String,
    pub train_races: usize,
    pub test_races: usize,
    pub bets: usize,
    pub wins: usize,
    pub stake_total_eur: f64,
    pub profit_eur: f64,
    pub roi_pct: f64,
    pub expected_profit_eur: f64,
    pub expected_roi_pct: f64,
    pub max_drawdown_eur: f64,
    pub equity_shape_score: f64,
    pub oos_brier: f64,
    pub oos_log_loss: f64,
    #[serde(default)]
    pub tracks: Vec<WfoSegmentSummary>,
}

/// Risultato di un singolo fold temporale del Walk-Forward Optimization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WfoFoldSummary {
    pub fold_index: usize,
    pub is_today_window: bool,
    pub train_start: String,
    pub train_end: String,
    pub test_start: String,
    pub test_end: String,
    pub train_races: usize,
    pub test_races: usize,
    pub bets: usize,
    pub wins: usize,
    pub stake_total_eur: f64,
    pub profit_eur: f64,
    pub roi_pct: f64,
    #[serde(default)]
    pub expected_profit_eur: f64,
    #[serde(default)]
    pub expected_roi_pct: f64,
    pub oos_brier: f64,
    pub oos_log_loss: f64,
    #[serde(default)]
    pub equity_shape_score: f64,
    #[serde(default)]
    pub t2_avg_aggio_pct: Option<f64>,
    #[serde(default)]
    pub segment_stats: Vec<WfoSegmentSummary>,
    #[serde(default)]
    pub bet_details: Vec<WfoFoldBetDetail>,
    pub params: ModelParams,
}

/// Punto temporale della curva dei guadagni (equity curve) e del drawdown.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EquityPoint {
    pub date: String,
    pub fold_index: usize,
    pub daily_profit_eur: f64,
    pub cum_profit_eur: f64,
    #[serde(default)]
    pub daily_expected_profit_eur: f64,
    #[serde(default)]
    pub cum_expected_profit_eur: f64,
    pub high_water_eur: f64,
    pub drawdown_eur: f64,
    pub daily_bets: usize,
    pub daily_wins: usize,
}

/// Indicatori tecnici principali di profittabilità e qualità probabilistica OOS.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ProfitabilityMetrics {
    pub total_bets: usize,
    pub total_wins: usize,
    pub total_stake_eur: f64,
    pub net_profit_eur: f64,
    pub roi_pct: f64,
    #[serde(default)]
    pub expected_profit_eur: f64,
    #[serde(default)]
    pub expected_roi_pct: f64,
    pub profit_factor: Option<f64>,
    pub sharpe_annualized: Option<f64>,
    pub sortino_annualized: Option<f64>,
    pub max_drawdown_eur: f64,
    pub max_drawdown_pct: f64,
    pub calmar_ratio: Option<f64>,
    #[serde(default)]
    pub equity_shape_score: f64,
    pub win_rate_pct: f64,
    pub avg_winning_odds: Option<f64>,
    pub expectancy_per_bet_eur: f64,
    pub max_win_streak: usize,
    pub max_loss_streak: usize,
    pub oos_brier_score: Option<f64>,
    pub oos_log_loss: Option<f64>,
    pub oos_races: usize,
}

/// Output completo di una simulazione Walk-Forward Optimization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WfoResult {
    pub run_id: Option<i64>,
    pub created_at: String,
    pub config: WfoConfig,
    pub data_start_date: Option<String>,
    pub data_end_date: Option<String>,
    pub folds: Vec<WfoFoldSummary>,
    pub equity_curve: Vec<EquityPoint>,
    pub metrics: ProfitabilityMetrics,
    #[serde(default)]
    pub segment_summaries: Vec<WfoSegmentSummary>,
    #[serde(default)]
    pub segment_equity_curves: std::collections::BTreeMap<String, Vec<EquityPoint>>,
    pub recommended_today_params: ModelParams,
    pub today_backtest_start: String,
    pub today_backtest_end: String,
    pub today_prediction_start: String,
    pub today_prediction_end: String,
    #[serde(default)]
    pub compute_device: String,
    #[serde(default)]
    pub calibration_bins: Vec<CalibrationBin>,
}

/// Valore booleano predefinito `true` per i campi `serde(default)`.
fn default_true() -> bool {
    true
}

/// Preferenze e iperparametri WFO salvati in modo persistente in SQLite.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WfoUiSettings {
    pub backtest_window_days: u32,
    pub prediction_window_days: u32,
    pub stake_eur: f64,
    pub nn_epochs: u32,
    #[serde(default)]
    pub start_date: Option<String>,
    #[serde(default)]
    pub model_kind: WfoModelKind,
    #[serde(default)]
    pub scope: ScopeKind,
    #[serde(default)]
    pub country: Option<String>,
    #[serde(default)]
    pub discipline: Option<Discipline>,
    #[serde(default = "default_true")]
    pub only_value_bets: bool,
    #[serde(default = "default_true")]
    pub show_ev_line: bool,
    #[serde(default = "default_max_market_weight")]
    pub max_market_weight: f64,
    #[serde(default = "default_max_bets_per_race_cfg")]
    pub max_bets_per_race: u32,
    #[serde(default)]
    pub bet_market: BetMarketKind,
    #[serde(default)]
    pub staking_mode: StakingMode,
    #[serde(default = "default_kelly_fraction")]
    pub kelly_fraction: f64,
    #[serde(default = "default_edge_odds_slope")]
    pub edge_odds_slope: f64,
    #[serde(default = "default_true")]
    pub enable_skill_gate: bool,
    #[serde(default)]
    pub enable_causal_blacklist: bool,
    #[serde(default = "default_min_fit_races")]
    pub min_fit_races: u32,
    #[serde(default = "default_max_prob_pct")]
    pub max_prob_pct: f64,
    #[serde(default = "default_max_edge_pct")]
    pub max_edge_pct: f64,
    #[serde(default)]
    pub only_real_place_payouts: bool,
}

impl WfoUiSettings {
    /// Costruisce le impostazioni persistenti a partire dalla configurazione WFO corrente e dal flag EV.
    pub fn from_config(cfg: &WfoConfig, show_ev_line: bool) -> Self {
        Self {
            backtest_window_days: cfg.backtest_window_days,
            prediction_window_days: cfg.prediction_window_days,
            stake_eur: cfg.stake_eur,
            nn_epochs: cfg.nn_epochs,
            start_date: cfg.start_date.clone(),
            model_kind: cfg.model_kind,
            scope: cfg.scope,
            country: cfg.country.clone(),
            discipline: cfg.discipline,
            only_value_bets: cfg.only_value_bets,
            show_ev_line,
            max_market_weight: cfg.max_market_weight,
            max_bets_per_race: cfg.max_bets_per_race.clamp(1, 10),
            bet_market: cfg.bet_market,
            staking_mode: cfg.staking_mode,
            kelly_fraction: cfg.kelly_fraction,
            edge_odds_slope: cfg.edge_odds_slope,
            enable_skill_gate: cfg.enable_skill_gate,
            enable_causal_blacklist: cfg.enable_causal_blacklist,
            min_fit_races: cfg.min_fit_races.clamp(3, 200),
            max_prob_pct: cfg.max_prob_pct.clamp(15.0, 100.0),
            max_edge_pct: cfg.max_edge_pct.clamp(10.0, 500.0),
            only_real_place_payouts: cfg.only_real_place_payouts,
        }
    }

    /// Applica gli iperparametri salvati alla configurazione WFO attiva.
    pub fn apply_to_config(&self, cfg: &mut WfoConfig) {
        cfg.backtest_window_days = self.backtest_window_days.max(1);
        cfg.prediction_window_days = self.prediction_window_days.max(1);
        cfg.stake_eur = self.stake_eur.max(1.0);
        cfg.nn_epochs = self.nn_epochs.clamp(10, 500);
        cfg.start_date = self.start_date.clone();
        cfg.model_kind = self.model_kind;
        cfg.scope = self.scope;
        cfg.country = self.country.clone();
        cfg.discipline = self.discipline;
        cfg.only_value_bets = self.only_value_bets;
        cfg.max_market_weight = self.max_market_weight.clamp(0.0, 0.98);
        cfg.max_bets_per_race = self.max_bets_per_race.clamp(1, 10);
        cfg.bet_market = self.bet_market;
        cfg.staking_mode = self.staking_mode;
        cfg.kelly_fraction = self.kelly_fraction.clamp(0.05, 0.50);
        cfg.edge_odds_slope = self.edge_odds_slope.clamp(0.0, 30.0);
        cfg.enable_skill_gate = self.enable_skill_gate;
        cfg.enable_causal_blacklist = self.enable_causal_blacklist;
        cfg.min_fit_races = self.min_fit_races.clamp(3, 200);
        cfg.max_prob_pct = self.max_prob_pct.clamp(15.0, 100.0);
        cfg.max_edge_pct = self.max_edge_pct.clamp(10.0, 500.0);
        cfg.only_real_place_payouts = self.only_real_place_payouts;
    }
}

/// Singola selezione Vincente o Piazzato da inserire nella schedina su `https://www.snai.it/ippica`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutobetSelection {
    pub track_name: String,
    pub discipline: Discipline,
    pub race_number: u32,
    pub saddle_number: Option<u32>,
    pub horse_name: String,
    pub expected_odds: Option<f64>,
    #[serde(default)]
    pub bet_market: BetMarketKind,
    #[serde(default = "default_place_slots_sel")]
    pub place_slots: u32,
}

/// Richiesta di apertura browser e inserimento automatico delle puntate (senza login né invio).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutobetRequest {
    pub selections: Vec<AutobetSelection>,
    pub stake_eur: f64,
}

/// Esito di inserimento di una singola selezione nella schedina SNAI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutobetItemResult {
    pub track_name: String,
    pub race_number: u32,
    pub horse_name: String,
    pub inserted: bool,
    pub detail: String,
}

/// Esito complessivo della sessione di inserimento assistito su `https://www.snai.it/ippica`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutobetOutcome {
    pub browser_used: String,
    pub inserted_count: usize,
    pub total_count: usize,
    pub items: Vec<AutobetItemResult>,
    pub message: String,
}

/// Metadati salvati di una sessione WFO persistita in SQLite.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WfoRunRecord {
    pub id: i64,
    pub created_at: String,
    pub backtest_window_days: u32,
    pub prediction_window_days: u32,
    pub net_profit_eur: f64,
    pub roi_pct: f64,
    pub sharpe: Option<f64>,
    pub max_drawdown_eur: f64,
    pub folds_count: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifica che le finestre partano dal primo giorno di dati e terminino con quella che contiene oggi.
    #[test]
    fn test_windows_forward_from_first_day() {
        let w = compute_wfo_windows("2026-12-10", "2026-12-27", 5, 4);
        assert_eq!(w.first().unwrap().train_start, "2026-12-10");
        assert_eq!(w.first().unwrap().test_start, "2026-12-15");
        assert_eq!(w.len(), 4);
        let last = w.last().unwrap();
        assert!(last.contains_today);
        assert_eq!(last.test_start, "2026-12-27");
        assert!(compute_wfo_windows("2026-12-25", "2026-12-27", 5, 4).is_empty());
    }
}
