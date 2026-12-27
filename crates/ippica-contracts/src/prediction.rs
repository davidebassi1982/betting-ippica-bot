//! Tipi per parametri del modello, pronostici per cavallo e valutazione giornaliera.

use crate::domain::Discipline;
use serde::{Deserialize, Serialize};

/// Parametri ottimizzabili del modello di previsione e delle regole di puntata.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelParams {
    pub w_form: f64,
    pub w_speed_class: f64,
    pub w_aptitude: f64,
    pub w_connections: f64,
    pub softmax_temp: f64,
    pub market_weight: f64,
    pub min_edge_pct: f64,
    pub min_prob: f64,
    pub max_odds: f64,
}

impl Default for ModelParams {
    /// Restituisce la configurazione predefinita del modello statistico-probabilistico.
    fn default() -> Self {
        Self {
            w_form: 0.30,
            w_speed_class: 0.28,
            w_aptitude: 0.20,
            w_connections: 0.22,
            softmax_temp: 1.15,
            market_weight: 0.30,
            min_edge_pct: 8.0,
            min_prob: 0.12,
            max_odds: 15.0,
        }
    }
}

impl ModelParams {
    /// Normalizza i pesi delle 4 feature affinché siano non negativi e sommino a 1.0.
    pub fn normalized_weights(&self) -> (f64, f64, f64, f64) {
        let wf = self.w_form.max(0.0);
        let ws = self.w_speed_class.max(0.0);
        let wa = self.w_aptitude.max(0.0);
        let wc = self.w_connections.max(0.0);
        let sum = wf + ws + wa + wc;
        if sum <= 1e-9 {
            (0.25, 0.25, 0.25, 0.25)
        } else {
            (wf / sum, ws / sum, wa / sum, wc / sum)
        }
    }
}

impl ModelParams {
    /// Indica se un partente soddisfa le regole di puntata del modello (quota, probabilità ed edge minimi).
    pub fn is_recommended_bet(&self, p: &RunnerPrediction) -> bool {
        if p.is_scratched {
            return false;
        }
        let Some(q) = p.odds_current.filter(|&q| q > 1.0 && q <= self.max_odds) else {
            return false;
        };
        p.prob_win_stat >= self.min_prob && (p.prob_win_stat * q - 1.0) * 100.0 >= self.min_edge_pct
    }
}

/// Scomposizione dei punteggi standardizzati usati dal modello per un cavallo.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureBreakdown {
    pub form_z: f64,
    pub speed_class_z: f64,
    pub aptitude_z: f64,
    pub connections_z: f64,
    pub est_km_sec: Option<f64>,
    pub eff_rating: Option<f64>,
    pub history_runs_used: usize,
    pub layoff_days: Option<i64>,
}

/// Pronostico calcolato per un singolo cavallo partente.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunnerPrediction {
    pub race_db_id: i64,
    pub race_date: String,
    pub track_code: String,
    pub track_name: String,
    pub discipline: Discipline,
    pub is_foreign: bool,
    pub race_number: u32,
    pub scheduled_time: String,
    pub race_name: String,
    pub horse_id: String,
    pub horse_name: String,
    pub saddle_number: Option<u32>,
    pub draw_stall: Option<u32>,
    pub is_scratched: bool,
    pub driver_jockey_name: Option<String>,
    pub trainer_name: Option<String>,
    pub recent_form_code: Option<String>,
    pub odds_current: Option<f64>,
    pub odds_opening: Option<f64>,
    pub weight_kg: Option<f64>,
    pub entry_distance_m: Option<u32>,
    pub rating_current: Option<f64>,
    pub actual_finish: Option<String>,
    pub actual_finish_pos: Option<u32>,
    pub actual_time_or_margin: Option<String>,
    pub actual_tote_odds: Option<f64>,
    pub actual_place_payout_eur: Option<f64>,
    pub prob_win_stat: f64,
    pub prob_win_market: Option<f64>,
    pub prob_win_final: f64,
    pub prob_place_final: f64,
    pub place_slots: u32,
    pub fair_odds_stat: Option<f64>,
    pub fair_odds_final: Option<f64>,
    pub value_edge_pct: Option<f64>,
    pub rank_in_race: Option<u32>,
    pub model_score: f64,
    pub features: FeatureBreakdown,
}

/// Raccolta dei pronostici per una singola corsa.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RacePrediction {
    pub race_db_id: i64,
    pub meeting_date: String,
    pub track_code: String,
    pub track_name: String,
    pub discipline: Discipline,
    pub is_foreign: bool,
    pub race_number: u32,
    pub scheduled_time: String,
    pub is_tqq: bool,
    pub race_name: String,
    pub race_category: Option<String>,
    pub prize_eur: Option<f64>,
    pub distance_m: Option<u32>,
    pub track_type: Option<String>,
    pub going: Option<String>,
    pub has_result: bool,
    pub win_payout_eur: Option<f64>,
    pub place_payouts_text: Option<String>,
    pub exacta_payout_eur: Option<f64>,
    pub trio_payout_eur: Option<f64>,
    pub active_runners: usize,
    pub place_slots: u32,
    pub market_weight_used: f64,
    pub predictions: Vec<RunnerPrediction>,
}

/// Esito del pronostico rispetto al vincitore reale della corsa.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PredictionOutcome {
    HitTop1,
    HitTop3,
    Miss,
}

/// Metriche aggregate di accuratezza e ROI per un sottoinsieme di corse.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GroupMetrics {
    pub label: String,
    pub total_races: usize,
    pub completed_races: usize,
    pub upcoming_races: usize,
    pub top1_wins: usize,
    pub top3_wins: usize,
    pub top1_placed: usize,
    pub brier_sum: f64,
    pub top1_roi_bets: usize,
    pub top1_roi_profit_eur: f64,
    pub value_bets: usize,
    pub value_wins: usize,
    pub value_profit_eur: f64,
}

impl GroupMetrics {
    /// Percentuale di vittorie centrate dal favorito #1.
    pub fn top1_win_pct(&self) -> f64 {
        if self.completed_races == 0 {
            0.0
        } else {
            (self.top1_wins as f64 / self.completed_races as f64) * 100.0
        }
    }

    /// Percentuale di corse in cui il vincitore rientra nella Top 3 pronosticata.
    pub fn top3_win_pct(&self) -> f64 {
        if self.completed_races == 0 {
            0.0
        } else {
            (self.top3_wins as f64 / self.completed_races as f64) * 100.0
        }
    }

    /// Percentuale di corse in cui il favorito #1 termina a premio.
    pub fn top1_place_pct(&self) -> f64 {
        if self.completed_races == 0 {
            0.0
        } else {
            (self.top1_placed as f64 / self.completed_races as f64) * 100.0
        }
    }

    /// Brier score medio delle corse completate.
    pub fn mean_brier_score(&self) -> Option<f64> {
        if self.completed_races == 0 {
            None
        } else {
            Some(self.brier_sum / self.completed_races as f64)
        }
    }

    /// ROI percentuale flat sul favorito #1.
    pub fn top1_roi_pct(&self) -> Option<f64> {
        if self.top1_roi_bets == 0 {
            None
        } else {
            Some((self.top1_roi_profit_eur / self.top1_roi_bets as f64) * 100.0)
        }
    }

    /// ROI percentuale flat sulle selezioni value.
    pub fn value_roi_pct(&self) -> Option<f64> {
        if self.value_bets == 0 {
            None
        } else {
            Some((self.value_profit_eur / self.value_bets as f64) * 100.0)
        }
    }
}

/// Confronto tra favorito pronosticato e vincitore ufficiale di una corsa conclusa.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletedRaceComparison {
    pub race_db_id: i64,
    pub scheduled_time: String,
    pub track_name: String,
    pub is_foreign: bool,
    pub discipline: Discipline,
    pub race_number: u32,
    pub race_name: String,
    pub fav_horse_name: String,
    pub fav_prob_pct: f64,
    pub fav_actual_finish: String,
    pub winner_horse_name: String,
    pub winner_saddle: Option<u32>,
    pub winner_pred_rank: Option<u32>,
    pub winner_prob_pct: f64,
    pub winner_payout: Option<f64>,
    pub outcome: PredictionOutcome,
}

/// Riepilogo completo della valutazione post-corsa giornaliera.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluationSummary {
    pub total: GroupMetrics,
    pub italia: GroupMetrics,
    pub estero: GroupMetrics,
    pub trotto: GroupMetrics,
    pub galoppo: GroupMetrics,
    pub comparisons: Vec<CompletedRaceComparison>,
}
