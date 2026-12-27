use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Discipline {
    Trotto,
    Galoppo,
}

impl Discipline {
    pub fn as_code(self) -> &'static str {
        match self {
            Discipline::Trotto => "T",
            Discipline::Galoppo => "G",
        }
    }

    pub fn from_code(s: &str) -> Option<Self> {
        match s.trim().to_ascii_uppercase().as_str() {
            "T" | "TR" | "TROTTO" => Some(Discipline::Trotto),
            "G" | "GL" | "GALOPPO" => Some(Discipline::Galoppo),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Discipline::Trotto => "Trotto",
            Discipline::Galoppo => "Galoppo",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Discipline::Trotto => "TR",
            Discipline::Galoppo => "GL",
        }
    }
}

impl fmt::Display for Discipline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RaceSummary {
    pub snai_race_id: String,
    pub race_number: u32,
    pub scheduled_time: String,
    pub is_tqq: bool,
    pub url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeetingSummary {
    pub section: String, // "oggi" | "domani" | "dichiarati" | "ieri" | "archivio"
    pub meeting_date: String,
    pub track_code: String,
    pub track_name: String,
    pub discipline: Discipline,
    pub is_foreign: bool,
    pub url: String,
    pub pdf_url: Option<String>,
    pub races: Vec<RaceSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RaceDetail {
    pub meeting_date: String,
    pub track_code: String,
    pub track_name: String,
    pub discipline: Discipline,
    pub is_foreign: bool,
    pub snai_race_id: String,
    pub race_number: u32,
    pub scheduled_time: String,
    pub is_tqq: bool,
    pub race_name: String,
    pub race_category: Option<String>,
    pub conditions_text: Option<String>,
    pub prize_eur: Option<f64>,
    pub distance_m: Option<u32>,
    pub track_type: Option<String>,
    pub specialty: Option<String>,
    pub going: Option<String>,
    pub commentary: Option<String>,
    pub source_url: String,
    pub has_result: bool,
    pub win_payout_eur: Option<f64>,
    pub place_payouts_text: Option<String>,
    pub exacta_payout_eur: Option<f64>,
    pub trio_payout_eur: Option<f64>,
    pub result_url: Option<String>,
    pub result_updated_at: Option<String>,
    pub runners: Vec<RunnerEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunnerEntry {
    pub horse_id: String,
    pub horse_name: String,
    pub horse_bio_code: Option<String>,
    pub sex: Option<String>,
    pub coat: Option<String>,
    pub age: Option<u32>,
    pub prestazioni_url: Option<String>,
    pub saddle_number: Option<u32>,
    pub draw_stall: Option<u32>,
    pub is_scratched: bool,
    pub recent_form_code: Option<String>,
    pub entry_distance_m: Option<u32>,
    pub weight_kg: Option<f64>,
    pub equipment: Option<String>,
    pub rating_current: Option<f64>,
    pub rating_prev: Option<f64>,
    pub rpr_rating: Option<f64>,
    pub odds_current: Option<f64>,
    pub odds_opening: Option<f64>,
    pub driver_jockey_name: Option<String>,
    pub driver_jockey_role: Option<String>, // "driver" | "fantino"
    pub driver_jockey_slug: Option<String>,
    pub driver_jockey_url: Option<String>,
    pub is_apprentice: bool,
    pub trainer_name: Option<String>,
    pub trainer_slug: Option<String>,
    pub trainer_url: Option<String>,
    pub owner_name: Option<String>,
    pub sire: Option<String>,
    pub dam: Option<String>,
    pub actual_finish: Option<String>,
    pub actual_finish_pos: Option<u32>,
    pub actual_time_or_margin: Option<String>,
    pub actual_tote_odds: Option<f64>,
    pub actual_place_payout_eur: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParsedRunnerResult {
    pub horse_id: String,
    pub horse_name: String,
    pub horse_bio_code: Option<String>,
    pub sex: Option<String>,
    pub coat: Option<String>,
    pub age: Option<u32>,
    pub prestazioni_url: Option<String>,
    pub saddle_number: Option<u32>,
    pub draw_stall: Option<u32>,
    pub finish_raw: Option<String>,
    pub finish_pos: Option<u32>,
    pub is_scratched: bool,
    pub actual_time_or_margin: Option<String>,
    pub actual_tote_odds: Option<f64>,
    pub actual_place_payout_eur: Option<f64>,
    pub entry_distance_m: Option<u32>,
    pub weight_kg: Option<f64>,
    pub equipment: Option<String>,
    pub rating_current: Option<f64>,
    pub driver_jockey_name: Option<String>,
    pub driver_jockey_role: Option<String>,
    pub driver_jockey_slug: Option<String>,
    pub driver_jockey_url: Option<String>,
    pub trainer_name: Option<String>,
    pub trainer_slug: Option<String>,
    pub trainer_url: Option<String>,
    pub owner_name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParsedRaceResult {
    pub meeting_date: String,
    pub track_code: String,
    pub track_name: String,
    pub discipline: Discipline,
    pub is_foreign: bool,
    pub snai_race_id: String,
    pub race_number: u32,
    pub scheduled_time: String,
    pub is_tqq: bool,
    pub race_name: String,
    pub race_category: Option<String>,
    pub conditions_text: Option<String>,
    pub prize_eur: Option<f64>,
    pub distance_m: Option<u32>,
    pub track_type: Option<String>,
    pub going: Option<String>,
    pub result_url: String,
    pub has_result: bool,
    pub win_payout_eur: Option<f64>,
    pub place_payouts_text: Option<String>,
    pub exacta_payout_eur: Option<f64>,
    pub trio_payout_eur: Option<f64>,
    pub runners: Vec<ParsedRunnerResult>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HorseDetails {
    pub horse_id: String,
    pub discipline: Discipline,
    pub name: Option<String>,
    pub country: Option<String>,
    pub sex: Option<String>,
    pub coat: Option<String>,
    pub age: Option<u32>,
    pub sire: Option<String>,
    pub dam: Option<String>,
    pub breeder: Option<String>,
    pub rating_current: Option<f64>,
    pub rec_1600_sec: Option<f64>,
    pub rec_2000_sec: Option<f64>,
    pub career_runs: i64,
    pub career_wins: i64,
    pub career_seconds: i64,
    pub career_thirds: i64,
    pub career_earnings_eur: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StatBreakdownRow {
    pub dimension: String,
    pub bucket: String,
    pub runs: i64,
    pub wins: i64,
    pub seconds: i64,
    pub thirds: i64,
    pub earnings_eur: Option<f64>,
    pub rec_1600_sec: Option<f64>,
    pub rec_2000_sec: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PastPerformanceRow {
    pub prestazione_key: String,
    pub perf_date: Option<String>,
    pub perf_date_raw: Option<String>,
    pub finish_raw: Option<String>,
    pub finish_pos: Option<i64>,
    pub starters: Option<i64>,
    pub track_name: Option<String>,
    pub prize_eur: Option<f64>,
    pub race_category: Option<String>,
    pub distance_m: Option<i64>,
    pub track_type: Option<String>,
    pub specialty: Option<String>,
    pub going: Option<String>,
    pub km_time_sec: Option<f64>,
    pub margin_text: Option<String>,
    pub saddle_number: Option<i64>,
    pub draw_stall: Option<i64>,
    pub shoes: Option<String>,
    pub equipment: Option<String>,
    pub weight_kg: Option<f64>,
    pub tote_odds: Option<f64>,
    pub driver_jockey_name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HorsePrestazioniBundle {
    pub horse: HorseDetails,
    pub breakdowns: Vec<StatBreakdownRow>,
    pub performances: Vec<PastPerformanceRow>,
    pub race_going: Option<String>,
    pub race_category: Option<String>,
    pub race_track_type: Option<String>,
    pub race_specialty: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonStatRow {
    pub dimension: String,
    pub bucket: String,
    pub runs: i64,
    pub wins: i64,
    pub placed: i64,
    pub earnings_eur: f64,
    pub win_rate_pct: Option<f64>,
    pub gp_1eur: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonStatsBundle {
    pub role: String, // "driver" | "fantino" | "allenatore"
    pub discipline: Discipline,
    pub slug: String,
    pub display_name: Option<String>,
    pub rows: Vec<PersonStatRow>,
}

#[derive(Debug, Clone)]
pub struct PersonKey {
    pub role: String,
    pub discipline: Discipline,
    pub slug: String,
    pub url: String,
    pub display_name: String,
}

impl PersonKey {
    pub fn cache_id(&self) -> String {
        format!("{}:{}:{}", self.role, self.discipline.as_code(), self.slug)
    }
}

#[derive(Debug, Clone)]
pub struct RaceContext {
    pub race_db_id: i64,
    pub race: RaceDetail,
    pub horses: HashMap<String, HorseDetails>,
    pub horse_breakdowns: HashMap<String, Vec<StatBreakdownRow>>,
    pub horse_performances: HashMap<String, Vec<PastPerformanceRow>>,
    pub person_stats: HashMap<(String, String, String), Vec<PersonStatRow>>,
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PredictionOutcome {
    HitTop1,
    HitTop3,
    Miss,
}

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
    pub fn top1_win_pct(&self) -> f64 {
        if self.completed_races == 0 {
            0.0
        } else {
            (self.top1_wins as f64 / self.completed_races as f64) * 100.0
        }
    }

    pub fn top3_win_pct(&self) -> f64 {
        if self.completed_races == 0 {
            0.0
        } else {
            (self.top3_wins as f64 / self.completed_races as f64) * 100.0
        }
    }

    pub fn top1_place_pct(&self) -> f64 {
        if self.completed_races == 0 {
            0.0
        } else {
            (self.top1_placed as f64 / self.completed_races as f64) * 100.0
        }
    }

    pub fn mean_brier_score(&self) -> Option<f64> {
        if self.completed_races == 0 {
            None
        } else {
            Some(self.brier_sum / self.completed_races as f64)
        }
    }

    pub fn top1_roi_pct(&self) -> Option<f64> {
        if self.top1_roi_bets == 0 {
            None
        } else {
            Some((self.top1_roi_profit_eur / self.top1_roi_bets as f64) * 100.0)
        }
    }

    pub fn value_roi_pct(&self) -> Option<f64> {
        if self.value_bets == 0 {
            None
        } else {
            Some((self.value_profit_eur / self.value_bets as f64) * 100.0)
        }
    }
}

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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluationSummary {
    pub total: GroupMetrics,
    pub italia: GroupMetrics,
    pub estero: GroupMetrics,
    pub trotto: GroupMetrics,
    pub galoppo: GroupMetrics,
    pub comparisons: Vec<CompletedRaceComparison>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DbStatsSummary {
    pub meetings: i64,
    pub meetings_italia: i64,
    pub meetings_estero: i64,
    pub races: i64,
    pub races_completed: i64,
    pub horses: i64,
    pub race_entries: i64,
    pub horse_stat_breakdowns: i64,
    pub horse_performances: i64,
    pub person_stats: i64,
    pub race_predictions: i64,
    pub evaluated_races: usize,
    pub top1_win_hits: usize,
    pub top3_win_hits: usize,
    pub mean_brier_score: Option<f64>,
    pub dates: Vec<String>,
}
