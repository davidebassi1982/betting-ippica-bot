//! Tipi per parametri del modello, pronostici per cavallo e valutazione giornaliera.

use crate::domain::Discipline;
use serde::{Deserialize, Serialize};

/// Dimensione del vettore di feature PIT per cavallo in ingresso alla rete Self-Attention.
pub const NN_INPUT_DIM: usize = 8;
/// Dimensione latente (`d_model`) del blocco Self-Attention 1-Head.
pub const NN_HIDDEN_DIM: usize = 8;
/// Numero totale di parametri (`W_enc` + `b_enc` + `W_Q` + `W_K` + `W_V` + `w_out_h` + `w_out_c` + `b_out` + `w_skip`).
pub const NN_PARAM_COUNT: usize =
    NN_HIDDEN_DIM * NN_INPUT_DIM
        + NN_HIDDEN_DIM
        + 3 * NN_HIDDEN_DIM * NN_HIDDEN_DIM
        + 2 * NN_HIDDEN_DIM
        + 1
        + NN_INPUT_DIM;

/// Pesi serializzabili di una rete neurale Race-Level Self-Attention 1-Head (`(N × 8) -> N`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NeuralWeights {
    pub input_dim: usize,
    pub hidden_dim: usize,
    pub weights: Vec<f32>,
}

impl NeuralWeights {
    /// Verifica che i pesi serializzati corrispondano all'architettura Self-Attention corrente.
    pub fn is_compatible(&self) -> bool {
        self.input_dim == NN_INPUT_DIM
            && self.hidden_dim == NN_HIDDEN_DIM
            && self.weights.len() == NN_PARAM_COUNT
    }

    /// Inizializza in modo deterministico i pesi della rete Self-Attention 1-Head con skip fisico.
    pub fn init_deterministic() -> Self {
        let mut weights = vec![0.0_f32; NN_PARAM_COUNT];
        let b_enc_off = NN_HIDDEN_DIM * NN_INPUT_DIM;
        let wq_off = b_enc_off + NN_HIDDEN_DIM;
        let wk_off = wq_off + NN_HIDDEN_DIM * NN_HIDDEN_DIM;
        let wv_off = wk_off + NN_HIDDEN_DIM * NN_HIDDEN_DIM;
        let w_out_h_off = wv_off + NN_HIDDEN_DIM * NN_HIDDEN_DIM;
        let w_out_c_off = w_out_h_off + NN_HIDDEN_DIM;
        let b_out_off = w_out_c_off + NN_HIDDEN_DIM;
        let skip_off = b_out_off + 1;

        for idx in 0..b_enc_off {
            weights[idx] = ((idx as f32 * 0.731 + 0.17).sin()) * 0.22;
        }
        for o in 0..NN_HIDDEN_DIM {
            for d in 0..NN_HIDDEN_DIM {
                let k = o * NN_HIDDEN_DIM + d;
                weights[wq_off + k] = ((k as f32 * 0.913 + 0.23).sin()) * 0.18;
                weights[wk_off + k] = ((k as f32 * 1.071 + 0.59).sin()) * 0.18;
                weights[wv_off + k] = ((k as f32 * 0.619 + 0.83).sin()) * 0.18;
            }
            weights[w_out_h_off + o] = ((o as f32 * 1.19 + 0.41).sin()) * 0.10;
            weights[w_out_c_off + o] = ((o as f32 * 1.43 + 0.77).sin()) * 0.10;
        }
        let skip_init = [0.40_f32, 0.16, 0.12, 0.0, 0.32, 0.28, 0.22, 0.14];
        for (i, &v) in skip_init.iter().enumerate() {
            weights[skip_off + i] = v;
        }
        Self {
            input_dim: NN_INPUT_DIM,
            hidden_dim: NN_HIDDEN_DIM,
            weights,
        }
    }

    /// Esegue la forward pass Self-Attention 1-Head sull'intera corsa restituendo i logit equivarianti per tutti i partenti.
    pub fn forward_logits(&self, runner_feats: &[[f32; NN_INPUT_DIM]]) -> Vec<f64> {
        let n = runner_feats.len();
        if n == 0 || !self.is_compatible() {
            return vec![0.0; n];
        }
        let w = &self.weights;
        let b_enc_off = NN_HIDDEN_DIM * NN_INPUT_DIM;
        let wq_off = b_enc_off + NN_HIDDEN_DIM;
        let wk_off = wq_off + NN_HIDDEN_DIM * NN_HIDDEN_DIM;
        let wv_off = wk_off + NN_HIDDEN_DIM * NN_HIDDEN_DIM;
        let w_out_h_off = wv_off + NN_HIDDEN_DIM * NN_HIDDEN_DIM;
        let w_out_c_off = w_out_h_off + NN_HIDDEN_DIM;
        let b_out_off = w_out_c_off + NN_HIDDEN_DIM;
        let skip_off = b_out_off + 1;
        let scale = 1.0_f32 / (NN_HIDDEN_DIM as f32).sqrt();

        let mut h = vec![[0.0_f32; NN_HIDDEN_DIM]; n];
        let mut q = vec![[0.0_f32; NN_HIDDEN_DIM]; n];
        let mut k = vec![[0.0_f32; NN_HIDDEN_DIM]; n];
        let mut v = vec![[0.0_f32; NN_HIDDEN_DIM]; n];

        for (ri, x) in runner_feats.iter().enumerate() {
            for d in 0..NN_HIDDEN_DIM {
                let mut z = w[b_enc_off + d];
                for c in 0..NN_INPUT_DIM {
                    z += w[d * NN_INPUT_DIM + c] * x[c];
                }
                let zc = z.clamp(-16.0, 16.0);
                h[ri][d] = zc / (1.0_f32 + (-zc).exp());
            }
            for o in 0..NN_HIDDEN_DIM {
                let row = o * NN_HIDDEN_DIM;
                let (mut sq, mut sk, mut sv) = (0.0_f32, 0.0_f32, 0.0_f32);
                for d in 0..NN_HIDDEN_DIM {
                    let hd = h[ri][d];
                    sq += w[wq_off + row + d] * hd;
                    sk += w[wk_off + row + d] * hd;
                    sv += w[wv_off + row + d] * hd;
                }
                q[ri][o] = sq;
                k[ri][o] = sk;
                v[ri][o] = sv;
            }
        }

        let mut out = vec![0.0_f64; n];
        let mut scores = vec![0.0_f32; n];
        for i in 0..n {
            let mut max_s = f32::NEG_INFINITY;
            for j in 0..n {
                let mut dot = 0.0_f32;
                for o in 0..NN_HIDDEN_DIM {
                    dot += q[i][o] * k[j][o];
                }
                let s = dot * scale;
                scores[j] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_e = 0.0_f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum_e += *s;
            }
            let inv_sum = 1.0_f32 / sum_e.max(1e-12);
            let mut ctx = [0.0_f32; NN_HIDDEN_DIM];
            for j in 0..n {
                let a = scores[j] * inv_sum;
                for o in 0..NN_HIDDEN_DIM {
                    ctx[o] += a * v[j][o];
                }
            }
            let mut acc = w[b_out_off];
            for o in 0..NN_HIDDEN_DIM {
                acc += w[w_out_h_off + o] * h[i][o] + w[w_out_c_off + o] * ctx[o];
            }
            for c in 0..NN_INPUT_DIM {
                acc += w[skip_off + c] * runner_feats[i][c];
            }
            out[i] = acc as f64;
        }
        out
    }
}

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
    #[serde(default)]
    pub neural_weights: Option<NeuralWeights>,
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
            neural_weights: None,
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
        p.prob_win_final >= self.min_prob && (p.prob_win_final * q - 1.0) * 100.0 >= self.min_edge_pct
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifica che la rete neurale deterministica produca logit finiti e coerenti con le feature.
    #[test]
    fn test_neural_forward_monotonic() {
        let nn = NeuralWeights::init_deterministic();
        assert_eq!(nn.weights.len(), NN_PARAM_COUNT);
        assert!(nn.is_compatible());
        let feats = [
            [1.5_f32, 0.8, 0.6, 0.0, 1.1, 0.9, 0.7, 0.4],
            [-1.2_f32, -0.5, -0.5, 0.0, -0.9, -0.7, -0.5, -0.3],
        ];
        let logits = nn.forward_logits(&feats);
        assert_eq!(logits.len(), 2);
        assert!(logits[0].is_finite() && logits[1].is_finite());
        assert!(logits[0] > logits[1]);
    }

    /// Verifica che la Self-Attention 1-Head sia strettamente equivariante alle permutazioni dei partenti.
    #[test]
    fn test_neural_attention_permutation_equivariant() {
        let nn = NeuralWeights::init_deterministic();
        let a = [1.2_f32, 0.4, 0.5, 0.5, 0.8, 0.6, 0.3, 0.2];
        let b = [-0.7_f32, -0.2, -0.1, 0.5, -0.5, -0.4, -0.2, -0.1];
        let c = [0.3_f32, -0.6, 0.2, 0.5, 0.2, -0.1, 0.4, -0.3];
        let out_abc = nn.forward_logits(&[a, b, c]);
        let out_cab = nn.forward_logits(&[c, a, b]);
        assert!((out_abc[0] - out_cab[1]).abs() < 1e-6);
        assert!((out_abc[1] - out_cab[2]).abs() < 1e-6);
        assert!((out_abc[2] - out_cab[0]).abs() < 1e-6);
    }
}
