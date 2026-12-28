//! Tipi per parametri del modello, pronostici per cavallo e valutazione giornaliera.

use crate::domain::Discipline;
use serde::{Deserialize, Serialize};

/// Dimensione del vettore di feature PIT per cavallo in ingresso alla rete Self-Attention residua.
pub const NN_INPUT_DIM: usize = 12;
/// Nomi brevi delle 12 feature PIT in ingresso alla rete Self-Attention residua.
pub const NN_FEATURE_NAMES: [&str; NN_INPUT_DIM] = [
    "Vel", "PesoC", "PesoΔ", "Terr", "Form", "Clas",
    "Conn", "Apt", "Rip", "Mom", "JSw", "Prof",
];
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

/// Pesi serializzabili di una rete neurale Race-Level Self-Attention 1-Head residua (`(N × 12) -> N`).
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
            weights[idx] = ((idx as f32 * 0.731 + 0.17).sin()) * 0.14;
        }
        for o in 0..NN_HIDDEN_DIM {
            for d in 0..NN_HIDDEN_DIM {
                let k = o * NN_HIDDEN_DIM + d;
                weights[wq_off + k] = ((k as f32 * 0.913 + 0.23).sin()) * 0.12;
                weights[wk_off + k] = ((k as f32 * 1.071 + 0.59).sin()) * 0.12;
                weights[wv_off + k] = ((k as f32 * 0.619 + 0.83).sin()) * 0.12;
            }
            weights[w_out_h_off + o] = ((o as f32 * 1.19 + 0.41).sin()) * 0.03;
            weights[w_out_c_off + o] = ((o as f32 * 1.43 + 0.77).sin()) * 0.03;
        }
        let skip_init = [
            0.04_f32, 0.02, 0.01, 0.0, 0.04, 0.03, 0.03, 0.02, 0.02, 0.02, 0.02, 0.02,
        ];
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

    /// Restituisce i 12 pesi diretti (`skip`) associati alle 12 feature PIT in ingresso.
    pub fn skip_weights(&self) -> &[f32] {
        if !self.is_compatible() {
            return &[];
        }
        let skip_off = NN_PARAM_COUNT - NN_INPUT_DIM;
        &self.weights[skip_off..skip_off + NN_INPUT_DIM]
    }
}

/// Quota minima predefinita per le scommesse consigliate.
fn default_min_odds() -> f64 {
    2.0
}

/// Aggio massimo predefinito di corsa (`%`) per ammettere puntate.
fn default_max_race_aggio_pct() -> f64 {
    28.0
}

/// Numero massimo predefinito di puntate suggerite per singola corsa.
fn default_max_bets_per_race() -> u32 {
    3
}

/// Restituisce la chiave canonica di un segmento `(Paese, Disciplina)` (es. `"REGNO UNITO|G"`).
pub fn segment_key(country: &str, disc: Discipline) -> String {
    format!("{}|{}", country.trim().to_ascii_uppercase(), disc.as_code())
}

/// Restituisce l'etichetta leggibile di un segmento `(Paese, Disciplina)` (es. `"REGNO UNITO — Galoppo"`).
pub fn segment_label(country: &str, disc: Discipline) -> String {
    format!("{} — {}", country.trim(), disc.label())
}

/// Restituisce la chiave canonica di un singolo ippodromo `(Paese, Disciplina, track_code)` (es. `"FRANCIA|T|FR2"`).
pub fn track_segment_key(country: &str, disc: Discipline, track_code: &str) -> String {
    format!(
        "{}|{}|{}",
        country.trim().to_ascii_uppercase(),
        disc.as_code(),
        track_code.trim().to_ascii_uppercase()
    )
}

/// Calcola un fingerprint FNV-1a a 64 bit dei pesi neurali per verificarne l'unicità tra ippodromi e fold.
pub fn neural_weights_fingerprint(w: &NeuralWeights) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &val in &w.weights {
        for b in val.to_bits().to_le_bytes() {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash
}

/// Parametri e pesi neurali dedicati a uno specifico segmento `(Paese, Disciplina)` o singolo ippodromo.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SegmentModelParams {
    #[serde(default)]
    pub neural_weights: Option<NeuralWeights>,
    pub softmax_temp: f64,
    pub market_weight: f64,
    pub min_edge_pct: f64,
    pub min_prob: f64,
    #[serde(default = "default_min_odds")]
    pub min_odds: f64,
    pub max_odds: f64,
    #[serde(default = "default_max_race_aggio_pct")]
    pub max_race_aggio_pct: f64,
    #[serde(default = "default_max_bets_per_race")]
    pub max_bets_per_race: u32,
    #[serde(default)]
    pub fit_races: usize,
    #[serde(default)]
    pub cal_shape_score: f64,
    #[serde(default)]
    pub has_neural: bool,
    #[serde(default)]
    pub weight_hash: u64,
    #[serde(default)]
    pub model_label: String,
    #[serde(default)]
    pub skip_weights: Vec<f32>,
    #[serde(default)]
    pub linear_weights: [f64; 4],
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
    #[serde(default = "default_min_odds")]
    pub min_odds: f64,
    pub max_odds: f64,
    #[serde(default = "default_max_race_aggio_pct")]
    pub max_race_aggio_pct: f64,
    #[serde(default = "default_max_bets_per_race")]
    pub max_bets_per_race: u32,
    #[serde(default)]
    pub neural_weights: Option<NeuralWeights>,
    #[serde(default)]
    pub neural_weights_trotto: Option<NeuralWeights>,
    #[serde(default)]
    pub segment_models: std::collections::BTreeMap<String, SegmentModelParams>,
    #[serde(default)]
    pub track_models: std::collections::BTreeMap<String, SegmentModelParams>,
}

impl Default for ModelParams {
    /// Restituisce la configurazione predefinita del modello statistico-probabilistico.
    fn default() -> Self {
        Self {
            w_form: 0.30,
            w_speed_class: 0.28,
            w_aptitude: 0.20,
            w_connections: 0.22,
            softmax_temp: 1.0,
            market_weight: 0.0,
            min_edge_pct: 8.0,
            min_prob: 0.12,
            min_odds: default_min_odds(),
            max_odds: 10.0,
            max_race_aggio_pct: default_max_race_aggio_pct(),
            max_bets_per_race: default_max_bets_per_race(),
            neural_weights: None,
            neural_weights_trotto: None,
            segment_models: std::collections::BTreeMap::new(),
            track_models: std::collections::BTreeMap::new(),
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

    /// Restituisce i pesi neurali compatibili per la disciplina richiesta (con fallback ai pesi Galoppo/comuni).
    pub fn neural_weights_for(&self, disc: Discipline) -> Option<&NeuralWeights> {
        match disc {
            Discipline::Trotto => self
                .neural_weights_trotto
                .as_ref()
                .filter(|n| n.is_compatible())
                .or_else(|| self.neural_weights.as_ref().filter(|n| n.is_compatible())),
            Discipline::Galoppo => self
                .neural_weights
                .as_ref()
                .filter(|n| n.is_compatible())
                .or_else(|| self.neural_weights_trotto.as_ref().filter(|n| n.is_compatible())),
        }
    }

    /// Indica se almeno una rete neurale compatibile (disciplina, segmento o ippodromo) è presente nei parametri.
    pub fn has_compatible_neural(&self) -> bool {
        self.neural_weights.as_ref().is_some_and(NeuralWeights::is_compatible)
            || self.neural_weights_trotto.as_ref().is_some_and(NeuralWeights::is_compatible)
            || self
                .segment_models
                .values()
                .any(|s| s.has_neural || s.neural_weights.as_ref().is_some_and(NeuralWeights::is_compatible))
            || self
                .track_models
                .values()
                .any(|s| s.has_neural || s.neural_weights.as_ref().is_some_and(NeuralWeights::is_compatible))
    }

    /// Indica se esiste un modello dedicato (con pesi neurali compatibili o soglie calibrate) per `(country, disc)`.
    pub fn has_segment_model(&self, country: &str, disc: Discipline) -> bool {
        self.segment_models
            .get(&segment_key(country, disc))
            .is_some_and(|s| s.neural_weights.as_ref().is_none_or(NeuralWeights::is_compatible))
    }

    /// Indica se esiste un modello dedicato per lo specifico ippodromo `(country, disc, track_code)`.
    pub fn has_track_model(&self, country: &str, disc: Discipline, track_code: &str) -> bool {
        self.track_models
            .get(&track_segment_key(country, disc, track_code))
            .is_some_and(|s| s.neural_weights.as_ref().is_none_or(NeuralWeights::is_compatible))
    }

    /// Applica i campi di un `SegmentModelParams` a `out` per la disciplina specificata.
    fn apply_override_fields(out: &mut ModelParams, seg: &SegmentModelParams, disc: Discipline) {
        out.softmax_temp = seg.softmax_temp;
        out.market_weight = seg.market_weight;
        out.min_edge_pct = seg.min_edge_pct;
        out.min_prob = seg.min_prob;
        out.min_odds = seg.min_odds;
        out.max_odds = seg.max_odds;
        out.max_race_aggio_pct = seg.max_race_aggio_pct;
        out.max_bets_per_race = seg.max_bets_per_race.max(1);
        if let Some(ref w) = seg.neural_weights {
            if w.is_compatible() {
                match disc {
                    Discipline::Galoppo => out.neural_weights = Some(w.clone()),
                    Discipline::Trotto => out.neural_weights_trotto = Some(w.clone()),
                }
            }
        } else if !seg.has_neural && seg.linear_weights.iter().sum::<f64>() > 1e-9 {
            out.w_form = seg.linear_weights[0];
            out.w_speed_class = seg.linear_weights[1];
            out.w_aptitude = seg.linear_weights[2];
            out.w_connections = seg.linear_weights[3];
        }
    }

    /// Restituisce i parametri effettivi per uno specifico segmento `(country, disc)` con fallback unificato.
    pub fn effective_for_segment(&self, country: &str, disc: Discipline) -> ModelParams {
        let mut out = ModelParams {
            segment_models: std::collections::BTreeMap::new(),
            track_models: std::collections::BTreeMap::new(),
            ..self.clone()
        };
        if let Some(seg) = self.segment_models.get(&segment_key(country, disc)) {
            Self::apply_override_fields(&mut out, seg, disc);
        }
        out
    }

    /// Risolve esclusivamente il modello dedicato allo specifico ippodromo `(country, disc, track_code)`,
    /// azzerando i pesi globali di disciplina per evitare qualsiasi fallback gerarchico.
    pub fn resolve_track_model(
        &self,
        country: &str,
        disc: Discipline,
        track_code: &str,
    ) -> Option<(ModelParams, String)> {
        let trk = self.track_models.get(&track_segment_key(country, disc, track_code))?;
        let mut out = ModelParams {
            neural_weights: None,
            neural_weights_trotto: None,
            segment_models: std::collections::BTreeMap::new(),
            track_models: std::collections::BTreeMap::new(),
            ..self.clone()
        };
        Self::apply_override_fields(&mut out, trk, disc);
        let lbl = if !trk.model_label.is_empty() {
            trk.model_label.clone()
        } else if trk.has_neural || trk.neural_weights.as_ref().is_some_and(NeuralWeights::is_compatible) {
            "SA12 Ippodromo".to_string()
        } else {
            "Lin. Ippodromo".to_string()
        };
        Some((out, lbl))
    }

    /// Restituisce `(parametri, etichetta_modello)` per la corsa: se `track_models` è popolato, usa solo
    /// il modello dell'ippodromo senza alcun fallback a paese/disciplina (`"Non addestrato"` se assente).
    pub fn effective_for_race(
        &self,
        country: &str,
        disc: Discipline,
        track_code: &str,
    ) -> (ModelParams, String) {
        if let Some(res) = self.resolve_track_model(country, disc, track_code) {
            return res;
        }
        if !self.track_models.is_empty() {
            let light = ModelParams {
                neural_weights: None,
                neural_weights_trotto: None,
                segment_models: std::collections::BTreeMap::new(),
                track_models: std::collections::BTreeMap::new(),
                ..self.clone()
            };
            return (light, "Non addestrato".to_string());
        }
        let mut out = ModelParams {
            segment_models: std::collections::BTreeMap::new(),
            track_models: std::collections::BTreeMap::new(),
            ..self.clone()
        };
        if let Some(seg) = self.segment_models.get(&segment_key(country, disc)) {
            Self::apply_override_fields(&mut out, seg, disc);
            let lbl = if !seg.model_label.is_empty() {
                seg.model_label.clone()
            } else if seg.has_neural || seg.neural_weights.as_ref().is_some_and(NeuralWeights::is_compatible) {
                "SA12 Paese/Disc".to_string()
            } else {
                "Lin. Paese/Disc".to_string()
            };
            return (out, lbl);
        }
        let lbl = if self.neural_weights_for(disc).is_some() {
            "SA12 Disciplina".to_string()
        } else {
            "Lin. Unificato".to_string()
        };
        (out, lbl)
    }
}

impl ModelParams {
    /// Indica se un partente soddisfa le regole di puntata del modello (fascia quote, probabilità ed edge minimi).
    pub fn is_recommended_bet(&self, p: &RunnerPrediction) -> bool {
        if p.is_scratched {
            return false;
        }
        let Some(q) = p.odds_current.filter(|&q| q > 1.0 && q >= self.min_odds && q <= self.max_odds) else {
            return false;
        };
        p.prob_win_final >= self.min_prob && (p.prob_win_final * q - 1.0) * 100.0 >= self.min_edge_pct
    }

    /// Restituisce fino a `max_bets_per_race` puntate consigliate per una corsa; se `track_models` è popolato
    /// e l'ippodromo non ha modello dedicato, restituisce lista vuota (zero puntate di fallback).
    pub fn recommended_runners_for_race<'a>(&self, race: &'a RacePrediction) -> Vec<&'a RunnerPrediction> {
        let active: Vec<&RunnerPrediction> = race.predictions.iter().filter(|p| !p.is_scratched).collect();
        if active.is_empty() {
            return Vec::new();
        }
        let country = crate::domain::country_from_track_code(&race.track_code, race.is_foreign);
        if !self.track_models.is_empty()
            && self.resolve_track_model(country, race.discipline, &race.track_code).is_none()
        {
            return Vec::new();
        }
        let (eff, _) = self.effective_for_race(country, race.discipline, &race.track_code);
        let odds_vals: Vec<f64> = active.iter().filter_map(|p| p.odds_current.filter(|&q| q > 1.0)).collect();
        if odds_vals.len() as f64 / active.len() as f64 >= 0.90 {
            let sum_inv: f64 = odds_vals.iter().map(|&q| 1.0 / q).sum();
            let aggio_pct = (sum_inv - 1.0) * 100.0;
            if aggio_pct > eff.max_race_aggio_pct {
                return Vec::new();
            }
        }
        let mut cands: Vec<&RunnerPrediction> = active
            .into_iter()
            .filter(|p| eff.is_recommended_bet(p))
            .collect();
        cands.sort_by(|a, b| {
            let ea = a.value_edge_pct.unwrap_or(f64::NEG_INFINITY);
            let eb = b.value_edge_pct.unwrap_or(f64::NEG_INFINITY);
            eb.partial_cmp(&ea).unwrap_or(std::cmp::Ordering::Equal)
        });
        cands.truncate(eff.max_bets_per_race.max(1) as usize);
        cands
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
            [1.5_f32, 0.8, 0.6, 0.0, 1.1, 0.9, 0.7, 0.4, 0.6, 0.5, 0.3, 0.4],
            [-1.2_f32, -0.5, -0.5, 0.0, -0.9, -0.7, -0.5, -0.3, -0.5, -0.4, -0.2, -0.3],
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
        let a = [1.2_f32, 0.4, 0.5, 0.5, 0.8, 0.6, 0.3, 0.2, 0.6, 0.4, 0.1, 0.2];
        let b = [-0.7_f32, -0.2, -0.1, 0.5, -0.5, -0.4, -0.2, -0.1, -0.4, -0.3, -0.1, -0.2];
        let c = [0.3_f32, -0.6, 0.2, 0.5, 0.2, -0.1, 0.4, -0.3, 0.1, -0.1, 0.2, 0.0];
        let out_abc = nn.forward_logits(&[a, b, c]);
        let out_cab = nn.forward_logits(&[c, a, b]);
        assert!((out_abc[0] - out_cab[1]).abs() < 1e-6);
        assert!((out_abc[1] - out_cab[2]).abs() < 1e-6);
        assert!((out_abc[2] - out_cab[0]).abs() < 1e-6);
    }

    /// Verifica il routing dedicato per `(Paese, Disciplina)`, il fallback e la selezione multi-bet per corsa.
    #[test]
    fn test_segment_model_routing_and_multi_bets() {
        let mut p = ModelParams {
            min_edge_pct: 20.0,
            min_prob: 0.20,
            max_bets_per_race: 1,
            ..Default::default()
        };
        let seg_w = NeuralWeights::init_deterministic();
        p.segment_models.insert(
            segment_key("FRANCIA", Discipline::Trotto),
            SegmentModelParams {
                neural_weights: Some(seg_w.clone()),
                softmax_temp: 1.35,
                market_weight: 0.25,
                min_edge_pct: 5.0,
                min_prob: 0.10,
                min_odds: 1.5,
                max_odds: 12.0,
                max_race_aggio_pct: 40.0,
                max_bets_per_race: 2,
                fit_races: 80,
                cal_shape_score: 0.72,
                has_neural: true,
                weight_hash: neural_weights_fingerprint(&seg_w),
                model_label: "SA12 Paese/Disc".into(),
                skip_weights: seg_w.skip_weights().to_vec(),
                linear_weights: [0.0; 4],
            },
        );
        assert_eq!(seg_w.skip_weights().len(), NN_INPUT_DIM);
        assert!(p.has_segment_model("FRANCIA", Discipline::Trotto));
        assert!(!p.has_segment_model("ITALIA", Discipline::Galoppo));
        let eff_fr = p.effective_for_segment("FRANCIA", Discipline::Trotto);
        assert!((eff_fr.softmax_temp - 1.35).abs() < 1e-9);
        assert_eq!(eff_fr.max_bets_per_race, 2);
        assert!(eff_fr.neural_weights_trotto.is_some());
        let eff_it = p.effective_for_segment("ITALIA", Discipline::Galoppo);
        assert!((eff_it.min_edge_pct - 20.0).abs() < 1e-9);
        assert_eq!(eff_it.max_bets_per_race, 1);

        let mk_rp = |hid: &str, prob: f64, odds: f64| RunnerPrediction {
            race_db_id: 1, race_date: "2026-12-27".into(), track_code: "FRV".into(),
            track_name: "Vincennes".into(), discipline: Discipline::Trotto, is_foreign: true,
            race_number: 1, scheduled_time: "15:00".into(), race_name: "T".into(),
            horse_id: hid.into(), horse_name: hid.into(), saddle_number: Some(1), draw_stall: None,
            is_scratched: false, driver_jockey_name: None, trainer_name: None, recent_form_code: None,
            odds_current: Some(odds), odds_opening: Some(odds), weight_kg: None, entry_distance_m: None,
            rating_current: None, actual_finish: None, actual_finish_pos: None, actual_time_or_margin: None,
            actual_tote_odds: None, actual_place_payout_eur: None, prob_win_stat: prob, prob_win_market: Some(prob),
            prob_win_final: prob, prob_place_final: prob, place_slots: 2, fair_odds_stat: None,
            fair_odds_final: None, value_edge_pct: Some((prob * odds - 1.0) * 100.0), rank_in_race: Some(1),
            model_score: 0.0,
            features: FeatureBreakdown { form_z: 0.0, speed_class_z: 0.0, aptitude_z: 0.0, connections_z: 0.0, est_km_sec: None, eff_rating: None, history_runs_used: 0, layoff_days: None },
        };
        let race = RacePrediction {
            race_db_id: 1, meeting_date: "2026-12-27".into(), track_code: "FRV".into(),
            track_name: "Vincennes".into(), discipline: Discipline::Trotto, is_foreign: true,
            race_number: 1, scheduled_time: "15:00".into(), is_tqq: false, race_name: "T".into(),
            race_category: None, prize_eur: None, distance_m: None, track_type: None, going: None,
            has_result: false, win_payout_eur: None, place_payouts_text: None, exacta_payout_eur: None,
            trio_payout_eur: None, active_runners: 3, place_slots: 2, market_weight_used: 0.25,
            predictions: vec![mk_rp("A", 0.35, 3.6), mk_rp("B", 0.30, 3.8), mk_rp("C", 0.25, 4.5)],
        };
        let rec = p.recommended_runners_for_race(&race);
        assert_eq!(rec.len(), 2, "Deve applicare max_bets_per_race=2 del segmento FRANCIA|T");
        assert_eq!(rec[0].horse_id, "A");
    }

    /// Verifica il routing esclusivo per ippodromo: quando `track_models` è popolato, un ippodromo assente
    /// restituisce `"Non addestrato"` e `0` puntate consigliate (nessun fallback a Paese o Disciplina).
    #[test]
    fn test_track_model_routing_hierarchy() {
        let mut p = ModelParams { min_edge_pct: 22.0, ..Default::default() };
        let w_disc = NeuralWeights::init_deterministic();
        let mut w_seg = w_disc.clone();
        w_seg.weights[0] += 0.1;
        let mut w_trk = w_disc.clone();
        w_trk.weights[0] += 0.3;
        p.neural_weights_trotto = Some(w_disc.clone());
        p.segment_models.insert(
            segment_key("FRANCIA", Discipline::Trotto),
            SegmentModelParams {
                neural_weights: Some(w_seg.clone()),
                softmax_temp: 1.2, market_weight: 0.3, min_edge_pct: 10.0, min_prob: 0.12,
                min_odds: 1.8, max_odds: 10.0, max_race_aggio_pct: 30.0, max_bets_per_race: 2,
                fit_races: 100, cal_shape_score: 0.4, has_neural: true,
                weight_hash: neural_weights_fingerprint(&w_seg), model_label: "SA12 Paese/Disc".into(),
                skip_weights: w_seg.skip_weights().to_vec(), linear_weights: [0.0; 4],
            },
        );
        p.track_models.insert(
            track_segment_key("FRANCIA", Discipline::Trotto, "FR2"),
            SegmentModelParams {
                neural_weights: Some(w_trk.clone()),
                softmax_temp: 0.9, market_weight: 0.45, min_edge_pct: 4.0, min_prob: 0.10,
                min_odds: 1.6, max_odds: 12.0, max_race_aggio_pct: 35.0, max_bets_per_race: 3,
                fit_races: 40, cal_shape_score: 0.7, has_neural: true,
                weight_hash: neural_weights_fingerprint(&w_trk), model_label: "SA12 Ippodromo".into(),
                skip_weights: w_trk.skip_weights().to_vec(), linear_weights: [0.0; 4],
            },
        );
        assert_ne!(neural_weights_fingerprint(&w_seg), neural_weights_fingerprint(&w_trk));
        let (eff_trk, lbl_trk) = p.effective_for_race("FRANCIA", Discipline::Trotto, "FR2");
        assert_eq!(lbl_trk, "SA12 Ippodromo");
        assert!((eff_trk.softmax_temp - 0.9).abs() < 1e-9);
        assert_eq!(eff_trk.max_bets_per_race, 3);
        assert!(eff_trk.neural_weights.is_none());
        assert!(eff_trk.neural_weights_trotto.is_some());

        let (eff_miss, lbl_miss) = p.effective_for_race("FRANCIA", Discipline::Trotto, "FR99");
        assert_eq!(lbl_miss, "Non addestrato");
        assert!(eff_miss.neural_weights.is_none() && eff_miss.neural_weights_trotto.is_none());

        let (_eff_other, lbl_other) = p.effective_for_race("SVEZIA", Discipline::Trotto, "SE5");
        assert_eq!(lbl_other, "Non addestrato");

        let mk_rp = RunnerPrediction {
            race_db_id: 1, race_date: "2026-12-27".into(), track_code: "FR99".into(),
            track_name: "Unknown".into(), discipline: Discipline::Trotto, is_foreign: true,
            race_number: 1, scheduled_time: "15:00".into(), race_name: "T".into(),
            horse_id: "A".into(), horse_name: "A".into(), saddle_number: Some(1), draw_stall: None,
            is_scratched: false, driver_jockey_name: None, trainer_name: None, recent_form_code: None,
            odds_current: Some(4.0), odds_opening: Some(4.0), weight_kg: None, entry_distance_m: None,
            rating_current: None, actual_finish: None, actual_finish_pos: None, actual_time_or_margin: None,
            actual_tote_odds: None, actual_place_payout_eur: None, prob_win_stat: 0.4, prob_win_market: Some(0.25),
            prob_win_final: 0.4, prob_place_final: 0.6, place_slots: 2, fair_odds_stat: None,
            fair_odds_final: None, value_edge_pct: Some(60.0), rank_in_race: Some(1), model_score: 0.0,
            features: FeatureBreakdown { form_z: 0.0, speed_class_z: 0.0, aptitude_z: 0.0, connections_z: 0.0, est_km_sec: None, eff_rating: None, history_runs_used: 0, layoff_days: None },
        };
        let race_untrained = RacePrediction {
            race_db_id: 1, meeting_date: "2026-12-27".into(), track_code: "FR99".into(),
            track_name: "Unknown".into(), discipline: Discipline::Trotto, is_foreign: true,
            race_number: 1, scheduled_time: "15:00".into(), is_tqq: false, race_name: "T".into(),
            race_category: None, prize_eur: None, distance_m: None, track_type: None, going: None,
            has_result: false, win_payout_eur: None, place_payouts_text: None, exacta_payout_eur: None,
            trio_payout_eur: None, active_runners: 1, place_slots: 1, market_weight_used: 0.0,
            predictions: vec![mk_rp],
        };
        assert!(p.recommended_runners_for_race(&race_untrained).is_empty());
    }
}
