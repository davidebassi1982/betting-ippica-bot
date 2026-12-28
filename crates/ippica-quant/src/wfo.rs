//! Motore Walk-Forward Optimization (WFO) con rete Self-Attention residua ancorata al mercato,
//! addestramento **esclusivo per singolo ippodromo** per ogni fold, fit shape-aware e multi-bet.
//! I livelli `Paese/Disciplina`, `Fold` e `Complessivo` sono esclusivamente la somma algebrica degli ippodromi.

use anyhow::{bail, Result};
use chrono::{Duration, NaiveDate};
use ippica_contracts::{
    apply_market_residual, blend_residual_market_probs, compute_equity_shape_metrics,
    compute_wfo_windows, country_from_track_code, de_vig_odds, estimate_place_odds,
    harville_place_probabilities, neural_weights_fingerprint, parse_iso_date,
    place_slots_for_field, segment_key, softmax, track_segment_key, BetMarketKind, CalibrationBin,
    Discipline, HistoricalRaceRecord, ModelParams, NeuralWeights, SegmentModelParams, StakingMode,
    WfoConfig, WfoFoldBetDetail, WfoFoldSummary, WfoModelKind, WfoSegmentSummary, NN_INPUT_DIM,
};
use std::collections::{BTreeMap, HashMap};

/// Dati di validazione disgiunta passati al trainer per Early Stopping.
pub type WfoValData<'a> = (
    &'a [Vec<[f32; NN_INPUT_DIM]>],
    &'a [Option<usize>],
    &'a [Vec<f32>],
);

/// Callback per addestrare la rete neurale residua con `base_logits`, pesi `t-2`, `val_data`, `linear_only`, pausa e stop.
pub type NnTrainerFn<'a> = &'a dyn Fn(
    &[Vec<[f32; NN_INPUT_DIM]>],
    &[Option<usize>],
    &[Vec<f32>],
    &[f32],
    Option<WfoValData<'_>>,
    Option<&NeuralWeights>,
    bool,
    u32,
    f32,
    &dyn Fn(u32, u32) -> bool,
) -> (NeuralWeights, String);

/// Hook di controllo forniti da `lib.rs` per gestire pausa, stop e barra di avanzamento WFO.
pub struct WfoControlHooks<'a> {
    pub wait_if_paused_or_stopped: &'a dyn Fn(&str) -> bool,
    pub on_progress: &'a dyn Fn(usize, usize, &str),
}

/// Dati grezzi OOS aggregati per un singolo segmento `(Paese, Disciplina)`.
pub struct WfoSegmentRawOutcome {
    pub country: String,
    pub discipline: Discipline,
    pub has_dedicated_model: bool,
    pub model_label: String,
    pub train_races: usize,
    pub test_races: usize,
    pub daily_ledger: Vec<(String, usize, f64, f64, usize, usize)>,
    pub bet_outcomes: Vec<(f64, f64, bool, f64, f64)>,
    pub oos_brier_sum: f64,
    pub oos_log_loss_sum: f64,
    pub oos_races: usize,
}

/// Dati grezzi OOS aggregati per un singolo ippodromo `(Paese, Disciplina, track_code)`.
pub struct WfoTrackRawOutcome {
    pub parent_segment_key: String,
    pub track_code: String,
    pub track_name: String,
    pub country: String,
    pub discipline: Discipline,
    pub has_dedicated_model: bool,
    pub model_label: String,
    pub train_races: usize,
    pub test_races: usize,
    pub daily_ledger: Vec<(String, usize, f64, f64, usize, usize)>,
    pub bet_outcomes: Vec<(f64, f64, bool, f64, f64)>,
    pub oos_brier_sum: f64,
    pub oos_log_loss_sum: f64,
    pub oos_races: usize,
}

/// Risultato intermedio del motore WFO restituito al coordinatore `lib.rs`.
pub struct WfoRawOutcome {
    pub data_start_date: Option<String>,
    pub data_end_date: Option<String>,
    pub folds: Vec<WfoFoldSummary>,
    pub daily_ledger: Vec<(String, usize, f64, f64, usize, usize)>,
    pub bet_outcomes: Vec<(f64, f64, bool, f64, f64)>,
    pub segment_raws: BTreeMap<String, WfoSegmentRawOutcome>,
    pub track_raws: BTreeMap<String, WfoTrackRawOutcome>,
    pub oos_brier_sum: f64,
    pub oos_log_loss_sum: f64,
    pub oos_races: usize,
    pub recommended_today_params: ModelParams,
    pub today_backtest_start: String,
    pub today_backtest_end: String,
    pub today_prediction_start: String,
    pub today_prediction_end: String,
    pub compute_device: String,
    pub calibration_bins: Vec<CalibrationBin>,
}

/// Aggio Piazzato empirico separato per corse italiane ed estere (2 e 3 posti pagati), stimato causalmente su `t-2`.
#[derive(Debug, Clone, Copy)]
struct T2PlaceVig {
    it_s2: f64,
    it_s3: f64,
    foreign_s2: f64,
    foreign_s3: f64,
}

impl Default for T2PlaceVig {
    /// Restituisce gli aggi Place empirici predefiniti (`Italia` più alta, `Estero` più bassa).
    fn default() -> Self {
        Self { it_s2: 1.26, it_s3: 1.24, foreign_s2: 1.16, foreign_s3: 1.14 }
    }
}

impl T2PlaceVig {
    /// Restituisce l'aggio Piazzato corrispondente a `(is_foreign, slots)`.
    fn vig_for(self, is_foreign: bool, slots: u32) -> f64 {
        match (is_foreign, slots <= 2) {
            (false, true) => self.it_s2,
            (false, false) => self.it_s3,
            (true, true) => self.foreign_s2,
            (true, false) => self.foreign_s3,
        }
    }
}

/// Record precalcolato per velocizzare calibrazione temperatura/mercato e griglia soglie su `cal_idx`.
struct CachedCalRace {
    res_logits: Vec<f64>,
    odds: Vec<Option<f64>>,
    market_probs: Option<Vec<f64>>,
    aggio_pct: f64,
    winner_pos: Option<usize>,
    is_foreign: bool,
    place_slots: u32,
    placed_flags: Vec<bool>,
    place_payouts: Vec<Option<f64>>,
    has_real_place_payouts: bool,
    weight: f64,
}

/// Estrae quote, probabilità de-vigate e aggio percentuale solo se il libro è completo e privo di distorsioni ante-ritiro.
fn usable_race_market(
    race: &HistoricalRaceRecord,
    active_idx: &[usize],
    use_tote_if_missing: bool,
) -> (Vec<Option<f64>>, Option<Vec<f64>>, f64) {
    let n = active_idx.len();
    if n < 2 {
        return (vec![None; n], None, f64::INFINITY);
    }
    let raw_odds: Vec<Option<f64>> = active_idx
        .iter()
        .map(|&idx| {
            let r = &race.runners[idx];
            r.odds_pre_race
                .or(if use_tote_if_missing { r.actual_tote_odds } else { None })
                .filter(|&v| v > 1.0)
        })
        .collect();
    let valid_count = raw_odds.iter().filter(|q| q.is_some()).count();
    if (valid_count as f64 / n as f64) < 0.90 {
        return (vec![None; n], None, f64::INFINITY);
    }
    let sum_inv: f64 = raw_odds.iter().flatten().map(|&q| 1.0 / q).sum();
    let is_archive_fallback = active_idx.iter().all(|&i| race.runners[i].odds_pre_race.is_none());
    let has_scratched = race.runners.iter().any(|r| r.is_scratched);
    if is_archive_fallback {
        if sum_inv < 1.08 {
            return (vec![None; n], None, f64::INFINITY);
        }
        if has_scratched && race.win_payout_eur.is_none() && sum_inv < 1.17 {
            return (vec![None; n], None, f64::INFINITY);
        }
    } else if sum_inv < 1.02 {
        return (vec![None; n], None, f64::INFINITY);
    }
    match de_vig_odds(&raw_odds, 0.90) {
        Some(mp) => (raw_odds, Some(mp), (sum_inv - 1.0) * 100.0),
        None => (vec![None; n], None, f64::INFINITY),
    }
}

/// Converte un vettore PIT `f64` 16D in `f32` per il forward/training neurale.
fn to_nn_vec(f: [f64; NN_INPUT_DIM]) -> [f32; NN_INPUT_DIM] {
    let mut out = [0.0_f32; NN_INPUT_DIM];
    for i in 0..NN_INPUT_DIM {
        out[i] = f[i] as f32;
    }
    out
}

/// Costruisce il vettore PIT 16D, le quote valide e le probabilità di mercato de-vigate per una corsa.
fn build_nn_race_features(
    race: &HistoricalRaceRecord,
    feats: &[[f64; NN_INPUT_DIM]],
    use_tote_if_missing: bool,
) -> (Vec<usize>, Vec<[f32; NN_INPUT_DIM]>, Vec<Option<f64>>, Option<Vec<f64>>) {
    let active_idx: Vec<usize> = race.runners.iter().enumerate().filter(|(_, r)| !r.is_scratched).map(|(i, _)| i).collect();
    let (odds, market_probs, _) = usable_race_market(race, &active_idx, use_tote_if_missing);
    let nn_feats = active_idx
        .iter()
        .map(|&idx| to_nn_vec(feats.get(idx).copied().unwrap_or([0.0; NN_INPUT_DIM])))
        .collect();
    (active_idx, nn_feats, odds, market_probs)
}

/// Converte le probabilità di mercato in logit centrati (`ln(p_mkt) - mean`) per l'offset residuo GPU.
fn centered_log_market(mp: &[f64]) -> Vec<f32> {
    let logs: Vec<f32> = mp.iter().map(|&p| p.max(1e-6).ln() as f32).collect();
    let mean = logs.iter().sum::<f32>() / logs.len().max(1) as f32;
    logs.into_iter().map(|l| (l - mean).clamp(-6.0, 6.0)).collect()
}

/// Restituisce la griglia di candidati `(w_form, w_speed, w_apt, w_conn, temp, w_mkt)` per la modalità lineare.
fn param_grid() -> Vec<(f64, f64, f64, f64, f64, f64)> {
    let weights = [
        (0.30, 0.28, 0.20, 0.22),
        (0.42, 0.24, 0.16, 0.18),
        (0.24, 0.40, 0.16, 0.20),
        (0.24, 0.24, 0.32, 0.20),
        (0.22, 0.22, 0.18, 0.38),
        (0.36, 0.34, 0.15, 0.15),
        (0.25, 0.25, 0.25, 0.25),
    ];
    let mut grid = Vec::new();
    for &(wf, ws, wa, wc) in &weights {
        for &temp in &[0.85, 1.15, 1.50] {
            for &wm in &[0.0, 0.30, 0.55] {
                grid.push((wf, ws, wa, wc, temp, wm));
            }
        }
    }
    grid
}

/// Calcola i logit residui (o lineari) per una singola corsa usando il modello della disciplina corretta.
fn raw_race_logits(
    race: &HistoricalRaceRecord,
    feats: &[[f64; NN_INPUT_DIM]],
    p: &ModelParams,
    use_tote_if_missing: bool,
) -> (Vec<usize>, Vec<f64>, Vec<Option<f64>>, Option<Vec<f64>>, f64, bool) {
    let active_idx: Vec<usize> = race.runners.iter().enumerate().filter(|(_, r)| !r.is_scratched).map(|(i, _)| i).collect();
    let (odds, market_probs, aggio_pct) = usable_race_market(race, &active_idx, use_tote_if_missing);
    if let Some(nn) = p.neural_weights_for(race.discipline) {
        let race_x: Vec<[f32; NN_INPUT_DIM]> = active_idx
            .iter()
            .map(|&idx| to_nn_vec(feats.get(idx).copied().unwrap_or([0.0; NN_INPUT_DIM])))
            .collect();
        let logits = if active_idx.len() <= 1 {
            vec![0.0; active_idx.len()]
        } else {
            nn.forward_logits(&race_x)
        };
        return (active_idx, logits, odds, market_probs, aggio_pct, true);
    }

    let (wf, ws, wa, wc) = p.normalized_weights();
    let logits: Vec<f64> = active_idx
        .iter()
        .map(|&idx| {
            let f = feats.get(idx).copied().unwrap_or([0.0; NN_INPUT_DIM]);
            wf * f[4] + ws * (0.6 * f[0] + 0.4 * f[5]) + wa * f[7] + wc * f[6]
        })
        .collect();
    (active_idx, logits, odds, market_probs, aggio_pct, false)
}

/// Calcola le probabilità statistica e finale per una singola corsa (rete neurale residua o lineare).
fn score_race(
    race: &HistoricalRaceRecord,
    feats: &[[f64; NN_INPUT_DIM]],
    p: &ModelParams,
    use_tote_if_missing: bool,
) -> (Vec<f64>, Vec<f64>, Vec<Option<f64>>, f64) {
    let (active_idx, logits, odds, market_probs, aggio_pct, is_nn) =
        raw_race_logits(race, feats, p, use_tote_if_missing);
    let temp = p.softmax_temp.max(0.1);
    let w_mkt = p.market_weight.clamp(0.0, 1.0);
    let p_stat = if active_idx.len() <= 1 {
        vec![1.0; active_idx.len()]
    } else {
        softmax(&logits, temp)
    };
    let p_final = match market_probs {
        Some(mp) if is_nn => apply_market_residual(&logits, &mp, (1.0 - w_mkt) * temp),
        Some(mp) => blend_residual_market_probs(&logits, &mp, temp, w_mkt),
        None => p_stat.clone(),
    };
    (p_stat, p_final, odds, aggio_pct)
}

/// Calcola lo stake per la scommessa corrente (`Flat` oppure `FractionalKelly` arrotondato a `0.50 €`).
fn compute_bet_stake(prob: f64, odds: f64, bankroll: f64, cfg: &WfoConfig) -> f64 {
    match cfg.staking_mode {
        StakingMode::Flat => cfg.stake_eur.max(1.0),
        StakingMode::FractionalKelly => {
            if odds <= 1.01 {
                return cfg.stake_eur.max(1.0);
            }
            let f_kelly = ((prob * odds - 1.0) / (odds - 1.0).max(0.05)).clamp(0.0, 0.25);
            let raw = bankroll.max(100.0) * cfg.kelly_fraction.clamp(0.05, 0.50) * f_kelly;
            let rounded = (raw * 2.0).round() / 2.0;
            rounded.clamp(1.0, (cfg.stake_eur * 3.0).max(1.0))
        }
    }
}

/// Seleziona al massimo `max_bets_per_race` cavalli ammissibili ordinati per edge decrescente,
/// applicando la soglia di edge crescente con la quota (`min_edge_pct + edge_odds_slope * ln(q)`).
fn select_bets_for_race(
    pf: &[f64],
    odds: &[Option<f64>],
    aggio_pct: f64,
    p: &ModelParams,
    only_value_bets: bool,
) -> Vec<usize> {
    if !only_value_bets {
        return pf
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|x| vec![x.0])
            .unwrap_or_default();
    }
    if aggio_pct > p.max_race_aggio_pct {
        return Vec::new();
    }
    let slope = p.edge_odds_slope.max(0.0);
    let mut cands: Vec<(usize, f64)> = (0..pf.len())
        .filter_map(|k| {
            let q = odds[k].filter(|&v| v > 1.0 && v >= p.min_odds && v <= p.max_odds)?;
            let edge = (pf[k] * q - 1.0) * 100.0;
            let eff_min_edge = p.min_edge_pct + slope * q.ln();
            (pf[k] >= p.min_prob && pf[k] <= p.max_prob && edge >= eff_min_edge && edge <= p.max_edge_pct)
                .then_some((k, edge))
        })
        .collect();
    cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    cands.truncate(p.max_bets_per_race.max(1) as usize);
    cands.into_iter().map(|x| x.0).collect()
}

/// Calcola dal solo batch precedente `t-2` l'aggio medio per ippodromo, per segmento `(paese, disciplina)` e globale.
fn compute_t2_aggio_profile(
    t2_idx: &[usize],
    races: &[HistoricalRaceRecord],
    use_tote_if_missing: bool,
) -> (HashMap<String, f64>, HashMap<(String, Discipline), f64>, Option<f64>) {
    let mut trk_acc: HashMap<String, (f64, usize)> = HashMap::new();
    let mut seg_acc: HashMap<(String, Discipline), (f64, usize)> = HashMap::new();
    let mut g_sum = 0.0_f64;
    let mut g_cnt = 0usize;
    for &idx in t2_idx {
        let race = &races[idx];
        let active_idx: Vec<usize> = race.runners.iter().enumerate().filter(|(_, r)| !r.is_scratched).map(|(i, _)| i).collect();
        let (_, mp, aggio_pct) = usable_race_market(race, &active_idx, use_tote_if_missing);
        if mp.is_none() || !aggio_pct.is_finite() {
            continue;
        }
        let aggio = (aggio_pct / 100.0).max(0.05);
        let country = country_from_track_code(&race.track_code, race.is_foreign).to_string();
        let tk = track_segment_key(&country, race.discipline, &race.track_code);
        let t_entry = trk_acc.entry(tk).or_insert((0.0, 0));
        t_entry.0 += aggio;
        t_entry.1 += 1;
        let entry = seg_acc.entry((country, race.discipline)).or_insert((0.0, 0));
        entry.0 += aggio;
        entry.1 += 1;
        g_sum += aggio;
        g_cnt += 1;
    }
    let trk_map = trk_acc
        .into_iter()
        .filter(|(_, (_, c))| *c >= 5)
        .map(|(k, (s, c))| (k, s / c as f64))
        .collect();
    let seg_map = seg_acc
        .into_iter()
        .filter(|(_, (_, c))| *c >= 5)
        .map(|(k, (s, c))| (k, s / c as f64))
        .collect();
    let global = (g_cnt > 0).then_some(g_sum / g_cnt as f64);
    (trk_map, seg_map, global)
}

/// Calcola la mediana di un vettore di osservazioni se ne contiene almeno `min_obs`, altrimenti `default`.
fn median_or(mut vals: Vec<f64>, min_obs: usize, default: f64) -> f64 {
    if vals.len() < min_obs {
        return default;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = vals.len() / 2;
    let m = if vals.len() % 2 == 0 {
        0.5 * (vals[mid - 1] + vals[mid])
    } else {
        vals[mid]
    };
    m.clamp(1.08, 1.50)
}

/// Stima causalmente dal solo batch `t-2` l'aggio empirico del mercato Piazzato separando `Italia` ed `Estero`
/// e differenziando corse a 2 e 3 posti pagati.
fn compute_t2_place_vig(
    t2_idx: &[usize],
    races: &[HistoricalRaceRecord],
    use_tote_if_missing: bool,
) -> T2PlaceVig {
    let mut it_v2 = Vec::new();
    let mut it_v3 = Vec::new();
    let mut fo_v2 = Vec::new();
    let mut fo_v3 = Vec::new();
    for &idx in t2_idx {
        let race = &races[idx];
        let active: Vec<usize> = race
            .runners
            .iter()
            .enumerate()
            .filter(|(_, r)| !r.is_scratched)
            .map(|(i, _)| i)
            .collect();
        let sl = place_slots_for_field(active.len());
        if sl < 2 {
            continue;
        }
        let (_, mp_opt, _) = usable_race_market(race, &active, use_tote_if_missing);
        let Some(mp) = mp_opt else { continue };
        let pm_place = harville_place_probabilities(&mp, sl as usize);
        for (k, &ri) in active.iter().enumerate() {
            let r = &race.runners[ri];
            if !r.actual_finish_pos.is_some_and(|p| p <= sl) {
                continue;
            }
            let Some(pay) = r.actual_place_payout_eur.filter(|&v| v > 1.0) else {
                continue;
            };
            let implied = (1.0 / (pm_place[k].max(0.04) * pay)).clamp(1.02, 2.50);
            match (race.is_foreign, sl == 2) {
                (false, true) => it_v2.push(implied),
                (false, false) => it_v3.push(implied),
                (true, true) => fo_v2.push(implied),
                (true, false) => fo_v3.push(implied),
            }
        }
    }
    let def = T2PlaceVig::default();
    T2PlaceVig {
        it_s2: median_or(it_v2, 15, def.it_s2),
        it_s3: median_or(it_v3, 15, def.it_s3),
        foreign_s2: median_or(fo_v2, 15, def.foreign_s2),
        foreign_s3: median_or(fo_v3, 15, def.foreign_s3),
    }
}

/// Assegna il peso inversamente proporzionale all'aggio `t-2` (priorità: ippodromo > segmento > globale).
fn race_weight_from_t2(
    race: &HistoricalRaceRecord,
    trk_aggio: &HashMap<String, f64>,
    seg_aggio: &HashMap<(String, Discipline), f64>,
    global_aggio: Option<f64>,
) -> f32 {
    let Some(g) = global_aggio else { return 1.0 };
    let country = country_from_track_code(&race.track_code, race.is_foreign).to_string();
    let tk = track_segment_key(&country, race.discipline, &race.track_code);
    let eff = trk_aggio
        .get(&tk)
        .copied()
        .or_else(|| seg_aggio.get(&(country, race.discipline)).copied())
        .unwrap_or(g);
    ((g / eff.max(0.05)).clamp(0.25, 2.50)) as f32
}

/// Valuta un insieme di corse con pesi opzionali per corsa restituendo `(brier_sum, log_loss_sum, weight_sum)`.
fn eval_prob_loss_weighted(
    indices: &[usize],
    races: &[HistoricalRaceRecord],
    pit: &[Vec<[f64; NN_INPUT_DIM]>],
    p: &ModelParams,
    use_tote: bool,
    weights: Option<&[f32]>,
) -> (f64, f64, f64) {
    let (mut brier, mut ll, mut w_sum) = (0.0, 0.0, 0.0);
    for (pos, &idx) in indices.iter().enumerate() {
        let race = &races[idx];
        let active: Vec<usize> = race.runners.iter().enumerate().filter(|(_, r)| !r.is_scratched).map(|(i, _)| i).collect();
        let Some(w_pos) = active.iter().position(|&i| race.runners[i].actual_finish_pos == Some(1)) else { continue };
        let w = weights.and_then(|arr| arr.get(pos).copied()).unwrap_or(1.0) as f64;
        let (_, pf, _, _) = score_race(race, &pit[idx], p, use_tote);
        for (k, &prob) in pf.iter().enumerate() {
            let y = if k == w_pos { 1.0 } else { 0.0 };
            brier += w * (prob - y).powi(2);
        }
        ll -= w * pf[w_pos].clamp(1e-6, 1.0).ln();
        w_sum += w;
    }
    (brier, ll, w_sum)
}

/// Valuta un insieme di corse senza pesatura restituendo `(brier_sum, log_loss_sum, count)`.
#[allow(dead_code)]
fn eval_prob_loss(
    indices: &[usize],
    races: &[HistoricalRaceRecord],
    pit: &[Vec<[f64; NN_INPUT_DIM]>],
    p: &ModelParams,
    use_tote: bool,
) -> (f64, f64, usize) {
    let (b, l, ws) = eval_prob_loss_weighted(indices, races, pit, p, use_tote, None);
    (b, l, ws.round() as usize)
}

/// Simula le puntate su un insieme di indici corsa restituendo `(profit_reale, profit_atteso, bets, wins)`.
#[allow(dead_code)]
fn eval_betting(
    indices: &[usize],
    races: &[HistoricalRaceRecord],
    pit: &[Vec<[f64; NN_INPUT_DIM]>],
    p: &ModelParams,
    cfg: &WfoConfig,
) -> (f64, f64, usize, usize) {
    let (mut prof, mut exp_prof, mut nb, mut nw) = (0.0, 0.0, 0usize, 0usize);
    for &idx in indices {
        let race = &races[idx];
        let active: Vec<usize> = race.runners.iter().enumerate().filter(|(_, r)| !r.is_scratched).map(|(i, _)| i).collect();
        let (_, pf, odds, aggio_pct) = score_race(race, &pit[idx], p, cfg.use_tote_odds_if_missing);
        for k in select_bets_for_race(&pf, &odds, aggio_pct, p, cfg.only_value_bets) {
            let Some(q) = odds[k].filter(|&v| v > 1.0) else { continue };
            nb += 1;
            exp_prof += cfg.stake_eur * (pf[k] * q - 1.0);
            if race.runners[active[k]].actual_finish_pos == Some(1) {
                nw += 1;
                prof += cfg.stake_eur * (q - 1.0);
            } else {
                prof -= cfg.stake_eur;
            }
        }
    }
    (prof, exp_prof, nb, nw)
}

/// Precalcola una sola volta logit residui, quote, aggio e vincitore su `cal_idx`.
fn precompute_cal_races(
    cal_idx: &[usize],
    cal_weights: &[f32],
    races: &[HistoricalRaceRecord],
    pit: &[Vec<[f64; NN_INPUT_DIM]>],
    base: &ModelParams,
    use_tote: bool,
) -> Vec<CachedCalRace> {
    cal_idx
        .iter()
        .enumerate()
        .map(|(pos, &idx)| {
            let race = &races[idx];
            let (active, res_logits, odds, market_probs, aggio_pct, _) =
                raw_race_logits(race, &pit[idx], base, use_tote);
            let winner_pos = active.iter().position(|&ri| race.runners[ri].actual_finish_pos == Some(1));
            let place_slots = place_slots_for_field(active.len());
            let placed_flags: Vec<bool> = active
                .iter()
                .map(|&ri| race.runners[ri].actual_finish_pos.is_some_and(|p| p <= place_slots))
                .collect();
            let place_payouts: Vec<Option<f64>> = active
                .iter()
                .map(|&ri| race.runners[ri].actual_place_payout_eur.filter(|&v| v > 1.0))
                .collect();
            let has_real_place_payouts = place_slots >= 2
                && placed_flags.iter().any(|&f| f)
                && placed_flags
                    .iter()
                    .zip(place_payouts.iter())
                    .all(|(&pl, pay)| !pl || pay.is_some());
            CachedCalRace {
                res_logits,
                odds,
                market_probs,
                aggio_pct,
                winner_pos,
                is_foreign: race.is_foreign,
                place_slots,
                placed_flags,
                place_payouts,
                has_real_place_payouts,
                weight: cal_weights.get(pos).copied().unwrap_or(1.0) as f64,
            }
        })
        .collect()
}

/// Converte un `CachedCalRace` in probabilità finali per `(temp, wm)`.
fn probs_from_cached(cr: &CachedCalRace, temp: f64, wm: f64, is_nn: bool) -> Vec<f64> {
    if cr.res_logits.len() <= 1 {
        return vec![1.0; cr.res_logits.len()];
    }
    match cr.market_probs {
        Some(ref mp) if is_nn => apply_market_residual(&cr.res_logits, mp, (1.0 - wm) * temp),
        Some(ref mp) => blend_residual_market_probs(&cr.res_logits, mp, temp, wm),
        None => softmax(&cr.res_logits, temp),
    }
}

/// Divide cronologicamente `train_idx` in `fit_idx` (primi ~75% giorni) e `cal_idx` (ultimi ~25% giorni).
fn split_train_fit_cal(train_idx: &[usize], races: &[HistoricalRaceRecord]) -> (Vec<usize>, Vec<usize>, bool) {
    let mut distinct_days: Vec<&str> = train_idx.iter().map(|&i| races[i].meeting_date.as_str()).collect();
    distinct_days.sort_unstable();
    distinct_days.dedup();
    if distinct_days.len() < 4 || train_idx.len() < 12 {
        return (train_idx.to_vec(), Vec::new(), false);
    }
    let split_day_idx = ((distinct_days.len() * 3) / 4).clamp(1, distinct_days.len() - 1);
    let split_date = distinct_days[split_day_idx];
    let mut fit_idx = Vec::with_capacity(train_idx.len());
    let mut cal_idx = Vec::with_capacity(train_idx.len());
    for &idx in train_idx {
        if races[idx].meeting_date.as_str() < split_date {
            fit_idx.push(idx);
        } else {
            cal_idx.push(idx);
        }
    }
    if fit_idx.is_empty() || cal_idx.is_empty() {
        return (train_idx.to_vec(), Vec::new(), false);
    }
    cal_idx.sort_by(|&a, &b| {
        races[a]
            .meeting_date
            .cmp(&races[b].meeting_date)
            .then_with(|| races[a].race_number.cmp(&races[b].race_number))
            .then_with(|| races[a].race_db_id.cmp(&races[b].race_db_id))
    });
    (fit_idx, cal_idx, true)
}

/// Calibra temperatura (`0.25..=1.50`) e peso residuo (`0..=cap`) su `cal_cache` minimizzando la LogLoss
/// regolarizzata (senza forzare puntate quando il mercato batte il modello). Restituisce `(params, cal_ll, market_ll)`.
fn calibrate_temp_and_market_cached(
    cal_cache: &[CachedCalRace],
    mut base: ModelParams,
    cfg: &WfoConfig,
    prev_params: Option<&ModelParams>,
    is_nn: bool,
) -> (ModelParams, f64, f64) {
    let cap = cfg.max_market_weight.clamp(0.0, 0.98);
    let mut wm_candidates: Vec<f64> = [0.0, 0.20, 0.40, 0.60, 0.75, 0.85, 0.92, 0.96, 0.98]
        .into_iter()
        .filter(|&wm| wm <= cap + 1e-9)
        .collect();
    if wm_candidates.iter().all(|&wm| (wm - cap).abs() > 1e-6) {
        wm_candidates.push(cap);
    }
    let (ref_temp, ref_wm) = (
        prev_params.map(|p| p.softmax_temp).unwrap_or(0.90),
        prev_params.map(|p| p.market_weight).unwrap_or(0.85).min(cap),
    );
    let (mut mkt_ll_sum, mut mkt_w_sum) = (0.0_f64, 0.0_f64);
    for cr in cal_cache {
        if let (Some(ref mp), Some(w_pos)) = (&cr.market_probs, cr.winner_pos) {
            if let Some(&pm) = mp.get(w_pos) {
                mkt_ll_sum -= cr.weight * pm.clamp(1e-6, 1.0).ln();
                mkt_w_sum += cr.weight;
            }
        }
    }
    let market_ll = if mkt_w_sum > 1e-9 { mkt_ll_sum / mkt_w_sum } else { f64::INFINITY };

    let mut best_score = f64::INFINITY;
    let mut best_ll = f64::INFINITY;
    let mut best_pair = (base.softmax_temp.clamp(0.15, 1.50), base.market_weight.min(cap));
    for &temp in &[0.15, 0.25, 0.45, 0.70, 0.90, 1.15, 1.50] {
        for &wm in &wm_candidates {
            let (mut brier, mut ll, mut w_sum) = (0.0, 0.0, 0.0);
            for cr in cal_cache {
                let pf = probs_from_cached(cr, temp, wm, is_nn);
                if let Some(w_pos) = cr.winner_pos {
                    for (k, &prob) in pf.iter().enumerate() {
                        let y = if k == w_pos { 1.0 } else { 0.0 };
                        brier += cr.weight * (prob - y).powi(2);
                    }
                    ll -= cr.weight * pf[w_pos].clamp(1e-6, 1.0).ln();
                    w_sum += cr.weight;
                }
            }
            if w_sum <= 1e-9 { continue; }
            let mean_ll = ll / w_sum;
            let reg = 0.002 * ((temp - ref_temp).powi(2) + (wm - ref_wm).powi(2));
            let score = mean_ll + 0.5 * (brier / w_sum) + reg;
            if score < best_score {
                best_score = score;
                best_ll = mean_ll;
                best_pair = (temp, wm);
            }
        }
    }
    base.softmax_temp = best_pair.0;
    base.market_weight = best_pair.1;
    (base, best_ll, market_ll)
}

/// Ottimizza la griglia di soglie su `cal_cache` nativamente sul mercato (`Win` o `Place`) con tetti
/// anti-overconfidence, edge crescente con la quota, multi-bet e obiettivo shape-aware.
/// Restituisce `(params, best_shape_r2, best_cal_profit, best_cal_bets)`.
#[allow(clippy::too_many_arguments)]
fn optimize_thresholds_cached(
    cal_cache: &[CachedCalRace],
    has_disjoint_cal: bool,
    mut base: ModelParams,
    cfg: &WfoConfig,
    prev_params: Option<&ModelParams>,
    is_nn: bool,
    min_bets: usize,
    t2_place_vig: T2PlaceVig,
) -> (ModelParams, f64, f64, usize) {
    let default_fb = match cfg.bet_market {
        BetMarketKind::Place => (4.0, 0.14, 1.35, 4.5, 22.0),
        BetMarketKind::Win => (4.0, 0.14, 1.9, 6.5, 22.0),
    };
    let fallback = prev_params
        .map(|p| (p.min_edge_pct, p.min_prob, p.min_odds, p.max_odds, p.max_race_aggio_pct))
        .unwrap_or(default_fb);
    let max_bpr = cfg.max_bets_per_race.clamp(1, 10);
    let slope = cfg.edge_odds_slope.max(0.0);
    let max_p = (cfg.max_prob_pct / 100.0).clamp(0.15, 1.0);
    let max_e = cfg.max_edge_pct.clamp(10.0, 500.0);
    base.max_bets_per_race = max_bpr;
    base.edge_odds_slope = slope;
    base.max_prob = max_p;
    base.max_edge_pct = max_e;
    base.bet_market = cfg.bet_market;
    base.place_vig_slots2 = t2_place_vig.it_s2;
    base.place_vig_slots3 = t2_place_vig.it_s3;
    base.foreign_place_vig_slots2 = t2_place_vig.foreign_s2;
    base.foreign_place_vig_slots3 = t2_place_vig.foreign_s3;
    if !has_disjoint_cal || cal_cache.is_empty() {
        base.min_edge_pct = fallback.0;
        base.min_prob = fallback.1;
        base.min_odds = fallback.2;
        base.max_odds = fallback.3;
        base.max_race_aggio_pct = fallback.4;
        return (base, 0.0, 0.0, 0);
    }

    let cal_probs: Vec<Vec<f64>> = cal_cache
        .iter()
        .map(|cr| probs_from_cached(cr, base.softmax_temp.max(0.1), base.market_weight.clamp(0.0, 1.0), is_nn))
        .collect();
    let cands_by_race: Vec<(f64, Vec<(f64, f64, f64, f64, bool)>)> = cal_cache
        .iter()
        .zip(cal_probs.iter())
        .map(|(cr, pf)| {
            let mut cands: Vec<(f64, f64, f64, f64, bool)> = match cfg.bet_market {
                BetMarketKind::Win => (0..pf.len())
                    .filter_map(|k| {
                        let q = cr.odds[k].filter(|&v| v > 1.0)?;
                        let edge = (pf[k] * q - 1.0) * 100.0;
                        Some((q, q, pf[k], edge, cr.winner_pos == Some(k)))
                    })
                    .collect(),
                BetMarketKind::Place => {
                    if cr.place_slots < 2 || (cfg.only_real_place_payouts && !cr.has_real_place_payouts) {
                        Vec::new()
                    } else if let Some(ref mp) = cr.market_probs {
                        let p_place = harville_place_probabilities(pf, cr.place_slots as usize);
                        let pm_place = harville_place_probabilities(mp, cr.place_slots as usize);
                        let vig = t2_place_vig.vig_for(cr.is_foreign, cr.place_slots);
                        (0..pf.len())
                            .map(|k| {
                                let q_sel = estimate_place_odds(pm_place[k], vig);
                                let q_settle = cr.place_payouts.get(k).copied().flatten().unwrap_or(q_sel);
                                let prob = p_place[k];
                                let edge = (prob * q_sel - 1.0) * 100.0;
                                let won = cr.placed_flags.get(k).copied().unwrap_or(false);
                                (q_sel, q_settle, prob, edge, won)
                            })
                            .collect()
                    } else {
                        Vec::new()
                    }
                }
            };
            cands.sort_by(|a, b| b.3.partial_cmp(&a.3).unwrap_or(std::cmp::Ordering::Equal));
            (cr.aggio_pct, cands)
        })
        .collect();

    let (min_o_grid, max_o_grid, mp_grid, edge_grid, min_gap): (&[f64], &[f64], &[f64], &[f64], f64) =
        match cfg.bet_market {
            BetMarketKind::Place => (
                &[1.15, 1.35, 1.65, 2.10],
                &[3.0, 4.5, 7.0],
                &[0.14, 0.22, 0.30, 0.40],
                &[2.0, 4.0, 7.0, 11.0, 16.0],
                0.5,
            ),
            BetMarketKind::Win => (
                &[1.50, 1.90, 2.30],
                &[4.5, 6.5, 10.0],
                &[0.14, 0.20, 0.28, 0.36],
                &[2.0, 4.0, 7.0, 11.0, 16.0, 22.0],
                1.0,
            ),
        };

    let max_bpr_usize = max_bpr as usize;
    let mut bet_pls: Vec<f64> = Vec::with_capacity(cal_cache.len() * max_bpr_usize);
    let mut best_obj = f64::NEG_INFINITY;
    let mut best_shape = 0.0_f64;
    let mut best_prof = 0.0_f64;
    let mut best_bets = 0usize;
    let mut best_t = None;
    for &max_agg in &[15.0, 18.0, 22.0, 28.0] {
        for &min_o in min_o_grid {
            for &max_o in max_o_grid {
                if max_o <= min_o + min_gap { continue; }
                for &mp in mp_grid {
                    for &edge in edge_grid {
                        bet_pls.clear();
                        let (mut prof, mut exp_prof) = (0.0, 0.0);
                        for (agg, cands) in &cands_by_race {
                            if *agg > max_agg { continue; }
                            let mut taken = 0usize;
                            for &(q_sel, q_settle, prob, e, won) in cands {
                                if taken >= max_bpr_usize { break; }
                                let eff_min_edge = edge + slope * q_sel.ln();
                                if q_sel >= min_o && q_sel <= max_o && prob >= mp && prob <= max_p && e >= eff_min_edge && e <= max_e {
                                    let pl = if won { cfg.stake_eur * (q_settle - 1.0) } else { -cfg.stake_eur };
                                    bet_pls.push(pl);
                                    exp_prof += cfg.stake_eur * (e / 100.0);
                                    prof += pl;
                                    taken += 1;
                                }
                            }
                        }
                        let nb = bet_pls.len();
                        if nb >= min_bets {
                            let (signed_r2, ulcer_eur, _max_dd) =
                                compute_equity_shape_metrics(&bet_pls, cfg.stake_eur);
                            let scale = cfg.stake_eur.max(1.0) * (nb as f64).sqrt();
                            let norm_prof = prof / scale;
                            let norm_ulcer = ulcer_eur / scale;
                            let ev_gap = (prof - exp_prof).abs() / scale;
                            let obj = norm_prof + 0.65 * signed_r2 - 0.35 * norm_ulcer - 0.20 * ev_gap;
                            if obj > best_obj {
                                best_obj = obj;
                                best_shape = signed_r2;
                                best_prof = prof;
                                best_bets = nb;
                                best_t = Some((edge, mp, min_o, max_o, max_agg));
                            }
                        }
                    }
                }
            }
        }
    }
    let chosen = best_t.unwrap_or(fallback);
    base.min_edge_pct = chosen.0;
    base.min_prob = chosen.1;
    base.min_odds = chosen.2;
    base.max_odds = chosen.3;
    base.max_race_aggio_pct = chosen.4;
    (base, best_shape, best_prof, best_bets)
}

/// Ottimizza la griglia lineare su uno specifico insieme di indici `fit_idx` pesato `t-2`.
fn fit_linear_grid(
    fit_idx: &[usize],
    fit_weights: &[f32],
    races: &[HistoricalRaceRecord],
    pit: &[Vec<[f64; NN_INPUT_DIM]>],
    cfg: &WfoConfig,
    prev_params: Option<&ModelParams>,
    base_template: ModelParams,
) -> ModelParams {
    let (rf, rs, ra, rc) = prev_params
        .map(|p| p.normalized_weights())
        .unwrap_or((0.25, 0.25, 0.25, 0.25));
    let mut best = base_template;
    let mut best_loss = f64::INFINITY;
    for (wf, ws, wa, wc, temp, wm) in param_grid() {
        let cand = ModelParams {
            w_form: wf, w_speed_class: ws, w_aptitude: wa, w_connections: wc,
            softmax_temp: temp, market_weight: wm, neural_weights: None, neural_weights_trotto: None,
            segment_models: BTreeMap::new(), track_models: BTreeMap::new(),
            ..best.clone()
        };
        let (brier, ll, w_sum) = eval_prob_loss_weighted(fit_idx, races, pit, &cand, cfg.use_tote_odds_if_missing, Some(fit_weights));
        if w_sum <= 1e-9 { continue; }
        let reg = 0.02 * ((wf - rf).powi(2) + (ws - rs).powi(2) + (wa - ra).powi(2) + (wc - rc).powi(2));
        let score = (ll / w_sum) + 0.5 * (brier / w_sum) + reg;
        if score < best_loss { best_loss = score; best = cand; }
    }
    best
}

/// Costruisce un `SegmentModelParams` completo di fingerprint pesi, esito skill gate ed etichetta `model_label`.
fn to_segment_model_params(
    p: &ModelParams,
    neural_weights: Option<NeuralWeights>,
    fit_races: usize,
    cal_shape_score: f64,
    model_label: &str,
    skill_passed: bool,
    cal_ll_gain: f64,
) -> SegmentModelParams {
    let has_neural = neural_weights.as_ref().is_some_and(NeuralWeights::is_compatible);
    let weight_hash = neural_weights.as_ref().map(neural_weights_fingerprint).unwrap_or(0);
    let skip_weights = neural_weights
        .as_ref()
        .map(|w| w.skip_weights().to_vec())
        .unwrap_or_default();
    let (wf, ws, wa, wc) = p.normalized_weights();
    SegmentModelParams {
        neural_weights,
        softmax_temp: p.softmax_temp,
        market_weight: p.market_weight,
        min_edge_pct: p.min_edge_pct,
        min_prob: p.min_prob,
        min_odds: p.min_odds,
        max_odds: p.max_odds,
        max_race_aggio_pct: p.max_race_aggio_pct,
        max_bets_per_race: p.max_bets_per_race.max(1),
        fit_races,
        cal_shape_score,
        has_neural,
        weight_hash,
        model_label: model_label.to_string(),
        skip_weights,
        linear_weights: [wf, ws, wa, wc],
        edge_odds_slope: p.edge_odds_slope,
        skill_passed,
        cal_ll_gain,
        max_prob: p.max_prob,
        max_edge_pct: p.max_edge_pct,
    }
}

/// Rimuove i vettori dei pesi neurali dei singoli ippodromi nei fold storici per mantenere snello il JSON SQLite,
/// conservando integralmente `weight_hash`, `has_neural`, `model_label`, soglie e pesi `segment_models`.
fn strip_fold_track_weights(p: &ModelParams) -> ModelParams {
    let mut out = p.clone();
    for trk in out.track_models.values_mut() {
        trk.neural_weights = None;
    }
    out
}

/// Addestra un modello indipendente per **ogni singolo ippodromo** (`init_weights = None`, zero gerarchia/fallback)
/// sulla sola finestra `[train]` pesata `t-2`. I pesi globali e `segment_models` restano sempre vuoti.
#[allow(clippy::too_many_arguments)]
fn optimize_on_train(
    train_idx: &[usize],
    t2_trk_aggio: &HashMap<String, f64>,
    t2_seg_aggio: &HashMap<(String, Discipline), f64>,
    t2_global_aggio: Option<f64>,
    t2_place_vig: T2PlaceVig,
    races: &[HistoricalRaceRecord],
    pit: &[Vec<[f64; NN_INPUT_DIM]>],
    cfg: &WfoConfig,
    prev_params: Option<&ModelParams>,
    train_nn: NnTrainerFn<'_>,
    fold_label: &str,
    base_unit: usize,
    units_per_fold: usize,
    total_units: usize,
    hooks: &WfoControlHooks<'_>,
) -> (ModelParams, String, bool) {
    let min_fit = cfg.min_fit_races.max(3) as usize;
    let max_p = (cfg.max_prob_pct / 100.0).clamp(0.15, 1.0);
    let max_e = cfg.max_edge_pct.clamp(10.0, 500.0);
    let mut out = ModelParams {
        neural_weights: None,
        neural_weights_trotto: None,
        segment_models: BTreeMap::new(),
        track_models: BTreeMap::new(),
        max_bets_per_race: cfg.max_bets_per_race.clamp(1, 10),
        max_prob: max_p,
        max_edge_pct: max_e,
        bet_market: cfg.bet_market,
        place_vig_slots2: t2_place_vig.it_s2,
        place_vig_slots3: t2_place_vig.it_s3,
        foreign_place_vig_slots2: t2_place_vig.foreign_s2,
        foreign_place_vig_slots3: t2_place_vig.foreign_s3,
        ..ModelParams::default()
    };
    if train_idx.is_empty() {
        let dev = if cfg.model_kind == WfoModelKind::NeuralGpu {
            "Rete Neurale GPU (nessuna gara di train)"
        } else {
            "CPU — Griglia Lineare (nessuna gara di train)"
        };
        return (out, dev.to_string(), true);
    }
    let (fit_idx, cal_idx, has_disjoint_cal) = split_train_fit_cal(train_idx, races);
    let fit_weights: Vec<f32> = fit_idx
        .iter()
        .map(|&idx| race_weight_from_t2(&races[idx], t2_trk_aggio, t2_seg_aggio, t2_global_aggio))
        .collect();
    let cal_weights: Vec<f32> = cal_idx
        .iter()
        .map(|&idx| race_weight_from_t2(&races[idx], t2_trk_aggio, t2_seg_aggio, t2_global_aggio))
        .collect();

    // Unica scansione O(N) di `fit_idx` per singolo ippodromo (dataset residuo + indici lineari)
    let mut cal_by_trk: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
    for (&idx, &w) in cal_idx.iter().zip(cal_weights.iter()) {
        let r = &races[idx];
        let c = country_from_track_code(&r.track_code, r.is_foreign);
        let te = cal_by_trk.entry(track_segment_key(c, r.discipline, &r.track_code)).or_default();
        te.0.push(idx);
        te.1.push(w);
    }

    let (def_min_o, def_max_o) = match cfg.bet_market {
        BetMarketKind::Place => (1.35, 6.0),
        BetMarketKind::Win => (2.0, 10.0),
    };
    let default_prior = |max_bpr: u32| ModelParams {
        softmax_temp: 0.85,
        market_weight: 0.75,
        min_edge_pct: 6.0,
        edge_odds_slope: cfg.edge_odds_slope.max(0.0),
        max_edge_pct: max_e,
        min_prob: 0.14,
        max_prob: max_p,
        min_odds: def_min_o,
        max_odds: def_max_o,
        max_race_aggio_pct: 28.0,
        max_bets_per_race: max_bpr,
        bet_market: cfg.bet_market,
        place_vig_slots2: t2_place_vig.it_s2,
        place_vig_slots3: t2_place_vig.it_s3,
        foreign_place_vig_slots2: t2_place_vig.foreign_s2,
        foreign_place_vig_slots3: t2_place_vig.foreign_s3,
        neural_weights: None,
        neural_weights_trotto: None,
        segment_models: BTreeMap::new(),
        track_models: BTreeMap::new(),
        ..ModelParams::default()
    };
    let max_bpr = cfg.max_bets_per_race.clamp(1, 10);
    let cap = cfg.max_market_weight.clamp(0.0, 0.98);

    if cfg.model_kind == WfoModelKind::NeuralGpu {
        type TrackNnEntry = (
            String,
            Discipline,
            String,
            String,
            Vec<Vec<[f32; NN_INPUT_DIM]>>,
            Vec<Option<usize>>,
            Vec<Vec<f32>>,
            Vec<f32>,
        );
        let mut nn_by_trk: BTreeMap<String, TrackNnEntry> = BTreeMap::new();
        for (pos, &idx) in fit_idx.iter().enumerate() {
            let race = &races[idx];
            let (active, xf, _, mp_opt) = build_nn_race_features(race, &pit[idx], cfg.use_tote_odds_if_missing);
            let Some(mp) = mp_opt else { continue };
            let Some(w_rel) = active.iter().position(|&ri| race.runners[ri].actual_finish_pos == Some(1)) else { continue };
            let c = country_from_track_code(&race.track_code, race.is_foreign).to_string();
            let tk = track_segment_key(&c, race.discipline, &race.track_code);
            let entry = nn_by_trk.entry(tk).or_insert_with(|| {
                (c, race.discipline, race.track_code.clone(), race.track_name.clone(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
            });
            entry.4.push(xf);
            entry.5.push(Some(w_rel));
            entry.6.push(centered_log_market(&mp));
            entry.7.push(fit_weights[pos]);
        }

        let trk_datasets: Vec<(String, TrackNnEntry)> = nn_by_trk
            .into_iter()
            .filter(|(_, e)| e.4.len() >= min_fit)
            .collect();
        if trk_datasets.is_empty() {
            return (out, format!("Rete Neurale GPU (nessun ippodromo idoneo ≥{min_fit} gare)"), true);
        }

        let stopped_flag = std::cell::Cell::new(false);
        let stopped_ref = &stopped_flag;
        let total_trains = trk_datasets.len().max(1);
        let slot_span = (units_per_fold as f64) / (total_trains as f64);
        let mk_cb = |tag: String, slot_idx: usize| {
            move |step: u32, max_ep: u32| -> bool {
                let msg = format!("{fold_label} [{tag}] — Epoca {step}/{max_ep} (GPU NN)");
                if !(hooks.wait_if_paused_or_stopped)(&msg) {
                    stopped_ref.set(true);
                    return false;
                }
                let frac = (step as f64) / (max_ep.max(1) as f64);
                let local = ((slot_idx as f64 + frac) * slot_span).round() as usize;
                let done = (base_unit + local).min(total_units);
                (hooks.on_progress)(done, total_units, &msg);
                true
            }
        };

        let mut dev = String::new();
        let trk_epochs = cfg.nn_epochs.clamp(10, 400);
        for (slot, (trk_k, (country, disc, track_code, track_name, tx_s, tw_s, tb_s, trw_s))) in
            trk_datasets.into_iter().enumerate()
        {
            let fit_cnt = tx_s.len();
            // Complessità adattiva: sotto 40 gare di fit usa solo i 16 pesi skip (Lin16, 15 DOF)
            let linear_only = fit_cnt < 40;
            let base_label = if linear_only { "Lin16 Ippodromo" } else { "SA16 Ippodromo" };
            let tag = format!("{track_name} ({}{})", disc.as_code(), if linear_only { "/L" } else { "" });
            let cb_trk = mk_cb(tag, slot);

            // Costruisce il slice di validazione disgiunto da `cal_by_trk` per Early Stopping
            let (mut vx, mut vw, mut vb) = (Vec::new(), Vec::new(), Vec::new());
            if has_disjoint_cal {
                if let Some((ct_idx, _)) = cal_by_trk.get(&trk_k) {
                    if ct_idx.len() >= 4 {
                        for &cidx in ct_idx {
                            let race = &races[cidx];
                            let (active, xf, _, mp_opt) = build_nn_race_features(race, &pit[cidx], cfg.use_tote_odds_if_missing);
                            let Some(mp) = mp_opt else { continue };
                            let Some(w_rel) = active.iter().position(|&ri| race.runners[ri].actual_finish_pos == Some(1)) else { continue };
                            vx.push(xf);
                            vw.push(Some(w_rel));
                            vb.push(centered_log_market(&mp));
                        }
                    }
                }
            }
            let val_opt: Option<WfoValData<'_>> = (!vx.is_empty()).then_some((&vx, &vw, &vb));

            // Zero warm-start da modelli parent: ogni ippodromo è addestrato in modo indipendente (`init = None`)
            let (trk_w, d) = train_nn(
                &tx_s, &tw_s, &tb_s, &trw_s, val_opt, None, linear_only, trk_epochs, cfg.nn_learning_rate, &cb_trk,
            );
            if dev.is_empty() {
                dev = d;
            }
            if stopped_flag.get() {
                return (out, dev, false);
            }

            let prior_ref = prev_params
                .and_then(|pp| pp.resolve_track_model(&country, disc, &track_code).map(|x| x.0))
                .unwrap_or_else(|| default_prior(max_bpr));
            let mut trk_base = ModelParams {
                neural_weights: None,
                neural_weights_trotto: None,
                segment_models: BTreeMap::new(),
                track_models: BTreeMap::new(),
                ..prior_ref.clone()
            };
            match disc {
                Discipline::Galoppo => trk_base.neural_weights = Some(trk_w.clone()),
                Discipline::Trotto => trk_base.neural_weights_trotto = Some(trk_w.clone()),
            }
            trk_base.max_bets_per_race = max_bpr;
            trk_base.edge_odds_slope = cfg.edge_odds_slope.max(0.0);

            let (trk_tuned, trk_shape, skill_passed, cal_ll_gain, final_label) = match cal_by_trk.get(&trk_k) {
                Some((ct_idx, ct_w)) if has_disjoint_cal && ct_idx.len() >= 4 => {
                    let trk_cal_cache = precompute_cal_races(ct_idx, ct_w, races, pit, &trk_base, cfg.use_tote_odds_if_missing);
                    let (trk_cal, cal_ll, mkt_ll) = calibrate_temp_and_market_cached(&trk_cal_cache, trk_base, cfg, Some(&prior_ref), true);
                    let (tuned, shape, cal_prof, cal_bets) = optimize_thresholds_cached(&trk_cal_cache, true, trk_cal, cfg, Some(&prior_ref), true, 3, t2_place_vig);
                    let ll_gain = if cal_ll.is_finite() && mkt_ll.is_finite() { mkt_ll - cal_ll } else { 0.0 };
                    let passed = if cfg.enable_skill_gate {
                        cal_ll < mkt_ll && cal_bets >= 3 && cal_prof > 0.0 && shape > 0.0
                    } else {
                        true
                    };
                    let lbl = if passed { base_label } else { "Astensione (Skill)" };
                    (tuned, shape, passed, ll_gain, lbl)
                }
                _ => {
                    trk_base.softmax_temp = prior_ref.softmax_temp;
                    trk_base.market_weight = prior_ref.market_weight.min(cap);
                    trk_base.min_edge_pct = prior_ref.min_edge_pct;
                    trk_base.min_prob = prior_ref.min_prob;
                    trk_base.min_odds = prior_ref.min_odds;
                    trk_base.max_odds = prior_ref.max_odds;
                    trk_base.max_race_aggio_pct = prior_ref.max_race_aggio_pct;
                    let passed = !cfg.enable_skill_gate;
                    let lbl = if passed { base_label } else { "Astensione (Skill)" };
                    (trk_base, 0.0, passed, 0.0, lbl)
                }
            };
            out.track_models.insert(
                trk_k,
                to_segment_model_params(&trk_tuned, Some(trk_w), fit_cnt, trk_shape, final_label, skill_passed, cal_ll_gain),
            );
        }
        return (out, dev, true);
    }

    // Modalità Griglia Lineare CPU: esclusivamente per singolo ippodromo (>= 3 gare fit)
    let mut fit_by_trk: BTreeMap<String, (String, Discipline, String, Vec<(usize, f32)>)> = BTreeMap::new();
    for (&idx, &w) in fit_idx.iter().zip(fit_weights.iter()) {
        let r = &races[idx];
        let c = country_from_track_code(&r.track_code, r.is_foreign).to_string();
        let tk = track_segment_key(&c, r.discipline, &r.track_code);
        fit_by_trk
            .entry(tk)
            .or_insert_with(|| (c, r.discipline, r.track_code.clone(), Vec::new()))
            .3
            .push((idx, w));
    }

    for (trk_k, (country, disc, track_code, pairs)) in &fit_by_trk {
        if pairs.len() < min_fit {
            continue;
        }
        let trk_fit_idx: Vec<usize> = pairs.iter().map(|x| x.0).collect();
        let trk_fit_w: Vec<f32> = pairs.iter().map(|x| x.1).collect();
        let prior_ref = prev_params
            .and_then(|pp| pp.resolve_track_model(country, *disc, track_code).map(|x| x.0))
            .unwrap_or_else(|| default_prior(max_bpr));
        let mut trk_base = fit_linear_grid(&trk_fit_idx, &trk_fit_w, races, pit, cfg, Some(&prior_ref), prior_ref.clone());
        trk_base.max_bets_per_race = max_bpr;
        trk_base.edge_odds_slope = cfg.edge_odds_slope.max(0.0);
        trk_base.max_prob = max_p;
        trk_base.max_edge_pct = max_e;
        trk_base.bet_market = cfg.bet_market;
        trk_base.place_vig_slots2 = t2_place_vig.it_s2;
        trk_base.place_vig_slots3 = t2_place_vig.it_s3;
        trk_base.foreign_place_vig_slots2 = t2_place_vig.foreign_s2;
        trk_base.foreign_place_vig_slots3 = t2_place_vig.foreign_s3;
        let (trk_tuned, trk_shape, skill_passed, cal_ll_gain, final_label) = match cal_by_trk.get(trk_k) {
            Some((ct_idx, ct_w)) if has_disjoint_cal && ct_idx.len() >= 4 => {
                let trk_cal_cache = precompute_cal_races(ct_idx, ct_w, races, pit, &trk_base, cfg.use_tote_odds_if_missing);
                let (trk_cal, cal_ll, mkt_ll) = calibrate_temp_and_market_cached(&trk_cal_cache, trk_base, cfg, Some(&prior_ref), false);
                let (tuned, shape, cal_prof, cal_bets) = optimize_thresholds_cached(&trk_cal_cache, true, trk_cal, cfg, Some(&prior_ref), false, 3, t2_place_vig);
                let ll_gain = if cal_ll.is_finite() && mkt_ll.is_finite() { mkt_ll - cal_ll } else { 0.0 };
                let passed = if cfg.enable_skill_gate {
                    cal_ll < mkt_ll && cal_bets >= 3 && cal_prof > 0.0 && shape > 0.0
                } else {
                    true
                };
                let lbl = if passed { "Lin. Ippodromo" } else { "Astensione (Skill)" };
                (tuned, shape, passed, ll_gain, lbl)
            }
            _ => {
                trk_base.softmax_temp = prior_ref.softmax_temp;
                trk_base.market_weight = prior_ref.market_weight.min(cap);
                trk_base.min_edge_pct = prior_ref.min_edge_pct;
                trk_base.min_prob = prior_ref.min_prob;
                trk_base.min_odds = prior_ref.min_odds;
                trk_base.max_odds = prior_ref.max_odds;
                trk_base.max_race_aggio_pct = prior_ref.max_race_aggio_pct;
                let passed = !cfg.enable_skill_gate;
                let lbl = if passed { "Lin. Ippodromo" } else { "Astensione (Skill)" };
                (trk_base, 0.0, passed, 0.0, lbl)
            }
        };
        out.track_models.insert(
            trk_k.clone(),
            to_segment_model_params(&trk_tuned, None, trk_fit_idx.len(), trk_shape, final_label, skill_passed, cal_ll_gain),
        );
    }
    (out, "CPU — Griglia Lineare (per Ippodromo)".to_string(), true)
}

/// Esegue il Walk-Forward Optimization procedendo IN AVANTI dal 1° giorno di dati fino alla finestra odierna.
pub fn run_walk_forward(
    races: &[HistoricalRaceRecord],
    pit: &[Vec<[f64; NN_INPUT_DIM]>],
    cfg: &WfoConfig,
    train_nn: NnTrainerFn<'_>,
    hooks: &WfoControlHooks<'_>,
) -> Result<WfoRawOutcome> {
    if races.is_empty() {
        bail!("Nessuna corsa conclusa nel database per eseguire il Walk-Forward Optimization.");
    }
    let today = parse_iso_date(&cfg.today_date)?;
    let mut race_dates: Vec<(usize, NaiveDate)> = Vec::with_capacity(races.len());
    for (i, r) in races.iter().enumerate() {
        if let Ok(d) = parse_iso_date(&r.meeting_date) { race_dates.push((i, d)); }
    }
    let d_min = race_dates.iter().map(|x| x.1).min().ok_or_else(|| anyhow::anyhow!("Date corse non valide"))?;
    let d_max = race_dates.iter().map(|x| x.1).max().unwrap_or(d_min);
    let effective_end = today.max(d_max);
    let effective_end_str = effective_end.format("%Y-%m-%d").to_string();
    let eff_start = cfg
        .start_date
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|s| parse_iso_date(s).ok())
        .map(|d| d.max(d_min))
        .unwrap_or(d_min);
    let start_str = eff_start.format("%Y-%m-%d").to_string();
    let windows = compute_wfo_windows(&start_str, &effective_end_str, cfg.backtest_window_days, cfg.prediction_window_days);
    if windows.is_empty() {
        bail!(
            "Finestra di backtest ({} gg) troppo ampia rispetto all'intervallo {} / {}: riduci la finestra o scarica più storico.",
            cfg.backtest_window_days, start_str, effective_end_str
        );
    }

    let units_per_fold = if cfg.model_kind == WfoModelKind::NeuralGpu { cfg.nn_epochs.clamp(10, 500) as usize } else { 10 };
    let total_units = (windows.len() * units_per_fold).max(1);
    let n_windows = windows.len();

    let mut folds = Vec::with_capacity(n_windows);
    let mut daily_map: BTreeMap<String, (usize, f64, f64, usize, usize)> = BTreeMap::new();
    let mut bet_outcomes = Vec::new();
    let (mut oos_brier_sum, mut oos_ll_sum, mut oos_races) = (0.0, 0.0, 0usize);
    let mut prev_params: Option<ModelParams> = None;
    let mut last_params = ModelParams::default();
    let mut compute_device = String::new();
    let (mut tb_s, mut tb_e, mut tp_s, mut tp_e) = (String::new(), String::new(), String::new(), String::new());

    struct OverallSegAcc {
        country: String,
        discipline: Discipline,
        has_dedicated_model: bool,
        model_label: String,
        train_races: usize,
        test_races: usize,
        daily_map: BTreeMap<String, (usize, f64, f64, usize, usize)>,
        bet_outcomes: Vec<(f64, f64, bool, f64, f64)>,
        oos_brier_sum: f64,
        oos_log_loss_sum: f64,
        oos_races: usize,
    }
    struct OverallTrkAcc {
        parent_segment_key: String,
        track_code: String,
        track_name: String,
        country: String,
        discipline: Discipline,
        has_dedicated_model: bool,
        model_label: String,
        train_races: usize,
        test_races: usize,
        daily_map: BTreeMap<String, (usize, f64, f64, usize, usize)>,
        bet_outcomes: Vec<(f64, f64, bool, f64, f64)>,
        oos_brier_sum: f64,
        oos_log_loss_sum: f64,
        oos_races: usize,
    }
    let mut overall_seg_map: BTreeMap<String, OverallSegAcc> = BTreeMap::new();
    let mut overall_trk_map: BTreeMap<String, OverallTrkAcc> = BTreeMap::new();
    // Storico OOS strettamente dei fold precedenti (< pos) per la Blacklist causale degli ippodromi
    let mut prior_track_oos: HashMap<String, (usize, f64, f64)> = HashMap::new(); // (bets, stake_sum, profit_sum)
    let mut cum_real_profit = 0.0_f64;
    // 10 decili di calibrazione: (count, sum_pred_p, sum_won, bet_cnt, bet_stake, bet_ev, bet_pl)
    let mut cal_bins_acc: [(usize, f64, usize, usize, f64, f64, f64); 10] = [(0, 0.0, 0, 0, 0.0, 0.0, 0.0); 10];

    for (pos, w) in windows.iter().enumerate() {
        let fold_label = format!("Fold #{}/{n_windows} ({} / {})", pos + 1, w.test_start, w.test_end);
        let base_unit = pos * units_per_fold;
        if !(hooks.wait_if_paused_or_stopped)(&fold_label) { break; }
        (hooks.on_progress)(base_unit, total_units, &format!("Avvio {fold_label}..."));

        let train_start = parse_iso_date(&w.train_start)?;
        let train_end = parse_iso_date(&w.train_end)?;
        let test_start = parse_iso_date(&w.test_start)?;
        let pred_end = parse_iso_date(&w.test_end)?;
        let eval_end = pred_end.min(effective_end);
        let fold_idx = w.index;

        let t2_start = train_start - Duration::days(cfg.backtest_window_days.max(1) as i64);
        let t2_end = train_start - Duration::days(1);
        let t2_idx: Vec<usize> = race_dates.iter().filter(|x| x.1 >= t2_start && x.1 <= t2_end).map(|x| x.0).collect();
        let (t2_trk_aggio, t2_seg_aggio, t2_global_aggio) = compute_t2_aggio_profile(&t2_idx, races, cfg.use_tote_odds_if_missing);
        let t2_place_vig = compute_t2_place_vig(&t2_idx, races, cfg.use_tote_odds_if_missing);

        let train_idx: Vec<usize> = race_dates.iter().filter(|x| x.1 >= train_start && x.1 <= train_end).map(|x| x.0).collect();
        let mut test_idx: Vec<usize> = race_dates.iter().filter(|x| x.1 >= test_start && x.1 <= eval_end).map(|x| x.0).collect();
        test_idx.sort_by(|&a, &b| {
            races[a]
                .meeting_date
                .cmp(&races[b].meeting_date)
                .then_with(|| races[a].race_number.cmp(&races[b].race_number))
                .then_with(|| races[a].race_db_id.cmp(&races[b].race_db_id))
        });

        let (mut params, dev, keep_going) = optimize_on_train(
            &train_idx, &t2_trk_aggio, &t2_seg_aggio, t2_global_aggio, t2_place_vig, races, pit, cfg,
            prev_params.as_ref(), train_nn, &fold_label, base_unit, units_per_fold, total_units, hooks,
        );
        if !dev.is_empty() { compute_device = dev; }
        if !keep_going { break; }

        // Blacklist causale basata esclusivamente sui fold precedenti (< pos)
        if cfg.enable_causal_blacklist {
            for (tk, trk) in &mut params.track_models {
                if let Some(&(pb, ps, pp)) = prior_track_oos.get(tk) {
                    if pb >= 10 && ps > 1e-9 && (pp / ps) * 100.0 < -15.0 {
                        trk.skill_passed = false;
                        trk.model_label = "Blacklist OOS".to_string();
                    }
                }
            }
        }

        let mut train_cnt_by_trk: HashMap<String, usize> = HashMap::new();
        for &ridx in &train_idx {
            let r = &races[ridx];
            let c = country_from_track_code(&r.track_code, r.is_foreign);
            *train_cnt_by_trk.entry(track_segment_key(c, r.discipline, &r.track_code)).or_insert(0) += 1;
        }

        struct FoldTrkAcc {
            parent_key: String,
            country: String,
            discipline: Discipline,
            track_code: String,
            track_name: String,
            has_dedicated_model: bool,
            model_label: String,
            train_races: usize,
            test_races: usize,
            bets: usize,
            wins: usize,
            stake_total_eur: f64,
            profit_eur: f64,
            expected_profit_eur: f64,
            brier_sum: f64,
            ll_sum: f64,
            prob_races: usize,
            bet_pls: Vec<f64>,
        }
        let mut fold_trk_map: BTreeMap<String, FoldTrkAcc> = BTreeMap::new();
        let mut fold_seg_bet_pls: HashMap<String, Vec<f64>> = HashMap::new();
        let mut f_bet_details = Vec::new();
        let mut f_bet_pls = Vec::new();

        for &ridx in &test_idx {
            let race = &races[ridx];
            let country = country_from_track_code(&race.track_code, race.is_foreign).to_string();
            let seg_k = segment_key(&country, race.discipline);
            let trk_k = track_segment_key(&country, race.discipline, &race.track_code);
            let trk_train = train_cnt_by_trk.get(&trk_k).copied().unwrap_or(0);
            let resolved = params.resolve_track_model(&country, race.discipline, &race.track_code);
            let (has_trk_ded, model_used) = match &resolved {
                Some((_, lbl)) => (true, lbl.clone()),
                None => {
                    let lbl = params
                        .track_models
                        .get(&trk_k)
                        .filter(|t| !t.skill_passed && !t.model_label.is_empty())
                        .map(|t| t.model_label.clone())
                        .unwrap_or_else(|| "Non addestrato".to_string());
                    (false, lbl)
                }
            };

            let f_trk = fold_trk_map.entry(trk_k.clone()).or_insert_with(|| FoldTrkAcc {
                parent_key: seg_k.clone(),
                country: country.clone(),
                discipline: race.discipline,
                track_code: race.track_code.clone(),
                track_name: race.track_name.clone(),
                has_dedicated_model: has_trk_ded,
                model_label: model_used.clone(),
                train_races: trk_train,
                test_races: 0, bets: 0, wins: 0, stake_total_eur: 0.0, profit_eur: 0.0, expected_profit_eur: 0.0,
                brier_sum: 0.0, ll_sum: 0.0, prob_races: 0, bet_pls: Vec::new(),
            });
            f_trk.test_races += 1;
            if has_trk_ded {
                f_trk.has_dedicated_model = true;
                f_trk.model_label = model_used.clone();
            }

            let o_trk = overall_trk_map.entry(trk_k.clone()).or_insert_with(|| OverallTrkAcc {
                parent_segment_key: seg_k.clone(),
                track_code: race.track_code.clone(),
                track_name: race.track_name.clone(),
                country: country.clone(),
                discipline: race.discipline,
                has_dedicated_model: has_trk_ded,
                model_label: model_used.clone(),
                train_races: 0, test_races: 0, daily_map: BTreeMap::new(), bet_outcomes: Vec::new(),
                oos_brier_sum: 0.0, oos_log_loss_sum: 0.0, oos_races: 0,
            });
            o_trk.test_races += 1;
            if has_trk_ded {
                o_trk.has_dedicated_model = true;
                o_trk.model_label = model_used.clone();
            }

            let Some((eff_params, _)) = resolved else {
                // Ippodromo non addestrato, in astensione skill o blacklist: zero puntate e nessun fallback
                continue;
            };

            let active: Vec<usize> = race.runners.iter().enumerate().filter(|(_, r)| !r.is_scratched).map(|(i, _)| i).collect();
            let (_, pf, odds, aggio_pct) = score_race(race, &pit[ridx], &eff_params, cfg.use_tote_odds_if_missing);
            if let Some(w_pos) = active.iter().position(|&i| race.runners[i].actual_finish_pos == Some(1)) {
                let mut r_brier = 0.0_f64;
                for (k, &prob) in pf.iter().enumerate() {
                    let y = if k == w_pos { 1.0 } else { 0.0 };
                    r_brier += (prob - y).powi(2);
                    if cfg.bet_market == BetMarketKind::Win {
                        let bi = ((prob.clamp(0.0, 0.9999) * 10.0) as usize).min(9);
                        cal_bins_acc[bi].0 += 1;
                        cal_bins_acc[bi].1 += prob;
                        if k == w_pos { cal_bins_acc[bi].2 += 1; }
                    }
                }
                let r_ll = -pf[w_pos].clamp(1e-6, 1.0).ln();
                f_trk.brier_sum += r_brier; f_trk.ll_sum += r_ll; f_trk.prob_races += 1;
                o_trk.oos_brier_sum += r_brier; o_trk.oos_log_loss_sum += r_ll; o_trk.oos_races += 1;
            }

            let (sel_probs, sel_odds, slots) = match cfg.bet_market {
                BetMarketKind::Win => (pf.clone(), odds.clone(), 1u32),
                BetMarketKind::Place => {
                    let sl = place_slots_for_field(active.len());
                    let all_placed_have_pay = sl >= 2
                        && active.iter().any(|&ri| race.runners[ri].actual_finish_pos.is_some_and(|p| p <= sl))
                        && active.iter().all(|&ri| {
                            let r = &race.runners[ri];
                            !r.actual_finish_pos.is_some_and(|p| p <= sl)
                                || r.actual_place_payout_eur.is_some_and(|v| v > 1.0)
                        });
                    if sl < 2 || (cfg.only_real_place_payouts && !all_placed_have_pay) {
                        (vec![0.0; active.len()], vec![None; active.len()], sl)
                    } else {
                        let p_place = harville_place_probabilities(&pf, sl as usize);
                        let vig = t2_place_vig.vig_for(race.is_foreign, sl);
                        for (k, &pp) in p_place.iter().enumerate() {
                            if race.runners[active[k]].actual_finish_pos.is_some() {
                                let bi = ((pp.clamp(0.0, 0.9999) * 10.0) as usize).min(9);
                                cal_bins_acc[bi].0 += 1;
                                cal_bins_acc[bi].1 += pp;
                                if race.runners[active[k]].actual_finish_pos.is_some_and(|pos| pos <= sl) {
                                    cal_bins_acc[bi].2 += 1;
                                }
                            }
                        }
                        let mp_opt = de_vig_odds(&odds, 0.90);
                        let q_place_est: Vec<Option<f64>> = match mp_opt {
                            Some(mp) => {
                                let pm_place = harville_place_probabilities(&mp, sl as usize);
                                pm_place.iter().map(|&pp| Some(estimate_place_odds(pp, vig))).collect()
                            }
                            None => vec![None; active.len()],
                        };
                        (p_place, q_place_est, sl)
                    }
                }
            };

            for k in select_bets_for_race(&sel_probs, &sel_odds, aggio_pct, &eff_params, cfg.only_value_bets) {
                let Some(q_sel) = sel_odds[k].filter(|&v| v > 1.0) else { continue };
                let runner = &race.runners[active[k]];
                let won = match cfg.bet_market {
                    BetMarketKind::Win => runner.actual_finish_pos == Some(1),
                    BetMarketKind::Place => runner.actual_finish_pos.map(|pos| pos <= slots).unwrap_or(false),
                };
                let bankroll = (1000.0 + cum_real_profit).max(100.0);
                let stake = compute_bet_stake(sel_probs[k], q_sel, bankroll, cfg);
                let q_settle = match cfg.bet_market {
                    BetMarketKind::Win => q_sel,
                    BetMarketKind::Place => runner.actual_place_payout_eur.filter(|&v| v > 1.0).unwrap_or(q_sel),
                };
                let pl = if won { stake * (q_settle - 1.0) } else { -stake };
                let expected_pl = stake * (sel_probs[k] * q_sel - 1.0);
                cum_real_profit += pl;

                let bi = ((sel_probs[k].clamp(0.0, 0.9999) * 10.0) as usize).min(9);
                cal_bins_acc[bi].3 += 1;
                cal_bins_acc[bi].4 += stake;
                cal_bins_acc[bi].5 += expected_pl;
                cal_bins_acc[bi].6 += pl;

                f_bet_pls.push(pl);
                fold_seg_bet_pls.entry(seg_k.clone()).or_default().push(pl);
                bet_outcomes.push((pl, expected_pl, won, q_settle, stake));

                f_trk.bets += 1; if won { f_trk.wins += 1; }
                f_trk.stake_total_eur += stake;
                f_trk.profit_eur += pl; f_trk.expected_profit_eur += expected_pl; f_trk.bet_pls.push(pl);

                o_trk.bet_outcomes.push((pl, expected_pl, won, q_settle, stake));
                let ot_e = o_trk.daily_map.entry(race.meeting_date.clone()).or_insert((fold_idx, 0.0, 0.0, 0, 0));
                ot_e.1 += pl; ot_e.2 += expected_pl; ot_e.3 += 1; if won { ot_e.4 += 1; }

                let o_seg = overall_seg_map.entry(seg_k.clone()).or_insert_with(|| OverallSegAcc {
                    country: country.clone(),
                    discipline: race.discipline,
                    has_dedicated_model: false,
                    model_label: String::new(),
                    train_races: 0, test_races: 0, daily_map: BTreeMap::new(), bet_outcomes: Vec::new(),
                    oos_brier_sum: 0.0, oos_log_loss_sum: 0.0, oos_races: 0,
                });
                o_seg.bet_outcomes.push((pl, expected_pl, won, q_settle, stake));

                f_bet_details.push(WfoFoldBetDetail {
                    race_date: race.meeting_date.clone(),
                    track_code: race.track_code.clone(),
                    track_name: race.track_name.clone(),
                    country: country.clone(),
                    discipline: race.discipline,
                    race_number: race.race_number,
                    horse_name: runner.horse_name.clone(),
                    saddle_number: runner.saddle_number,
                    odds: q_settle,
                    prob_win_pct: sel_probs[k] * 100.0,
                    edge_pct: (sel_probs[k] * q_sel - 1.0) * 100.0,
                    stake_eur: stake,
                    expected_profit_eur: expected_pl,
                    profit_eur: pl,
                    won,
                    actual_finish_pos: runner.actual_finish_pos,
                    model_used: model_used.clone(),
                    bet_market: cfg.bet_market,
                });
            }
        }

        // Aggregazione strettamente algebrica di Fold e Paese/Disciplina a partire dai soli ippodromi
        let (mut fb, mut fll, mut fc) = (0.0, 0.0, 0usize);
        let (mut f_prof, mut f_exp_prof, mut f_bets, mut f_wins, mut f_stake) = (0.0, 0.0, 0usize, 0usize, 0.0);
        for (trk_k, f_trk) in &fold_trk_map {
            fb += f_trk.brier_sum;
            fll += f_trk.ll_sum;
            fc += f_trk.prob_races;
            f_prof += f_trk.profit_eur;
            f_exp_prof += f_trk.expected_profit_eur;
            f_bets += f_trk.bets;
            f_wins += f_trk.wins;
            f_stake += f_trk.stake_total_eur;
            if let Some(o_trk) = overall_trk_map.get_mut(trk_k) {
                o_trk.train_races += f_trk.train_races;
            }
            if f_trk.bets > 0 {
                let pe = prior_track_oos.entry(trk_k.clone()).or_insert((0, 0.0, 0.0));
                pe.0 += f_trk.bets;
                pe.1 += f_trk.stake_total_eur;
                pe.2 += f_trk.profit_eur;
            }
        }
        oos_brier_sum += fb;
        oos_ll_sum += fll;
        oos_races += fc;

        struct FoldSegSum {
            country: String,
            discipline: Discipline,
            trained_cnt: usize,
            train_races: usize,
            test_races: usize,
            bets: usize,
            wins: usize,
            stake_total_eur: f64,
            profit_eur: f64,
            expected_profit_eur: f64,
            brier_sum: f64,
            ll_sum: f64,
            prob_races: usize,
            tracks: Vec<WfoSegmentSummary>,
        }
        let mut fold_seg_sums: BTreeMap<String, FoldSegSum> = BTreeMap::new();
        for (trk_k, a) in fold_trk_map {
            let s_tot = a.stake_total_eur;
            let (s_r2, _s_ui, s_dd) = compute_equity_shape_metrics(&a.bet_pls, cfg.stake_eur);
            let trk_summary = WfoSegmentSummary {
                segment_key: trk_k, country: a.country.clone(), discipline: a.discipline,
                track_code: Some(a.track_code), track_name: Some(a.track_name),
                has_dedicated_model: a.has_dedicated_model, model_label: a.model_label,
                train_races: a.train_races, test_races: a.test_races, bets: a.bets, wins: a.wins,
                stake_total_eur: s_tot, profit_eur: a.profit_eur,
                roi_pct: if s_tot > 0.0 { (a.profit_eur / s_tot) * 100.0 } else { 0.0 },
                expected_profit_eur: a.expected_profit_eur,
                expected_roi_pct: if s_tot > 0.0 { (a.expected_profit_eur / s_tot) * 100.0 } else { 0.0 },
                max_drawdown_eur: s_dd, equity_shape_score: s_r2,
                oos_brier: if a.prob_races > 0 { a.brier_sum / a.prob_races as f64 } else { 0.0 },
                oos_log_loss: if a.prob_races > 0 { a.ll_sum / a.prob_races as f64 } else { 0.0 },
                tracks: Vec::new(),
            };
            let entry = fold_seg_sums.entry(a.parent_key).or_insert_with(|| FoldSegSum {
                country: a.country, discipline: a.discipline, trained_cnt: 0,
                train_races: 0, test_races: 0, bets: 0, wins: 0, stake_total_eur: 0.0,
                profit_eur: 0.0, expected_profit_eur: 0.0, brier_sum: 0.0, ll_sum: 0.0, prob_races: 0,
                tracks: Vec::new(),
            });
            if a.has_dedicated_model {
                entry.trained_cnt += 1;
            }
            entry.train_races += a.train_races;
            entry.test_races += a.test_races;
            entry.bets += a.bets;
            entry.wins += a.wins;
            entry.stake_total_eur += s_tot;
            entry.profit_eur += a.profit_eur;
            entry.expected_profit_eur += a.expected_profit_eur;
            entry.brier_sum += a.brier_sum;
            entry.ll_sum += a.ll_sum;
            entry.prob_races += a.prob_races;
            entry.tracks.push(trk_summary);
        }

        let mut segment_stats: Vec<WfoSegmentSummary> = fold_seg_sums
            .into_iter()
            .map(|(seg_k, mut a)| {
                a.tracks.sort_by(|x, y| {
                    y.bets.cmp(&x.bets)
                        .then_with(|| y.profit_eur.partial_cmp(&x.profit_eur).unwrap_or(std::cmp::Ordering::Equal))
                        .then_with(|| y.test_races.cmp(&x.test_races))
                });
                let bet_pls = fold_seg_bet_pls.remove(&seg_k).unwrap_or_default();
                let (s_r2, _s_ui, s_dd) = compute_equity_shape_metrics(&bet_pls, cfg.stake_eur);
                let trk_cnt = a.tracks.len();
                WfoSegmentSummary {
                    segment_key: seg_k, country: a.country, discipline: a.discipline,
                    track_code: None, track_name: None,
                    has_dedicated_model: a.trained_cnt > 0,
                    model_label: format!("Somma {}/{trk_cnt} ipp.", a.trained_cnt),
                    train_races: a.train_races, test_races: a.test_races, bets: a.bets, wins: a.wins,
                    stake_total_eur: a.stake_total_eur, profit_eur: a.profit_eur,
                    roi_pct: if a.stake_total_eur > 0.0 { (a.profit_eur / a.stake_total_eur) * 100.0 } else { 0.0 },
                    expected_profit_eur: a.expected_profit_eur,
                    expected_roi_pct: if a.stake_total_eur > 0.0 { (a.expected_profit_eur / a.stake_total_eur) * 100.0 } else { 0.0 },
                    max_drawdown_eur: s_dd, equity_shape_score: s_r2,
                    oos_brier: if a.prob_races > 0 { a.brier_sum / a.prob_races as f64 } else { 0.0 },
                    oos_log_loss: if a.prob_races > 0 { a.ll_sum / a.prob_races as f64 } else { 0.0 },
                    tracks: a.tracks,
                }
            })
            .collect();
        segment_stats.sort_by(|a, b| {
            b.bets.cmp(&a.bets)
                .then_with(|| b.profit_eur.partial_cmp(&a.profit_eur).unwrap_or(std::cmp::Ordering::Equal))
                .then_with(|| b.test_races.cmp(&a.test_races))
        });

        let (fold_shape, _, _) = compute_equity_shape_metrics(&f_bet_pls, cfg.stake_eur);
        let stake_tot = f_stake;
        folds.push(WfoFoldSummary {
            fold_index: fold_idx,
            is_today_window: w.contains_today,
            train_start: w.train_start.clone(),
            train_end: w.train_end.clone(),
            test_start: w.test_start.clone(),
            test_end: eval_end.format("%Y-%m-%d").to_string(),
            train_races: train_idx.len(), test_races: test_idx.len(), bets: f_bets, wins: f_wins,
            stake_total_eur: stake_tot, profit_eur: f_prof,
            roi_pct: if stake_tot > 0.0 { (f_prof / stake_tot) * 100.0 } else { 0.0 },
            expected_profit_eur: f_exp_prof,
            expected_roi_pct: if stake_tot > 0.0 { (f_exp_prof / stake_tot) * 100.0 } else { 0.0 },
            oos_brier: if fc > 0 { fb / fc as f64 } else { 0.0 },
            oos_log_loss: if fc > 0 { fll / fc as f64 } else { 0.0 },
            equity_shape_score: fold_shape,
            t2_avg_aggio_pct: t2_global_aggio.map(|g| g * 100.0),
            segment_stats,
            bet_details: f_bet_details,
            params: strip_fold_track_weights(&params),
        });

        prev_params = Some(params.clone());
        last_params = params;
        tb_s = w.train_start.clone();
        tb_e = w.train_end.clone();
        tp_s = w.test_start.clone();
        tp_e = w.test_end.clone();
        (hooks.on_progress)((pos + 1) * units_per_fold, total_units, &format!("{fold_label} completato"));
    }

    if folds.is_empty() {
        bail!("Walk-Forward interrotto dall'utente prima del completamento del 1° fold.");
    }

    // Aggregazione finale dei segmenti e del ledger globale esclusivamente come somma algebrica degli ippodromi
    let mut seg_trk_cnt: HashMap<String, (usize, usize)> = HashMap::new();
    for o_trk in overall_trk_map.values() {
        let cnt = seg_trk_cnt.entry(o_trk.parent_segment_key.clone()).or_insert((0, 0));
        cnt.1 += 1;
        if o_trk.has_dedicated_model {
            cnt.0 += 1;
        }
        for (d, &(fi, pl, ev, nb, nw)) in &o_trk.daily_map {
            let g_e = daily_map.entry(d.clone()).or_insert((fi, 0.0, 0.0, 0, 0));
            g_e.1 += pl;
            g_e.2 += ev;
            g_e.3 += nb;
            g_e.4 += nw;
        }
        let o_seg = overall_seg_map
            .entry(o_trk.parent_segment_key.clone())
            .or_insert_with(|| OverallSegAcc {
                country: o_trk.country.clone(),
                discipline: o_trk.discipline,
                has_dedicated_model: false,
                model_label: String::new(),
                train_races: 0,
                test_races: 0,
                daily_map: BTreeMap::new(),
                bet_outcomes: Vec::new(),
                oos_brier_sum: 0.0,
                oos_log_loss_sum: 0.0,
                oos_races: 0,
            });
        o_seg.train_races += o_trk.train_races;
        o_seg.test_races += o_trk.test_races;
        o_seg.oos_brier_sum += o_trk.oos_brier_sum;
        o_seg.oos_log_loss_sum += o_trk.oos_log_loss_sum;
        o_seg.oos_races += o_trk.oos_races;
        for (d, &(fi, pl, ev, nb, nw)) in &o_trk.daily_map {
            let s_e = o_seg.daily_map.entry(d.clone()).or_insert((fi, 0.0, 0.0, 0, 0));
            s_e.1 += pl;
            s_e.2 += ev;
            s_e.3 += nb;
            s_e.4 += nw;
        }
    }
    for (seg_k, o_seg) in &mut overall_seg_map {
        let (trained_cnt, trk_cnt) = seg_trk_cnt.get(seg_k).copied().unwrap_or((0, 0));
        o_seg.has_dedicated_model = trained_cnt > 0;
        o_seg.model_label = format!("Somma {trained_cnt}/{trk_cnt} ipp.");
    }

    let segment_raws = overall_seg_map
        .into_iter()
        .map(|(k, a)| {
            (k, WfoSegmentRawOutcome {
                country: a.country, discipline: a.discipline, has_dedicated_model: a.has_dedicated_model,
                model_label: a.model_label, train_races: a.train_races, test_races: a.test_races,
                daily_ledger: a.daily_map.into_iter().map(|(d, v)| (d, v.0, v.1, v.2, v.3, v.4)).collect(),
                bet_outcomes: a.bet_outcomes, oos_brier_sum: a.oos_brier_sum,
                oos_log_loss_sum: a.oos_log_loss_sum, oos_races: a.oos_races,
            })
        })
        .collect();
    let track_raws = overall_trk_map
        .into_iter()
        .map(|(k, a)| {
            (k, WfoTrackRawOutcome {
                parent_segment_key: a.parent_segment_key, track_code: a.track_code,
                track_name: a.track_name, country: a.country, discipline: a.discipline,
                has_dedicated_model: a.has_dedicated_model, model_label: a.model_label,
                train_races: a.train_races, test_races: a.test_races,
                daily_ledger: a.daily_map.into_iter().map(|(d, v)| (d, v.0, v.1, v.2, v.3, v.4)).collect(),
                bet_outcomes: a.bet_outcomes, oos_brier_sum: a.oos_brier_sum,
                oos_log_loss_sum: a.oos_log_loss_sum, oos_races: a.oos_races,
            })
        })
        .collect();

    let calibration_bins: Vec<CalibrationBin> = cal_bins_acc
        .iter()
        .enumerate()
        .map(|(i, &(cnt, sp, sw, bc, bs, bev, bpl))| CalibrationBin {
            bin_low: (i as f64) * 10.0,
            bin_high: ((i + 1) as f64) * 10.0,
            count: cnt,
            avg_pred_prob: if cnt > 0 { (sp / cnt as f64) * 100.0 } else { 0.0 },
            actual_win_rate: if cnt > 0 { (sw as f64 / cnt as f64) * 100.0 } else { 0.0 },
            bet_count: bc,
            avg_ev_roi_pct: if bs > 1e-9 { (bev / bs) * 100.0 } else { 0.0 },
            actual_roi_pct: if bs > 1e-9 { (bpl / bs) * 100.0 } else { 0.0 },
        })
        .collect();

    Ok(WfoRawOutcome {
        data_start_date: Some(start_str),
        data_end_date: Some(d_max.format("%Y-%m-%d").to_string()),
        folds,
        daily_ledger: daily_map.into_iter().map(|(d, v)| (d, v.0, v.1, v.2, v.3, v.4)).collect(),
        bet_outcomes,
        segment_raws,
        track_raws,
        oos_brier_sum, oos_log_loss_sum: oos_ll_sum, oos_races,
        recommended_today_params: last_params,
        today_backtest_start: tb_s, today_backtest_end: tb_e,
        today_prediction_start: tp_s, today_prediction_end: tp_e,
        compute_device,
        calibration_bins,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ippica_contracts::HistoricalRunnerRecord;

    /// Helper sintetico per creare un partente di test 16D.
    fn mk_runner(id: &str, saddle: u32, q_pre: Option<f64>, q_tote: Option<f64>, scr: bool, pos: Option<u32>) -> HistoricalRunnerRecord {
        HistoricalRunnerRecord {
            horse_id: id.into(), horse_name: id.into(), saddle_number: Some(saddle), draw_stall: Some(saddle),
            is_scratched: scr, entry_distance_m: None, weight_kg: Some(57.0), rating_current: Some(75.0),
            odds_pre_race: q_pre, odds_opening: None, actual_tote_odds: q_tote, actual_place_payout_eur: None,
            actual_finish_pos: pos, actual_time_or_margin: None, driver_jockey_key: None, trainer_key: None,
            recent_form_code: None, age: Some(4), sex: Some("c".into()), equipment: None,
        }
    }

    /// Dummy trainer compatibile con la firma estesa (`val_data` + `linear_only`).
    fn dummy_trainer(
        _: &[Vec<[f32; NN_INPUT_DIM]>], _: &[Option<usize>], _: &[Vec<f32>], _: &[f32],
        _: Option<WfoValData<'_>>, _: Option<&NeuralWeights>, _: bool, _: u32, _: f32, _: &dyn Fn(u32, u32) -> bool,
    ) -> (NeuralWeights, String) {
        (NeuralWeights::init_deterministic(), "dummy".into())
    }

    /// Verifica che i fold partano dal 1° giorno di dati e avanzino fino alla finestra odierna.
    #[test]
    fn test_wfo_reaches_today_window() {
        let start = NaiveDate::from_ymd_opt(2026, 12, 10).unwrap();
        let races: Vec<_> = (0..18).map(|d| HistoricalRaceRecord {
            race_db_id: d, meeting_date: (start + Duration::days(d)).format("%Y-%m-%d").to_string(),
            track_code: "IT1".into(), track_name: "Roma".into(), discipline: Discipline::Galoppo,
            is_foreign: false, race_number: 1, prize_eur: Some(8000.0), distance_m: Some(1600),
            track_type: None, going: Some("Buono".into()), win_payout_eur: Some(2.4),
            runners: vec![mk_runner("A", 1, Some(2.4), Some(2.4), false, Some(1)), mk_runner("B", 2, Some(1.5), Some(1.5), false, Some(2))],
        }).collect();
        let pit = vec![vec![[1.0; NN_INPUT_DIM], [-1.0; NN_INPUT_DIM]]; 18];
        let cfg = WfoConfig { backtest_window_days: 5, prediction_window_days: 4, today_date: "2026-12-27".into(), model_kind: WfoModelKind::LinearGrid, enable_skill_gate: false, ..Default::default() };
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let res = run_walk_forward(&races, &pit, &cfg, &dummy_trainer, &hooks).unwrap();
        assert_eq!(res.folds.first().unwrap().train_start, "2026-12-10");
        assert!(res.folds.last().unwrap().is_today_window);
        let sum_exp_folds: f64 = res.folds.iter().map(|f| f.expected_profit_eur).sum();
        let sum_exp_bets: f64 = res.bet_outcomes.iter().map(|b| b.1).sum();
        assert!((sum_exp_folds - sum_exp_bets).abs() < 1e-9);
    }

    /// Verifica che pausa/ripresa e stop anticipato del WFO funzionino senza blocchi.
    #[test]
    fn test_wfo_pause_and_stop() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        use std::time::{Duration as StdDur, Instant};
        let start = NaiveDate::from_ymd_opt(2026, 12, 10).unwrap();
        let races: Vec<_> = (0..18).map(|d| HistoricalRaceRecord {
            race_db_id: d, meeting_date: (start + Duration::days(d)).format("%Y-%m-%d").to_string(),
            track_code: "IT1".into(), track_name: "Roma".into(), discipline: Discipline::Galoppo,
            is_foreign: false, race_number: 1, prize_eur: Some(8000.0), distance_m: Some(1600),
            track_type: None, going: Some("Buono".into()), win_payout_eur: Some(2.4),
            runners: vec![mk_runner("A", 1, Some(2.4), Some(2.4), false, Some(1)), mk_runner("B", 2, Some(1.5), Some(1.5), false, Some(2))],
        }).collect();
        let pit = vec![vec![[1.0; NN_INPUT_DIM], [-1.0; NN_INPUT_DIM]]; 18];
        let pause = Arc::new(AtomicBool::new(true));
        let stop = Arc::new(AtomicBool::new(false));
        let pause_bg = Arc::clone(&pause);
        std::thread::spawn(move || { std::thread::sleep(StdDur::from_millis(120)); pause_bg.store(false, Ordering::SeqCst); });
        let seen = std::cell::Cell::new(0usize);
        let t0 = Instant::now();
        let hooks = WfoControlHooks {
            wait_if_paused_or_stopped: &|_| { while pause.load(Ordering::SeqCst) && !stop.load(Ordering::SeqCst) { std::thread::sleep(StdDur::from_millis(20)); } !stop.load(Ordering::SeqCst) },
            on_progress: &|done, _, _| { seen.set(done); if done >= 10 { stop.store(true, Ordering::SeqCst); } },
        };
        let cfg = WfoConfig { backtest_window_days: 5, prediction_window_days: 4, today_date: "2026-12-27".into(), model_kind: WfoModelKind::LinearGrid, enable_skill_gate: false, ..Default::default() };
        let res = run_walk_forward(&races, &pit, &cfg, &dummy_trainer, &hooks).unwrap();
        assert!(t0.elapsed() >= StdDur::from_millis(100));
        assert_eq!(res.folds.len(), 1);
        assert!(seen.get() >= 10);
    }

    /// Verifica che modificare esiti e quote dal test del fold #2 in avanti non cambi i parametri dei fold #1 e #2.
    #[test]
    fn test_wfo_strict_no_future_leakage() {
        let mut races = Vec::new();
        let mut pit = Vec::new();
        let start = NaiveDate::from_ymd_opt(2026, 12, 1).unwrap();
        for d in 0..24 {
            let ds = (start + Duration::days(d)).format("%Y-%m-%d").to_string();
            for rno in 0..3 {
                let a_wins = (d + rno) % 3 != 0;
                races.push(HistoricalRaceRecord {
                    race_db_id: d * 10 + rno, meeting_date: ds.clone(), track_code: "IT1".into(), track_name: "Roma".into(),
                    discipline: Discipline::Galoppo, is_foreign: false, race_number: rno as u32 + 1, prize_eur: Some(8000.0),
                    distance_m: Some(1600), track_type: None, going: Some("Buono".into()), win_payout_eur: Some(2.2),
                    runners: vec![
                        mk_runner("A", 1, Some(2.2), Some(2.2), false, Some(if a_wins { 1 } else { 2 })),
                        mk_runner("B", 2, Some(1.55), Some(1.55), false, Some(if a_wins { 2 } else { 1 })),
                    ],
                });
                pit.push(if a_wins { vec![[1.0; NN_INPUT_DIM], [-1.0; NN_INPUT_DIM]] } else { vec![[-0.6; NN_INPUT_DIM], [0.6; NN_INPUT_DIM]] });
            }
        }
        let cfg = WfoConfig { backtest_window_days: 8, prediction_window_days: 5, today_date: "2026-12-24".into(), model_kind: WfoModelKind::LinearGrid, enable_skill_gate: false, ..Default::default() };
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let base = run_walk_forward(&races, &pit, &cfg, &dummy_trainer, &hooks).unwrap();
        let cutoff = base.folds[1].test_start.clone();
        let mut mutated = races.clone();
        for r in &mut mutated {
            if r.meeting_date >= cutoff {
                r.runners[0].actual_finish_pos = Some(2); r.runners[1].actual_finish_pos = Some(1);
                r.runners[0].odds_pre_race = Some(99.0); r.runners[1].odds_pre_race = Some(1.05);
            }
        }
        let after = run_walk_forward(&mutated, &pit, &cfg, &dummy_trainer, &hooks).unwrap();
        assert_eq!(base.folds[0].params, after.folds[0].params);
        assert_eq!(base.folds[1].params, after.folds[1].params);
    }

    /// Verifica che il motore WFO avanzi anche sui giorni futuri se presenti nel DB.
    #[test]
    fn test_wfo_advances_to_future_dates_in_db() {
        let start = NaiveDate::from_ymd_opt(2026, 12, 15).unwrap();
        let races: Vec<_> = (0..20).map(|d| HistoricalRaceRecord {
            race_db_id: d, meeting_date: (start + Duration::days(d)).format("%Y-%m-%d").to_string(),
            track_code: "IT1".into(), track_name: "Roma".into(), discipline: Discipline::Galoppo,
            is_foreign: false, race_number: 1, prize_eur: Some(8000.0), distance_m: Some(1600),
            track_type: None, going: Some("Buono".into()), win_payout_eur: Some(2.4),
            runners: vec![mk_runner("A", 1, Some(2.4), Some(2.4), false, Some(1)), mk_runner("B", 2, Some(1.5), Some(1.5), false, Some(2))],
        }).collect();
        let pit = vec![vec![[1.0; NN_INPUT_DIM], [-1.0; NN_INPUT_DIM]]; 20];
        let cfg = WfoConfig { backtest_window_days: 5, prediction_window_days: 4, today_date: "2026-12-27".into(), model_kind: WfoModelKind::LinearGrid, enable_skill_gate: false, ..Default::default() };
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let res = run_walk_forward(&races, &pit, &cfg, &dummy_trainer, &hooks).unwrap();
        assert_eq!(res.data_end_date.as_deref(), Some("2027-01-03"));
        assert!(res.today_prediction_end >= "2027-01-03".to_string());
    }

    /// Verifica che quote parziali, overround < 1.08 o ritirati non decurtati producano zero puntate.
    #[test]
    fn test_wfo_rejects_unadjusted_scratch_arbitrage_and_partial_odds() {
        let mk_race = |id: i64, payout: Option<f64>, runners: Vec<HistoricalRunnerRecord>| HistoricalRaceRecord {
            race_db_id: id, meeting_date: "2026-12-10".into(), track_code: "US1".into(), track_name: "Gulfstream".into(),
            discipline: Discipline::Galoppo, is_foreign: true, race_number: id as u32, prize_eur: Some(10000.0),
            distance_m: Some(1600), track_type: None, going: Some("Good".into()), win_payout_eur: payout, runners,
        };
        let races = vec![
            mk_race(1, Some(3.0), vec![mk_runner("A", 1, None, Some(3.0), false, Some(1)), mk_runner("B", 2, None, Some(2.0), false, Some(2)), mk_runner("C", 3, None, None, false, None)]),
            mk_race(2, Some(3.0), vec![mk_runner("A", 1, None, Some(2.5), false, Some(1)), mk_runner("B", 2, None, Some(1.6), false, Some(2))]),
            mk_race(3, None, vec![mk_runner("A", 1, None, Some(2.5), false, Some(1)), mk_runner("B", 2, None, Some(1.35), false, Some(2)), mk_runner("S", 3, None, None, true, None)]),
        ];
        let pit = vec![vec![[1.0; NN_INPUT_DIM]; 3], vec![[1.0; NN_INPUT_DIM]; 2], vec![[1.0; NN_INPUT_DIM]; 3]];
        let cfg = WfoConfig { only_value_bets: false, ..Default::default() };
        let params = ModelParams { min_edge_pct: -50.0, min_prob: 0.01, min_odds: 1.01, max_odds: 50.0, max_race_aggio_pct: 90.0, ..Default::default() };
        assert_eq!(eval_betting(&[0, 1, 2], &races, &pit, &params, &cfg).2, 0);
    }

    /// Verifica che con meno di 4 giorni di train la NN non faccia fallback in-sample sulle soglie
    /// e popoli solo il modello dedicato dell'ippodromo (`IT1`).
    #[test]
    fn test_wfo_no_insample_threshold_fallback_on_nn_fit() {
        let races: Vec<_> = (0..6).map(|k| HistoricalRaceRecord {
            race_db_id: k, meeting_date: format!("2026-12-0{}", (k / 2) + 1), track_code: "IT1".into(), track_name: "Roma".into(),
            discipline: Discipline::Galoppo, is_foreign: false, race_number: ((k % 2) + 1) as u32, prize_eur: Some(8000.0),
            distance_m: Some(1600), track_type: None, going: Some("Buono".into()), win_payout_eur: Some(2.2),
            runners: vec![mk_runner("A", 1, Some(2.2), Some(2.2), false, Some(1)), mk_runner("B", 2, Some(1.55), Some(1.55), false, Some(2))],
        }).collect();
        let pit = vec![vec![[1.2; NN_INPUT_DIM], [-1.2; NN_INPUT_DIM]]; 6];
        let cfg = WfoConfig { backtest_window_days: 3, prediction_window_days: 2, today_date: "2026-12-05".into(), model_kind: WfoModelKind::NeuralGpu, enable_skill_gate: false, ..Default::default() };
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let (params, _, ok) = optimize_on_train(&[0, 1, 2, 3, 4, 5], &HashMap::new(), &HashMap::new(), None, T2PlaceVig::default(), &races, &pit, &cfg, None, &dummy_trainer, "test", 0, 10, 10, &hooks);
        assert!(ok);
        assert!(params.neural_weights.is_none() && params.neural_weights_trotto.is_none());
        assert!(params.segment_models.is_empty());
        let it1 = params.track_models.get(&track_segment_key("ITALIA", Discipline::Galoppo, "IT1")).expect("IT1 addestrato");
        assert!((it1.min_edge_pct - 6.0).abs() < 1e-9);
        assert!((it1.min_prob - 0.14).abs() < 1e-9);
        assert!((it1.min_odds - 2.0).abs() < 1e-9);
        assert!((it1.max_odds - 10.0).abs() < 1e-9);
        assert!((it1.max_race_aggio_pct - 28.0).abs() < 1e-9);
    }

    /// Verifica che `calibrate_temp_and_market_cached` rispetti rigorosamente `max_market_weight`.
    #[test]
    fn test_wfo_respects_max_market_weight_cap() {
        let races: Vec<_> = (0..6).map(|d| HistoricalRaceRecord {
            race_db_id: d, meeting_date: format!("2026-12-0{}", d + 1), track_code: "IT1".into(), track_name: "Roma".into(),
            discipline: Discipline::Galoppo, is_foreign: false, race_number: 1, prize_eur: Some(8000.0),
            distance_m: Some(1600), track_type: None, going: Some("Buono".into()), win_payout_eur: Some(2.2),
            runners: vec![mk_runner("A", 1, Some(2.2), Some(2.2), false, Some(1)), mk_runner("B", 2, Some(1.55), Some(1.55), false, Some(2))],
        }).collect();
        let pit = vec![vec![[1.0; NN_INPUT_DIM], [-1.0; NN_INPUT_DIM]]; 6];
        let cache = precompute_cal_races(&[0, 1, 2, 3, 4, 5], &[1.0; 6], &races, &pit, &ModelParams::default(), true);
        let cfg = WfoConfig { max_market_weight: 0.60, ..Default::default() };
        let (cal, _ll, _mkt_ll) = calibrate_temp_and_market_cached(&cache, ModelParams::default(), &cfg, None, true);
        assert!(cal.market_weight <= 0.60 + 1e-9);
    }

    /// Verifica che i pesi ricavati da `t-2` privilegino i segmenti a basso aggio e siano neutri senza `t-2`.
    #[test]
    fn test_wfo_t2_aggio_weights_strictly_disjoint_and_favors_low_aggio() {
        let mk_r = |id: i64, tc: &str, foreign: bool, q1: f64, q2: f64| HistoricalRaceRecord {
            race_db_id: id, meeting_date: "2026-12-01".into(), track_code: tc.into(), track_name: tc.into(),
            discipline: Discipline::Galoppo, is_foreign: foreign, race_number: id as u32, prize_eur: Some(10000.0),
            distance_m: Some(1600), track_type: None, going: None, win_payout_eur: Some(q1),
            runners: vec![mk_runner("A", 1, None, Some(q1), false, Some(1)), mk_runner("B", 2, None, Some(q2), false, Some(2))],
        };
        let mut t2 = Vec::new();
        for i in 0..6 { t2.push(mk_r(i, "FR1", true, 2.0, 1.6)); t2.push(mk_r(100 + i, "IT1", false, 1.5, 1.25)); }
        let idxs: Vec<usize> = (0..t2.len()).collect();
        let (trk, seg, glob) = compute_t2_aggio_profile(&idxs, &t2, true);
        assert!(race_weight_from_t2(&t2[0], &trk, &seg, glob) > race_weight_from_t2(&t2[1], &trk, &seg, glob) * 2.0);
        assert!((race_weight_from_t2(&t2[0], &HashMap::new(), &HashMap::new(), None) - 1.0).abs() < 1e-6);
    }

    /// Verifica che ogni fold WFO popoli `bet_details` coerente con `bets` e `profit_eur`.
    #[test]
    fn test_wfo_populates_fold_bet_details() {
        let start = NaiveDate::from_ymd_opt(2026, 12, 1).unwrap();
        let races: Vec<_> = (0..16).map(|d| HistoricalRaceRecord {
            race_db_id: d, meeting_date: (start + Duration::days(d)).format("%Y-%m-%d").to_string(),
            track_code: "FR1".into(), track_name: "Longchamp".into(), discipline: Discipline::Galoppo,
            is_foreign: true, race_number: 1, prize_eur: Some(12000.0), distance_m: Some(1600),
            track_type: None, going: None, win_payout_eur: Some(2.2),
            runners: vec![mk_runner("A", 1, Some(2.2), Some(2.2), false, Some(1)), mk_runner("B", 2, Some(1.55), Some(1.55), false, Some(2))],
        }).collect();
        let pit = vec![vec![[1.2; NN_INPUT_DIM], [-1.2; NN_INPUT_DIM]]; 16];
        let cfg = WfoConfig { backtest_window_days: 5, prediction_window_days: 4, today_date: "2026-12-16".into(), model_kind: WfoModelKind::LinearGrid, only_value_bets: false, enable_skill_gate: false, ..Default::default() };
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let res = run_walk_forward(&races, &pit, &cfg, &dummy_trainer, &hooks).unwrap();
        for f in &res.folds {
            assert_eq!(f.bet_details.len(), f.bets);
            assert!((f.bet_details.iter().map(|b| b.profit_eur).sum::<f64>() - f.profit_eur).abs() < 1e-9);
        }
        assert!(res.folds.last().unwrap().t2_avg_aggio_pct.is_some());
    }

    /// Verifica che `FRANCIA|G|FR1` e `FRANCIA|T|FR1` siano addestrati separatamente senza modelli globali o di paese.
    #[test]
    fn test_wfo_separate_discipline_models_and_one_bet_per_race() {
        let mut races = Vec::new();
        let mut pit = Vec::new();
        let start = NaiveDate::from_ymd_opt(2026, 12, 1).unwrap();
        for d in 0..8 {
            let ds = (start + Duration::days(d)).format("%Y-%m-%d").to_string();
            for disc in [Discipline::Galoppo, Discipline::Trotto] {
                for rno in 0..2 {
                    races.push(HistoricalRaceRecord {
                        race_db_id: d * 10 + rno + if disc == Discipline::Trotto { 1000 } else { 0 },
                        meeting_date: ds.clone(), track_code: "FR1".into(), track_name: "Vincennes".into(),
                        discipline: disc, is_foreign: true, race_number: rno as u32 + 1,
                        prize_eur: Some(10000.0), distance_m: Some(2100), track_type: None, going: None, win_payout_eur: Some(2.6),
                        runners: vec![mk_runner("A", 1, Some(2.6), Some(2.6), false, Some(1)), mk_runner("B", 2, Some(1.45), Some(1.45), false, Some(2))],
                    });
                    pit.push(vec![[1.1; NN_INPUT_DIM], [-1.1; NN_INPUT_DIM]]);
                }
            }
        }
        let calls = std::cell::Cell::new(0usize);
        let trainer = |_: &[Vec<[f32; NN_INPUT_DIM]>], _: &[Option<usize>], _: &[Vec<f32>], _: &[f32], _: Option<WfoValData<'_>>, init: Option<&NeuralWeights>, linear_only: bool, _: u32, _: f32, _: &dyn Fn(u32, u32) -> bool| {
            assert!(init.is_none(), "Nessun warm-start da modelli parent");
            assert!(linear_only, "Sotto 40 gare fit deve selezionare Lin16");
            calls.set(calls.get() + 1);
            (NeuralWeights::init_linear_only(), "mock-gpu".into())
        };
        let idxs: Vec<usize> = (0..races.len()).collect();
        let cfg = WfoConfig { model_kind: WfoModelKind::NeuralGpu, nn_epochs: 10, enable_skill_gate: false, ..Default::default() };
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let (params, _, ok) = optimize_on_train(&idxs, &HashMap::new(), &HashMap::new(), None, T2PlaceVig::default(), &races, &pit, &cfg, None, &trainer, "test", 0, 20, 20, &hooks);
        assert!(ok);
        assert_eq!(calls.get(), 2, "Deve addestrare un modello per FRANCIA|G|FR1 e uno per FRANCIA|T|FR1");
        assert!(params.neural_weights.is_none() && params.neural_weights_trotto.is_none());
        assert!(params.segment_models.is_empty());
        assert_eq!(params.track_models.len(), 2);

        let sel = select_bets_for_race(&[0.50, 0.45], &[Some(3.0), Some(2.8)], 15.0, &ModelParams { min_edge_pct: 5.0, min_prob: 0.1, min_odds: 1.5, max_odds: 10.0, max_race_aggio_pct: 25.0, max_bets_per_race: 1, ..Default::default() }, true);
        assert_eq!(sel, vec![0], "Con max_bets_per_race=1 deve scegliere solo il cavallo con edge più alto");
    }

    /// Verifica l'addestramento esclusivo per ippodromo (`>= 5` gare fit), zero fallback su ippodromi piccoli
    /// e l'uguaglianza algebrica esatta tra somma degli ippodromi, Paese/Disciplina e Fold.
    #[test]
    fn test_wfo_separate_country_discipline_models_and_stats() {
        let mut races = Vec::new();
        let mut pit = Vec::new();
        let start = NaiveDate::from_ymd_opt(2026, 11, 1).unwrap();
        let mut id = 1i64;
        for d in 0..24 {
            let ds = (start + Duration::days(d)).format("%Y-%m-%d").to_string();
            for rno in 1..=3 {
                races.push(HistoricalRaceRecord {
                    race_db_id: id, meeting_date: ds.clone(), track_code: "FRV".into(), track_name: "Longchamp".into(),
                    discipline: Discipline::Galoppo, is_foreign: true, race_number: rno, prize_eur: Some(12000.0),
                    distance_m: Some(1600), track_type: None, going: Some("Good".into()), win_payout_eur: Some(2.5),
                    runners: vec![mk_runner("A", 1, Some(2.5), Some(2.5), false, Some(1)), mk_runner("B", 2, Some(1.5), Some(1.5), false, Some(2))],
                });
                pit.push(vec![[1.0; NN_INPUT_DIM], [-1.0; NN_INPUT_DIM]]);
                id += 1;

                races.push(HistoricalRaceRecord {
                    race_db_id: id, meeting_date: ds.clone(), track_code: "IT1".into(), track_name: "Milano".into(),
                    discipline: Discipline::Trotto, is_foreign: false, race_number: rno, prize_eur: Some(9000.0),
                    distance_m: Some(1600), track_type: None, going: None, win_payout_eur: Some(2.4),
                    runners: vec![mk_runner("C", 1, Some(2.4), Some(2.4), false, Some(1)), mk_runner("D", 2, Some(1.55), Some(1.55), false, Some(2))],
                });
                pit.push(vec![[0.9; NN_INPUT_DIM], [-0.9; NN_INPUT_DIM]]);
                id += 1;
            }
            if d % 5 == 0 {
                races.push(HistoricalRaceRecord {
                    race_db_id: id, meeting_date: ds.clone(), track_code: "GB1".into(), track_name: "Tiny".into(),
                    discipline: Discipline::Galoppo, is_foreign: true, race_number: 9, prize_eur: Some(5000.0),
                    distance_m: Some(1400), track_type: None, going: None, win_payout_eur: Some(2.4),
                    runners: vec![mk_runner("E", 1, Some(2.4), Some(2.4), false, Some(1)), mk_runner("F", 2, Some(1.55), Some(1.55), false, Some(2))],
                });
                pit.push(vec![[0.8; NN_INPUT_DIM], [-0.8; NN_INPUT_DIM]]);
                id += 1;
            }
        }
        let cfg = WfoConfig {
            backtest_window_days: 18,
            prediction_window_days: 6,
            today_date: "2026-11-24".into(),
            model_kind: WfoModelKind::NeuralGpu,
            nn_epochs: 10,
            max_bets_per_race: 2,
            enable_skill_gate: false,
            ..Default::default()
        };
        let trainer = |_: &[Vec<[f32; NN_INPUT_DIM]>], _: &[Option<usize>], _: &[Vec<f32>], _: &[f32], _: Option<WfoValData<'_>>, init: Option<&NeuralWeights>, _: bool, _: u32, _: f32, _: &dyn Fn(u32, u32) -> bool| {
            assert!(init.is_none());
            (NeuralWeights::init_deterministic(), "mock-gpu".into())
        };
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let res = run_walk_forward(&races, &pit, &cfg, &trainer, &hooks).unwrap();
        let fold = &res.folds[0];
        assert!(fold.params.segment_models.is_empty());
        assert!(fold.params.neural_weights.is_none() && fold.params.neural_weights_trotto.is_none());
        assert!(fold.params.has_track_model("FRANCIA", Discipline::Galoppo, "FRV"));
        assert!(fold.params.has_track_model("ITALIA", Discipline::Trotto, "IT1"));
        assert!(!fold.params.has_track_model("REGNO UNITO", Discipline::Galoppo, "GB1"));

        let gb_seg = fold.segment_stats.iter().find(|s| s.discipline == Discipline::Galoppo && s.country != "FRANCIA").unwrap();
        assert_eq!(gb_seg.bets, 0, "Ippodromo non addestrato non deve emettere puntate");
        assert_eq!(gb_seg.tracks[0].model_label, "Non addestrato");
        assert!(gb_seg.model_label.starts_with("Somma 0/1"));

        assert_eq!(fold.segment_stats.iter().map(|s| s.bets).sum::<usize>(), fold.bets);
        assert!((fold.segment_stats.iter().map(|s| s.profit_eur).sum::<f64>() - fold.profit_eur).abs() < 1e-9);
        assert_eq!(res.segment_raws.values().map(|s| s.bet_outcomes.len()).sum::<usize>(), res.bet_outcomes.len());
    }

    /// Verifica che `max_bets_per_race = 3` consenta più puntate nella stessa corsa e popoli `equity_shape_score`.
    #[test]
    fn test_wfo_allows_multiple_bets_per_race_and_shape_score() {
        let mut races = Vec::new();
        let mut pit = Vec::new();
        let start = NaiveDate::from_ymd_opt(2026, 12, 1).unwrap();
        for d in 0..16 {
            let ds = (start + Duration::days(d)).format("%Y-%m-%d").to_string();
            races.push(HistoricalRaceRecord {
                race_db_id: d, meeting_date: ds, track_code: "FRV".into(), track_name: "Vincennes".into(),
                discipline: Discipline::Trotto, is_foreign: true, race_number: 1, prize_eur: Some(12000.0),
                distance_m: Some(2100), track_type: None, going: None, win_payout_eur: Some(3.2),
                runners: vec![
                    mk_runner("A", 1, Some(3.2), Some(3.2), false, Some(1)),
                    mk_runner("B", 2, Some(3.2), Some(3.2), false, Some(2)),
                    mk_runner("C", 3, Some(3.2), Some(3.2), false, Some(3)),
                    mk_runner("D", 4, Some(3.2), Some(3.2), false, Some(4)),
                ],
            });
            pit.push(vec![
                [1.4; NN_INPUT_DIM],
                [1.3; NN_INPUT_DIM],
                [-1.4; NN_INPUT_DIM],
                [-1.3; NN_INPUT_DIM],
            ]);
        }
        let cfg = WfoConfig {
            backtest_window_days: 6,
            prediction_window_days: 5,
            today_date: "2026-12-16".into(),
            model_kind: WfoModelKind::LinearGrid,
            max_bets_per_race: 3,
            only_value_bets: true,
            enable_skill_gate: false,
            ..Default::default()
        };
        let p = ModelParams {
            min_edge_pct: 2.0,
            min_prob: 0.15,
            min_odds: 1.5,
            max_odds: 10.0,
            max_race_aggio_pct: 50.0,
            max_bets_per_race: 3,
            ..Default::default()
        };
        let sel = select_bets_for_race(&[0.36, 0.35, 0.15, 0.14], &[Some(3.2); 4], 25.0, &p, true);
        assert_eq!(sel.len(), 2, "Deve consentire entrambe le selezioni positive sulla stessa corsa");
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let res = run_walk_forward(&races, &pit, &cfg, &dummy_trainer, &hooks).unwrap();
        assert!(!res.folds.is_empty());
        assert!(res.folds[0].equity_shape_score.is_finite());
        assert!(res.folds[0].equity_shape_score >= -1.0 && res.folds[0].equity_shape_score <= 1.0);
    }

    /// Verifica che ogni ippodromo (`>= 5` gare fit) riceva un modello indipendente (`init = None`) con
    /// pesi diversi tra ippodromi e tra fold, `segment_models` vuoto e `FRANCIA|T` somma algebrica esatta.
    #[test]
    fn test_wfo_separate_track_models_distinct_weights_per_track_and_fold() {
        let mut races = Vec::new();
        let mut pit = Vec::new();
        let start = NaiveDate::from_ymd_opt(2026, 11, 1).unwrap();
        let mut id = 1i64;
        for d in 0..30 {
            let ds = (start + Duration::days(d)).format("%Y-%m-%d").to_string();
            for (tc, tn, win_odds) in [("FR2", "Vincennes", 2.6), ("FR3", "Enghien", 2.8)] {
                for rno in 1..=2 {
                    races.push(HistoricalRaceRecord {
                        race_db_id: id, meeting_date: ds.clone(), track_code: tc.into(), track_name: tn.into(),
                        discipline: Discipline::Trotto, is_foreign: true, race_number: rno,
                        prize_eur: Some(12000.0), distance_m: Some(2100), track_type: None, going: None, win_payout_eur: Some(win_odds),
                        runners: vec![
                            mk_runner("A", 1, Some(win_odds), Some(win_odds), false, Some(1)),
                            mk_runner("B", 2, Some(1.45), Some(1.45), false, Some(2)),
                        ],
                    });
                    pit.push(vec![[1.1; NN_INPUT_DIM], [-1.1; NN_INPUT_DIM]]);
                    id += 1;
                }
            }
        }
        let seq = std::cell::Cell::new(0u32);
        let trainer = |xs: &[Vec<[f32; NN_INPUT_DIM]>], _: &[Option<usize>], _: &[Vec<f32>], _: &[f32], _: Option<WfoValData<'_>>, init: Option<&NeuralWeights>, _: bool, _: u32, _: f32, _: &dyn Fn(u32, u32) -> bool| {
            assert!(init.is_none(), "Ogni ippodromo deve essere addestrato senza warm-start da parent");
            let n = seq.get() + 1;
            seq.set(n);
            let mut w = NeuralWeights::init_deterministic();
            let bump = (n as f32) * 0.013 + (xs.len() as f32) * 0.001;
            w.weights[0] += bump;
            let skip_idx = w.weights.len() - NN_INPUT_DIM;
            w.weights[skip_idx] += bump;
            (w, "mock-gpu".into())
        };
        let cfg = WfoConfig {
            backtest_window_days: 18,
            prediction_window_days: 6,
            today_date: "2026-11-30".into(),
            model_kind: WfoModelKind::NeuralGpu,
            nn_epochs: 20,
            only_value_bets: false,
            enable_skill_gate: false,
            ..Default::default()
        };
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let res = run_walk_forward(&races, &pit, &cfg, &trainer, &hooks).unwrap();
        assert!(res.folds.len() >= 2);

        let f0 = &res.folds[0];
        let f1 = &res.folds[1];
        assert!(f0.params.segment_models.is_empty() && f1.params.segment_models.is_empty());
        assert!(f0.params.neural_weights.is_none() && f0.params.neural_weights_trotto.is_none());
        let k_fr2 = track_segment_key("FRANCIA", Discipline::Trotto, "FR2");
        let k_fr3 = track_segment_key("FRANCIA", Discipline::Trotto, "FR3");
        let m0_fr2 = f0.params.track_models.get(&k_fr2).expect("FR2 fold 0");
        let m0_fr3 = f0.params.track_models.get(&k_fr3).expect("FR3 fold 0");
        let m1_fr2 = f1.params.track_models.get(&k_fr2).expect("FR2 fold 1");
        assert!(m0_fr2.has_neural && m0_fr3.has_neural && m1_fr2.has_neural);
        assert_eq!(m0_fr2.model_label, "Lin16 Ippodromo");
        assert_ne!(m0_fr2.weight_hash, m0_fr3.weight_hash, "Ippodromi diversi devono avere pesi diversi");
        assert_ne!(m0_fr2.weight_hash, m1_fr2.weight_hash, "Fold diversi devono avere pesi diversi");
        assert!(m0_fr2.neural_weights.is_none(), "I fold storici devono alleggerire i vettori pesi track");
        assert_eq!(m0_fr2.skip_weights.len(), NN_INPUT_DIM, "I 16 pesi skip compatti devono restare disponibili nei fold storici");
        assert_ne!(m0_fr2.skip_weights, m0_fr3.skip_weights, "I pesi skip tra ippodromi devono essere diversi");
        assert_ne!(m0_fr2.skip_weights, m1_fr2.skip_weights, "I pesi skip tra fold devono essere diversi");
        assert!(res.recommended_today_params.track_models.get(&k_fr2).unwrap().neural_weights.is_some(), "Il modello live deve conservare tutti i pesi track");

        let fr_seg = f0.segment_stats.iter().find(|s| s.country == "FRANCIA" && s.discipline == Discipline::Trotto).unwrap();
        assert_eq!(fr_seg.model_label, "Somma 2/2 ipp.");
        assert_eq!(fr_seg.tracks.len(), 2);
        assert_eq!(fr_seg.tracks.iter().map(|t| t.bets).sum::<usize>(), fr_seg.bets);
        assert!((fr_seg.tracks.iter().map(|t| t.profit_eur).sum::<f64>() - fr_seg.profit_eur).abs() < 1e-9);
        assert!((fr_seg.tracks.iter().map(|t| t.expected_profit_eur).sum::<f64>() - fr_seg.expected_profit_eur).abs() < 1e-9);
        assert!(f0.bet_details.iter().all(|b| b.model_used == "Lin16 Ippodromo"));
        assert_eq!(res.track_raws.values().map(|t| t.bet_outcomes.len()).sum::<usize>(), res.bet_outcomes.len());
    }

    /// Verifica che il Skill Gate metta in astensione (0 puntate) un ippodromo con calibrazione negativa.
    #[test]
    fn test_wfo_skill_gate_abstains_on_negative_cal() {
        let mut races = Vec::new();
        let mut pit = Vec::new();
        let start = NaiveDate::from_ymd_opt(2026, 11, 1).unwrap();
        for d in 0..24 {
            let ds = (start + Duration::days(d)).format("%Y-%m-%d").to_string();
            // Outsider vince sempre ma il modello favorisce il perdente -> calibrazione pessima
            races.push(HistoricalRaceRecord {
                race_db_id: d, meeting_date: ds, track_code: "IT1".into(), track_name: "Roma".into(),
                discipline: Discipline::Galoppo, is_foreign: false, race_number: 1, prize_eur: Some(8000.0),
                distance_m: Some(1600), track_type: None, going: None, win_payout_eur: Some(1.4),
                runners: vec![mk_runner("A", 1, Some(3.5), Some(3.5), false, Some(2)), mk_runner("B", 2, Some(1.4), Some(1.4), false, Some(1))],
            });
            pit.push(vec![[1.5; NN_INPUT_DIM], [-1.5; NN_INPUT_DIM]]);
        }
        let cfg = WfoConfig {
            backtest_window_days: 18,
            prediction_window_days: 6,
            today_date: "2026-11-24".into(),
            model_kind: WfoModelKind::LinearGrid,
            enable_skill_gate: true,
            ..Default::default()
        };
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let res = run_walk_forward(&races, &pit, &cfg, &dummy_trainer, &hooks).unwrap();
        let f0 = &res.folds[0];
        let it1 = f0.params.track_models.get(&track_segment_key("ITALIA", Discipline::Galoppo, "IT1")).unwrap();
        assert!(!it1.skill_passed);
        assert_eq!(it1.model_label, "Astensione (Skill)");
        assert_eq!(f0.bets, 0, "Un ippodromo che fallisce il Skill Gate non deve emettere puntate");
    }

    /// Verifica che la Blacklist OOS causale blocchi un ippodromo solo nei fold successivi a perdite `< -15%`.
    #[test]
    fn test_wfo_causal_blacklist_blocks_only_future_folds() {
        let mut races = Vec::new();
        let mut pit = Vec::new();
        let start = NaiveDate::from_ymd_opt(2026, 11, 1).unwrap();
        let mut id = 1i64;
        for d in 0..30 {
            let ds = (start + Duration::days(d)).format("%Y-%m-%d").to_string();
            for rno in 1..=2 {
                // Nei fold di test (d >= 10), A perde sempre -> ROI -100% sul fold 0, blacklist nel fold 2+
                let a_pos = if d < 10 { 1 } else { 2 };
                let b_pos = if d < 10 { 2 } else { 1 };
                races.push(HistoricalRaceRecord {
                    race_db_id: id, meeting_date: ds.clone(), track_code: "IT1".into(), track_name: "Roma".into(),
                    discipline: Discipline::Galoppo, is_foreign: false, race_number: rno, prize_eur: Some(8000.0),
                    distance_m: Some(1600), track_type: None, going: None, win_payout_eur: Some(2.4),
                    runners: vec![mk_runner("A", 1, Some(2.4), Some(2.4), false, Some(a_pos)), mk_runner("B", 2, Some(1.5), Some(1.5), false, Some(b_pos))],
                });
                pit.push(vec![[1.2; NN_INPUT_DIM], [-1.2; NN_INPUT_DIM]]);
                id += 1;
            }
        }
        let cfg = WfoConfig {
            backtest_window_days: 10,
            prediction_window_days: 6,
            today_date: "2026-11-30".into(),
            model_kind: WfoModelKind::LinearGrid,
            only_value_bets: false,
            enable_skill_gate: false,
            enable_causal_blacklist: true,
            ..Default::default()
        };
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let res = run_walk_forward(&races, &pit, &cfg, &dummy_trainer, &hooks).unwrap();
        assert!(res.folds[0].bets >= 10, "Fold #1 non deve ancora essere bloccato dalla blacklist");
        assert!(res.folds[0].profit_eur < 0.0);
        assert_eq!(res.folds[1].bets, 0, "Fold #2 deve essere bloccato da Blacklist OOS dopo Fold #1");
        let it1_f1 = res.folds[1].params.track_models.get(&track_segment_key("ITALIA", Discipline::Galoppo, "IT1")).unwrap();
        assert!(!it1_f1.skill_passed && it1_f1.model_label == "Blacklist OOS");
    }

    /// Verifica Fractional Kelly, mercato Piazzato e popolamento dei 10 decili `calibration_bins`.
    #[test]
    fn test_wfo_fractional_kelly_and_place_market_and_calibration_bins() {
        let mut races = Vec::new();
        let mut pit = Vec::new();
        let start = NaiveDate::from_ymd_opt(2026, 12, 1).unwrap();
        for d in 0..16 {
            let ds = (start + Duration::days(d)).format("%Y-%m-%d").to_string();
            let mut r1 = mk_runner("A", 1, Some(3.0), Some(3.0), false, Some(2));
            r1.actual_place_payout_eur = Some(1.65);
            races.push(HistoricalRaceRecord {
                race_db_id: d, meeting_date: ds, track_code: "FRV".into(), track_name: "Vincennes".into(),
                discipline: Discipline::Trotto, is_foreign: true, race_number: 1, prize_eur: Some(10000.0),
                distance_m: Some(2100), track_type: None, going: None, win_payout_eur: Some(2.5),
                runners: vec![
                    r1,
                    mk_runner("B", 2, Some(2.5), Some(2.5), false, Some(1)),
                    mk_runner("C", 3, Some(4.5), Some(4.5), false, Some(3)),
                    mk_runner("D", 4, Some(8.0), Some(8.0), false, Some(4)),
                ],
            });
            pit.push(vec![[1.3; NN_INPUT_DIM], [0.8; NN_INPUT_DIM], [-0.5; NN_INPUT_DIM], [-1.2; NN_INPUT_DIM]]);
        }
        let cfg = WfoConfig {
            backtest_window_days: 6,
            prediction_window_days: 5,
            today_date: "2026-12-16".into(),
            model_kind: WfoModelKind::LinearGrid,
            bet_market: BetMarketKind::Place,
            staking_mode: StakingMode::FractionalKelly,
            kelly_fraction: 0.15,
            only_value_bets: false,
            enable_skill_gate: false,
            ..Default::default()
        };
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let res = run_walk_forward(&races, &pit, &cfg, &dummy_trainer, &hooks).unwrap();
        assert_eq!(res.calibration_bins.len(), 10);
        assert!(res.calibration_bins.iter().map(|b| b.count).sum::<usize>() > 0);
        let sum_stake_folds: f64 = res.folds.iter().map(|f| f.stake_total_eur).sum();
        let sum_stake_bets: f64 = res.bet_outcomes.iter().map(|b| b.4).sum();
        assert!((sum_stake_folds - sum_stake_bets).abs() < 1e-9);
        assert!(res.folds.iter().flat_map(|f| &f.bet_details).all(|b| b.bet_market == BetMarketKind::Place));
    }

    /// Verifica che `min_fit_races = 40` escluda dall'addestramento gli ippodromi sotto soglia.
    #[test]
    fn test_wfo_min_fit_races_filters_small_tracks() {
        let races: Vec<_> = (0..20).map(|k| HistoricalRaceRecord {
            race_db_id: k, meeting_date: format!("2026-12-{:02}", (k % 20) + 1), track_code: "IT1".into(),
            track_name: "Roma".into(), discipline: Discipline::Galoppo, is_foreign: false,
            race_number: 1, prize_eur: Some(8000.0), distance_m: Some(1600), track_type: None, going: None,
            win_payout_eur: Some(2.4),
            runners: vec![mk_runner("A", 1, Some(2.4), Some(2.4), false, Some(1)), mk_runner("B", 2, Some(1.5), Some(1.5), false, Some(2))],
        }).collect();
        let pit = vec![vec![[1.1; NN_INPUT_DIM], [-1.1; NN_INPUT_DIM]]; 20];
        let idxs: Vec<usize> = (0..20).collect();
        let cfg = WfoConfig { model_kind: WfoModelKind::LinearGrid, min_fit_races: 40, enable_skill_gate: false, ..Default::default() };
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let (params, _, ok) = optimize_on_train(&idxs, &HashMap::new(), &HashMap::new(), None, T2PlaceVig::default(), &races, &pit, &cfg, None, &dummy_trainer, "test", 0, 10, 10, &hooks);
        assert!(ok);
        assert!(params.track_models.is_empty(), "Con 20 gare (< 40) nessun ippodromo deve essere addestrato");
    }

    /// Verifica che `select_bets_for_race` applichi i tetti superiori `max_prob` e `max_edge_pct`.
    #[test]
    fn test_wfo_max_prob_and_max_edge_caps() {
        let p = ModelParams {
            min_edge_pct: 5.0,
            max_edge_pct: 40.0,
            min_prob: 0.10,
            max_prob: 0.45,
            min_odds: 1.5,
            max_odds: 10.0,
            max_race_aggio_pct: 50.0,
            max_bets_per_race: 3,
            ..Default::default()
        };
        // #0 prob 0.55 (> max_prob), #1 edge +60% (> max_edge_pct), #2 prob 0.30 & q=4.0 -> edge +20% OK
        let sel = select_bets_for_race(&[0.55, 0.20, 0.30], &[Some(2.2), Some(8.0), Some(4.0)], 15.0, &p, true);
        assert_eq!(sel, vec![2]);
    }

    /// Verifica la stima causale `t-2` separata Italia/Estero dell'aggio Place e il filtro `only_real_place_payouts`.
    #[test]
    fn test_wfo_place_t2_vig_and_native_place_calibration() {
        let mut t2 = Vec::new();
        for i in 0..20 {
            let mut r1 = mk_runner("A", 1, Some(2.4), Some(2.4), false, Some(1));
            r1.actual_place_payout_eur = Some(1.30);
            let mut r2 = mk_runner("B", 2, Some(3.5), Some(3.5), false, Some(2));
            r2.actual_place_payout_eur = Some(1.55);
            t2.push(HistoricalRaceRecord {
                race_db_id: i, meeting_date: "2026-11-01".into(), track_code: "IT1".into(), track_name: "Roma".into(),
                discipline: Discipline::Galoppo, is_foreign: false, race_number: i as u32 + 1,
                prize_eur: Some(8000.0), distance_m: Some(1600), track_type: None, going: None, win_payout_eur: Some(2.4),
                runners: vec![r1, r2, mk_runner("C", 3, Some(4.5), Some(4.5), false, Some(3)), mk_runner("D", 4, Some(8.0), Some(8.0), false, Some(4))],
            });
            let mut f1 = mk_runner("E", 1, Some(2.4), Some(2.4), false, Some(1));
            f1.actual_place_payout_eur = Some(1.45);
            let mut f2 = mk_runner("F", 2, Some(3.5), Some(3.5), false, Some(2));
            f2.actual_place_payout_eur = Some(1.75);
            t2.push(HistoricalRaceRecord {
                race_db_id: 100 + i, meeting_date: "2026-11-01".into(), track_code: "FR1".into(), track_name: "Vincennes".into(),
                discipline: Discipline::Trotto, is_foreign: true, race_number: i as u32 + 1,
                prize_eur: Some(10000.0), distance_m: Some(2100), track_type: None, going: None, win_payout_eur: Some(2.4),
                runners: vec![f1, f2, mk_runner("G", 3, Some(4.5), Some(4.5), false, Some(3)), mk_runner("H", 4, Some(8.0), Some(8.0), false, Some(4))],
            });
        }
        let idxs: Vec<usize> = (0..t2.len()).collect();
        let vig = compute_t2_place_vig(&idxs, &t2, true);
        assert!((1.08..=1.50).contains(&vig.it_s2), "it_s2 atteso in [1.08, 1.50], ottenuto {}", vig.it_s2);
        assert!((1.08..=1.50).contains(&vig.foreign_s2), "foreign_s2 atteso in [1.08, 1.50], ottenuto {}", vig.foreign_s2);
        assert!(vig.it_s2 > vig.foreign_s2, "Italia (payout più bassi) deve avere vig stimata maggiore dell'estero");
        assert!((vig.it_s3 - 1.24).abs() < 1e-9);
        assert!((vig.foreign_s3 - 1.14).abs() < 1e-9);

        // Con only_real_place_payouts=true, corse senza actual_place_payout_eur sui piazzati generano 0 puntate
        let start = NaiveDate::from_ymd_opt(2026, 12, 1).unwrap();
        let races: Vec<_> = (0..16).map(|d| HistoricalRaceRecord {
            race_db_id: d, meeting_date: (start + Duration::days(d)).format("%Y-%m-%d").to_string(),
            track_code: "SE1".into(), track_name: "Solvalla".into(), discipline: Discipline::Trotto, is_foreign: true,
            race_number: 1, prize_eur: Some(10000.0), distance_m: Some(2100), track_type: None, going: None, win_payout_eur: Some(2.5),
            runners: vec![
                mk_runner("A", 1, Some(3.0), Some(3.0), false, Some(2)),
                mk_runner("B", 2, Some(2.5), Some(2.5), false, Some(1)),
                mk_runner("C", 3, Some(4.5), Some(4.5), false, Some(3)),
                mk_runner("D", 4, Some(8.0), Some(8.0), false, Some(4)),
            ],
        }).collect();
        let pit = vec![vec![[1.2; NN_INPUT_DIM], [0.8; NN_INPUT_DIM], [-0.5; NN_INPUT_DIM], [-1.2; NN_INPUT_DIM]]; 16];
        let cfg = WfoConfig {
            backtest_window_days: 6, prediction_window_days: 5, today_date: "2026-12-16".into(),
            model_kind: WfoModelKind::LinearGrid, bet_market: BetMarketKind::Place,
            only_real_place_payouts: true, only_value_bets: false, enable_skill_gate: false, ..Default::default()
        };
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let res = run_walk_forward(&races, &pit, &cfg, &dummy_trainer, &hooks).unwrap();
        assert_eq!(res.bet_outcomes.len(), 0, "Con only_real_place_payouts=true deve saltare corse senza payout ufficiali");
    }
}
