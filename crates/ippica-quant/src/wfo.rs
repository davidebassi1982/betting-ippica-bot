//! Motore Walk-Forward Optimization (WFO) con rete Self-Attention residua ancorata al mercato,
//! addestramento **esclusivo per singolo ippodromo** per ogni fold, fit shape-aware e multi-bet.
//! I livelli `Paese/Disciplina`, `Fold` e `Complessivo` sono esclusivamente la somma algebrica degli ippodromi.

use anyhow::{bail, Result};
use chrono::{Duration, NaiveDate};
use ippica_contracts::{
    apply_market_residual, blend_residual_market_probs, compute_equity_shape_metrics,
    compute_wfo_windows, country_from_track_code, de_vig_odds, neural_weights_fingerprint,
    parse_iso_date, segment_key, softmax, track_segment_key, Discipline, HistoricalRaceRecord,
    ModelParams, NeuralWeights, SegmentModelParams, WfoConfig, WfoFoldBetDetail, WfoFoldSummary,
    WfoModelKind, WfoSegmentSummary, NN_INPUT_DIM,
};
use std::collections::{BTreeMap, HashMap};

/// Callback per addestrare la rete neurale residua con `base_logits`, pesi `t-2`, warm-start opzionale, progresso, pausa e stop.
pub type NnTrainerFn<'a> = &'a dyn Fn(
    &[Vec<[f32; NN_INPUT_DIM]>],
    &[Option<usize>],
    &[Vec<f32>],
    &[f32],
    Option<&NeuralWeights>,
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
    pub bet_outcomes: Vec<(f64, f64, bool, f64)>,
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
    pub bet_outcomes: Vec<(f64, f64, bool, f64)>,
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
    pub bet_outcomes: Vec<(f64, f64, bool, f64)>,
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
}

/// Record precalcolato per velocizzare calibrazione temperatura/mercato e griglia soglie su `cal_idx`.
struct CachedCalRace {
    res_logits: Vec<f64>,
    odds: Vec<Option<f64>>,
    market_probs: Option<Vec<f64>>,
    aggio_pct: f64,
    winner_pos: Option<usize>,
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

/// Costruisce il vettore PIT 12D, le quote valide e le probabilità di mercato de-vigate per una corsa.
fn build_nn_race_features(
    race: &HistoricalRaceRecord,
    feats: &[[f64; NN_INPUT_DIM]],
    use_tote_if_missing: bool,
) -> (Vec<usize>, Vec<[f32; NN_INPUT_DIM]>, Vec<Option<f64>>, Option<Vec<f64>>) {
    let active_idx: Vec<usize> = race.runners.iter().enumerate().filter(|(_, r)| !r.is_scratched).map(|(i, _)| i).collect();
    let (odds, market_probs, _) = usable_race_market(race, &active_idx, use_tote_if_missing);
    let nn_feats = active_idx
        .iter()
        .map(|&idx| {
            let f = feats.get(idx).copied().unwrap_or([0.0; NN_INPUT_DIM]);
            [
                f[0] as f32, f[1] as f32, f[2] as f32, f[3] as f32,
                f[4] as f32, f[5] as f32, f[6] as f32, f[7] as f32,
                f[8] as f32, f[9] as f32, f[10] as f32, f[11] as f32,
            ]
        })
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
            .map(|&idx| {
                let f = feats.get(idx).copied().unwrap_or([0.0; NN_INPUT_DIM]);
                [
                    f[0] as f32, f[1] as f32, f[2] as f32, f[3] as f32,
                    f[4] as f32, f[5] as f32, f[6] as f32, f[7] as f32,
                    f[8] as f32, f[9] as f32, f[10] as f32, f[11] as f32,
                ]
            })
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

/// Seleziona al massimo `max_bets_per_race` cavalli ammissibili ordinati per edge decrescente.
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
    let mut cands: Vec<(usize, f64)> = (0..pf.len())
        .filter_map(|k| {
            let q = odds[k].filter(|&v| v > 1.0 && v >= p.min_odds && v <= p.max_odds)?;
            let edge = (pf[k] * q - 1.0) * 100.0;
            (pf[k] >= p.min_prob && edge >= p.min_edge_pct).then_some((k, edge))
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
            CachedCalRace {
                res_logits,
                odds,
                market_probs,
                aggio_pct,
                winner_pos,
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

/// Calibra temperatura e peso residuo su `cal_cache` entro `max_market_weight`, garantendo almeno 5 bet operative.
fn calibrate_temp_and_market_cached(
    cal_cache: &[CachedCalRace],
    mut base: ModelParams,
    cfg: &WfoConfig,
    prev_params: Option<&ModelParams>,
    is_nn: bool,
) -> ModelParams {
    let cap = cfg.max_market_weight.clamp(0.0, 0.95);
    let mut wm_candidates: Vec<f64> = [0.0, 0.15, 0.30, 0.45, 0.60, 0.70, 0.80, 0.90]
        .into_iter()
        .filter(|&wm| wm <= cap + 1e-9)
        .collect();
    if wm_candidates.iter().all(|&wm| (wm - cap).abs() > 1e-6) {
        wm_candidates.push(cap);
    }
    let (ref_temp, ref_wm) = (
        prev_params.map(|p| p.softmax_temp).unwrap_or(1.0),
        prev_params.map(|p| p.market_weight).unwrap_or(0.0).min(cap),
    );
    let max_bpr = cfg.max_bets_per_race.clamp(1, 10);
    let mut best_active: Option<(f64, (f64, f64))> = None;
    let mut best_any: Option<(f64, (f64, f64))> = None;
    for &temp in &[0.60, 0.85, 1.0, 1.25, 1.50, 2.0] {
        for &wm in &wm_candidates {
            let (mut brier, mut ll, mut w_sum, mut nb) = (0.0, 0.0, 0.0, 0usize);
            let mut probe = base.clone();
            probe.min_edge_pct = 3.0;
            probe.min_prob = 0.08;
            probe.min_odds = 1.8;
            probe.max_odds = 15.0;
            probe.max_race_aggio_pct = 55.0;
            probe.max_bets_per_race = max_bpr;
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
                if cfg.only_value_bets {
                    nb += select_bets_for_race(&pf, &cr.odds, cr.aggio_pct, &probe, true).len();
                } else {
                    nb += 1;
                }
            }
            if w_sum <= 1e-9 { continue; }
            let reg = 0.004 * ((temp - ref_temp).powi(2) + (wm - ref_wm).powi(2));
            let score = (ll / w_sum) + 0.5 * (brier / w_sum) + reg;
            if best_any.map(|b| score < b.0).unwrap_or(true) {
                best_any = Some((score, (temp, wm)));
            }
            if (!cfg.only_value_bets || nb >= 5) && best_active.map(|b| score < b.0).unwrap_or(true) {
                best_active = Some((score, (temp, wm)));
            }
        }
    }
    let best_pair = best_active
        .or(best_any)
        .map(|x| x.1)
        .unwrap_or((base.softmax_temp, base.market_weight.min(cap)));
    base.softmax_temp = best_pair.0;
    base.market_weight = best_pair.1;
    base
}

/// Ottimizza la griglia completa di soglie su `cal_cache` con multi-bet e obiettivo shape-aware (`R²` + Ulcer Index).
fn optimize_thresholds_cached(
    cal_cache: &[CachedCalRace],
    has_disjoint_cal: bool,
    mut base: ModelParams,
    cfg: &WfoConfig,
    prev_params: Option<&ModelParams>,
    is_nn: bool,
    min_bets: usize,
) -> (ModelParams, f64) {
    let fallback = prev_params
        .map(|p| (p.min_edge_pct, p.min_prob, p.min_odds, p.max_odds, p.max_race_aggio_pct))
        .unwrap_or((6.0, 0.14, 2.0, 10.0, 28.0));
    let max_bpr = cfg.max_bets_per_race.clamp(1, 10);
    base.max_bets_per_race = max_bpr;
    if !has_disjoint_cal || cal_cache.is_empty() {
        base.min_edge_pct = fallback.0;
        base.min_prob = fallback.1;
        base.min_odds = fallback.2;
        base.max_odds = fallback.3;
        base.max_race_aggio_pct = fallback.4;
        return (base, 0.0);
    }

    let cal_probs: Vec<Vec<f64>> = cal_cache
        .iter()
        .map(|cr| probs_from_cached(cr, base.softmax_temp.max(0.1), base.market_weight.clamp(0.0, 1.0), is_nn))
        .collect();
    let cands_by_race: Vec<(f64, Vec<(f64, f64, f64, bool)>)> = cal_cache
        .iter()
        .zip(cal_probs.iter())
        .map(|(cr, pf)| {
            let mut cands: Vec<(f64, f64, f64, bool)> = (0..pf.len())
                .filter_map(|k| {
                    let q = cr.odds[k].filter(|&v| v > 1.0)?;
                    let edge = (pf[k] * q - 1.0) * 100.0;
                    Some((q, pf[k], edge, cr.winner_pos == Some(k)))
                })
                .collect();
            cands.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
            (cr.aggio_pct, cands)
        })
        .collect();

    let max_bpr_usize = max_bpr as usize;
    let mut bet_pls: Vec<f64> = Vec::with_capacity(cal_cache.len() * max_bpr_usize);
    let mut best_obj = f64::NEG_INFINITY;
    let mut best_shape = 0.0_f64;
    let mut best_t = None;
    for &max_agg in &[18.0, 22.0, 28.0, 55.0] {
        for &min_o in &[1.8, 2.3, 2.8] {
            for &max_o in &[6.5, 10.0, 15.0] {
                if max_o <= min_o + 1.0 { continue; }
                for &mp in &[0.08, 0.14, 0.20, 0.26] {
                    for &edge in &[3.0, 6.0, 10.0, 15.0, 20.0, 25.0] {
                        bet_pls.clear();
                        let (mut prof, mut exp_prof) = (0.0, 0.0);
                        for (agg, cands) in &cands_by_race {
                            if *agg > max_agg { continue; }
                            let mut taken = 0usize;
                            for &(q, prob, e, won) in cands {
                                if taken >= max_bpr_usize { break; }
                                if q >= min_o && q <= max_o && prob >= mp && e >= edge {
                                    let pl = if won { cfg.stake_eur * (q - 1.0) } else { -cfg.stake_eur };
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
    (base, best_shape)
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

/// Costruisce un `SegmentModelParams` completo di fingerprint pesi ed etichetta `model_label`.
fn to_segment_model_params(
    p: &ModelParams,
    neural_weights: Option<NeuralWeights>,
    fit_races: usize,
    cal_shape_score: f64,
    model_label: &str,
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
    let mut out = ModelParams {
        neural_weights: None,
        neural_weights_trotto: None,
        segment_models: BTreeMap::new(),
        track_models: BTreeMap::new(),
        max_bets_per_race: cfg.max_bets_per_race.clamp(1, 10),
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

    let default_prior = |max_bpr: u32| ModelParams {
        softmax_temp: 1.0,
        market_weight: 0.0,
        min_edge_pct: 6.0,
        min_prob: 0.14,
        min_odds: 2.0,
        max_odds: 10.0,
        max_race_aggio_pct: 28.0,
        max_bets_per_race: max_bpr,
        neural_weights: None,
        neural_weights_trotto: None,
        segment_models: BTreeMap::new(),
        track_models: BTreeMap::new(),
        ..ModelParams::default()
    };
    let max_bpr = cfg.max_bets_per_race.clamp(1, 10);
    let cap = cfg.max_market_weight.clamp(0.0, 0.95);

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
            .filter(|(_, e)| e.4.len() >= 5)
            .collect();
        if trk_datasets.is_empty() {
            return (out, "Rete Neurale GPU (nessun ippodromo idoneo ≥5 gare)".to_string(), true);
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
            let tag = format!("{track_name} ({})", disc.as_code());
            let cb_trk = mk_cb(tag, slot);
            let fit_cnt = tx_s.len();
            // Zero warm-start da modelli parent: ogni ippodromo è addestrato in modo indipendente (`init = None`)
            let (trk_w, d) = train_nn(&tx_s, &tw_s, &tb_s, &trw_s, None, trk_epochs, cfg.nn_learning_rate, &cb_trk);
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

            let (trk_tuned, trk_shape) = match cal_by_trk.get(&trk_k) {
                Some((ct_idx, ct_w)) if has_disjoint_cal && ct_idx.len() >= 4 => {
                    let trk_cal_cache = precompute_cal_races(ct_idx, ct_w, races, pit, &trk_base, cfg.use_tote_odds_if_missing);
                    let trk_cal = calibrate_temp_and_market_cached(&trk_cal_cache, trk_base, cfg, Some(&prior_ref), true);
                    optimize_thresholds_cached(&trk_cal_cache, true, trk_cal, cfg, Some(&prior_ref), true, 3)
                }
                _ => {
                    trk_base.softmax_temp = prior_ref.softmax_temp;
                    trk_base.market_weight = prior_ref.market_weight.min(cap);
                    trk_base.min_edge_pct = prior_ref.min_edge_pct;
                    trk_base.min_prob = prior_ref.min_prob;
                    trk_base.min_odds = prior_ref.min_odds;
                    trk_base.max_odds = prior_ref.max_odds;
                    trk_base.max_race_aggio_pct = prior_ref.max_race_aggio_pct;
                    (trk_base, 0.0)
                }
            };
            out.track_models.insert(
                trk_k,
                to_segment_model_params(&trk_tuned, Some(trk_w), fit_cnt, trk_shape, "SA12 Ippodromo"),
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
        if pairs.len() < 3 {
            continue;
        }
        let trk_fit_idx: Vec<usize> = pairs.iter().map(|x| x.0).collect();
        let trk_fit_w: Vec<f32> = pairs.iter().map(|x| x.1).collect();
        let prior_ref = prev_params
            .and_then(|pp| pp.resolve_track_model(country, *disc, track_code).map(|x| x.0))
            .unwrap_or_else(|| default_prior(max_bpr));
        let mut trk_base = fit_linear_grid(&trk_fit_idx, &trk_fit_w, races, pit, cfg, Some(&prior_ref), prior_ref.clone());
        trk_base.max_bets_per_race = max_bpr;
        let (trk_tuned, trk_shape) = match cal_by_trk.get(trk_k) {
            Some((ct_idx, ct_w)) if has_disjoint_cal && ct_idx.len() >= 4 => {
                let trk_cal_cache = precompute_cal_races(ct_idx, ct_w, races, pit, &trk_base, cfg.use_tote_odds_if_missing);
                let trk_cal = calibrate_temp_and_market_cached(&trk_cal_cache, trk_base, cfg, Some(&prior_ref), false);
                optimize_thresholds_cached(&trk_cal_cache, true, trk_cal, cfg, Some(&prior_ref), false, 3)
            }
            _ => {
                trk_base.softmax_temp = prior_ref.softmax_temp;
                trk_base.market_weight = prior_ref.market_weight.min(cap);
                trk_base.min_edge_pct = prior_ref.min_edge_pct;
                trk_base.min_prob = prior_ref.min_prob;
                trk_base.min_odds = prior_ref.min_odds;
                trk_base.max_odds = prior_ref.max_odds;
                trk_base.max_race_aggio_pct = prior_ref.max_race_aggio_pct;
                (trk_base, 0.0)
            }
        };
        out.track_models.insert(
            trk_k.clone(),
            to_segment_model_params(&trk_tuned, None, trk_fit_idx.len(), trk_shape, "Lin. Ippodromo"),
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
        bet_outcomes: Vec<(f64, f64, bool, f64)>,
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
        bet_outcomes: Vec<(f64, f64, bool, f64)>,
        oos_brier_sum: f64,
        oos_log_loss_sum: f64,
        oos_races: usize,
    }
    let mut overall_seg_map: BTreeMap<String, OverallSegAcc> = BTreeMap::new();
    let mut overall_trk_map: BTreeMap<String, OverallTrkAcc> = BTreeMap::new();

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

        let train_idx: Vec<usize> = race_dates.iter().filter(|x| x.1 >= train_start && x.1 <= train_end).map(|x| x.0).collect();
        let mut test_idx: Vec<usize> = race_dates.iter().filter(|x| x.1 >= test_start && x.1 <= eval_end).map(|x| x.0).collect();
        test_idx.sort_by(|&a, &b| {
            races[a]
                .meeting_date
                .cmp(&races[b].meeting_date)
                .then_with(|| races[a].race_number.cmp(&races[b].race_number))
                .then_with(|| races[a].race_db_id.cmp(&races[b].race_db_id))
        });

        let (params, dev, keep_going) = optimize_on_train(
            &train_idx, &t2_trk_aggio, &t2_seg_aggio, t2_global_aggio, races, pit, cfg,
            prev_params.as_ref(), train_nn, &fold_label, base_unit, units_per_fold, total_units, hooks,
        );
        if !dev.is_empty() { compute_device = dev; }
        if !keep_going { break; }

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
                None => (false, "Non addestrato".to_string()),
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
                test_races: 0, bets: 0, wins: 0, profit_eur: 0.0, expected_profit_eur: 0.0,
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
                // Ippodromo non addestrato: zero puntate e nessun fallback a Paese o Disciplina
                continue;
            };

            let active: Vec<usize> = race.runners.iter().enumerate().filter(|(_, r)| !r.is_scratched).map(|(i, _)| i).collect();
            let (_, pf, odds, aggio_pct) = score_race(race, &pit[ridx], &eff_params, cfg.use_tote_odds_if_missing);
            if let Some(w_pos) = active.iter().position(|&i| race.runners[i].actual_finish_pos == Some(1)) {
                let mut r_brier = 0.0_f64;
                for (k, &prob) in pf.iter().enumerate() {
                    let y = if k == w_pos { 1.0 } else { 0.0 };
                    r_brier += (prob - y).powi(2);
                }
                let r_ll = -pf[w_pos].clamp(1e-6, 1.0).ln();
                f_trk.brier_sum += r_brier; f_trk.ll_sum += r_ll; f_trk.prob_races += 1;
                o_trk.oos_brier_sum += r_brier; o_trk.oos_log_loss_sum += r_ll; o_trk.oos_races += 1;
            }

            for k in select_bets_for_race(&pf, &odds, aggio_pct, &eff_params, cfg.only_value_bets) {
                let Some(q) = odds[k].filter(|&v| v > 1.0) else { continue };
                let runner = &race.runners[active[k]];
                let won = runner.actual_finish_pos == Some(1);
                let pl = if won { cfg.stake_eur * (q - 1.0) } else { -cfg.stake_eur };
                let expected_pl = cfg.stake_eur * (pf[k] * q - 1.0);
                f_bet_pls.push(pl);
                fold_seg_bet_pls.entry(seg_k.clone()).or_default().push(pl);
                bet_outcomes.push((pl, expected_pl, won, q));

                f_trk.bets += 1; if won { f_trk.wins += 1; }
                f_trk.profit_eur += pl; f_trk.expected_profit_eur += expected_pl; f_trk.bet_pls.push(pl);

                o_trk.bet_outcomes.push((pl, expected_pl, won, q));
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
                o_seg.bet_outcomes.push((pl, expected_pl, won, q));

                f_bet_details.push(WfoFoldBetDetail {
                    race_date: race.meeting_date.clone(),
                    track_code: race.track_code.clone(),
                    track_name: race.track_name.clone(),
                    country: country.clone(),
                    discipline: race.discipline,
                    race_number: race.race_number,
                    horse_name: runner.horse_name.clone(),
                    saddle_number: runner.saddle_number,
                    odds: q,
                    prob_win_pct: pf[k] * 100.0,
                    edge_pct: (pf[k] * q - 1.0) * 100.0,
                    stake_eur: cfg.stake_eur,
                    expected_profit_eur: expected_pl,
                    profit_eur: pl,
                    won,
                    actual_finish_pos: runner.actual_finish_pos,
                    model_used: model_used.clone(),
                });
            }
        }

        // Aggregazione strettamente algebrica di Fold e Paese/Disciplina a partire dai soli ippodromi
        let (mut fb, mut fll, mut fc) = (0.0, 0.0, 0usize);
        let (mut f_prof, mut f_exp_prof, mut f_bets, mut f_wins) = (0.0, 0.0, 0usize, 0usize);
        for (trk_k, f_trk) in &fold_trk_map {
            fb += f_trk.brier_sum;
            fll += f_trk.ll_sum;
            fc += f_trk.prob_races;
            f_prof += f_trk.profit_eur;
            f_exp_prof += f_trk.expected_profit_eur;
            f_bets += f_trk.bets;
            f_wins += f_trk.wins;
            if let Some(o_trk) = overall_trk_map.get_mut(trk_k) {
                o_trk.train_races += f_trk.train_races;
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
            let s_tot = a.bets as f64 * cfg.stake_eur;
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
        let stake_tot = f_bets as f64 * cfg.stake_eur;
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
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ippica_contracts::HistoricalRunnerRecord;

    /// Helper sintetico per creare un partente di test 12D.
    fn mk_runner(id: &str, saddle: u32, q_pre: Option<f64>, q_tote: Option<f64>, scr: bool, pos: Option<u32>) -> HistoricalRunnerRecord {
        HistoricalRunnerRecord {
            horse_id: id.into(), horse_name: id.into(), saddle_number: Some(saddle), draw_stall: Some(saddle),
            is_scratched: scr, entry_distance_m: None, weight_kg: Some(57.0), rating_current: Some(75.0),
            odds_pre_race: q_pre, actual_tote_odds: q_tote, actual_finish_pos: pos,
            actual_time_or_margin: None, driver_jockey_key: None, trainer_key: None,
            recent_form_code: None, age: Some(4), sex: Some("c".into()), equipment: None,
        }
    }

    /// Verifica che i fold partano dal 1° giorno di dati e avanzino fino alla finestra odierna.
    #[test]
    fn test_wfo_reaches_today_window() {
        let start = NaiveDate::from_ymd_opt(2026, 12, 10).unwrap();
        let races: Vec<_> = (0..18).map(|d| HistoricalRaceRecord {
            race_db_id: d, meeting_date: (start + Duration::days(d)).format("%Y-%m-%d").to_string(),
            track_code: "IT1".into(), track_name: "Roma".into(), discipline: Discipline::Galoppo,
            is_foreign: false, race_number: 1, prize_eur: Some(8000.0), distance_m: Some(1600),
            going: Some("Buono".into()), win_payout_eur: Some(2.4),
            runners: vec![mk_runner("A", 1, Some(2.4), Some(2.4), false, Some(1)), mk_runner("B", 2, Some(1.5), Some(1.5), false, Some(2))],
        }).collect();
        let pit = vec![vec![[1.0; NN_INPUT_DIM], [-1.0; NN_INPUT_DIM]]; 18];
        let cfg = WfoConfig { backtest_window_days: 5, prediction_window_days: 4, today_date: "2026-12-27".into(), model_kind: WfoModelKind::LinearGrid, ..Default::default() };
        let dummy = |_: &[Vec<[f32; NN_INPUT_DIM]>], _: &[Option<usize>], _: &[Vec<f32>], _: &[f32], _: Option<&NeuralWeights>, _: u32, _: f32, _: &dyn Fn(u32, u32) -> bool| (NeuralWeights::init_deterministic(), "dummy".into());
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let res = run_walk_forward(&races, &pit, &cfg, &dummy, &hooks).unwrap();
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
            going: Some("Buono".into()), win_payout_eur: Some(2.4),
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
        let cfg = WfoConfig { backtest_window_days: 5, prediction_window_days: 4, today_date: "2026-12-27".into(), model_kind: WfoModelKind::LinearGrid, ..Default::default() };
        let dummy = |_: &[Vec<[f32; NN_INPUT_DIM]>], _: &[Option<usize>], _: &[Vec<f32>], _: &[f32], _: Option<&NeuralWeights>, _: u32, _: f32, _: &dyn Fn(u32, u32) -> bool| (NeuralWeights::init_deterministic(), "dummy".into());
        let res = run_walk_forward(&races, &pit, &cfg, &dummy, &hooks).unwrap();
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
                    distance_m: Some(1600), going: Some("Buono".into()), win_payout_eur: Some(2.2),
                    runners: vec![
                        mk_runner("A", 1, Some(2.2), Some(2.2), false, Some(if a_wins { 1 } else { 2 })),
                        mk_runner("B", 2, Some(1.55), Some(1.55), false, Some(if a_wins { 2 } else { 1 })),
                    ],
                });
                pit.push(if a_wins { vec![[1.0; NN_INPUT_DIM], [-1.0; NN_INPUT_DIM]] } else { vec![[-0.6; NN_INPUT_DIM], [0.6; NN_INPUT_DIM]] });
            }
        }
        let cfg = WfoConfig { backtest_window_days: 8, prediction_window_days: 5, today_date: "2026-12-24".into(), model_kind: WfoModelKind::LinearGrid, ..Default::default() };
        let dummy = |_: &[Vec<[f32; NN_INPUT_DIM]>], _: &[Option<usize>], _: &[Vec<f32>], _: &[f32], _: Option<&NeuralWeights>, _: u32, _: f32, _: &dyn Fn(u32, u32) -> bool| (NeuralWeights::init_deterministic(), "dummy".into());
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let base = run_walk_forward(&races, &pit, &cfg, &dummy, &hooks).unwrap();
        let cutoff = base.folds[1].test_start.clone();
        let mut mutated = races.clone();
        for r in &mut mutated {
            if r.meeting_date >= cutoff {
                r.runners[0].actual_finish_pos = Some(2); r.runners[1].actual_finish_pos = Some(1);
                r.runners[0].odds_pre_race = Some(99.0); r.runners[1].odds_pre_race = Some(1.05);
            }
        }
        let after = run_walk_forward(&mutated, &pit, &cfg, &dummy, &hooks).unwrap();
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
            going: Some("Buono".into()), win_payout_eur: Some(2.4),
            runners: vec![mk_runner("A", 1, Some(2.4), Some(2.4), false, Some(1)), mk_runner("B", 2, Some(1.5), Some(1.5), false, Some(2))],
        }).collect();
        let pit = vec![vec![[1.0; NN_INPUT_DIM], [-1.0; NN_INPUT_DIM]]; 20];
        let cfg = WfoConfig { backtest_window_days: 5, prediction_window_days: 4, today_date: "2026-12-27".into(), model_kind: WfoModelKind::LinearGrid, ..Default::default() };
        let dummy = |_: &[Vec<[f32; NN_INPUT_DIM]>], _: &[Option<usize>], _: &[Vec<f32>], _: &[f32], _: Option<&NeuralWeights>, _: u32, _: f32, _: &dyn Fn(u32, u32) -> bool| (NeuralWeights::init_deterministic(), "dummy".into());
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let res = run_walk_forward(&races, &pit, &cfg, &dummy, &hooks).unwrap();
        assert_eq!(res.data_end_date.as_deref(), Some("2027-01-03"));
        assert!(res.today_prediction_end >= "2027-01-03".to_string());
    }

    /// Verifica che quote parziali, overround < 1.08 o ritirati non decurtati producano zero puntate.
    #[test]
    fn test_wfo_rejects_unadjusted_scratch_arbitrage_and_partial_odds() {
        let mk_race = |id: i64, payout: Option<f64>, runners: Vec<HistoricalRunnerRecord>| HistoricalRaceRecord {
            race_db_id: id, meeting_date: "2026-12-10".into(), track_code: "US1".into(), track_name: "Gulfstream".into(),
            discipline: Discipline::Galoppo, is_foreign: true, race_number: id as u32, prize_eur: Some(10000.0),
            distance_m: Some(1600), going: Some("Good".into()), win_payout_eur: payout, runners,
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
            distance_m: Some(1600), going: Some("Buono".into()), win_payout_eur: Some(2.2),
            runners: vec![mk_runner("A", 1, Some(2.2), Some(2.2), false, Some(1)), mk_runner("B", 2, Some(1.55), Some(1.55), false, Some(2))],
        }).collect();
        let pit = vec![vec![[1.2; NN_INPUT_DIM], [-1.2; NN_INPUT_DIM]]; 6];
        let cfg = WfoConfig { backtest_window_days: 3, prediction_window_days: 2, today_date: "2026-12-05".into(), model_kind: WfoModelKind::NeuralGpu, ..Default::default() };
        let dummy = |_: &[Vec<[f32; NN_INPUT_DIM]>], _: &[Option<usize>], _: &[Vec<f32>], _: &[f32], _: Option<&NeuralWeights>, _: u32, _: f32, _: &dyn Fn(u32, u32) -> bool| (NeuralWeights::init_deterministic(), "dummy".into());
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let (params, _, ok) = optimize_on_train(&[0, 1, 2, 3, 4, 5], &HashMap::new(), &HashMap::new(), None, &races, &pit, &cfg, None, &dummy, "test", 0, 10, 10, &hooks);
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
            distance_m: Some(1600), going: Some("Buono".into()), win_payout_eur: Some(2.2),
            runners: vec![mk_runner("A", 1, Some(2.2), Some(2.2), false, Some(1)), mk_runner("B", 2, Some(1.55), Some(1.55), false, Some(2))],
        }).collect();
        let pit = vec![vec![[1.0; NN_INPUT_DIM], [-1.0; NN_INPUT_DIM]]; 6];
        let cache = precompute_cal_races(&[0, 1, 2, 3, 4, 5], &[1.0; 6], &races, &pit, &ModelParams::default(), true);
        let cfg = WfoConfig { max_market_weight: 0.60, ..Default::default() };
        let cal = calibrate_temp_and_market_cached(&cache, ModelParams::default(), &cfg, None, true);
        assert!(cal.market_weight <= 0.60 + 1e-9);
    }

    /// Verifica che i pesi ricavati da `t-2` privilegino i segmenti a basso aggio e siano neutri senza `t-2`.
    #[test]
    fn test_wfo_t2_aggio_weights_strictly_disjoint_and_favors_low_aggio() {
        let mk_r = |id: i64, tc: &str, foreign: bool, q1: f64, q2: f64| HistoricalRaceRecord {
            race_db_id: id, meeting_date: "2026-12-01".into(), track_code: tc.into(), track_name: tc.into(),
            discipline: Discipline::Galoppo, is_foreign: foreign, race_number: id as u32, prize_eur: Some(10000.0),
            distance_m: Some(1600), going: None, win_payout_eur: Some(q1),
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
            going: None, win_payout_eur: Some(2.2),
            runners: vec![mk_runner("A", 1, Some(2.2), Some(2.2), false, Some(1)), mk_runner("B", 2, Some(1.55), Some(1.55), false, Some(2))],
        }).collect();
        let pit = vec![vec![[1.2; NN_INPUT_DIM], [-1.2; NN_INPUT_DIM]]; 16];
        let cfg = WfoConfig { backtest_window_days: 5, prediction_window_days: 4, today_date: "2026-12-16".into(), model_kind: WfoModelKind::LinearGrid, only_value_bets: false, ..Default::default() };
        let dummy = |_: &[Vec<[f32; NN_INPUT_DIM]>], _: &[Option<usize>], _: &[Vec<f32>], _: &[f32], _: Option<&NeuralWeights>, _: u32, _: f32, _: &dyn Fn(u32, u32) -> bool| (NeuralWeights::init_deterministic(), "dummy".into());
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let res = run_walk_forward(&races, &pit, &cfg, &dummy, &hooks).unwrap();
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
                        prize_eur: Some(10000.0), distance_m: Some(2100), going: None, win_payout_eur: Some(2.6),
                        runners: vec![mk_runner("A", 1, Some(2.6), Some(2.6), false, Some(1)), mk_runner("B", 2, Some(1.45), Some(1.45), false, Some(2))],
                    });
                    pit.push(vec![[1.1; NN_INPUT_DIM], [-1.1; NN_INPUT_DIM]]);
                }
            }
        }
        let calls = std::cell::Cell::new(0usize);
        let trainer = |_: &[Vec<[f32; NN_INPUT_DIM]>], _: &[Option<usize>], _: &[Vec<f32>], _: &[f32], init: Option<&NeuralWeights>, _: u32, _: f32, _: &dyn Fn(u32, u32) -> bool| {
            assert!(init.is_none(), "Nessun warm-start da modelli parent");
            calls.set(calls.get() + 1);
            (NeuralWeights::init_deterministic(), "mock-gpu".into())
        };
        let idxs: Vec<usize> = (0..races.len()).collect();
        let cfg = WfoConfig { model_kind: WfoModelKind::NeuralGpu, nn_epochs: 10, ..Default::default() };
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let (params, _, ok) = optimize_on_train(&idxs, &HashMap::new(), &HashMap::new(), None, &races, &pit, &cfg, None, &trainer, "test", 0, 20, 20, &hooks);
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
                    distance_m: Some(1600), going: Some("Good".into()), win_payout_eur: Some(2.5),
                    runners: vec![mk_runner("A", 1, Some(2.5), Some(2.5), false, Some(1)), mk_runner("B", 2, Some(1.5), Some(1.5), false, Some(2))],
                });
                pit.push(vec![[1.0; NN_INPUT_DIM], [-1.0; NN_INPUT_DIM]]);
                id += 1;

                races.push(HistoricalRaceRecord {
                    race_db_id: id, meeting_date: ds.clone(), track_code: "IT1".into(), track_name: "Milano".into(),
                    discipline: Discipline::Trotto, is_foreign: false, race_number: rno, prize_eur: Some(9000.0),
                    distance_m: Some(1600), going: None, win_payout_eur: Some(2.4),
                    runners: vec![mk_runner("C", 1, Some(2.4), Some(2.4), false, Some(1)), mk_runner("D", 2, Some(1.55), Some(1.55), false, Some(2))],
                });
                pit.push(vec![[0.9; NN_INPUT_DIM], [-0.9; NN_INPUT_DIM]]);
                id += 1;
            }
            if d % 5 == 0 {
                races.push(HistoricalRaceRecord {
                    race_db_id: id, meeting_date: ds.clone(), track_code: "GB1".into(), track_name: "Tiny".into(),
                    discipline: Discipline::Galoppo, is_foreign: true, race_number: 9, prize_eur: Some(5000.0),
                    distance_m: Some(1400), going: None, win_payout_eur: Some(2.4),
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
            ..Default::default()
        };
        let trainer = |_: &[Vec<[f32; NN_INPUT_DIM]>], _: &[Option<usize>], _: &[Vec<f32>], _: &[f32], init: Option<&NeuralWeights>, _: u32, _: f32, _: &dyn Fn(u32, u32) -> bool| {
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
                distance_m: Some(2100), going: None, win_payout_eur: Some(3.2),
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
        let dummy = |_: &[Vec<[f32; NN_INPUT_DIM]>], _: &[Option<usize>], _: &[Vec<f32>], _: &[f32], _: Option<&NeuralWeights>, _: u32, _: f32, _: &dyn Fn(u32, u32) -> bool| (NeuralWeights::init_deterministic(), "dummy".into());
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let res = run_walk_forward(&races, &pit, &cfg, &dummy, &hooks).unwrap();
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
                        prize_eur: Some(12000.0), distance_m: Some(2100), going: None, win_payout_eur: Some(win_odds),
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
        let trainer = |xs: &[Vec<[f32; NN_INPUT_DIM]>], _: &[Option<usize>], _: &[Vec<f32>], _: &[f32], init: Option<&NeuralWeights>, _: u32, _: f32, _: &dyn Fn(u32, u32) -> bool| {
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
        assert_eq!(m0_fr2.model_label, "SA12 Ippodromo");
        assert_ne!(m0_fr2.weight_hash, m0_fr3.weight_hash, "Ippodromi diversi devono avere pesi diversi");
        assert_ne!(m0_fr2.weight_hash, m1_fr2.weight_hash, "Fold diversi devono avere pesi diversi");
        assert!(m0_fr2.neural_weights.is_none(), "I fold storici devono alleggerire i vettori pesi track");
        assert_eq!(m0_fr2.skip_weights.len(), NN_INPUT_DIM, "I 12 pesi skip compatti devono restare disponibili nei fold storici");
        assert_ne!(m0_fr2.skip_weights, m0_fr3.skip_weights, "I pesi skip tra ippodromi devono essere diversi");
        assert_ne!(m0_fr2.skip_weights, m1_fr2.skip_weights, "I pesi skip tra fold devono essere diversi");
        assert!(res.recommended_today_params.track_models.get(&k_fr2).unwrap().neural_weights.is_some(), "Il modello live deve conservare tutti i pesi track");

        let fr_seg = f0.segment_stats.iter().find(|s| s.country == "FRANCIA" && s.discipline == Discipline::Trotto).unwrap();
        assert_eq!(fr_seg.model_label, "Somma 2/2 ipp.");
        assert_eq!(fr_seg.tracks.len(), 2);
        assert_eq!(fr_seg.tracks.iter().map(|t| t.bets).sum::<usize>(), fr_seg.bets);
        assert!((fr_seg.tracks.iter().map(|t| t.profit_eur).sum::<f64>() - fr_seg.profit_eur).abs() < 1e-9);
        assert!((fr_seg.tracks.iter().map(|t| t.expected_profit_eur).sum::<f64>() - fr_seg.expected_profit_eur).abs() < 1e-9);
        assert!(f0.bet_details.iter().all(|b| b.model_used == "SA12 Ippodromo"));
        assert_eq!(res.track_raws.values().map(|t| t.bet_outcomes.len()).sum::<usize>(), res.bet_outcomes.len());
    }
}
