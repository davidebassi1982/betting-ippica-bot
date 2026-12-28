//! Motore Walk-Forward Optimization (WFO) con finestre scorrevoli fino alla finestra di previsione odierna.

use anyhow::{bail, Result};
use chrono::{Duration, NaiveDate};
use ippica_contracts::{
    blend_residual_market_probs, compute_wfo_windows, country_from_track_code, de_vig_odds,
    parse_iso_date, softmax, Discipline, HistoricalRaceRecord, ModelParams, NeuralWeights,
    WfoConfig, WfoFoldBetDetail, WfoFoldSummary, WfoModelKind, NN_INPUT_DIM,
};
use std::collections::{BTreeMap, HashMap};

/// Callback per addestrare la rete neurale con pesi per corsa (`t-2`), progresso, pausa e stop.
pub type NnTrainerFn<'a> = &'a dyn Fn(
    &[Vec<[f32; NN_INPUT_DIM]>],
    &[Option<usize>],
    &[f32],
    u32,
    f32,
    &dyn Fn(u32, u32) -> bool,
) -> (NeuralWeights, String);

/// Hook di controllo forniti da `lib.rs` per gestire pausa, stop e barra di avanzamento WFO.
pub struct WfoControlHooks<'a> {
    pub wait_if_paused_or_stopped: &'a dyn Fn(&str) -> bool,
    pub on_progress: &'a dyn Fn(usize, usize, &str),
}

/// Risultato intermedio del motore WFO restituito al coordinatore `lib.rs`.
pub struct WfoRawOutcome {
    pub data_start_date: Option<String>,
    pub data_end_date: Option<String>,
    pub folds: Vec<WfoFoldSummary>,
    pub daily_ledger: Vec<(String, usize, f64, f64, usize, usize)>,
    pub bet_outcomes: Vec<(f64, f64, bool, f64)>,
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

/// Estrae quote e probabilità di mercato de-vigate solo se il libro quote è completo e privo di distorsioni ante-ritiro.
fn usable_race_market(
    race: &HistoricalRaceRecord,
    active_idx: &[usize],
    use_tote_if_missing: bool,
) -> (Vec<Option<f64>>, Option<Vec<f64>>) {
    let n = active_idx.len();
    if n < 2 {
        return (vec![None; n], None);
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
        return (vec![None; n], None);
    }
    let sum_inv: f64 = raw_odds.iter().flatten().map(|&q| 1.0 / q).sum();
    let is_archive_fallback = active_idx.iter().all(|&i| race.runners[i].odds_pre_race.is_none());
    let has_scratched = race.runners.iter().any(|r| r.is_scratched);
    if is_archive_fallback {
        if sum_inv < 1.08 {
            return (vec![None; n], None);
        }
        if has_scratched && race.win_payout_eur.is_none() && sum_inv < 1.17 {
            return (vec![None; n], None);
        }
    } else if sum_inv < 1.02 {
        return (vec![None; n], None);
    }
    match de_vig_odds(&raw_odds, 0.90) {
        Some(mp) => (raw_odds, Some(mp)),
        None => (vec![None; n], None),
    }
}

/// Costruisce gli 8 input PIT `[speed_z, weight_field, weight_hist_delta, going_score, form_z, class_rating_z, connections_z, aptitude_z]`.
/// Le quote restano fuori dalla rete neurale e vengono usate solo nel blending residuo finale.
fn build_nn_race_features(
    race: &HistoricalRaceRecord,
    feats: &[[f64; NN_INPUT_DIM]],
    use_tote_if_missing: bool,
) -> (Vec<usize>, Vec<[f32; NN_INPUT_DIM]>, Vec<Option<f64>>, Option<Vec<f64>>) {
    let active_idx: Vec<usize> = race.runners.iter().enumerate().filter(|(_, r)| !r.is_scratched).map(|(i, _)| i).collect();
    let (odds, market_probs) = usable_race_market(race, &active_idx, use_tote_if_missing);
    let nn_feats = active_idx
        .iter()
        .map(|&idx| {
            let f = feats.get(idx).copied().unwrap_or([0.0; NN_INPUT_DIM]);
            [
                f[0] as f32,
                f[1] as f32,
                f[2] as f32,
                f[3] as f32,
                f[4] as f32,
                f[5] as f32,
                f[6] as f32,
                f[7] as f32,
            ]
        })
        .collect();
    (active_idx, nn_feats, odds, market_probs)
}

/// Restituisce la griglia di candidati `(w_form, w_speed, w_apt, w_conn, temp, w_mkt)`.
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

/// Calcola le probabilità statistica e finale per una singola corsa (rete neurale GPU o lineare).
fn score_race(
    race: &HistoricalRaceRecord,
    feats: &[[f64; NN_INPUT_DIM]],
    p: &ModelParams,
    use_tote_if_missing: bool,
) -> (Vec<f64>, Vec<f64>, Vec<Option<f64>>) {
    if let Some(ref nn) = p.neural_weights.as_ref().filter(|n| n.is_compatible()) {
        let (active_idx, race_x, odds, market_probs) = build_nn_race_features(race, feats, use_tote_if_missing);
        let temp = p.softmax_temp.max(0.1);
        let logits = if active_idx.len() <= 1 {
            vec![0.0; active_idx.len()]
        } else {
            nn.forward_logits(&race_x)
        };
        let p_stat = if active_idx.len() <= 1 {
            vec![1.0; active_idx.len()]
        } else {
            softmax(&logits, temp)
        };
        let w_mkt = p.market_weight.clamp(0.0, 1.0);
        let p_final = match market_probs {
            Some(mp) => blend_residual_market_probs(&logits, &mp, temp, w_mkt),
            None => p_stat.clone(),
        };
        return (p_stat, p_final, odds);
    }

    let (wf, ws, wa, wc) = p.normalized_weights();
    let active_idx: Vec<usize> = race.runners.iter().enumerate().filter(|(_, r)| !r.is_scratched).map(|(i, _)| i).collect();
    let mut logits = Vec::with_capacity(active_idx.len());
    for &idx in &active_idx {
        let f = feats.get(idx).copied().unwrap_or([0.0; NN_INPUT_DIM]);
        logits.push(wf * f[4] + ws * (0.6 * f[0] + 0.4 * f[5]) + wa * f[7] + wc * f[6]);
    }
    let (odds, market_probs) = usable_race_market(race, &active_idx, use_tote_if_missing);
    let p_stat = if active_idx.len() <= 1 { vec![1.0; active_idx.len()] } else { softmax(&logits, p.softmax_temp) };
    let w_mkt = p.market_weight.clamp(0.0, 1.0);
    let p_final = match market_probs {
        Some(mp) => blend_residual_market_probs(&logits, &mp, p.softmax_temp, w_mkt),
        None => p_stat.clone(),
    };
    (p_stat, p_final, odds)
}

/// Calcola dal solo batch precedente `t-2` l'aggio medio per segmento `(paese, disciplina)` e l'aggio globale.
fn compute_t2_aggio_profile(
    t2_idx: &[usize],
    races: &[HistoricalRaceRecord],
    use_tote_if_missing: bool,
) -> (HashMap<(String, Discipline), f64>, Option<f64>) {
    let mut seg_acc: HashMap<(String, Discipline), (f64, usize)> = HashMap::new();
    let mut g_sum = 0.0_f64;
    let mut g_cnt = 0usize;
    for &idx in t2_idx {
        let race = &races[idx];
        let active_idx: Vec<usize> = race
            .runners
            .iter()
            .enumerate()
            .filter(|(_, r)| !r.is_scratched)
            .map(|(i, _)| i)
            .collect();
        let (odds, mp) = usable_race_market(race, &active_idx, use_tote_if_missing);
        if mp.is_none() {
            continue;
        }
        let sum_inv: f64 = odds.iter().flatten().map(|&q| 1.0 / q).sum();
        let aggio = (sum_inv - 1.0).max(0.05);
        let country = country_from_track_code(&race.track_code, race.is_foreign).to_string();
        let entry = seg_acc.entry((country, race.discipline)).or_insert((0.0, 0));
        entry.0 += aggio;
        entry.1 += 1;
        g_sum += aggio;
        g_cnt += 1;
    }
    let seg_map = seg_acc
        .into_iter()
        .filter(|(_, (_, c))| *c >= 5)
        .map(|(k, (s, c))| (k, s / c as f64))
        .collect();
    let global = (g_cnt > 0).then_some(g_sum / g_cnt as f64);
    (seg_map, global)
}

/// Assegna il peso inversamente proporzionale all'aggio del segmento `(paese, disciplina)` misurato su `t-2`.
fn race_weight_from_t2(
    race: &HistoricalRaceRecord,
    seg_aggio: &HashMap<(String, Discipline), f64>,
    global_aggio: Option<f64>,
) -> f32 {
    let Some(g) = global_aggio else { return 1.0 };
    let country = country_from_track_code(&race.track_code, race.is_foreign).to_string();
    let seg = seg_aggio.get(&(country, race.discipline)).copied().unwrap_or(g);
    ((g / seg.max(0.05)).clamp(0.25, 2.50)) as f32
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
        let (_, pf, _) = score_race(race, &pit[idx], p, use_tote);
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
fn eval_prob_loss(indices: &[usize], races: &[HistoricalRaceRecord], pit: &[Vec<[f64; NN_INPUT_DIM]>], p: &ModelParams, use_tote: bool) -> (f64, f64, usize) {
    let (b, l, ws) = eval_prob_loss_weighted(indices, races, pit, p, use_tote, None);
    (b, l, ws.round() as usize)
}

/// Simula le puntate su un insieme di indici corsa restituendo `(profit_reale, profit_atteso, bets, wins)`.
fn eval_betting(
    indices: &[usize], races: &[HistoricalRaceRecord], pit: &[Vec<[f64; NN_INPUT_DIM]>],
    p: &ModelParams, cfg: &WfoConfig,
) -> (f64, f64, usize, usize) {
    let (mut prof, mut exp_prof, mut nb, mut nw) = (0.0, 0.0, 0usize, 0usize);
    for &idx in indices {
        let race = &races[idx];
        let active: Vec<usize> = race.runners.iter().enumerate().filter(|(_, r)| !r.is_scratched).map(|(i, _)| i).collect();
        let (_, pf, odds) = score_race(race, &pit[idx], p, cfg.use_tote_odds_if_missing);
        if cfg.only_value_bets {
            for k in 0..active.len() {
                let Some(q) = odds[k].filter(|&v| v > 1.0 && v <= p.max_odds) else { continue };
                let edge = (pf[k] * q - 1.0) * 100.0;
                if pf[k] >= p.min_prob && edge >= p.min_edge_pct {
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
        } else if let Some((best_k, _)) = pf.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal)) {
            if let Some(q) = odds[best_k].filter(|&v| v > 1.0 && v <= p.max_odds) {
                nb += 1;
                exp_prof += cfg.stake_eur * (pf[best_k] * q - 1.0);
                if race.runners[active[best_k]].actual_finish_pos == Some(1) {
                    nw += 1;
                    prof += cfg.stake_eur * (q - 1.0);
                } else {
                    prof -= cfg.stake_eur;
                }
            }
        }
    }
    (prof, exp_prof, nb, nw)
}

/// Divide cronologicamente `train_idx` in `fit_idx` (primi ~75% giorni) e `cal_idx` (ultimi ~25% giorni).
/// Il flag booleano indica se `cal_idx` è temporalmente disgiunto e utilizzabile per calibrazione out-of-sample.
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
    (fit_idx, cal_idx, true)
}

/// Calibra temperatura softmax e peso del mercato entro `max_market_weight` su `cal_idx` con pesatura aggio `t-2`.
fn calibrate_temp_and_market(
    cal_idx: &[usize],
    cal_weights: &[f32],
    races: &[HistoricalRaceRecord],
    pit: &[Vec<[f64; NN_INPUT_DIM]>],
    mut base: ModelParams,
    cfg: &WfoConfig,
    prev_params: Option<&ModelParams>,
) -> ModelParams {
    let cap = cfg.max_market_weight.clamp(0.0, 0.95);
    let mut wm_candidates: Vec<f64> = [0.0, 0.15, 0.30, 0.45, 0.55, 0.65, 0.70, 0.75, 0.80, 0.85, 0.92]
        .into_iter()
        .filter(|&wm| wm <= cap + 1e-9)
        .collect();
    if wm_candidates.iter().all(|&wm| (wm - cap).abs() > 1e-6) {
        wm_candidates.push(cap);
    }
    let (ref_temp, ref_wm) = (
        prev_params.map(|p| p.softmax_temp).unwrap_or(1.15),
        prev_params.map(|p| p.market_weight).unwrap_or(cap).min(cap),
    );
    let mut best_active: Option<(f64, (f64, f64))> = None;
    let mut best_any: Option<(f64, (f64, f64))> = None;
    for &temp in &[0.85, 1.0, 1.15, 1.35, 1.60, 2.0] {
        for &wm in &wm_candidates {
            let mut cand = base.clone();
            cand.softmax_temp = temp;
            cand.market_weight = wm;
            let (brier, ll, w_sum) = eval_prob_loss_weighted(cal_idx, races, pit, &cand, cfg.use_tote_odds_if_missing, Some(cal_weights));
            if w_sum <= 1e-9 { continue; }
            let reg = 0.005 * ((temp - ref_temp).powi(2) + (wm - ref_wm).powi(2));
            let score = (ll / w_sum) + 0.5 * (brier / w_sum) + reg;
            if best_any.map(|b| score < b.0).unwrap_or(true) {
                best_any = Some((score, (temp, wm)));
            }
            let is_active = if !cfg.only_value_bets {
                true
            } else {
                let mut probe = cand;
                probe.min_edge_pct = 1.0;
                probe.min_prob = 0.06;
                probe.max_odds = 22.0;
                eval_betting(cal_idx, races, pit, &probe, cfg).2 >= 5
            };
            if is_active && best_active.map(|b| score < b.0).unwrap_or(true) {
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

/// Cerca le soglie di puntata ottimali su un singolo sottoinsieme storico penalizzando la sovrastima dell'EV.
fn search_thresholds_on_slice(
    slice_idx: &[usize],
    races: &[HistoricalRaceRecord],
    pit: &[Vec<[f64; NN_INPUT_DIM]>],
    base: &ModelParams,
    cfg: &WfoConfig,
) -> Option<(f64, f64, f64)> {
    let mut best_obj = f64::NEG_INFINITY;
    let mut best_thresh = None;
    for &edge in &[1.0, 2.0, 4.0, 7.0, 10.0] {
        for &mp in &[0.06, 0.10, 0.14, 0.20] {
            for &mo in &[8.0, 14.0, 22.0] {
                let mut cand = base.clone();
                cand.min_edge_pct = edge; cand.min_prob = mp; cand.max_odds = mo;
                let (prof, exp_prof, nb, _) = eval_betting(slice_idx, races, pit, &cand, cfg);
                if nb >= 5 {
                    let denom = (nb as f64).sqrt();
                    let obj = (prof / denom) - 0.25 * ((prof - exp_prof).abs() / denom);
                    if obj > best_obj {
                        best_obj = obj;
                        best_thresh = Some((edge, mp, mo));
                    }
                }
            }
        }
    }
    best_thresh
}

/// Ottimizza le soglie di puntata `(min_edge_pct, min_prob, max_odds)` sulla sola sotto-finestra disgiunta `cal_idx` (mai in-sample su `fit_idx` né sul test).
fn optimize_thresholds(
    cal_idx: &[usize],
    has_disjoint_cal: bool,
    races: &[HistoricalRaceRecord],
    pit: &[Vec<[f64; NN_INPUT_DIM]>],
    mut base: ModelParams,
    cfg: &WfoConfig,
    prev_params: Option<&ModelParams>,
) -> ModelParams {
    let fallback = prev_params
        .map(|p| (p.min_edge_pct, p.min_prob, p.max_odds))
        .unwrap_or((2.0, 0.08, 15.0));
    let best_thresh = if has_disjoint_cal {
        search_thresholds_on_slice(cal_idx, races, pit, &base, cfg).unwrap_or(fallback)
    } else {
        fallback
    };
    base.min_edge_pct = best_thresh.0;
    base.min_prob = best_thresh.1;
    base.max_odds = best_thresh.2;
    base
}

/// Calibra i parametri probabilistici e le soglie di puntata sulla sola finestra `[train]` pesata con l'aggio di `t-2`.
#[allow(clippy::too_many_arguments)]
fn optimize_on_train(
    train_idx: &[usize],
    t2_seg_aggio: &HashMap<(String, Discipline), f64>,
    t2_global_aggio: Option<f64>,
    races: &[HistoricalRaceRecord],
    pit: &[Vec<[f64; NN_INPUT_DIM]>],
    cfg: &WfoConfig,
    prev_params: Option<&ModelParams>,
    train_nn: NnTrainerFn<'_>,
    fold_label: &str,
    base_unit: usize,
    total_units: usize,
    hooks: &WfoControlHooks<'_>,
) -> (ModelParams, String, bool) {
    let mut best = ModelParams::default();
    if train_idx.is_empty() {
        let dev = if cfg.model_kind == WfoModelKind::NeuralGpu { "Rete Neurale GPU (nessuna gara di train)" } else { "CPU — Griglia Lineare" };
        return (best, dev.to_string(), true);
    }
    let (fit_idx, cal_idx, has_disjoint_cal) = split_train_fit_cal(train_idx, races);
    let fit_weights: Vec<f32> = fit_idx
        .iter()
        .map(|&idx| race_weight_from_t2(&races[idx], t2_seg_aggio, t2_global_aggio))
        .collect();
    let cal_weights: Vec<f32> = cal_idx
        .iter()
        .map(|&idx| race_weight_from_t2(&races[idx], t2_seg_aggio, t2_global_aggio))
        .collect();
    if cfg.model_kind == WfoModelKind::NeuralGpu {
        let mut nn_feats = Vec::with_capacity(fit_idx.len());
        let mut winners = Vec::with_capacity(fit_idx.len());
        let mut nn_race_weights = Vec::with_capacity(fit_idx.len());
        for (pos, &idx) in fit_idx.iter().enumerate() {
            let (active, xf, _, _) = build_nn_race_features(&races[idx], &pit[idx], cfg.use_tote_odds_if_missing);
            let w_rel = active.iter().position(|&ri| races[idx].runners[ri].actual_finish_pos == Some(1));
            if w_rel.is_some() {
                nn_feats.push(xf);
                winners.push(w_rel);
                nn_race_weights.push(fit_weights[pos]);
            }
        }
        let stopped_flag = std::cell::Cell::new(false);
        let on_epoch = |step: u32, max_ep: u32| -> bool {
            let msg = format!("{fold_label} — Epoca {step}/{max_ep} (GPU NN)");
            if !(hooks.wait_if_paused_or_stopped)(&msg) {
                stopped_flag.set(true);
                return false;
            }
            (hooks.on_progress)(base_unit + step as usize, total_units, &msg);
            true
        };
        let (weights, dev) = train_nn(&nn_feats, &winners, &nn_race_weights, cfg.nn_epochs, cfg.nn_learning_rate, &on_epoch);
        best.neural_weights = Some(weights);
        if stopped_flag.get() {
            return (best, dev, false);
        }
        let calibrated = if has_disjoint_cal {
            calibrate_temp_and_market(&cal_idx, &cal_weights, races, pit, best, cfg, prev_params)
        } else {
            let (ref_temp, ref_wm) = prev_params
                .map(|p| (p.softmax_temp, p.market_weight))
                .unwrap_or((1.15, 0.45));
            best.softmax_temp = ref_temp;
            best.market_weight = ref_wm.min(cfg.max_market_weight.clamp(0.0, 0.95));
            best
        };
        let tuned = optimize_thresholds(&cal_idx, has_disjoint_cal, races, pit, calibrated, cfg, prev_params);
        return (tuned, dev, true);
    }
    let (rf, rs, ra, rc) = prev_params
        .map(|p| p.normalized_weights())
        .unwrap_or((0.25, 0.25, 0.25, 0.25));
    let mut best_loss = f64::INFINITY;
    for (wf, ws, wa, wc, temp, wm) in param_grid() {
        let cand = ModelParams { w_form: wf, w_speed_class: ws, w_aptitude: wa, w_connections: wc, softmax_temp: temp, market_weight: wm, neural_weights: None, ..best.clone() };
        let (brier, ll, w_sum) = eval_prob_loss_weighted(&fit_idx, races, pit, &cand, cfg.use_tote_odds_if_missing, Some(&fit_weights));
        if w_sum <= 1e-9 { continue; }
        let reg = 0.02 * ((wf - rf).powi(2) + (ws - rs).powi(2) + (wa - ra).powi(2) + (wc - rc).powi(2));
        let score = (ll / w_sum) + 0.5 * (brier / w_sum) + reg;
        if score < best_loss { best_loss = score; best = cand; }
    }
    let calibrated = if has_disjoint_cal {
        calibrate_temp_and_market(&cal_idx, &cal_weights, races, pit, best, cfg, prev_params)
    } else {
        best
    };
    let tuned = optimize_thresholds(&cal_idx, has_disjoint_cal, races, pit, calibrated, cfg, prev_params);
    (tuned, "CPU — Griglia Lineare".to_string(), true)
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

    for (pos, w) in windows.iter().enumerate() {
        let fold_label = format!("Fold #{}/{n_windows} ({} / {})", pos + 1, w.test_start, w.test_end);
        let base_unit = pos * units_per_fold;
        if !(hooks.wait_if_paused_or_stopped)(&fold_label) {
            break;
        }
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
        let (t2_seg_aggio, t2_global_aggio) = compute_t2_aggio_profile(&t2_idx, races, cfg.use_tote_odds_if_missing);

        let train_idx: Vec<usize> = race_dates.iter().filter(|x| x.1 >= train_start && x.1 <= train_end).map(|x| x.0).collect();
        let test_idx: Vec<usize> = race_dates.iter().filter(|x| x.1 >= test_start && x.1 <= eval_end).map(|x| x.0).collect();
        let (params, dev, keep_going) = optimize_on_train(
            &train_idx,
            &t2_seg_aggio,
            t2_global_aggio,
            races,
            pit,
            cfg,
            prev_params.as_ref(),
            train_nn,
            &fold_label,
            base_unit,
            total_units,
            hooks,
        );
        if !dev.is_empty() { compute_device = dev; }
        if !keep_going {
            break;
        }
        let (fb, fll, fc) = eval_prob_loss(&test_idx, races, pit, &params, cfg.use_tote_odds_if_missing);
        oos_brier_sum += fb; oos_ll_sum += fll; oos_races += fc;

        let (mut f_prof, mut f_exp_prof, mut f_bets, mut f_wins) = (0.0, 0.0, 0usize, 0usize);
        let mut f_bet_details = Vec::new();
        for &ridx in &test_idx {
            let race = &races[ridx];
            let active: Vec<usize> = race.runners.iter().enumerate().filter(|(_, r)| !r.is_scratched).map(|(i, _)| i).collect();
            let (_, pf, odds) = score_race(race, &pit[ridx], &params, cfg.use_tote_odds_if_missing);
            let chosen: Vec<usize> = if cfg.only_value_bets {
                (0..active.len()).filter(|&k| {
                    odds[k].map(|q| q > 1.0 && q <= params.max_odds && pf[k] >= params.min_prob && (pf[k] * q - 1.0) * 100.0 >= params.min_edge_pct).unwrap_or(false)
                }).collect()
            } else {
                pf.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal)).map(|x| vec![x.0]).unwrap_or_default()
            };
            for k in chosen {
                let Some(q) = odds[k].filter(|&v| v > 1.0) else { continue };
                let runner = &race.runners[active[k]];
                let won = runner.actual_finish_pos == Some(1);
                let pl = if won { cfg.stake_eur * (q - 1.0) } else { -cfg.stake_eur };
                let expected_pl = cfg.stake_eur * (pf[k] * q - 1.0);
                f_prof += pl; f_exp_prof += expected_pl; f_bets += 1; if won { f_wins += 1; }
                bet_outcomes.push((pl, expected_pl, won, q));
                f_bet_details.push(WfoFoldBetDetail {
                    race_date: race.meeting_date.clone(),
                    track_name: race.track_name.clone(),
                    country: country_from_track_code(&race.track_code, race.is_foreign).to_string(),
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
                });
                let entry = daily_map.entry(race.meeting_date.clone()).or_insert((fold_idx, 0.0, 0.0, 0, 0));
                entry.1 += pl; entry.2 += expected_pl; entry.3 += 1; if won { entry.4 += 1; }
            }
        }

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
            t2_avg_aggio_pct: t2_global_aggio.map(|g| g * 100.0),
            bet_details: f_bet_details,
            params: params.clone(),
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

    Ok(WfoRawOutcome {
        data_start_date: Some(start_str),
        data_end_date: Some(d_max.format("%Y-%m-%d").to_string()),
        folds,
        daily_ledger: daily_map.into_iter().map(|(d, v)| (d, v.0, v.1, v.2, v.3, v.4)).collect(),
        bet_outcomes, oos_brier_sum, oos_log_loss_sum: oos_ll_sum, oos_races,
        recommended_today_params: last_params,
        today_backtest_start: tb_s, today_backtest_end: tb_e,
        today_prediction_start: tp_s, today_prediction_end: tp_e,
        compute_device,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;
    use ippica_contracts::{Discipline, HistoricalRunnerRecord};

    /// Verifica che i fold partano dal 1° giorno di dati e avanzino fino alla finestra odierna.
    #[test]
    fn test_wfo_reaches_today_window() {
        let mut races = Vec::new();
        let mut pit = Vec::new();
        let start = NaiveDate::from_ymd_opt(2026, 12, 10).unwrap();
        for d in 0..18 {
            let ds = (start + Duration::days(d)).format("%Y-%m-%d").to_string();
            races.push(HistoricalRaceRecord {
                race_db_id: d, meeting_date: ds, track_code: "IT1".into(), track_name: "Roma".into(),
                discipline: Discipline::Galoppo, is_foreign: false, race_number: 1, prize_eur: Some(8000.0),
                distance_m: Some(1600), going: Some("Buono".into()), win_payout_eur: Some(3.0),
                runners: vec![
                    HistoricalRunnerRecord { horse_id: "A".into(), horse_name: "A".into(), saddle_number: Some(1), draw_stall: Some(1), is_scratched: false, entry_distance_m: None, weight_kg: Some(57.0), rating_current: Some(80.0), odds_pre_race: Some(2.4), actual_tote_odds: Some(2.4), actual_finish_pos: Some(1), actual_time_or_margin: None, driver_jockey_key: None, trainer_key: None, recent_form_code: None },
                    HistoricalRunnerRecord { horse_id: "B".into(), horse_name: "B".into(), saddle_number: Some(2), draw_stall: Some(2), is_scratched: false, entry_distance_m: None, weight_kg: Some(57.0), rating_current: Some(65.0), odds_pre_race: Some(1.5), actual_tote_odds: Some(1.5), actual_finish_pos: Some(2), actual_time_or_margin: None, driver_jockey_key: None, trainer_key: None, recent_form_code: None },
                ],
            });
            pit.push(vec![[1.0, 1.0, 0.5, 0.0, 0.9, 0.8, 0.6, 0.5], [-1.0, -1.0, -0.5, 0.0, -0.9, -0.8, -0.6, -0.5]]);
        }
        let cfg = WfoConfig { backtest_window_days: 5, prediction_window_days: 4, today_date: "2026-12-27".into(), model_kind: WfoModelKind::LinearGrid, ..Default::default() };
        let dummy_nn = |_: &[Vec<[f32; NN_INPUT_DIM]>], _: &[Option<usize>], _: &[f32], _: u32, _: f32, _: &dyn Fn(u32, u32) -> bool| {
            (NeuralWeights::init_deterministic(), "dummy".into())
        };
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let res = run_walk_forward(&races, &pit, &cfg, &dummy_nn, &hooks).unwrap();
        assert_eq!(res.folds.first().unwrap().train_start, "2026-12-10");
        assert_eq!(res.folds.first().unwrap().test_start, "2026-12-15");
        assert!(res.folds.last().unwrap().is_today_window);
        assert!(res.today_prediction_start <= "2026-12-27".to_string());
        assert!(res.today_prediction_end >= "2026-12-27".to_string());
        let sum_exp_folds: f64 = res.folds.iter().map(|f| f.expected_profit_eur).sum();
        let sum_exp_bets: f64 = res.bet_outcomes.iter().map(|b| b.1).sum();
        assert!((sum_exp_folds - sum_exp_bets).abs() < 1e-9);
        assert!(res.folds.iter().all(|f| f.expected_profit_eur.is_finite() && f.expected_roi_pct.is_finite()));
        for f in &res.folds {
            let expected_roi = if f.stake_total_eur > 0.0 { (f.expected_profit_eur / f.stake_total_eur) * 100.0 } else { 0.0 };
            assert!((f.expected_roi_pct - expected_roi).abs() < 1e-9);
        }
    }

    /// Verifica che pausa/ripresa e stop anticipato del WFO funzionino senza blocchi.
    #[test]
    fn test_wfo_pause_and_stop() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        use std::time::{Duration as StdDur, Instant};
        let mut races = Vec::new();
        let mut pit = Vec::new();
        let start = NaiveDate::from_ymd_opt(2026, 12, 10).unwrap();
        for d in 0..18 {
            let ds = (start + Duration::days(d)).format("%Y-%m-%d").to_string();
            races.push(HistoricalRaceRecord {
                race_db_id: d, meeting_date: ds, track_code: "IT1".into(), track_name: "Roma".into(),
                discipline: Discipline::Galoppo, is_foreign: false, race_number: 1, prize_eur: Some(8000.0),
                distance_m: Some(1600), going: Some("Buono".into()), win_payout_eur: Some(3.0),
                runners: vec![
                    HistoricalRunnerRecord { horse_id: "A".into(), horse_name: "A".into(), saddle_number: Some(1), draw_stall: Some(1), is_scratched: false, entry_distance_m: None, weight_kg: Some(57.0), rating_current: Some(80.0), odds_pre_race: Some(2.4), actual_tote_odds: Some(2.4), actual_finish_pos: Some(1), actual_time_or_margin: None, driver_jockey_key: None, trainer_key: None, recent_form_code: None },
                    HistoricalRunnerRecord { horse_id: "B".into(), horse_name: "B".into(), saddle_number: Some(2), draw_stall: Some(2), is_scratched: false, entry_distance_m: None, weight_kg: Some(57.0), rating_current: Some(65.0), odds_pre_race: Some(1.5), actual_tote_odds: Some(1.5), actual_finish_pos: Some(2), actual_time_or_margin: None, driver_jockey_key: None, trainer_key: None, recent_form_code: None },
                ],
            });
            pit.push(vec![[1.0, 1.0, 0.5, 0.0, 0.9, 0.8, 0.6, 0.5], [-1.0, -1.0, -0.5, 0.0, -0.9, -0.8, -0.6, -0.5]]);
        }
        let pause = Arc::new(AtomicBool::new(true));
        let stop = Arc::new(AtomicBool::new(false));
        let pause_bg = Arc::clone(&pause);
        std::thread::spawn(move || {
            std::thread::sleep(StdDur::from_millis(120));
            pause_bg.store(false, Ordering::SeqCst);
        });
        let seen = std::cell::Cell::new(0usize);
        let t0 = Instant::now();
        let hooks = WfoControlHooks {
            wait_if_paused_or_stopped: &|_| {
                while pause.load(Ordering::SeqCst) && !stop.load(Ordering::SeqCst) {
                    std::thread::sleep(StdDur::from_millis(20));
                }
                !stop.load(Ordering::SeqCst)
            },
            on_progress: &|done, _, _| {
                seen.set(done);
                if done >= 10 { stop.store(true, Ordering::SeqCst); }
            },
        };
        let cfg = WfoConfig { backtest_window_days: 5, prediction_window_days: 4, today_date: "2026-12-27".into(), model_kind: WfoModelKind::LinearGrid, ..Default::default() };
        let dummy_nn = |_: &[Vec<[f32; NN_INPUT_DIM]>], _: &[Option<usize>], _: &[f32], _: u32, _: f32, _: &dyn Fn(u32, u32) -> bool| {
            (NeuralWeights::init_deterministic(), "dummy".into())
        };
        let res = run_walk_forward(&races, &pit, &cfg, &dummy_nn, &hooks).unwrap();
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
                    distance_m: Some(1600), going: Some("Buono".into()), win_payout_eur: Some(2.6),
                    runners: vec![
                        HistoricalRunnerRecord { horse_id: "A".into(), horse_name: "A".into(), saddle_number: Some(1), draw_stall: Some(1), is_scratched: false, entry_distance_m: None, weight_kg: Some(57.0), rating_current: Some(80.0), odds_pre_race: Some(2.2), actual_tote_odds: Some(2.2), actual_finish_pos: Some(if a_wins { 1 } else { 2 }), actual_time_or_margin: None, driver_jockey_key: None, trainer_key: None, recent_form_code: None },
                        HistoricalRunnerRecord { horse_id: "B".into(), horse_name: "B".into(), saddle_number: Some(2), draw_stall: Some(2), is_scratched: false, entry_distance_m: None, weight_kg: Some(57.0), rating_current: Some(65.0), odds_pre_race: Some(1.55), actual_tote_odds: Some(1.55), actual_finish_pos: Some(if a_wins { 2 } else { 1 }), actual_time_or_margin: None, driver_jockey_key: None, trainer_key: None, recent_form_code: None },
                    ],
                });
                pit.push(if a_wins { vec![[1.0, 0.8, 0.5, 0.0, 0.9, 0.7, 0.6, 0.4], [-1.0, -0.8, -0.5, 0.0, -0.9, -0.7, -0.6, -0.4]] } else { vec![[-0.6, -0.5, -0.3, 0.0, -0.5, -0.4, -0.3, -0.2], [0.6, 0.5, 0.3, 0.0, 0.5, 0.4, 0.3, 0.2]] });
            }
        }
        let cfg = WfoConfig { backtest_window_days: 8, prediction_window_days: 5, today_date: "2026-12-24".into(), model_kind: WfoModelKind::LinearGrid, ..Default::default() };
        let dummy_nn = |_: &[Vec<[f32; NN_INPUT_DIM]>], _: &[Option<usize>], _: &[f32], _: u32, _: f32, _: &dyn Fn(u32, u32) -> bool| {
            (NeuralWeights::init_deterministic(), "dummy".into())
        };
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let base = run_walk_forward(&races, &pit, &cfg, &dummy_nn, &hooks).unwrap();
        assert!(base.folds.len() >= 2);
        let cutoff = base.folds[1].test_start.clone();

        let mut mutated = races.clone();
        for r in &mut mutated {
            if r.meeting_date >= cutoff {
                r.runners[0].actual_finish_pos = Some(2);
                r.runners[1].actual_finish_pos = Some(1);
                r.runners[0].odds_pre_race = Some(99.0);
                r.runners[1].odds_pre_race = Some(1.05);
                r.runners[0].actual_tote_odds = Some(99.0);
                r.runners[1].actual_tote_odds = Some(1.05);
            }
        }
        let after = run_walk_forward(&mutated, &pit, &cfg, &dummy_nn, &hooks).unwrap();
        assert_eq!(base.folds[0].params, after.folds[0].params);
        assert_eq!(base.folds[1].params, after.folds[1].params);
    }

    /// Verifica che il motore WFO avanzi anche sui giorni futuri se presenti nelle statistiche del DB.
    #[test]
    fn test_wfo_advances_to_future_dates_in_db() {
        let mut races = Vec::new();
        let mut pit = Vec::new();
        let start = NaiveDate::from_ymd_opt(2026, 12, 15).unwrap();
        for d in 0..20 {
            let ds = (start + Duration::days(d)).format("%Y-%m-%d").to_string();
            races.push(HistoricalRaceRecord {
                race_db_id: d, meeting_date: ds, track_code: "IT1".into(), track_name: "Roma".into(),
                discipline: Discipline::Galoppo, is_foreign: false, race_number: 1, prize_eur: Some(8000.0),
                distance_m: Some(1600), going: Some("Buono".into()), win_payout_eur: Some(3.0),
                runners: vec![
                    HistoricalRunnerRecord { horse_id: "A".into(), horse_name: "A".into(), saddle_number: Some(1), draw_stall: Some(1), is_scratched: false, entry_distance_m: None, weight_kg: Some(57.0), rating_current: Some(80.0), odds_pre_race: Some(2.4), actual_tote_odds: Some(2.4), actual_finish_pos: Some(1), actual_time_or_margin: None, driver_jockey_key: None, trainer_key: None, recent_form_code: None },
                    HistoricalRunnerRecord { horse_id: "B".into(), horse_name: "B".into(), saddle_number: Some(2), draw_stall: Some(2), is_scratched: false, entry_distance_m: None, weight_kg: Some(57.0), rating_current: Some(65.0), odds_pre_race: Some(1.5), actual_tote_odds: Some(1.5), actual_finish_pos: Some(2), actual_time_or_margin: None, driver_jockey_key: None, trainer_key: None, recent_form_code: None },
                ],
            });
            pit.push(vec![[1.0, 1.0, 0.5, 0.0, 0.9, 0.8, 0.6, 0.5], [-1.0, -1.0, -0.5, 0.0, -0.9, -0.8, -0.6, -0.5]]);
        }
        // Data odierna fissata al 2026-12-27, ma il DB ha corse fino al 2027-01-03
        let cfg = WfoConfig { backtest_window_days: 5, prediction_window_days: 4, today_date: "2026-12-27".into(), model_kind: WfoModelKind::LinearGrid, ..Default::default() };
        let dummy_nn = |_: &[Vec<[f32; NN_INPUT_DIM]>], _: &[Option<usize>], _: &[f32], _: u32, _: f32, _: &dyn Fn(u32, u32) -> bool| {
            (NeuralWeights::init_deterministic(), "dummy".into())
        };
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let res = run_walk_forward(&races, &pit, &cfg, &dummy_nn, &hooks).unwrap();
        assert_eq!(res.data_end_date.as_deref(), Some("2027-01-03"));
        assert!(res.today_prediction_end >= "2027-01-03".to_string());
    }

    /// Verifica che le corse storiche con quote parziali, overround < 1.08 o ritirati non decurtati (< 1.17) producano zero puntate.
    #[test]
    fn test_wfo_rejects_unadjusted_scratch_arbitrage_and_partial_odds() {
        let mk = |id: &str, q: Option<f64>, scr: bool, pos: Option<u32>| HistoricalRunnerRecord {
            horse_id: id.into(), horse_name: id.into(), saddle_number: Some(1), draw_stall: Some(1),
            is_scratched: scr, entry_distance_m: None, weight_kg: Some(57.0), rating_current: None,
            odds_pre_race: None, actual_tote_odds: q, actual_finish_pos: pos,
            actual_time_or_margin: None, driver_jockey_key: None, trainer_key: None, recent_form_code: None,
        };
        let mk_race = |id: i64, payout: Option<f64>, runners: Vec<HistoricalRunnerRecord>| HistoricalRaceRecord {
            race_db_id: id, meeting_date: "2026-12-10".into(), track_code: "US1".into(), track_name: "Gulfstream".into(),
            discipline: Discipline::Galoppo, is_foreign: true, race_number: id as u32, prize_eur: Some(10000.0),
            distance_m: Some(1600), going: Some("Good".into()), win_payout_eur: payout, runners,
        };
        // 1) Copertura quote parziale (< 90%)
        let r_partial = mk_race(1, Some(3.0), vec![
            mk("A", Some(3.0), false, Some(1)),
            mk("B", Some(2.0), false, Some(2)),
            mk("C", None, false, None),
        ]);
        // 2) Overround < 1.08 senza ritirati (libro monco)
        let r_low_ov = mk_race(2, Some(3.0), vec![
            mk("A", Some(2.5), false, Some(1)),
            mk("B", Some(1.6), false, Some(2)),
        ]); // sum_inv = 0.4 + 0.625 = 1.025 < 1.08
        // 3) Ritirato con win_payout_eur=None e overround < 1.17 (quota ante-ritiro non decurtata Rule 4)
        let r_scratch = mk_race(3, None, vec![
            mk("A", Some(2.5), false, Some(1)),
            mk("B", Some(1.35), false, Some(2)),
            mk("S", None, true, None),
        ]); // sum_inv = 0.4 + 0.7407 = 1.1407 < 1.17
        let races = vec![r_partial, r_low_ov, r_scratch];
        let pit = vec![vec![[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 3], vec![[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 2], vec![[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 3]];
        let cfg = WfoConfig { only_value_bets: false, ..Default::default() };
        let params = ModelParams { min_edge_pct: -50.0, min_prob: 0.01, max_odds: 50.0, ..Default::default() };
        let (_, _, nb, _) = eval_betting(&[0, 1, 2], &races, &pit, &params, &cfg);
        assert_eq!(nb, 0, "Nessuna puntata deve essere ammessa su quote parziali o non decurtate");
    }

    /// Verifica che con meno di 4 giorni di train la NN GPU non esegua fallback in-sample sulle soglie di fit_idx.
    #[test]
    fn test_wfo_no_insample_threshold_fallback_on_nn_fit() {
        let mut races = Vec::new();
        let mut pit = Vec::new();
        for d in 0..3 {
            let ds = format!("2026-12-0{}", d + 1);
            races.push(HistoricalRaceRecord {
                race_db_id: d, meeting_date: ds, track_code: "IT1".into(), track_name: "Roma".into(),
                discipline: Discipline::Galoppo, is_foreign: false, race_number: 1, prize_eur: Some(8000.0),
                distance_m: Some(1600), going: Some("Buono".into()), win_payout_eur: Some(2.2),
                runners: vec![
                    HistoricalRunnerRecord { horse_id: "A".into(), horse_name: "A".into(), saddle_number: Some(1), draw_stall: Some(1), is_scratched: false, entry_distance_m: None, weight_kg: Some(57.0), rating_current: Some(80.0), odds_pre_race: Some(2.2), actual_tote_odds: Some(2.2), actual_finish_pos: Some(1), actual_time_or_margin: None, driver_jockey_key: None, trainer_key: None, recent_form_code: None },
                    HistoricalRunnerRecord { horse_id: "B".into(), horse_name: "B".into(), saddle_number: Some(2), draw_stall: Some(2), is_scratched: false, entry_distance_m: None, weight_kg: Some(57.0), rating_current: Some(65.0), odds_pre_race: Some(1.55), actual_tote_odds: Some(1.55), actual_finish_pos: Some(2), actual_time_or_margin: None, driver_jockey_key: None, trainer_key: None, recent_form_code: None },
                ],
            });
            pit.push(vec![[1.2, 0.8, 0.5, 0.0, 0.9, 0.7, 0.5, 0.3], [-1.2, -0.8, -0.5, 0.0, -0.9, -0.7, -0.5, -0.3]]);
        }
        let cfg = WfoConfig { backtest_window_days: 3, prediction_window_days: 2, today_date: "2026-12-05".into(), model_kind: WfoModelKind::NeuralGpu, ..Default::default() };
        let dummy_nn = |_: &[Vec<[f32; NN_INPUT_DIM]>], _: &[Option<usize>], _: &[f32], _: u32, _: f32, _: &dyn Fn(u32, u32) -> bool| {
            (NeuralWeights::init_deterministic(), "dummy".into())
        };
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let (params, _, ok) = optimize_on_train(&[0, 1, 2], &HashMap::new(), None, &races, &pit, &cfg, None, &dummy_nn, "test", 0, 10, &hooks);
        assert!(ok);
        assert!((params.min_edge_pct - 2.0).abs() < 1e-9);
        assert!((params.min_prob - 0.08).abs() < 1e-9);
        assert!((params.max_odds - 15.0).abs() < 1e-9);
        assert!((params.softmax_temp - 1.15).abs() < 1e-9);
        assert!((params.market_weight - 0.45).abs() < 1e-9);
    }

    /// Verifica che `calibrate_temp_and_market` rispetti rigorosamente il cap `max_market_weight`.
    #[test]
    fn test_wfo_respects_max_market_weight_cap() {
        let races: Vec<HistoricalRaceRecord> = (0..6)
            .map(|d| HistoricalRaceRecord {
                race_db_id: d, meeting_date: format!("2026-12-0{}", d + 1),
                track_code: "IT1".into(), track_name: "Roma".into(),
                discipline: Discipline::Galoppo, is_foreign: false, race_number: 1,
                prize_eur: Some(8000.0), distance_m: Some(1600), going: Some("Buono".into()),
                win_payout_eur: Some(2.2),
                runners: vec![
                    HistoricalRunnerRecord { horse_id: "A".into(), horse_name: "A".into(), saddle_number: Some(1), draw_stall: Some(1), is_scratched: false, entry_distance_m: None, weight_kg: Some(57.0), rating_current: Some(80.0), odds_pre_race: Some(2.2), actual_tote_odds: Some(2.2), actual_finish_pos: Some(1), actual_time_or_margin: None, driver_jockey_key: None, trainer_key: None, recent_form_code: None },
                    HistoricalRunnerRecord { horse_id: "B".into(), horse_name: "B".into(), saddle_number: Some(2), draw_stall: Some(2), is_scratched: false, entry_distance_m: None, weight_kg: Some(57.0), rating_current: Some(65.0), odds_pre_race: Some(1.55), actual_tote_odds: Some(1.55), actual_finish_pos: Some(2), actual_time_or_margin: None, driver_jockey_key: None, trainer_key: None, recent_form_code: None },
                ],
            })
            .collect();
        let pit = vec![vec![[1.0, 0.0, 0.0, 0.0, 0.8, 0.6, 0.4, 0.2], [-1.0, 0.0, 0.0, 0.0, -0.8, -0.6, -0.4, -0.2]]; 6];
        let cfg = WfoConfig { max_market_weight: 0.60, ..Default::default() };
        let cal_w = vec![1.0_f32; 6];
        let cal = calibrate_temp_and_market(&[0, 1, 2, 3, 4, 5], &cal_w, &races, &pit, ModelParams::default(), &cfg, None);
        assert!(cal.market_weight <= 0.60 + 1e-9, "market_weight deve rispettare il cap max_market_weight");
    }

    /// Verifica che i pesi ricavati da `t-2` privilegino i segmenti a basso aggio e siano neutri senza `t-2`.
    #[test]
    fn test_wfo_t2_aggio_weights_strictly_disjoint_and_favors_low_aggio() {
        let mk_race = |id: i64, tc: &str, foreign: bool, q1: f64, q2: f64| HistoricalRaceRecord {
            race_db_id: id, meeting_date: "2026-12-01".into(), track_code: tc.into(),
            track_name: tc.into(), discipline: Discipline::Galoppo, is_foreign: foreign,
            race_number: id as u32, prize_eur: Some(10000.0), distance_m: Some(1600),
            going: None, win_payout_eur: Some(q1),
            runners: vec![
                HistoricalRunnerRecord { horse_id: "A".into(), horse_name: "A".into(), saddle_number: Some(1), draw_stall: Some(1), is_scratched: false, entry_distance_m: None, weight_kg: Some(57.0), rating_current: None, odds_pre_race: None, actual_tote_odds: Some(q1), actual_finish_pos: Some(1), actual_time_or_margin: None, driver_jockey_key: None, trainer_key: None, recent_form_code: None },
                HistoricalRunnerRecord { horse_id: "B".into(), horse_name: "B".into(), saddle_number: Some(2), draw_stall: Some(2), is_scratched: false, entry_distance_m: None, weight_kg: Some(57.0), rating_current: None, odds_pre_race: None, actual_tote_odds: Some(q2), actual_finish_pos: Some(2), actual_time_or_margin: None, driver_jockey_key: None, trainer_key: None, recent_form_code: None },
            ],
        };
        let mut t2 = Vec::new();
        for i in 0..6 {
            t2.push(mk_race(i, "FR1", true, 2.0, 1.6));      // sum_inv=1.125 -> aggio 12.5%
            t2.push(mk_race(100 + i, "IT1", false, 1.5, 1.25)); // sum_inv=1.4667 -> aggio 46.7%
        }
        let idxs: Vec<usize> = (0..t2.len()).collect();
        let (seg, glob) = compute_t2_aggio_profile(&idxs, &t2, true);
        assert!(glob.is_some());
        let w_fr = race_weight_from_t2(&t2[0], &seg, glob);
        let w_it = race_weight_from_t2(&t2[1], &seg, glob);
        assert!(w_fr > w_it * 2.0, "FR a basso aggio ({w_fr}) deve pesare molto più di IT ({w_it})");
        assert!((race_weight_from_t2(&t2[0], &HashMap::new(), None) - 1.0).abs() < 1e-6);
    }

    /// Verifica che ogni fold WFO popoli `bet_details` coerente con `bets` e `profit_eur`.
    #[test]
    fn test_wfo_populates_fold_bet_details() {
        let mut races = Vec::new();
        let mut pit = Vec::new();
        let start = NaiveDate::from_ymd_opt(2026, 12, 1).unwrap();
        for d in 0..16 {
            let ds = (start + Duration::days(d)).format("%Y-%m-%d").to_string();
            races.push(HistoricalRaceRecord {
                race_db_id: d, meeting_date: ds, track_code: "FR1".into(), track_name: "Longchamp".into(),
                discipline: Discipline::Galoppo, is_foreign: true, race_number: 1, prize_eur: Some(12000.0),
                distance_m: Some(1600), going: None, win_payout_eur: Some(2.2),
                runners: vec![
                    HistoricalRunnerRecord { horse_id: "A".into(), horse_name: "Alpha".into(), saddle_number: Some(1), draw_stall: Some(1), is_scratched: false, entry_distance_m: None, weight_kg: Some(57.0), rating_current: None, odds_pre_race: Some(2.2), actual_tote_odds: Some(2.2), actual_finish_pos: Some(1), actual_time_or_margin: None, driver_jockey_key: None, trainer_key: None, recent_form_code: None },
                    HistoricalRunnerRecord { horse_id: "B".into(), horse_name: "Beta".into(), saddle_number: Some(2), draw_stall: Some(2), is_scratched: false, entry_distance_m: None, weight_kg: Some(57.0), rating_current: None, odds_pre_race: Some(1.55), actual_tote_odds: Some(1.55), actual_finish_pos: Some(2), actual_time_or_margin: None, driver_jockey_key: None, trainer_key: None, recent_form_code: None },
                ],
            });
            pit.push(vec![[1.2, 0.8, 0.5, 0.0, 0.9, 0.7, 0.5, 0.3], [-1.2, -0.8, -0.5, 0.0, -0.9, -0.7, -0.5, -0.3]]);
        }
        let cfg = WfoConfig { backtest_window_days: 5, prediction_window_days: 4, today_date: "2026-12-16".into(), model_kind: WfoModelKind::LinearGrid, only_value_bets: false, ..Default::default() };
        let dummy_nn = |_: &[Vec<[f32; NN_INPUT_DIM]>], _: &[Option<usize>], _: &[f32], _: u32, _: f32, _: &dyn Fn(u32, u32) -> bool| {
            (NeuralWeights::init_deterministic(), "dummy".into())
        };
        let hooks = WfoControlHooks { wait_if_paused_or_stopped: &|_| true, on_progress: &|_, _, _| {} };
        let res = run_walk_forward(&races, &pit, &cfg, &dummy_nn, &hooks).unwrap();
        assert!(!res.folds.is_empty());
        for f in &res.folds {
            assert_eq!(f.bet_details.len(), f.bets);
            let sum_pl: f64 = f.bet_details.iter().map(|b| b.profit_eur).sum();
            assert!((sum_pl - f.profit_eur).abs() < 1e-9);
        }
        assert!(res.folds.last().unwrap().t2_avg_aggio_pct.is_some());
    }
}
