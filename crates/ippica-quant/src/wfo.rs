//! Motore Walk-Forward Optimization (WFO) con finestre scorrevoli fino alla finestra di previsione odierna.

use anyhow::{bail, Result};
use chrono::NaiveDate;
use ippica_contracts::{
    compute_wfo_windows, de_vig_odds, parse_iso_date, softmax, HistoricalRaceRecord, ModelParams,
    WfoConfig, WfoFoldSummary,
};
use std::collections::BTreeMap;

/// Risultato intermedio del motore WFO restituito al coordinatore `lib.rs`.
pub struct WfoRawOutcome {
    pub data_start_date: Option<String>,
    pub data_end_date: Option<String>,
    pub folds: Vec<WfoFoldSummary>,
    pub daily_ledger: Vec<(String, usize, f64, usize, usize)>,
    pub bet_outcomes: Vec<(f64, bool, f64)>,
    pub oos_brier_sum: f64,
    pub oos_log_loss_sum: f64,
    pub oos_races: usize,
    pub recommended_today_params: ModelParams,
    pub today_backtest_start: String,
    pub today_backtest_end: String,
    pub today_prediction_start: String,
    pub today_prediction_end: String,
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

/// Calcola le probabilità finali per una singola corsa storica dato un vettore di feature PIT e parametri.
fn score_race(
    race: &HistoricalRaceRecord,
    feats: &[[f64; 4]],
    p: &ModelParams,
    use_tote_if_missing: bool,
) -> (Vec<f64>, Vec<f64>, Vec<Option<f64>>) {
    let (wf, ws, wa, wc) = p.normalized_weights();
    let active_idx: Vec<usize> = race.runners.iter().enumerate().filter(|(_, r)| !r.is_scratched).map(|(i, _)| i).collect();
    let mut logits = Vec::with_capacity(active_idx.len());
    let mut odds = Vec::with_capacity(active_idx.len());
    for &idx in &active_idx {
        let f = feats.get(idx).copied().unwrap_or([0.0; 4]);
        logits.push(wf * f[0] + ws * f[1] + wa * f[2] + wc * f[3]);
        let r = &race.runners[idx];
        let q = r.odds_pre_race.or(if use_tote_if_missing { r.actual_tote_odds } else { None }).filter(|&v| v > 1.0);
        odds.push(q);
    }
    let p_stat = if active_idx.len() <= 1 { vec![1.0; active_idx.len()] } else { softmax(&logits, p.softmax_temp) };
    let w_mkt = p.market_weight.clamp(0.0, 1.0);
    let p_final = if let Some(mp) = de_vig_odds(&odds, 0.90) {
        if w_mkt > 0.0 {
            let raw: Vec<f64> = p_stat.iter().zip(mp.iter()).map(|(&a, &b)| a.max(1e-9).powf(1.0 - w_mkt) * b.max(1e-9).powf(w_mkt)).collect();
            let s: f64 = raw.iter().sum();
            raw.into_iter().map(|v| v / s.max(1e-12)).collect()
        } else { p_stat.clone() }
    } else { p_stat.clone() };
    (p_stat, p_final, odds)
}

/// Valuta un insieme di corse restituendo `(brier_sum, log_loss_sum, count)`.
fn eval_prob_loss(indices: &[usize], races: &[HistoricalRaceRecord], pit: &[Vec<[f64; 4]>], p: &ModelParams, use_tote: bool) -> (f64, f64, usize) {
    let (mut brier, mut ll, mut cnt) = (0.0, 0.0, 0usize);
    for &idx in indices {
        let race = &races[idx];
        let active: Vec<usize> = race.runners.iter().enumerate().filter(|(_, r)| !r.is_scratched).map(|(i, _)| i).collect();
        let Some(w_pos) = active.iter().position(|&i| race.runners[i].actual_finish_pos == Some(1)) else { continue };
        let (_, pf, _) = score_race(race, &pit[idx], p, use_tote);
        for (k, &prob) in pf.iter().enumerate() {
            let y = if k == w_pos { 1.0 } else { 0.0 };
            brier += (prob - y).powi(2);
        }
        ll -= pf[w_pos].clamp(1e-6, 1.0).ln();
        cnt += 1;
    }
    (brier, ll, cnt)
}

/// Simula le puntate su un insieme di indici corsa restituendo `(profit, bets, wins)`.
fn eval_betting(
    indices: &[usize], races: &[HistoricalRaceRecord], pit: &[Vec<[f64; 4]>],
    p: &ModelParams, cfg: &WfoConfig,
) -> (f64, usize, usize) {
    let (mut prof, mut nb, mut nw) = (0.0, 0usize, 0usize);
    for &idx in indices {
        let race = &races[idx];
        let active: Vec<usize> = race.runners.iter().enumerate().filter(|(_, r)| !r.is_scratched).map(|(i, _)| i).collect();
        let (ps, pf, odds) = score_race(race, &pit[idx], p, cfg.use_tote_odds_if_missing);
        if cfg.only_value_bets {
            for k in 0..active.len() {
                let Some(q) = odds[k].filter(|&v| v > 1.0 && v <= p.max_odds) else { continue };
                let edge = (ps[k] * q - 1.0) * 100.0;
                if ps[k] >= p.min_prob && edge >= p.min_edge_pct {
                    nb += 1;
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
                if race.runners[active[best_k]].actual_finish_pos == Some(1) {
                    nw += 1;
                    prof += cfg.stake_eur * (q - 1.0);
                } else {
                    prof -= cfg.stake_eur;
                }
            }
        }
    }
    (prof, nb, nw)
}

/// Calibra i parametri probabilistici e le soglie di puntata sulla sola finestra di backtest `[train]`.
fn optimize_on_train(train_idx: &[usize], races: &[HistoricalRaceRecord], pit: &[Vec<[f64; 4]>], cfg: &WfoConfig) -> ModelParams {
    let mut best = ModelParams::default();
    if train_idx.is_empty() { return best; }
    let mut best_loss = f64::INFINITY;
    for (wf, ws, wa, wc, temp, wm) in param_grid() {
        let cand = ModelParams { w_form: wf, w_speed_class: ws, w_aptitude: wa, w_connections: wc, softmax_temp: temp, market_weight: wm, ..best.clone() };
        let (brier, ll, cnt) = eval_prob_loss(train_idx, races, pit, &cand, cfg.use_tote_odds_if_missing);
        if cnt == 0 { continue; }
        let reg = 0.02 * ((wf - 0.25).powi(2) + (ws - 0.25).powi(2) + (wa - 0.25).powi(2) + (wc - 0.25).powi(2));
        let score = (ll / cnt as f64) + 0.5 * (brier / cnt as f64) + reg;
        if score < best_loss { best_loss = score; best = cand; }
    }
    let mut best_obj = f64::NEG_INFINITY;
    let mut best_thresh = (best.min_edge_pct, best.min_prob, best.max_odds);
    for &edge in &[2.0, 6.0, 10.0, 15.0] {
        for &mp in &[0.08, 0.12, 0.18] {
            for &mo in &[10.0, 18.0, 30.0] {
                let mut cand = best.clone();
                cand.min_edge_pct = edge; cand.min_prob = mp; cand.max_odds = mo;
                let (prof, nb, _) = eval_betting(train_idx, races, pit, &cand, cfg);
                if nb >= 3 {
                    let obj = prof / (nb as f64).sqrt();
                    if obj > best_obj { best_obj = obj; best_thresh = (edge, mp, mo); }
                }
            }
        }
    }
    best.min_edge_pct = best_thresh.0;
    best.min_prob = best_thresh.1;
    best.max_odds = best_thresh.2;
    best
}

/// Esegue il Walk-Forward Optimization procedendo IN AVANTI dal 1° giorno di dati fino alla finestra odierna.
pub fn run_walk_forward(races: &[HistoricalRaceRecord], pit: &[Vec<[f64; 4]>], cfg: &WfoConfig) -> Result<WfoRawOutcome> {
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
    let start_str = cfg
        .start_date
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| d_min.format("%Y-%m-%d").to_string());
    let windows = compute_wfo_windows(&start_str, &cfg.today_date, cfg.backtest_window_days, cfg.prediction_window_days);
    if windows.is_empty() {
        bail!(
            "Finestra di backtest ({} gg) troppo ampia rispetto all'intervallo {} .. {}: riduci la finestra o scarica più storico.",
            cfg.backtest_window_days, start_str, cfg.today_date
        );
    }

    let mut folds = Vec::with_capacity(windows.len());
    let mut daily_map: BTreeMap<String, (usize, f64, usize, usize)> = BTreeMap::new();
    let mut bet_outcomes = Vec::new();
    let (mut oos_brier_sum, mut oos_ll_sum, mut oos_races) = (0.0, 0.0, 0usize);
    let mut last_params = ModelParams::default();
    let (mut tb_s, mut tb_e, mut tp_s, mut tp_e) = (String::new(), String::new(), String::new(), String::new());

    for w in &windows {
        let train_start = parse_iso_date(&w.train_start)?;
        let train_end = parse_iso_date(&w.train_end)?;
        let test_start = parse_iso_date(&w.test_start)?;
        let pred_end = parse_iso_date(&w.test_end)?;
        let eval_end = pred_end.min(today);
        let fold_idx = w.index;

        let train_idx: Vec<usize> = race_dates.iter().filter(|x| x.1 >= train_start && x.1 <= train_end).map(|x| x.0).collect();
        let test_idx: Vec<usize> = race_dates.iter().filter(|x| x.1 >= test_start && x.1 <= eval_end).map(|x| x.0).collect();
        let params = optimize_on_train(&train_idx, races, pit, cfg);
        let (fb, fll, fc) = eval_prob_loss(&test_idx, races, pit, &params, cfg.use_tote_odds_if_missing);
        oos_brier_sum += fb; oos_ll_sum += fll; oos_races += fc;

        let (mut f_prof, mut f_bets, mut f_wins) = (0.0, 0usize, 0usize);
        for &ridx in &test_idx {
            let race = &races[ridx];
            let active: Vec<usize> = race.runners.iter().enumerate().filter(|(_, r)| !r.is_scratched).map(|(i, _)| i).collect();
            let (ps, pf, odds) = score_race(race, &pit[ridx], &params, cfg.use_tote_odds_if_missing);
            let chosen: Vec<usize> = if cfg.only_value_bets {
                (0..active.len()).filter(|&k| {
                    odds[k].map(|q| q > 1.0 && q <= params.max_odds && ps[k] >= params.min_prob && (ps[k] * q - 1.0) * 100.0 >= params.min_edge_pct).unwrap_or(false)
                }).collect()
            } else {
                pf.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal)).map(|x| vec![x.0]).unwrap_or_default()
            };
            for k in chosen {
                let Some(q) = odds[k].filter(|&v| v > 1.0) else { continue };
                let won = race.runners[active[k]].actual_finish_pos == Some(1);
                let pl = if won { cfg.stake_eur * (q - 1.0) } else { -cfg.stake_eur };
                f_prof += pl; f_bets += 1; if won { f_wins += 1; }
                bet_outcomes.push((pl, won, q));
                let entry = daily_map.entry(race.meeting_date.clone()).or_insert((fold_idx, 0.0, 0, 0));
                entry.1 += pl; entry.2 += 1; if won { entry.3 += 1; }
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
            oos_brier: if fc > 0 { fb / fc as f64 } else { 0.0 },
            oos_log_loss: if fc > 0 { fll / fc as f64 } else { 0.0 },
            params: params.clone(),
        });

        last_params = params;
        tb_s = w.train_start.clone();
        tb_e = w.train_end.clone();
        tp_s = w.test_start.clone();
        tp_e = w.test_end.clone();
    }

    Ok(WfoRawOutcome {
        data_start_date: Some(start_str),
        data_end_date: Some(d_max.format("%Y-%m-%d").to_string()),
        folds,
        daily_ledger: daily_map.into_iter().map(|(d, v)| (d, v.0, v.1, v.2, v.3)).collect(),
        bet_outcomes, oos_brier_sum, oos_log_loss_sum: oos_ll_sum, oos_races,
        recommended_today_params: last_params,
        today_backtest_start: tb_s, today_backtest_end: tb_e,
        today_prediction_start: tp_s, today_prediction_end: tp_e,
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
                    HistoricalRunnerRecord { horse_id: "A".into(), horse_name: "A".into(), saddle_number: Some(1), draw_stall: Some(1), is_scratched: false, entry_distance_m: None, weight_kg: Some(57.0), rating_current: Some(80.0), odds_pre_race: Some(3.0), actual_tote_odds: Some(3.0), actual_finish_pos: Some(1), driver_jockey_key: None, trainer_key: None, recent_form_code: None },
                    HistoricalRunnerRecord { horse_id: "B".into(), horse_name: "B".into(), saddle_number: Some(2), draw_stall: Some(2), is_scratched: false, entry_distance_m: None, weight_kg: Some(57.0), rating_current: Some(65.0), odds_pre_race: Some(2.0), actual_tote_odds: Some(2.0), actual_finish_pos: Some(2), driver_jockey_key: None, trainer_key: None, recent_form_code: None },
                ],
            });
            pit.push(vec![[1.0, 1.0, 0.5, 0.5], [-1.0, -1.0, -0.5, -0.5]]);
        }
        let cfg = WfoConfig { backtest_window_days: 5, prediction_window_days: 4, today_date: "2026-12-27".into(), ..Default::default() };
        let res = run_walk_forward(&races, &pit, &cfg).unwrap();
        assert_eq!(res.folds.first().unwrap().train_start, "2026-12-10");
        assert_eq!(res.folds.first().unwrap().test_start, "2026-12-15");
        assert!(res.folds.last().unwrap().is_today_window);
        assert!(res.today_prediction_start <= "2026-12-27".to_string());
        assert!(res.today_prediction_end >= "2026-12-27".to_string());
    }
}
