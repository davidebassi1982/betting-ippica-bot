//! Costruzione dell'equity curve e degli indicatori tecnici di profittabilità OOS.

use ippica_contracts::{
    compute_equity_shape_metrics, sample_std_dev, Discipline, EquityPoint, ProfitabilityMetrics,
    WfoSegmentSummary,
};

/// Record giornaliero aggregato di scommesse, profitti reali e attesi prodotto dal motore WFO.
pub type DailyLedgerRow = (String, usize, f64, f64, usize, usize);

/// Singola scommessa simulata `(profitto_netto_eur, profitto_atteso_eur, vinta, quota_giocata, stake_eur)`.
pub type BetOutcomeRow = (f64, f64, bool, f64, f64);

/// Trasforma i ledger giornalieri e l'elenco scommesse in `Vec<EquityPoint>` e `ProfitabilityMetrics`.
pub fn compute_equity_and_metrics(
    daily: &[DailyLedgerRow],
    bets: &[BetOutcomeRow],
    stake_eur: f64,
    oos_brier_sum: f64,
    oos_log_loss_sum: f64,
    oos_races: usize,
) -> (Vec<EquityPoint>, ProfitabilityMetrics) {
    let mut curve = Vec::with_capacity(daily.len());
    let mut cum = 0.0;
    let mut cum_exp = 0.0;
    let mut hwm = 0.0_f64;
    let mut max_dd = 0.0_f64;
    let mut daily_profits = Vec::with_capacity(daily.len());

    for (date, fold_idx, profit, exp_profit, day_bets, day_wins) in daily {
        cum += *profit;
        cum_exp += *exp_profit;
        if cum > hwm { hwm = cum; }
        let dd = hwm - cum;
        if dd > max_dd { max_dd = dd; }
        daily_profits.push(*profit);
        curve.push(EquityPoint {
            date: date.clone(),
            fold_index: *fold_idx,
            daily_profit_eur: *profit,
            cum_profit_eur: cum,
            daily_expected_profit_eur: *exp_profit,
            cum_expected_profit_eur: cum_exp,
            high_water_eur: hwm,
            drawdown_eur: dd,
            daily_bets: *day_bets,
            daily_wins: *day_wins,
        });
    }

    let total_bets = bets.len();
    let total_wins = bets.iter().filter(|b| b.2).count();
    let total_stake_eur: f64 = bets.iter().map(|b| b.4).sum();
    let gross_win: f64 = bets.iter().filter(|b| b.0 > 0.0).map(|b| b.0).sum();
    let gross_loss: f64 = bets.iter().filter(|b| b.0 < 0.0).map(|b| b.0.abs()).sum();
    let net_profit_eur = cum;
    let roi_pct = if total_stake_eur > 0.0 { (net_profit_eur / total_stake_eur) * 100.0 } else { 0.0 };
    let expected_profit_eur: f64 = bets.iter().map(|b| b.1).sum();
    let expected_roi_pct = if total_stake_eur > 0.0 { (expected_profit_eur / total_stake_eur) * 100.0 } else { 0.0 };
    let profit_factor = if gross_loss > 1e-9 { Some(gross_win / gross_loss) } else { None };
    let avg_winning_odds = if total_wins > 0 {
        Some(bets.iter().filter(|b| b.2).map(|b| b.3).sum::<f64>() / total_wins as f64)
    } else {
        None
    };

    let mean_daily = if daily_profits.is_empty() { 0.0 } else { daily_profits.iter().sum::<f64>() / daily_profits.len() as f64 };
    let sharpe_annualized = sample_std_dev(&daily_profits)
        .filter(|&sd| sd > 1e-9)
        .map(|sd| (mean_daily / sd) * 365.0_f64.sqrt());

    let downside: Vec<f64> = daily_profits.iter().copied().filter(|&x| x < 0.0).collect();
    let sortino_annualized = if downside.len() >= 2 {
        let down_var = downside.iter().map(|x| x * x).sum::<f64>() / downside.len() as f64;
        let down_sd = down_var.sqrt();
        (down_sd > 1e-9).then_some((mean_daily / down_sd) * 365.0_f64.sqrt())
    } else {
        None
    };

    let ref_capital = (hwm.max(0.0) + total_stake_eur.min(stake_eur * 25.0)).max(stake_eur * 10.0);
    let max_drawdown_pct = (max_dd / ref_capital) * 100.0;
    let calmar_ratio = (max_dd > 1e-9).then_some(net_profit_eur / max_dd);

    let (mut cur_w, mut max_w, mut cur_l, mut max_l) = (0usize, 0usize, 0usize, 0usize);
    for &(_, _, won, _, _) in bets {
        if won {
            cur_w += 1; cur_l = 0; max_w = max_w.max(cur_w);
        } else {
            cur_l += 1; cur_w = 0; max_l = max_l.max(cur_l);
        }
    }

    let bet_pls: Vec<f64> = bets.iter().map(|b| b.0).collect();
    let (equity_shape_score, _, _) = compute_equity_shape_metrics(&bet_pls, stake_eur);

    let metrics = ProfitabilityMetrics {
        total_bets,
        total_wins,
        total_stake_eur,
        net_profit_eur,
        roi_pct,
        expected_profit_eur,
        expected_roi_pct,
        profit_factor,
        sharpe_annualized,
        sortino_annualized,
        max_drawdown_eur: max_dd,
        max_drawdown_pct,
        calmar_ratio,
        equity_shape_score,
        win_rate_pct: if total_bets > 0 { (total_wins as f64 / total_bets as f64) * 100.0 } else { 0.0 },
        avg_winning_odds,
        expectancy_per_bet_eur: if total_bets > 0 { net_profit_eur / total_bets as f64 } else { 0.0 },
        max_win_streak: max_w,
        max_loss_streak: max_l,
        oos_brier_score: (oos_races > 0).then_some(oos_brier_sum / oos_races as f64),
        oos_log_loss: (oos_races > 0).then_some(oos_log_loss_sum / oos_races as f64),
        oos_races,
    };
    (curve, metrics)
}

/// Costruisce riepilogo statistico ed equity curve OOS per un singolo segmento `(Paese, Disciplina)` o ippodromo.
#[allow(clippy::too_many_arguments)]
pub fn compute_segment_summary_and_curve(
    segment_key: &str,
    country: &str,
    discipline: Discipline,
    track_code: Option<&str>,
    track_name: Option<&str>,
    has_dedicated_model: bool,
    model_label: &str,
    train_races: usize,
    test_races: usize,
    daily: &[DailyLedgerRow],
    bets: &[BetOutcomeRow],
    stake_eur: f64,
    oos_brier_sum: f64,
    oos_log_loss_sum: f64,
    oos_races: usize,
) -> (WfoSegmentSummary, Vec<EquityPoint>) {
    let (curve, m) = compute_equity_and_metrics(
        daily,
        bets,
        stake_eur,
        oos_brier_sum,
        oos_log_loss_sum,
        oos_races,
    );
    let summary = WfoSegmentSummary {
        segment_key: segment_key.to_string(),
        country: country.to_string(),
        discipline,
        track_code: track_code.map(str::to_string),
        track_name: track_name.map(str::to_string),
        has_dedicated_model,
        model_label: model_label.to_string(),
        train_races,
        test_races,
        bets: m.total_bets,
        wins: m.total_wins,
        stake_total_eur: m.total_stake_eur,
        profit_eur: m.net_profit_eur,
        roi_pct: m.roi_pct,
        expected_profit_eur: m.expected_profit_eur,
        expected_roi_pct: m.expected_roi_pct,
        max_drawdown_eur: m.max_drawdown_eur,
        equity_shape_score: m.equity_shape_score,
        oos_brier: m.oos_brier_score.unwrap_or(0.0),
        oos_log_loss: m.oos_log_loss.unwrap_or(0.0),
        tracks: Vec::new(),
    };
    (summary, curve)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifica calcolo drawdown, profit factor, ROI e serie consecutive.
    #[test]
    fn test_equity_and_metrics() {
        let daily = vec![
            ("2026-01-01".into(), 0, 20.0, 5.0, 2, 1),
            ("2026-01-02".into(), 0, -10.0, 2.0, 1, 0),
            ("2026-01-03".into(), 1, -10.0, 3.0, 1, 0),
            ("2026-01-04".into(), 1, 30.0, 5.0, 2, 2),
        ];
        let bets = vec![
            (20.0, 3.0, true, 3.0, 10.0),
            (-10.0, 2.0, false, 4.0, 10.0),
            (-10.0, 3.0, false, 5.0, 10.0),
            (15.0, 2.5, true, 2.5, 10.0),
            (15.0, 4.5, true, 2.5, 10.0),
        ];
        let (curve, m) = compute_equity_and_metrics(&daily, &bets, 10.0, 1.2, 3.4, 4);
        assert_eq!(curve.len(), 4);
        assert!((m.net_profit_eur - 30.0).abs() < 1e-9);
        assert!((m.expected_profit_eur - 15.0).abs() < 1e-9);
        assert!((m.expected_roi_pct - 30.0).abs() < 1e-9);
        assert!((curve.last().unwrap().cum_expected_profit_eur - 15.0).abs() < 1e-9);
        assert!((m.max_drawdown_eur - 20.0).abs() < 1e-9);
        assert!((m.roi_pct - 60.0).abs() < 1e-9);
        assert_eq!(m.max_win_streak, 2);
        assert_eq!(m.max_loss_streak, 2);
        assert!(m.profit_factor.unwrap() > 2.4);
    }
}
