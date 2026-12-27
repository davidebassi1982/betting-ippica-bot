//! Valutazione giornaliera post-corsa dei pronostici rispetto agli esiti reali.

use ippica_contracts::{
    CompletedRaceComparison, Discipline, EvaluationSummary, GroupMetrics, PredictionOutcome,
    RacePrediction,
};

/// Confronta tutti i pronostici di una giornata con i vincitori ufficiali aggregando per ambito e disciplina.
pub fn evaluate_predictions(races: &[RacePrediction]) -> EvaluationSummary {
    let mut total = GroupMetrics { label: "Totale Giornata".into(), ..Default::default() };
    let mut italia = GroupMetrics { label: "Italia".into(), ..Default::default() };
    let mut estero = GroupMetrics { label: "Estero".into(), ..Default::default() };
    let mut trotto = GroupMetrics { label: "Trotto".into(), ..Default::default() };
    let mut galoppo = GroupMetrics { label: "Galoppo".into(), ..Default::default() };
    let mut comparisons = Vec::new();

    for rp in races {
        let active: Vec<_> = rp.predictions.iter().filter(|p| !p.is_scratched).collect();
        let winner = active.iter().find(|p| p.actual_finish_pos == Some(1)).copied();
        let completed = rp.has_result || winner.is_some();

        let update = |g: &mut GroupMetrics| {
            g.total_races += 1;
            let Some(w) = winner.filter(|_| completed) else {
                g.upcoming_races += 1;
                return;
            };
            g.completed_races += 1;
            if let Some(fav) = active.iter().find(|p| p.rank_in_race == Some(1)) {
                let fav_won = fav.actual_finish_pos == Some(1);
                if fav_won { g.top1_wins += 1; }
                if fav.actual_finish_pos.map(|pos| pos <= rp.place_slots).unwrap_or(false) {
                    g.top1_placed += 1;
                }
                if let Some(q) = rp.win_payout_eur.or(fav.actual_tote_odds).or(fav.odds_current).filter(|&q| q >= 1.0) {
                    g.top1_roi_bets += 1;
                    g.top1_roi_profit_eur += if fav_won { q - 1.0 } else { -1.0 };
                }
            }
            if matches!(w.rank_in_race, Some(1..=3)) { g.top3_wins += 1; }
            for p in &active {
                let y = if p.actual_finish_pos == Some(1) { 1.0 } else { 0.0 };
                g.brier_sum += (p.prob_win_final - y).powi(2);
                if p.features.history_runs_used >= 2
                    && p.prob_win_final >= 0.12
                    && p.value_edge_pct.unwrap_or(-999.0) >= 10.0
                {
                    if let Some(q) = p.odds_current.filter(|&q| q >= 1.0) {
                        g.value_bets += 1;
                        if p.actual_finish_pos == Some(1) {
                            g.value_wins += 1;
                            g.value_profit_eur += q - 1.0;
                        } else {
                            g.value_profit_eur -= 1.0;
                        }
                    }
                }
            }
        };

        update(&mut total);
        if rp.is_foreign { update(&mut estero); } else { update(&mut italia); }
        match rp.discipline {
            Discipline::Trotto => update(&mut trotto),
            Discipline::Galoppo => update(&mut galoppo),
        }

        if let Some(w) = winner.filter(|_| completed) {
            let fav = active.iter().find(|p| p.rank_in_race == Some(1)).copied();
            let outcome = match w.rank_in_race {
                Some(1) => PredictionOutcome::HitTop1,
                Some(2..=3) => PredictionOutcome::HitTop3,
                _ => PredictionOutcome::Miss,
            };
            comparisons.push(CompletedRaceComparison {
                race_db_id: rp.race_db_id,
                scheduled_time: rp.scheduled_time.clone(),
                track_name: rp.track_name.clone(),
                is_foreign: rp.is_foreign,
                discipline: rp.discipline,
                race_number: rp.race_number,
                race_name: rp.race_name.clone(),
                fav_horse_name: fav.map(|f| f.horse_name.clone()).unwrap_or_else(|| "-".into()),
                fav_prob_pct: fav.map(|f| f.prob_win_final * 100.0).unwrap_or(0.0),
                fav_actual_finish: fav.and_then(|f| f.actual_finish.clone()).unwrap_or_else(|| "-".into()),
                winner_horse_name: w.horse_name.clone(),
                winner_saddle: w.saddle_number,
                winner_pred_rank: w.rank_in_race,
                winner_prob_pct: w.prob_win_final * 100.0,
                winner_payout: rp.win_payout_eur.or(w.actual_tote_odds).or(w.odds_current),
                outcome,
            });
        }
    }

    comparisons.sort_by(|a, b| {
        a.scheduled_time
            .cmp(&b.scheduled_time)
            .then_with(|| a.track_name.cmp(&b.track_name))
            .then_with(|| a.race_number.cmp(&b.race_number))
    });

    EvaluationSummary { total, italia, estero, trotto, galoppo, comparisons }
}
