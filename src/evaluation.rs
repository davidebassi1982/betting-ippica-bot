use crate::models::{
    CompletedRaceComparison, Discipline, EvaluationSummary, GroupMetrics, PredictionOutcome,
    RacePrediction,
};

pub fn evaluate_predictions(races: &[RacePrediction]) -> EvaluationSummary {
    let mut total = GroupMetrics {
        label: "Totale Giornata".into(),
        ..Default::default()
    };
    let mut italia = GroupMetrics {
        label: "Italia".into(),
        ..Default::default()
    };
    let mut estero = GroupMetrics {
        label: "Estero".into(),
        ..Default::default()
    };
    let mut trotto = GroupMetrics {
        label: "Trotto".into(),
        ..Default::default()
    };
    let mut galoppo = GroupMetrics {
        label: "Galoppo".into(),
        ..Default::default()
    };

    let mut comparisons = Vec::new();

    for rp in races {
        let active: Vec<_> = rp.predictions.iter().filter(|p| !p.is_scratched).collect();
        let winner = active.iter().find(|p| p.actual_finish_pos == Some(1)).copied();
        let completed = rp.has_result || winner.is_some();

        let update_group = |g: &mut GroupMetrics, comp_opt: Option<&CompletedRaceComparison>| {
            g.total_races += 1;
            if !completed {
                g.upcoming_races += 1;
                return;
            }
            let Some(w) = winner else {
                g.upcoming_races += 1;
                return;
            };
            g.completed_races += 1;

            if let Some(fav) = active.iter().find(|p| p.rank_in_race == Some(1)) {
                let fav_won = fav.actual_finish_pos == Some(1);
                if fav_won {
                    g.top1_wins += 1;
                }
                if let Some(pos) = fav.actual_finish_pos {
                    if pos <= rp.place_slots {
                        g.top1_placed += 1;
                    }
                }
                // ROI €1 flat sul favorito #1 se abbiamo una quota/payout nota
                let win_quote = rp
                    .win_payout_eur
                    .or(fav.actual_tote_odds)
                    .or(fav.odds_current);
                if let Some(q) = win_quote {
                    if q >= 1.0 {
                        g.top1_roi_bets += 1;
                        if fav_won {
                            g.top1_roi_profit_eur += q - 1.0;
                        } else {
                            g.top1_roi_profit_eur -= 1.0;
                        }
                    }
                }
            }

            if matches!(w.rank_in_race, Some(1..=3)) {
                g.top3_wins += 1;
            }

            let mut race_brier = 0.0;
            for p in &active {
                let y = if p.actual_finish_pos == Some(1) {
                    1.0
                } else {
                    0.0
                };
                race_brier += (p.prob_win_final - y).powi(2);

                // Value bets ROI (€1 flat)
                if p.features.history_runs_used >= 2
                    && p.prob_win_stat >= 0.12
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
            g.brier_sum += race_brier;
            let _ = comp_opt;
        };

        let comp = if completed {
            if let Some(w) = winner {
                let fav = active.iter().find(|p| p.rank_in_race == Some(1)).copied();
                let outcome = match w.rank_in_race {
                    Some(1) => PredictionOutcome::HitTop1,
                    Some(2..=3) => PredictionOutcome::HitTop3,
                    _ => PredictionOutcome::Miss,
                };
                Some(CompletedRaceComparison {
                    race_db_id: rp.race_db_id,
                    scheduled_time: rp.scheduled_time.clone(),
                    track_name: rp.track_name.clone(),
                    is_foreign: rp.is_foreign,
                    discipline: rp.discipline,
                    race_number: rp.race_number,
                    race_name: rp.race_name.clone(),
                    fav_horse_name: fav
                        .map(|f| f.horse_name.clone())
                        .unwrap_or_else(|| "-".into()),
                    fav_prob_pct: fav.map(|f| f.prob_win_final * 100.0).unwrap_or(0.0),
                    fav_actual_finish: fav
                        .and_then(|f| f.actual_finish.clone())
                        .unwrap_or_else(|| "-".into()),
                    winner_horse_name: w.horse_name.clone(),
                    winner_saddle: w.saddle_number,
                    winner_pred_rank: w.rank_in_race,
                    winner_prob_pct: w.prob_win_final * 100.0,
                    winner_payout: rp
                        .win_payout_eur
                        .or(w.actual_tote_odds)
                        .or(w.odds_current),
                    outcome,
                })
            } else {
                None
            }
        } else {
            None
        };

        update_group(&mut total, comp.as_ref());
        if rp.is_foreign {
            update_group(&mut estero, comp.as_ref());
        } else {
            update_group(&mut italia, comp.as_ref());
        }
        match rp.discipline {
            Discipline::Trotto => update_group(&mut trotto, comp.as_ref()),
            Discipline::Galoppo => update_group(&mut galoppo, comp.as_ref()),
        }

        if let Some(c) = comp {
            comparisons.push(c);
        }
    }

    comparisons.sort_by(|a, b| {
        a.scheduled_time
            .cmp(&b.scheduled_time)
            .then_with(|| a.track_name.cmp(&b.track_name))
            .then_with(|| a.race_number.cmp(&b.race_number))
    });

    EvaluationSummary {
        total,
        italia,
        estero,
        trotto,
        galoppo,
        comparisons,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{FeatureBreakdown, RunnerPrediction};

    fn mk_pred(
        id: &str,
        rank: u32,
        prob: f64,
        actual_pos: Option<u32>,
        odds: f64,
    ) -> RunnerPrediction {
        RunnerPrediction {
            race_db_id: 1,
            race_date: "2026-12-27".into(),
            track_code: "IT11".into(),
            track_name: "Napoli".into(),
            discipline: Discipline::Galoppo,
            is_foreign: false,
            race_number: 1,
            scheduled_time: "14:00".into(),
            race_name: "TEST".into(),
            horse_id: id.into(),
            horse_name: id.into(),
            saddle_number: Some(rank),
            draw_stall: Some(rank),
            is_scratched: false,
            driver_jockey_name: None,
            trainer_name: None,
            recent_form_code: None,
            odds_current: Some(odds),
            odds_opening: Some(odds),
            weight_kg: None,
            entry_distance_m: None,
            rating_current: None,
            actual_finish: actual_pos.map(|p| p.to_string()),
            actual_finish_pos: actual_pos,
            actual_time_or_margin: None,
            actual_tote_odds: Some(odds),
            actual_place_payout_eur: None,
            prob_win_stat: prob,
            prob_win_market: Some(prob),
            prob_win_final: prob,
            prob_place_final: (prob * 2.0).min(0.95),
            place_slots: 2,
            fair_odds_stat: Some(1.0 / prob),
            fair_odds_final: Some(1.0 / prob),
            value_edge_pct: Some(0.0),
            rank_in_race: Some(rank),
            model_score: 0.0,
            features: FeatureBreakdown {
                form_z: 0.0,
                speed_class_z: 0.0,
                aptitude_z: 0.0,
                connections_z: 0.0,
                est_km_sec: None,
                eff_rating: None,
                history_runs_used: 3,
                layoff_days: None,
            },
        }
    }

    #[test]
    fn test_evaluation_metrics_hit_and_miss() {
        let r1 = RacePrediction {
            race_db_id: 1,
            meeting_date: "2026-12-27".into(),
            track_code: "IT11".into(),
            track_name: "Napoli".into(),
            discipline: Discipline::Galoppo,
            is_foreign: false,
            race_number: 1,
            scheduled_time: "14:00".into(),
            is_tqq: false,
            race_name: "R1".into(),
            race_category: None,
            prize_eur: None,
            distance_m: None,
            track_type: None,
            going: None,
            has_result: true,
            win_payout_eur: Some(2.5),
            place_payouts_text: None,
            exacta_payout_eur: None,
            trio_payout_eur: None,
            active_runners: 2,
            place_slots: 2,
            market_weight_used: 0.3,
            predictions: vec![
                mk_pred("FAV", 1, 0.7, Some(1), 2.5),
                mk_pred("DOG", 2, 0.3, Some(2), 4.0),
            ],
        };
        let mut r2 = r1.clone();
        r2.race_db_id = 2;
        r2.is_foreign = true;
        r2.discipline = Discipline::Trotto;
        r2.win_payout_eur = Some(5.0);
        r2.predictions = vec![
            mk_pred("FAV2", 1, 0.6, Some(2), 2.0),
            mk_pred("DOG2", 2, 0.4, Some(1), 5.0),
        ];

        let ev = evaluate_predictions(&[r1, r2]);
        assert_eq!(ev.total.completed_races, 2);
        assert_eq!(ev.total.top1_wins, 1);
        assert_eq!(ev.total.top3_wins, 2);
        assert_eq!(ev.total.top1_placed, 2);
        assert!((ev.total.top1_roi_profit_eur - 0.5).abs() < 1e-6); // (2.5-1) + (-1) = +0.5
        assert_eq!(ev.italia.completed_races, 1);
        assert_eq!(ev.estero.completed_races, 1);
        assert_eq!(ev.galoppo.completed_races, 1);
        assert_eq!(ev.trotto.completed_races, 1);
        assert_eq!(ev.comparisons[0].outcome, PredictionOutcome::HitTop1);
        assert_eq!(ev.comparisons[1].outcome, PredictionOutcome::HitTop3);
    }
}
