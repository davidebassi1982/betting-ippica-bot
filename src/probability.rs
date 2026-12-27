use crate::models::{
    Discipline, FeatureBreakdown, PastPerformanceRow, RaceContext, RacePrediction,
    RunnerPrediction, StatBreakdownRow,
};
use chrono::NaiveDate;

const W_FORM: f64 = 0.30;
const W_SPEED_CLASS: f64 = 0.28;
const W_APTITUDE: f64 = 0.20;
const W_CONNECTIONS: f64 = 0.22;
const SOFTMAX_TEMP: f64 = 1.15;

pub fn smoothed_rate(successes: f64, trials: f64, prior_mean: f64, prior_weight: f64) -> f64 {
    (successes + prior_weight * prior_mean) / (trials + prior_weight)
}

pub fn place_slots_for_field(active_count: usize) -> u32 {
    if active_count <= 3 {
        1
    } else if active_count <= 7 {
        2
    } else {
        3
    }
}

/// Calcola le probabilità di vittoria e piazzamento per tutti i cavalli di una corsa.
/// Esclude rigorosamente qualsiasi riga `horse_performances` dello stesso giorno o della stessa corsa (zero data leakage).
pub fn compute_race_predictions(ctx: &RaceContext, market_weight: f64) -> RacePrediction {
    let w_mkt = market_weight.clamp(0.0, 1.0);
    let race = &ctx.race;
    let race_date_parsed = NaiveDate::parse_from_str(&race.meeting_date, "%Y-%m-%d").ok();
    let target_key = format!(
        "{}_{}_{}",
        race.track_code, race.meeting_date, race.snai_race_id
    );

    let active_indices: Vec<usize> = race
        .runners
        .iter()
        .enumerate()
        .filter(|(_, r)| !r.is_scratched)
        .map(|(idx, _)| idx)
        .collect();
    let n_active = active_indices.len();
    let place_slots = place_slots_for_field(n_active);

    if n_active == 0 {
        let predictions = race
            .runners
            .iter()
            .map(|r| scratched_prediction(ctx, r, place_slots))
            .collect();
        return RacePrediction {
            race_db_id: ctx.race_db_id,
            meeting_date: race.meeting_date.clone(),
            track_code: race.track_code.clone(),
            track_name: race.track_name.clone(),
            discipline: race.discipline,
            is_foreign: race.is_foreign,
            race_number: race.race_number,
            scheduled_time: race.scheduled_time.clone(),
            is_tqq: race.is_tqq,
            race_name: race.race_name.clone(),
            race_category: race.race_category.clone(),
            prize_eur: race.prize_eur,
            distance_m: race.distance_m,
            track_type: race.track_type.clone(),
            going: race.going.clone(),
            active_runners: 0,
            place_slots,
            market_weight_used: w_mkt,
            has_result: race.has_result,
            win_payout_eur: race.win_payout_eur,
            place_payouts_text: race.place_payouts_text.clone(),
            exacta_payout_eur: race.exacta_payout_eur,
            trio_payout_eur: race.trio_payout_eur,
            predictions,
        };
    }

    // Statistiche di contesto sul campo partenti attivo
    let min_trotto_dist: u32 = active_indices
        .iter()
        .filter_map(|&i| race.runners[i].entry_distance_m.or(race.distance_m))
        .min()
        .unwrap_or(race.distance_m.unwrap_or(1600));

    let unique_dists: std::collections::HashSet<u32> = active_indices
        .iter()
        .filter_map(|&i| race.runners[i].entry_distance_m.or(race.distance_m))
        .collect();
    let is_nastri = race.discipline == Discipline::Trotto && unique_dists.len() > 1;

    let known_weights: Vec<f64> = active_indices
        .iter()
        .filter_map(|&i| race.runners[i].weight_kg)
        .collect();
    let mean_weight = if !known_weights.is_empty() {
        known_weights.iter().sum::<f64>() / known_weights.len() as f64
    } else {
        57.0
    };

    let known_stalls: Vec<f64> = active_indices
        .iter()
        .filter_map(|&i| race.runners[i].draw_stall.map(|v| v as f64))
        .collect();
    let mean_stall = if !known_stalls.is_empty() {
        known_stalls.iter().sum::<f64>() / known_stalls.len() as f64
    } else {
        (n_active as f64 + 1.0) / 2.0
    };

    let today_prize = race.prize_eur.unwrap_or(8000.0).max(1000.0);
    let race_dist = race.distance_m.unwrap_or(min_trotto_dist);

    struct RawRunnerFeats {
        idx: usize,
        form_raw: f64,
        est_km_sec: Option<f64>,
        raw_rating: Option<f64>,
        earnings_idx: f64,
        aptitude_raw: f64,
        connections_raw: f64,
        history_runs_used: usize,
        layoff_days: Option<i64>,
    }

    let mut raw_feats = Vec::with_capacity(n_active);

    for &idx in &active_indices {
        let runner = &race.runners[idx];
        let horse = ctx.horses.get(&runner.horse_id);
        let breakdowns = ctx
            .horse_breakdowns
            .get(&runner.horse_id)
            .map(Vec::as_slice)
            .unwrap_or(&[]);

        // Filtro rigoroso anti-leakage: solo prestazioni precedenti alla data della corsa
        let valid_perfs: Vec<&PastPerformanceRow> = ctx
            .horse_performances
            .get(&runner.horse_id)
            .map(|v| {
                v.iter()
                    .filter(|p| {
                        if p.prestazione_key == target_key {
                            return false;
                        }
                        match p.perf_date.as_deref() {
                            Some(d) => d < race.meeting_date.as_str(),
                            None => true,
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();

        // 1) FORM_RAW
        let (form_raw, layoff_days) = compute_form_feature(
            race.discipline,
            race_date_parsed,
            today_prize,
            runner.recent_form_code.as_deref(),
            breakdowns,
            &valid_perfs,
        );

        // 2) SPEED / CLASS RAW (imputazione cross-field fatta subito dopo)
        let career_runs = horse.map(|h| h.career_runs).unwrap_or(0).max(0) as f64;
        let career_earnings = horse.map(|h| h.career_earnings_eur).unwrap_or(0.0).max(0.0);
        let earnings_idx = (1.0 + career_earnings / career_runs.max(1.0)).ln();

        let (est_km_sec, raw_rating) = match race.discipline {
            Discipline::Trotto => {
                let rec = if race_dist < 1850 {
                    horse
                        .and_then(|h| h.rec_1600_sec)
                        .or_else(|| horse.and_then(|h| h.rec_2000_sec))
                } else {
                    horse
                        .and_then(|h| h.rec_2000_sec)
                        .or_else(|| horse.and_then(|h| h.rec_1600_sec))
                };
                let recent_times: Vec<f64> = valid_perfs
                    .iter()
                    .take(6)
                    .filter_map(|p| p.km_time_sec)
                    .collect();
                let mut est = match (rec, recent_times.is_empty()) {
                    (Some(r), false) => {
                        let avg = weighted_decay_avg(&recent_times, 0.72);
                        Some(0.45 * r + 0.55 * avg)
                    }
                    (Some(r), true) => Some(r),
                    (None, false) => Some(weighted_decay_avg(&recent_times, 0.72)),
                    (None, true) => None,
                };
                if let Some(ref mut km) = est {
                    let entry_dist = runner.entry_distance_m.unwrap_or(min_trotto_dist);
                    if entry_dist > min_trotto_dist {
                        let penalty = 0.75 * ((entry_dist - min_trotto_dist) as f64 / 20.0);
                        *km += penalty;
                    }
                }
                (est, None)
            }
            Discipline::Galoppo => {
                let base_rating = runner
                    .rating_current
                    .or_else(|| runner.rpr_rating)
                    .or_else(|| horse.and_then(|h| h.rating_current));
                let eff = base_rating.map(|r| {
                    let wt = runner.weight_kg.unwrap_or(mean_weight);
                    let trend = runner
                        .rating_prev
                        .map(|prev| (r - prev).clamp(-6.0, 6.0) * 0.25)
                        .unwrap_or(0.0);
                    r - 1.5 * (wt - mean_weight) + trend
                });
                (None, eff)
            }
        };

        // 3) APTITUDE_RAW
        let aptitude_raw = compute_aptitude_feature(
            race.discipline,
            race_dist,
            race.going.as_deref(),
            race.track_type.as_deref(),
            &race.track_name,
            is_nastri,
            runner.saddle_number,
            runner.draw_stall,
            mean_stall,
            breakdowns,
            &valid_perfs,
        );

        // 4) CONNECTIONS_RAW
        let connections_raw = compute_connections_feature(
            ctx,
            runner.driver_jockey_role.as_deref(),
            runner.driver_jockey_slug.as_deref(),
            runner.trainer_slug.as_deref(),
            runner.trainer_name.as_deref(),
            &race.track_name,
            race.discipline,
            is_nastri,
        );

        raw_feats.push(RawRunnerFeats {
            idx,
            form_raw,
            est_km_sec,
            raw_rating,
            earnings_idx,
            aptitude_raw,
            connections_raw,
            history_runs_used: valid_perfs.len(),
            layoff_days,
        });
    }

    // Imputazione media campo per tempo/km (Trotto) o rating (Galoppo)
    let speed_class_raw: Vec<f64> = match race.discipline {
        Discipline::Trotto => {
            let known_km: Vec<f64> = raw_feats.iter().filter_map(|f| f.est_km_sec).collect();
            let mean_km = if !known_km.is_empty() {
                known_km.iter().sum::<f64>() / known_km.len() as f64
            } else {
                76.0
            };
            let earn_z = z_scores(&raw_feats.iter().map(|f| f.earnings_idx).collect::<Vec<_>>());
            let km_z = z_scores(
                &raw_feats
                    .iter()
                    .map(|f| -f.est_km_sec.unwrap_or(mean_km))
                    .collect::<Vec<_>>(),
            );
            km_z.iter()
                .zip(earn_z.iter())
                .map(|(k, e)| 0.70 * k + 0.30 * e)
                .collect()
        }
        Discipline::Galoppo => {
            let known_rt: Vec<f64> = raw_feats.iter().filter_map(|f| f.raw_rating).collect();
            let rated_ratio = known_rt.len() as f64 / n_active as f64;
            let mean_rt = if !known_rt.is_empty() {
                known_rt.iter().sum::<f64>() / known_rt.len() as f64
            } else {
                70.0
            };
            let rt_z = z_scores(
                &raw_feats
                    .iter()
                    .map(|f| {
                        f.raw_rating
                            .unwrap_or(if rated_ratio > 0.70 { mean_rt - 2.0 } else { mean_rt })
                    })
                    .collect::<Vec<_>>(),
            );
            let earn_z = z_scores(&raw_feats.iter().map(|f| f.earnings_idx).collect::<Vec<_>>());
            rt_z.iter()
                .zip(earn_z.iter())
                .map(|(r, e)| 0.75 * r + 0.25 * e)
                .collect()
        }
    };

    let form_z = z_scores(&raw_feats.iter().map(|f| f.form_raw).collect::<Vec<_>>());
    let speed_z = z_scores(&speed_class_raw);
    let apt_z = z_scores(&raw_feats.iter().map(|f| f.aptitude_raw).collect::<Vec<_>>());
    let conn_z = z_scores(&raw_feats.iter().map(|f| f.connections_raw).collect::<Vec<_>>());

    let scores: Vec<f64> = (0..n_active)
        .map(|k| {
            W_FORM * form_z[k]
                + W_SPEED_CLASS * speed_z[k]
                + W_APTITUDE * apt_z[k]
                + W_CONNECTIONS * conn_z[k]
        })
        .collect();

    let stat_probs = if n_active == 1 {
        vec![1.0]
    } else {
        softmax(&scores, SOFTMAX_TEMP)
    };

    // Probabilità implicite di mercato (de-viggate) se almeno il 70% dei cavalli ha quote
    let market_probs: Option<Vec<f64>> = {
        let valid_odds: Vec<f64> = raw_feats
            .iter()
            .filter_map(|f| race.runners[f.idx].odds_current.filter(|&q| q > 1.0))
            .collect();
        if valid_odds.len() as f64 / n_active as f64 >= 0.70 && !valid_odds.is_empty() {
            let max_odd = valid_odds
                .iter()
                .cloned()
                .fold(0.0_f64, f64::max)
                .max(10.0);
            let inv: Vec<f64> = raw_feats
                .iter()
                .map(|f| {
                    let q = race.runners[f.idx]
                        .odds_current
                        .filter(|&q| q > 1.0)
                        .unwrap_or(max_odd * 1.25);
                    1.0 / q
                })
                .collect();
            let sum_inv: f64 = inv.iter().sum();
            if sum_inv > 0.0 {
                Some(inv.into_iter().map(|v| v / sum_inv).collect())
            } else {
                None
            }
        } else {
            None
        }
    };

    // Fusione log-lineare (opinion pool geometrico) tra modello statistico e mercato
    let final_probs: Vec<f64> = if let Some(ref mp) = market_probs {
        if w_mkt > 0.0 {
            let raw: Vec<f64> = stat_probs
                .iter()
                .zip(mp.iter())
                .map(|(&ps, &pm)| ps.max(1e-9).powf(1.0 - w_mkt) * pm.max(1e-9).powf(w_mkt))
                .collect();
            let sum: f64 = raw.iter().sum();
            raw.into_iter().map(|v| v / sum).collect()
        } else {
            stat_probs.clone()
        }
    } else {
        stat_probs.clone()
    };

    let place_probs = harville_place_probabilities(&final_probs, place_slots as usize);

    // Costruzione predizioni attive + ordinamento per prob_win_final desc
    let mut active_preds: Vec<RunnerPrediction> = Vec::with_capacity(n_active);
    for k in 0..n_active {
        let rf = &raw_feats[k];
        let runner = &race.runners[rf.idx];
        let p_stat = stat_probs[k];
        let p_mkt = market_probs.as_ref().map(|mp| mp[k]);
        let p_final = final_probs[k];
        let p_place = place_probs[k];

        let fair_odds_stat = (p_stat > 1e-6).then_some(1.0 / p_stat);
        let fair_odds_final = (p_final > 1e-6).then_some(1.0 / p_final);
        let value_edge_pct = runner.odds_current.map(|q| (p_stat * q - 1.0) * 100.0);

        active_preds.push(RunnerPrediction {
            race_db_id: ctx.race_db_id,
            race_date: race.meeting_date.clone(),
            track_code: race.track_code.clone(),
            track_name: race.track_name.clone(),
            discipline: race.discipline,
            is_foreign: race.is_foreign,
            race_number: race.race_number,
            scheduled_time: race.scheduled_time.clone(),
            race_name: race.race_name.clone(),
            horse_id: runner.horse_id.clone(),
            horse_name: runner.horse_name.clone(),
            saddle_number: runner.saddle_number,
            draw_stall: runner.draw_stall,
            is_scratched: false,
            driver_jockey_name: runner.driver_jockey_name.clone(),
            trainer_name: runner.trainer_name.clone(),
            recent_form_code: runner.recent_form_code.clone(),
            odds_current: runner.odds_current,
            odds_opening: runner.odds_opening,
            weight_kg: runner.weight_kg,
            entry_distance_m: runner.entry_distance_m,
            rating_current: runner.rating_current.or(runner.rpr_rating),
            actual_finish: runner.actual_finish.clone(),
            actual_finish_pos: runner.actual_finish_pos,
            actual_time_or_margin: runner.actual_time_or_margin.clone(),
            actual_tote_odds: runner.actual_tote_odds,
            actual_place_payout_eur: runner.actual_place_payout_eur,
            prob_win_stat: p_stat,
            prob_win_market: p_mkt,
            prob_win_final: p_final,
            prob_place_final: p_place,
            place_slots,
            fair_odds_stat,
            fair_odds_final,
            value_edge_pct,
            rank_in_race: None,
            model_score: scores[k],
            features: FeatureBreakdown {
                form_z: form_z[k],
                speed_class_z: speed_z[k],
                aptitude_z: apt_z[k],
                connections_z: conn_z[k],
                est_km_sec: rf.est_km_sec,
                eff_rating: rf.raw_rating,
                history_runs_used: rf.history_runs_used,
                layoff_days: rf.layoff_days,
            },
        });
    }

    active_preds.sort_by(|a, b| {
        b.prob_win_final
            .partial_cmp(&a.prob_win_final)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for (rank_idx, p) in active_preds.iter_mut().enumerate() {
        p.rank_in_race = Some((rank_idx + 1) as u32);
    }

    // Aggiunge in fondo gli eventuali cavalli ritirati (RT)
    for runner in race.runners.iter().filter(|r| r.is_scratched) {
        active_preds.push(scratched_prediction(ctx, runner, place_slots));
    }

    RacePrediction {
        race_db_id: ctx.race_db_id,
        meeting_date: race.meeting_date.clone(),
        track_code: race.track_code.clone(),
        track_name: race.track_name.clone(),
        discipline: race.discipline,
        is_foreign: race.is_foreign,
        race_number: race.race_number,
        scheduled_time: race.scheduled_time.clone(),
        is_tqq: race.is_tqq,
        race_name: race.race_name.clone(),
        race_category: race.race_category.clone(),
        prize_eur: race.prize_eur,
        distance_m: race.distance_m,
        track_type: race.track_type.clone(),
        going: race.going.clone(),
        active_runners: n_active,
        place_slots,
        market_weight_used: if market_probs.is_some() { w_mkt } else { 0.0 },
        has_result: race.has_result,
        win_payout_eur: race.win_payout_eur,
        place_payouts_text: race.place_payouts_text.clone(),
        exacta_payout_eur: race.exacta_payout_eur,
        trio_payout_eur: race.trio_payout_eur,
        predictions: active_preds,
    }
}

fn scratched_prediction(
    ctx: &RaceContext,
    runner: &crate::models::RunnerEntry,
    place_slots: u32,
) -> RunnerPrediction {
    let race = &ctx.race;
    RunnerPrediction {
        race_db_id: ctx.race_db_id,
        race_date: race.meeting_date.clone(),
        track_code: race.track_code.clone(),
        track_name: race.track_name.clone(),
        discipline: race.discipline,
        is_foreign: race.is_foreign,
        race_number: race.race_number,
        scheduled_time: race.scheduled_time.clone(),
        race_name: race.race_name.clone(),
        horse_id: runner.horse_id.clone(),
        horse_name: runner.horse_name.clone(),
        saddle_number: runner.saddle_number,
        draw_stall: runner.draw_stall,
        is_scratched: true,
        driver_jockey_name: runner.driver_jockey_name.clone(),
        trainer_name: runner.trainer_name.clone(),
        recent_form_code: runner.recent_form_code.clone(),
        odds_current: runner.odds_current,
        odds_opening: runner.odds_opening,
        weight_kg: runner.weight_kg,
        entry_distance_m: runner.entry_distance_m,
        rating_current: runner.rating_current.or(runner.rpr_rating),
        actual_finish: runner.actual_finish.clone(),
        actual_finish_pos: runner.actual_finish_pos,
        actual_time_or_margin: runner.actual_time_or_margin.clone(),
        actual_tote_odds: runner.actual_tote_odds,
        actual_place_payout_eur: runner.actual_place_payout_eur,
        prob_win_stat: 0.0,
        prob_win_market: None,
        prob_win_final: 0.0,
        prob_place_final: 0.0,
        place_slots,
        fair_odds_stat: None,
        fair_odds_final: None,
        value_edge_pct: None,
        rank_in_race: None,
        model_score: 0.0,
        features: FeatureBreakdown {
            form_z: 0.0,
            speed_class_z: 0.0,
            aptitude_z: 0.0,
            connections_z: 0.0,
            est_km_sec: None,
            eff_rating: None,
            history_runs_used: 0,
            layoff_days: None,
        },
    }
}

fn compute_form_feature(
    discipline: Discipline,
    race_date: Option<NaiveDate>,
    today_prize: f64,
    recent_form_code: Option<&str>,
    breakdowns: &[StatBreakdownRow],
    valid_perfs: &[&PastPerformanceRow],
) -> (f64, Option<i64>) {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut rp_count = 0usize;
    let mut non_rt_checked = 0usize;
    let mut layoff_days = None;

    for (idx, p) in valid_perfs.iter().take(8).enumerate() {
        let fin_upper = p
            .finish_raw
            .as_deref()
            .unwrap_or("")
            .trim()
            .to_ascii_uppercase();
        if fin_upper == "RT" || fin_upper == "RIT" {
            continue;
        }

        let delta_days = match (race_date, p.perf_date.as_deref()) {
            (Some(rd), Some(pd_str)) => NaiveDate::parse_from_str(pd_str, "%Y-%m-%d")
                .ok()
                .map(|pd| (rd - pd).num_days().max(1)),
            _ => None,
        };
        if layoff_days.is_none() {
            layoff_days = delta_days;
        }

        let recency_w = delta_days
            .map(|d| (-(d as f64) / 90.0).exp())
            .unwrap_or_else(|| 0.80_f64.powi(idx as i32));

        let class_mult = p
            .prize_eur
            .filter(|&pr| pr > 0.0)
            .map(|pr| ((1.0 + pr).ln() / (1.0 + today_prize).ln()).clamp(0.75, 1.35))
            .unwrap_or(1.0);

        let q = if let Some(pos) = p.finish_pos {
            let m = p.starters.unwrap_or(10).max(pos).max(2) as f64;
            let mut base = (1.0 - (pos - 1) as f64 / (m - 1.0)).max(0.0).powf(1.25);
            if pos == 1 {
                base += 0.15;
            } else if pos == 2 || pos == 3 {
                base += 0.06;
            }
            if discipline == Discipline::Galoppo
                && p.margin_text
                    .as_deref()
                    .map(|mt| mt.to_ascii_uppercase().contains("LONT"))
                    .unwrap_or(false)
            {
                base = (base - 0.12).max(0.02);
            }
            base
        } else {
            if matches!(fin_upper.as_str(), "RP" | "RC" | "NP" | "ARR" | "CAD" | "SQ") {
                rp_count += 1;
            }
            0.05
        };

        if non_rt_checked < 6 {
            non_rt_checked += 1;
        }
        num += recency_w * class_mult * q;
        den += recency_w;
    }

    let mut form_score = if den > 0.0 {
        num / den
    } else if let Some(code) = recent_form_code {
        parse_recent_form_code(code)
    } else {
        0.38
    };

    // Blend con tassi di vittoria/piazzamento smorzati (3 Mesi / 12 Mesi / Carriera)
    let period_row = breakdowns
        .iter()
        .find(|b| b.dimension == "periodo" && b.bucket.eq_ignore_ascii_case("3 mesi") && b.runs > 0)
        .or_else(|| {
            breakdowns
                .iter()
                .find(|b| b.dimension == "periodo" && b.bucket.eq_ignore_ascii_case("12 mesi") && b.runs > 0)
        })
        .or_else(|| {
            breakdowns
                .iter()
                .find(|b| b.dimension == "periodo" && b.bucket.eq_ignore_ascii_case("carriera") && b.runs > 0)
        });

    if let Some(pr) = period_row {
        let runs = pr.runs as f64;
        let wins = pr.wins as f64;
        let placed = (pr.wins + pr.seconds + pr.thirds) as f64;
        let sw = smoothed_rate(wins, runs, 0.11, 8.0);
        let sp = smoothed_rate(placed, runs, 0.34, 8.0);
        let period_score = 0.55 * sw + 0.45 * sp;
        form_score = 0.72 * form_score + 0.28 * (period_score * 1.9);
    }

    // Regolarità Trotto (penalità rotture RP) o rientro lungo Galoppo
    if discipline == Discipline::Trotto && non_rt_checked >= 2 {
        let rp_ratio = rp_count as f64 / non_rt_checked as f64;
        form_score -= 0.18 * rp_ratio;
    } else if discipline == Discipline::Galoppo {
        if let Some(days) = layoff_days {
            if days > 90 {
                form_score -= 0.12;
            }
        }
    }

    (form_score, layoff_days)
}

fn parse_recent_form_code(code: &str) -> f64 {
    let tokens: Vec<&str> = code
        .split('-')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if tokens.is_empty() {
        return 0.38;
    }
    let mut sum = 0.0;
    let mut w_sum = 0.0;
    for (i, tok) in tokens.iter().enumerate() {
        let w = 0.75_f64.powi(i as i32);
        let v = match tok.parse::<u32>() {
            Ok(1) => 0.95,
            Ok(2) => 0.72,
            Ok(3) => 0.55,
            Ok(4) => 0.38,
            Ok(5..=9) => 0.20,
            Ok(_) => 0.12,
            Err(_) => 0.06, // RP, NP, CAD...
        };
        sum += w * v;
        w_sum += w;
    }
    sum / w_sum
}

#[allow(clippy::too_many_arguments)]
fn compute_aptitude_feature(
    discipline: Discipline,
    race_dist: u32,
    going: Option<&str>,
    track_type: Option<&str>,
    track_name: &str,
    is_nastri: bool,
    saddle_number: Option<u32>,
    draw_stall: Option<u32>,
    mean_stall: f64,
    breakdowns: &[StatBreakdownRow],
    valid_perfs: &[&PastPerformanceRow],
) -> f64 {
    match discipline {
        Discipline::Trotto => {
            let dim = if race_dist < 1850 {
                "partenza_1600"
            } else {
                "partenza_2000"
            };
            let target_bucket = if is_nastri {
                "Nastri"
            } else {
                match saddle_number.unwrap_or(5) {
                    1..=7 => "1° Fila Aut.",
                    8..=14 => "2° Fila Aut.",
                    _ => "3° Fila Aut.",
                }
            };
            let row = breakdowns
                .iter()
                .find(|b| b.dimension == dim && b.bucket.contains(target_bucket));
            let mut score = if let Some(b) = row {
                let sw = smoothed_rate(b.wins as f64, b.runs as f64, 0.11, 6.0);
                let sp = smoothed_rate(
                    (b.wins + b.seconds + b.thirds) as f64,
                    b.runs as f64,
                    0.32,
                    6.0,
                );
                0.65 * sw + 0.35 * sp
            } else {
                0.65 * 0.11 + 0.35 * 0.32
            };

            // Affinità pista dalle prestazioni storiche
            let track_lower = track_name.to_ascii_lowercase();
            let (t_runs, t_wins, t_placed) = valid_perfs.iter().fold((0.0, 0.0, 0.0), |acc, p| {
                let match_t = p
                    .track_name
                    .as_deref()
                    .map(|tn| tn.to_ascii_lowercase() == track_lower)
                    .unwrap_or(false);
                if match_t && p.finish_pos.is_some() {
                    let pos = p.finish_pos.unwrap();
                    (
                        acc.0 + 1.0,
                        acc.1 + if pos == 1 { 1.0 } else { 0.0 },
                        acc.2 + if pos <= 3 { 1.0 } else { 0.0 },
                    )
                } else {
                    acc
                }
            });
            if t_runs > 0.0 {
                let tr_score = 0.60 * smoothed_rate(t_wins, t_runs, 0.11, 5.0)
                    + 0.40 * smoothed_rate(t_placed, t_runs, 0.32, 5.0);
                score = 0.65 * score + 0.35 * tr_score;
            }

            // Prior numero di avvio in Autostart
            if !is_nastri {
                score += match saddle_number.unwrap_or(6) {
                    1..=5 => 0.08,
                    6..=7 => 0.0,
                    8..=14 => -0.08,
                    _ => -0.14,
                };
            }
            score
        }
        Discipline::Galoppo => {
            let dist_bucket = if race_dist <= 1250 {
                "1000 - 1200"
            } else if race_dist <= 1650 {
                "1300 - 1600"
            } else if race_dist <= 2050 {
                "1700 - 2000"
            } else if race_dist <= 3000 {
                "2100 - 3000"
            } else {
                "> 3000"
            };
            let dist_score = breakdowns
                .iter()
                .find(|b| b.dimension == "distanza" && b.bucket == dist_bucket)
                .map(|b| {
                    0.65 * smoothed_rate(b.wins as f64, b.runs as f64, 0.11, 6.0)
                        + 0.35
                            * smoothed_rate(
                                (b.wins + b.seconds + b.thirds) as f64,
                                b.runs as f64,
                                0.32,
                                6.0,
                            )
                })
                .unwrap_or(0.1835);

            let g_comb = format!(
                "{} {}",
                going.unwrap_or(""),
                track_type.unwrap_or("")
            )
            .to_ascii_lowercase();
            let going_bucket = if g_comb.contains("all weather") {
                "All Weather"
            } else if g_comb.contains("sabbia") {
                "Sabbia"
            } else if g_comb.contains("l.pesante") || g_comb.contains("l. pesante") {
                "L.Pesante"
            } else if g_comb.contains("pesante") || g_comb.contains("heavy") {
                "Pesante"
            } else {
                "Duro, Buono, Morbido"
            };
            let going_score = breakdowns
                .iter()
                .find(|b| b.dimension == "terreno" && b.bucket == going_bucket)
                .map(|b| {
                    0.65 * smoothed_rate(b.wins as f64, b.runs as f64, 0.11, 6.0)
                        + 0.35
                            * smoothed_rate(
                                (b.wins + b.seconds + b.thirds) as f64,
                                b.runs as f64,
                                0.32,
                                6.0,
                            )
                })
                .unwrap_or(0.1835);

            let mut score = 0.55 * dist_score + 0.45 * going_score;
            if race_dist <= 1600 {
                if let Some(st) = draw_stall {
                    score += -0.015 * (st as f64 - mean_stall);
                }
            }
            score
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_connections_feature(
    ctx: &RaceContext,
    driver_role: Option<&str>,
    driver_slug: Option<&str>,
    trainer_slug: Option<&str>,
    trainer_name: Option<&str>,
    track_name: &str,
    discipline: Discipline,
    is_nastri: bool,
) -> f64 {
    let neutral = 0.65 * 0.11 + 0.35 * 0.32;
    let track_lower = track_name.to_ascii_lowercase();

    let driver_score = if let (Some(role), Some(slug)) = (driver_role, driver_slug) {
        let key = (
            role.to_string(),
            discipline.as_code().to_string(),
            slug.to_string(),
        );
        if let Some(rows) = ctx.person_stats.get(&key) {
            let mut s = rows
                .iter()
                .find(|r| r.dimension == "totale")
                .map(|r| {
                    0.65 * smoothed_rate(r.wins as f64, r.runs as f64, 0.11, 15.0)
                        + 0.35 * smoothed_rate(r.placed as f64, r.runs as f64, 0.32, 15.0)
                })
                .unwrap_or(neutral);

            if let Some(tr) = rows
                .iter()
                .find(|r| r.dimension == "ippodromo" && r.bucket.to_ascii_lowercase() == track_lower)
            {
                let tr_s = 0.65 * smoothed_rate(tr.wins as f64, tr.runs as f64, 0.11, 10.0)
                    + 0.35 * smoothed_rate(tr.placed as f64, tr.runs as f64, 0.32, 10.0);
                s = 0.70 * s + 0.30 * tr_s;
            }

            if discipline == Discipline::Trotto {
                let target = if is_nastri { "nastri" } else { "autostart" };
                if let Some(st) = rows.iter().find(|r| {
                    r.dimension == "partenza" && r.bucket.to_ascii_lowercase().contains(target)
                }) {
                    let st_s = 0.65 * smoothed_rate(st.wins as f64, st.runs as f64, 0.11, 12.0)
                        + 0.35 * smoothed_rate(st.placed as f64, st.runs as f64, 0.32, 12.0);
                    s = 0.85 * s + 0.15 * st_s;
                }
            }

            if let Some(tn) = trainer_name {
                let tn_lower = tn.to_ascii_lowercase();
                if let Some(syn) = rows.iter().find(|r| {
                    r.dimension == "allenatore" && r.bucket.to_ascii_lowercase() == tn_lower
                }) {
                    let syn_s = smoothed_rate(syn.wins as f64, syn.runs as f64, 0.11, 8.0);
                    s = 0.85 * s + 0.15 * (syn_s * 1.6);
                }
            }
            s
        } else {
            neutral
        }
    } else {
        neutral
    };

    let trainer_score = if let Some(slug) = trainer_slug {
        let key = (
            "allenatore".to_string(),
            discipline.as_code().to_string(),
            slug.to_string(),
        );
        ctx.person_stats
            .get(&key)
            .and_then(|rows| rows.iter().find(|r| r.dimension == "totale"))
            .map(|r| {
                0.65 * smoothed_rate(r.wins as f64, r.runs as f64, 0.11, 15.0)
                    + 0.35 * smoothed_rate(r.placed as f64, r.runs as f64, 0.32, 15.0)
            })
            .unwrap_or(neutral)
    } else {
        neutral
    };

    0.65 * driver_score + 0.35 * trainer_score
}

fn weighted_decay_avg(values: &[f64], decay: f64) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (i, &v) in values.iter().enumerate() {
        let w = decay.powi(i as i32);
        num += w * v;
        den += w;
    }
    num / den.max(1e-9)
}

fn z_scores(values: &[f64]) -> Vec<f64> {
    if values.is_empty() {
        return Vec::new();
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    let std = var.sqrt();
    if std < 1e-6 {
        return vec![0.0; values.len()];
    }
    values
        .iter()
        .map(|v| ((v - mean) / std).clamp(-2.8, 2.8))
        .collect()
}

fn softmax(logits: &[f64], temperature: f64) -> Vec<f64> {
    if logits.is_empty() {
        return Vec::new();
    }
    let scaled: Vec<f64> = logits.iter().map(|x| x * temperature).collect();
    let max_val = scaled.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scaled.iter().map(|x| (x - max_val).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

/// Formula di Harville esatta per la probabilità di piazzamento nei primi `k` (1, 2 o 3).
pub fn harville_place_probabilities(win_probs: &[f64], k: usize) -> Vec<f64> {
    let n = win_probs.len();
    if n == 0 {
        return Vec::new();
    }
    if k <= 1 || n <= 1 {
        return win_probs.to_vec();
    }

    let mut out = vec![0.0; n];
    for i in 0..n {
        let pi = win_probs[i];
        let mut p_top2 = pi;
        for a in 0..n {
            if a == i {
                continue;
            }
            let pa = win_probs[a];
            let rem1 = (1.0 - pa).max(1e-12);
            p_top2 += pa * (pi / rem1);
        }
        if k == 2 {
            out[i] = p_top2.clamp(0.0, 0.999);
            continue;
        }
        // k >= 3
        let mut p_third = 0.0;
        for a in 0..n {
            if a == i {
                continue;
            }
            let pa = win_probs[a];
            let rem1 = (1.0 - pa).max(1e-12);
            for b in 0..n {
                if b == i || b == a {
                    continue;
                }
                let pb = win_probs[b];
                let rem2 = (1.0 - pa - pb).max(1e-12);
                p_third += pa * (pb / rem1) * (pi / rem2);
            }
        }
        out[i] = (p_top2 + p_third).clamp(0.0, 0.999);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{HorseDetails, RaceDetail, RunnerEntry};
    use std::collections::HashMap;

    fn make_runner(id: &str, name: &str, saddle: u32, odds: f64, rating: f64, scratched: bool) -> RunnerEntry {
        RunnerEntry {
            horse_id: id.into(),
            horse_name: name.into(),
            horse_bio_code: Some("mb4".into()),
            sex: Some("m".into()),
            coat: Some("b".into()),
            age: Some(4),
            prestazioni_url: None,
            saddle_number: if scratched { None } else { Some(saddle) },
            draw_stall: Some(saddle),
            is_scratched: scratched,
            recent_form_code: Some("1-2-1".into()),
            entry_distance_m: None,
            weight_kg: Some(57.0),
            equipment: None,
            rating_current: Some(rating),
            rating_prev: Some(rating),
            rpr_rating: None,
            odds_current: Some(odds),
            odds_opening: Some(odds),
            driver_jockey_name: Some("Fantino".into()),
            driver_jockey_role: Some("fantino".into()),
            driver_jockey_slug: Some("fantino".into()),
            driver_jockey_url: None,
            is_apprentice: false,
            trainer_name: Some("Allenatore".into()),
            trainer_slug: Some("allenatore".into()),
            trainer_url: None,
            owner_name: None,
            sire: None,
            dam: None,
            actual_finish: None,
            actual_finish_pos: None,
            actual_time_or_margin: None,
            actual_tote_odds: None,
            actual_place_payout_eur: None,
        }
    }

    #[test]
    fn test_harville_sums_to_k() {
        let p = vec![0.35, 0.25, 0.15, 0.10, 0.06, 0.04, 0.03, 0.02];
        let p2 = harville_place_probabilities(&p, 2);
        let sum2: f64 = p2.iter().sum();
        assert!((sum2 - 2.0).abs() < 1e-6, "sum2={sum2}");

        let p3 = harville_place_probabilities(&p, 3);
        let sum3: f64 = p3.iter().sum();
        assert!((sum3 - 3.0).abs() < 1e-6, "sum3={sum3}");
    }

    #[test]
    fn test_probabilities_normalize_and_no_leakage() {
        let mut horses = HashMap::new();
        for (id, rt) in [("H1", 85.0), ("H2", 75.0), ("H3", 65.0), ("H4", 60.0)] {
            horses.insert(
                id.to_string(),
                HorseDetails {
                    horse_id: id.into(),
                    discipline: Discipline::Galoppo,
                    name: Some(id.into()),
                    country: Some("ITA".into()),
                    sex: None,
                    coat: None,
                    age: None,
                    sire: None,
                    dam: None,
                    breeder: None,
                    rating_current: Some(rt),
                    rec_1600_sec: None,
                    rec_2000_sec: None,
                    career_runs: 10,
                    career_wins: 2,
                    career_seconds: 2,
                    career_thirds: 1,
                    career_earnings_eur: 15000.0,
                },
            );
        }

        // Inseriamo una prestazione della STESSA corsa (deve essere ignorata!)
        let mut perfs = HashMap::new();
        perfs.insert(
            "H3".to_string(),
            vec![PastPerformanceRow {
                prestazione_key: "IT11_2026-12-27_213".into(),
                perf_date: Some("2026-12-27".into()),
                perf_date_raw: Some("27 Dic 26".into()),
                finish_raw: Some("1".into()),
                finish_pos: Some(1),
                starters: Some(4),
                track_name: Some("Napoli".into()),
                prize_eur: Some(5500.0),
                race_category: Some("RECLAMARE".into()),
                distance_m: Some(1500),
                track_type: Some("P.Grande".into()),
                specialty: Some("Piana".into()),
                going: Some("Morbido".into()),
                km_time_sec: None,
                margin_text: None,
                saddle_number: Some(3),
                draw_stall: Some(3),
                shoes: None,
                equipment: None,
                weight_kg: Some(57.0),
                tote_odds: Some(10.0),
                driver_jockey_name: None,
            }],
        );

        let ctx = RaceContext {
            race_db_id: 1,
            race: RaceDetail {
                meeting_date: "2026-12-27".into(),
                track_code: "IT11".into(),
                track_name: "Napoli".into(),
                discipline: Discipline::Galoppo,
                is_foreign: false,
                snai_race_id: "213".into(),
                race_number: 1,
                scheduled_time: "14:23".into(),
                is_tqq: false,
                race_name: "TEST".into(),
                race_category: Some("RECLAMARE".into()),
                conditions_text: None,
                prize_eur: Some(5500.0),
                distance_m: Some(1500),
                track_type: Some("P.Grande".into()),
                specialty: Some("Piana".into()),
                going: Some("Buono".into()),
                commentary: None,
                source_url: "https://ippica.snai.it".into(),
                has_result: false,
                win_payout_eur: None,
                place_payouts_text: None,
                exacta_payout_eur: None,
                trio_payout_eur: None,
                result_url: None,
                result_updated_at: None,
                runners: vec![
                    make_runner("H1", "BEST", 1, 2.0, 85.0, false),
                    make_runner("H2", "MID", 2, 4.0, 75.0, false),
                    make_runner("H3", "LOW", 3, 10.0, 65.0, false),
                    make_runner("H4", "RITIRATO", 4, 20.0, 60.0, true),
                ],
            },
            horses,
            horse_breakdowns: HashMap::new(),
            horse_performances: perfs,
            person_stats: HashMap::new(),
        };

        let rp = compute_race_predictions(&ctx, 0.30);
        assert_eq!(rp.active_runners, 3);
        assert_eq!(rp.place_slots, 1);

        let sum_final: f64 = rp.predictions.iter().map(|p| p.prob_win_final).sum();
        assert!((sum_final - 1.0).abs() < 1e-9);

        let h1 = rp.predictions.iter().find(|p| p.horse_id == "H1").unwrap();
        let h3 = rp.predictions.iter().find(|p| p.horse_id == "H3").unwrap();
        let h4 = rp.predictions.iter().find(|p| p.horse_id == "H4").unwrap();

        assert!(h1.prob_win_final > h3.prob_win_final);
        assert_eq!(h3.features.history_runs_used, 0, "Zero data leakage violato!");
        assert_eq!(h4.prob_win_final, 0.0);
        assert_eq!(h4.rank_in_race, None);
    }

    #[test]
    fn test_db_roundtrip() {
        let mut db = crate::db::Database::open_in_memory().unwrap();
        let m = crate::models::MeetingSummary {
            section: "oggi".into(),
            meeting_date: "2026-12-27".into(),
            track_code: "IT11".into(),
            track_name: "Napoli".into(),
            discipline: Discipline::Galoppo,
            is_foreign: false,
            url: "https://ippica.snai.it/partenti/G/IT11/2026-12-27".into(),
            pdf_url: None,
            races: vec![],
        };
        let mid = db.upsert_meeting(&m, "2026-12-27T12:00:00Z").unwrap();
        let race = RaceDetail {
            meeting_date: "2026-12-27".into(),
            track_code: "IT11".into(),
            track_name: "Napoli".into(),
            discipline: Discipline::Galoppo,
            is_foreign: false,
            snai_race_id: "213".into(),
            race_number: 1,
            scheduled_time: "14:23".into(),
            is_tqq: false,
            race_name: "PREMIO TEST".into(),
            race_category: None,
            conditions_text: None,
            prize_eur: Some(5500.0),
            distance_m: Some(1500),
            track_type: None,
            specialty: None,
            going: Some("Buono".into()),
            commentary: None,
            source_url: "https://ippica.snai.it/partenti/G/IT11/2026-12-27/213".into(),
            has_result: false,
            win_payout_eur: None,
            place_payouts_text: None,
            exacta_payout_eur: None,
            trio_payout_eur: None,
            result_url: None,
            result_updated_at: None,
            runners: vec![make_runner("H1", "CAVALLO UNO", 1, 2.5, 80.0, false)],
        };
        let rid = db
            .upsert_race_and_entries(mid, &race, "2026-12-27T12:00:00Z")
            .unwrap();
        assert!(rid > 0);
        let summary = db.stats_summary().unwrap();
        assert_eq!(summary.meetings, 1);
        assert_eq!(summary.races, 1);
        assert_eq!(summary.race_entries, 1);
    }
}
