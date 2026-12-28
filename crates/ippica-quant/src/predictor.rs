//! Modello probabilistico parametrizzato per singola corsa con protezione anti-leakage.

use chrono::NaiveDate;
use ippica_contracts::{
    apply_market_residual, blend_residual_market_probs, de_vig_odds, encode_going_score,
    encode_layoff_score, encode_sex_bonus, harville_place_probabilities,
    parse_galoppo_margin_lengths, place_slots_for_field, smoothed_rate, softmax,
    weighted_decay_avg, z_scores, Discipline, FeatureBreakdown, ModelParams, PastPerformanceRow,
    RaceContext, RacePrediction, RunnerEntry, RunnerPrediction, StatBreakdownRow, NN_INPUT_DIM,
};
use std::collections::HashSet;

/// Calcola le probabilità di vittoria e piazzamento per singola corsa usando esclusivamente il modello dell'ippodromo (se presente).
pub fn compute_race_predictions(ctx: &RaceContext, params: &ModelParams) -> RacePrediction {
    let country = ippica_contracts::country_from_track_code(&ctx.race.track_code, ctx.race.is_foreign);
    let (eff_params, _model_used) = params.effective_for_race(country, ctx.race.discipline, &ctx.race.track_code);
    let params = &eff_params;
    let (w_form, w_speed, w_apt, w_conn) = params.normalized_weights();
    let w_mkt = params.market_weight.clamp(0.0, 1.0);
    let race = &ctx.race;
    let race_date = NaiveDate::parse_from_str(&race.meeting_date, "%Y-%m-%d").ok();
    let target_key = format!("{}_{}_{}", race.track_code, race.meeting_date, race.snai_race_id);

    let active_idx: Vec<usize> = race
        .runners
        .iter()
        .enumerate()
        .filter(|(_, r)| !r.is_scratched)
        .map(|(i, _)| i)
        .collect();
    let n_active = active_idx.len();
    let place_slots = place_slots_for_field(n_active);

    if n_active == 0 {
        return RacePrediction {
            race_db_id: ctx.race_db_id, meeting_date: race.meeting_date.clone(),
            track_code: race.track_code.clone(), track_name: race.track_name.clone(),
            discipline: race.discipline, is_foreign: race.is_foreign, race_number: race.race_number,
            scheduled_time: race.scheduled_time.clone(), is_tqq: race.is_tqq,
            race_name: race.race_name.clone(), race_category: race.race_category.clone(),
            prize_eur: race.prize_eur, distance_m: race.distance_m,
            track_type: race.track_type.clone(), going: race.going.clone(),
            has_result: race.has_result, win_payout_eur: race.win_payout_eur,
            place_payouts_text: race.place_payouts_text.clone(),
            exacta_payout_eur: race.exacta_payout_eur, trio_payout_eur: race.trio_payout_eur,
            active_runners: 0, place_slots, market_weight_used: w_mkt,
            predictions: race.runners.iter().map(|r| scratched_pred(ctx, r, place_slots)).collect(),
        };
    }

    let min_dist = active_idx.iter().filter_map(|&i| race.runners[i].entry_distance_m.or(race.distance_m)).min().unwrap_or(1600);
    let uniq_dists: HashSet<u32> = active_idx.iter().filter_map(|&i| race.runners[i].entry_distance_m.or(race.distance_m)).collect();
    let is_nastri = race.discipline == Discipline::Trotto && uniq_dists.len() > 1;
    let kw: Vec<f64> = active_idx.iter().filter_map(|&i| race.runners[i].weight_kg).collect();
    let mean_wt = if kw.is_empty() { 57.0 } else { kw.iter().sum::<f64>() / kw.len() as f64 };
    let ks: Vec<f64> = active_idx.iter().filter_map(|&i| race.runners[i].draw_stall.map(|v| v as f64)).collect();
    let mean_stall = if ks.is_empty() { (n_active as f64 + 1.0) / 2.0 } else { ks.iter().sum::<f64>() / ks.len() as f64 };
    let today_prize = race.prize_eur.unwrap_or(8000.0).max(1000.0);
    let race_dist = race.distance_m.unwrap_or(min_dist);

    struct RawF { idx: usize, form: f64, km: Option<f64>, rt: Option<f64>, earn: f64, apt: f64, conn: f64, used: usize, layoff: Option<i64> }
    let mut raws = Vec::with_capacity(n_active);
    for &idx in &active_idx {
        let run = &race.runners[idx];
        let horse = ctx.horses.get(&run.horse_id);
        let bds = ctx.horse_breakdowns.get(&run.horse_id).map(Vec::as_slice).unwrap_or(&[]);
        let valid_perfs: Vec<&PastPerformanceRow> = ctx
            .horse_performances
            .get(&run.horse_id)
            .map(|v| {
                v.iter()
                    .filter(|p| p.prestazione_key != target_key && p.perf_date.as_deref().map(|d| d < race.meeting_date.as_str()).unwrap_or(true))
                    .collect()
            })
            .unwrap_or_default();

        let (form, layoff) = form_feature(race.discipline, race_date, today_prize, run.recent_form_code.as_deref(), bds, &valid_perfs);
        let c_runs = horse.map(|h| h.career_runs).unwrap_or(0).max(1) as f64;
        let earn = (1.0 + horse.map(|h| h.career_earnings_eur).unwrap_or(0.0).max(0.0) / c_runs).ln();
        let (km, rt) = match race.discipline {
            Discipline::Trotto => {
                let rec = if race_dist < 1850 { horse.and_then(|h| h.rec_1600_sec.or(h.rec_2000_sec)) } else { horse.and_then(|h| h.rec_2000_sec.or(h.rec_1600_sec)) };
                let times: Vec<f64> = valid_perfs.iter().take(6).filter_map(|p| p.km_time_sec).collect();
                let mut est = match (rec, times.is_empty()) {
                    (Some(r), false) => Some(0.45 * r + 0.55 * weighted_decay_avg(&times, 0.72)),
                    (Some(r), true) => Some(r),
                    (None, false) => Some(weighted_decay_avg(&times, 0.72)),
                    (None, true) => None,
                };
                if let Some(ref mut v) = est {
                    let ed = run.entry_distance_m.unwrap_or(min_dist);
                    if ed > min_dist { *v += 0.75 * ((ed - min_dist) as f64 / 20.0); }
                }
                (est, None)
            }
            Discipline::Galoppo => {
                let base_rt = run.rating_current.or(run.rpr_rating).or_else(|| horse.and_then(|h| h.rating_current));
                let eff = base_rt.map(|r| {
                    let trend = run.rating_prev.map(|p| (r - p).clamp(-6.0, 6.0) * 0.25).unwrap_or(0.0);
                    r - 1.5 * (run.weight_kg.unwrap_or(mean_wt) - mean_wt) + trend
                });
                (None, eff)
            }
        };
        let apt = aptitude_feature(race.discipline, race_dist, race.going.as_deref(), race.track_type.as_deref(), &race.track_name, is_nastri, run.saddle_number, run.draw_stall, mean_stall, bds, &valid_perfs);
        let conn = connections_feature(ctx, run, &race.track_name, race.discipline, is_nastri);
        raws.push(RawF { idx, form, km, rt, earn, apt, conn, used: valid_perfs.len(), layoff });
    }

    let speed_raw: Vec<f64> = match race.discipline {
        Discipline::Trotto => {
            let known: Vec<f64> = raws.iter().filter_map(|f| f.km).collect();
            let mk = if known.is_empty() { 76.0 } else { known.iter().sum::<f64>() / known.len() as f64 };
            let kz = z_scores(&raws.iter().map(|f| -f.km.unwrap_or(mk)).collect::<Vec<_>>());
            let ez = z_scores(&raws.iter().map(|f| f.earn).collect::<Vec<_>>());
            kz.iter().zip(ez.iter()).map(|(a, b)| 0.70 * a + 0.30 * b).collect()
        }
        Discipline::Galoppo => {
            let known: Vec<f64> = raws.iter().filter_map(|f| f.rt).collect();
            let mr = if known.is_empty() { 70.0 } else { known.iter().sum::<f64>() / known.len() as f64 };
            let pen = if known.len() as f64 / n_active as f64 > 0.70 { 2.0 } else { 0.0 };
            let rz = z_scores(&raws.iter().map(|f| f.rt.unwrap_or(mr - pen)).collect::<Vec<_>>());
            let ez = z_scores(&raws.iter().map(|f| f.earn).collect::<Vec<_>>());
            rz.iter().zip(ez.iter()).map(|(a, b)| 0.75 * a + 0.25 * b).collect()
        }
    };

    let form_z = z_scores(&raws.iter().map(|f| f.form).collect::<Vec<_>>());
    let speed_z = z_scores(&speed_raw);
    let apt_z = z_scores(&raws.iter().map(|f| f.apt).collect::<Vec<_>>());
    let conn_z = z_scores(&raws.iter().map(|f| f.conn).collect::<Vec<_>>());

    // Guardia rigorosa: de-vig solo se >= 90% dei partenti attivi ha quota pre-gara
    let odds_vec: Vec<Option<f64>> = raws.iter().map(|f| race.runners[f.idx].odds_current).collect();
    let market_probs = de_vig_odds(&odds_vec, 0.90);

    let (scores, stat_probs, final_probs): (Vec<f64>, Vec<f64>, Vec<f64>) = match params.neural_weights_for(race.discipline) {
        Some(nn) => {
            let going_score = encode_going_score(race.going.as_deref(), race.track_type.as_deref()) as f32;
            let mut raw_phys_speeds = Vec::with_capacity(n_active);
            let mut raw_mom = Vec::with_capacity(n_active);
            let mut raw_jsw = Vec::with_capacity(n_active);
            let mut raw_prof = Vec::with_capacity(n_active);
            let mut layoff_scores = Vec::with_capacity(n_active);
            let mut wf_vec = Vec::with_capacity(n_active);
            let mut whd_vec = Vec::with_capacity(n_active);

            let mut raw_mkt_mv = Vec::with_capacity(n_active);
            let mut raw_dist_d = Vec::with_capacity(n_active);

            for (k, rf) in raws.iter().enumerate() {
                let run = &race.runners[rf.idx];
                let prev_perfs: Vec<&PastPerformanceRow> = ctx
                    .horse_performances
                    .get(&run.horse_id)
                    .map(|v| {
                        v.iter()
                            .filter(|p| p.prestazione_key != target_key && p.perf_date.as_deref().map(|d| d < race.meeting_date.as_str()).unwrap_or(true))
                            .take(8)
                            .collect()
                    })
                    .unwrap_or_default();

                let sp = match race.discipline {
                    Discipline::Trotto => rf.km.map(|s| 1000.0 / s.max(40.0)),
                    Discipline::Galoppo => {
                        let hist: Vec<f64> = prev_perfs
                            .iter()
                            .filter_map(|p| {
                                let fu = p.finish_raw.as_deref().unwrap_or("").trim().to_ascii_uppercase();
                                if fu == "RT" || fu == "RIT" {
                                    return None;
                                }
                                let len = match p.finish_pos {
                                    Some(1) => 0.0,
                                    Some(pos) => p
                                        .margin_text
                                        .as_deref()
                                        .and_then(parse_galoppo_margin_lengths)
                                        .unwrap_or((pos.saturating_sub(1) as f64 * 1.5).clamp(0.5, 20.0)),
                                    None => 15.0,
                                };
                                Some(-(1.0 + len.clamp(0.0, 25.0)).ln())
                            })
                            .collect();
                        (!hist.is_empty()).then(|| weighted_decay_avg(&hist, 0.78))
                    }
                };
                raw_phys_speeds.push(sp);

                wf_vec.push(match race.discipline {
                    Discipline::Galoppo => (-(run.weight_kg.unwrap_or(mean_wt) - mean_wt) / 4.0).clamp(-2.8, 2.8),
                    Discipline::Trotto => {
                        let ed = run.entry_distance_m.unwrap_or(min_dist);
                        (-((ed.saturating_sub(min_dist)) as f64) / 20.0).clamp(-2.8, 0.0)
                    }
                });
                whd_vec.push(match race.discipline {
                    Discipline::Galoppo => {
                        let prev_wts: Vec<f64> = prev_perfs.iter().filter_map(|p| p.weight_kg).collect();
                        match (run.weight_kg, (!prev_wts.is_empty()).then(|| weighted_decay_avg(&prev_wts, 0.78))) {
                            (Some(w), Some(pw)) => (-(w - pw) / 4.0).clamp(-2.8, 2.8),
                            _ => 0.0,
                        }
                    }
                    Discipline::Trotto => 0.0,
                });

                layoff_scores.push(encode_layoff_score(rf.layoff));

                let perf_scores: Vec<f64> = prev_perfs
                    .iter()
                    .filter(|p| {
                        let fu = p.finish_raw.as_deref().unwrap_or("").trim().to_ascii_uppercase();
                        fu != "RT" && fu != "RIT"
                    })
                    .map(|p| {
                        p.finish_pos
                            .map(|pos| {
                                let m = p.starters.unwrap_or(10).max(pos).max(2) as f64;
                                (1.0 - (pos.saturating_sub(1) as f64) / (m - 1.0)).max(0.0).powf(1.2)
                            })
                            .unwrap_or(0.05)
                    })
                    .collect();
                let mom = if perf_scores.len() >= 2 {
                    let last = perf_scores[0];
                    let prev_mean = perf_scores[1..].iter().sum::<f64>() / (perf_scores.len() - 1) as f64;
                    last - prev_mean
                } else {
                    0.0
                };
                raw_mom.push(mom);

                // Allineato a pit_history: su live senza storico driver per singola corsa, jsw resta neutrale (0.0)
                let _ = k;
                raw_jsw.push(0.0);

                let age_val = run.age.unwrap_or(if race.discipline == Discipline::Trotto { 5 } else { 4 }) as f64;
                let sex_b = encode_sex_bonus(run.sex.as_deref(), race.discipline);
                let prof = match race.discipline {
                    Discipline::Trotto => {
                        let non_rt: Vec<_> = prev_perfs
                            .iter()
                            .filter(|p| {
                                let fu = p.finish_raw.as_deref().unwrap_or("").trim().to_ascii_uppercase();
                                fu != "RT" && fu != "RIT"
                            })
                            .collect();
                        let rp_cnt = non_rt.iter().filter(|p| p.finish_pos.is_none()).count() as f64;
                        let rp_rate = smoothed_rate(rp_cnt, non_rt.len() as f64, 0.22, 6.0);
                        -1.5 * rp_rate - 0.08 * (age_val - 5.0).abs() + sex_b
                    }
                    Discipline::Galoppo => {
                        let eq_cur = run.equipment.as_deref().unwrap_or("").trim().to_ascii_uppercase();
                        let eq_bonus = if !eq_cur.is_empty() { 0.10 } else { 0.0 };
                        eq_bonus - 0.08 * (age_val - 4.0).abs() + sex_b
                    }
                };
                raw_prof.push(prof);
                let mkt_mv = match (run.odds_opening, run.odds_current) {
                    (Some(oo), Some(oc)) if oo > 1.0 && oc > 1.0 => (oo / oc).ln().clamp(-2.0, 2.0),
                    _ => 0.0,
                };
                raw_mkt_mv.push(mkt_mv);

                let prev_dists: Vec<f64> = prev_perfs.iter().filter_map(|p| p.distance_m.map(|d| d as f64)).collect();
                let dist_pen = match (run.entry_distance_m.or(race.distance_m).map(|d| d as f64), (!prev_dists.is_empty()).then(|| weighted_decay_avg(&prev_dists, 0.78))) {
                    (Some(cd), Some(ad)) => (-(cd - ad).abs() / 400.0).clamp(-2.5, 0.0),
                    _ => 0.0,
                };
                let prev_goings: Vec<f64> = prev_perfs
                    .iter()
                    .filter(|p| p.going.is_some() || p.track_type.is_some())
                    .map(|p| encode_going_score(p.going.as_deref(), p.track_type.as_deref()))
                    .collect();
                let going_pen = if !prev_goings.is_empty() {
                    -0.30 * (going_score as f64 - weighted_decay_avg(&prev_goings, 0.78)).abs()
                } else {
                    0.0
                };
                raw_dist_d.push(dist_pen + going_pen);
            }

            let known_sp: Vec<f64> = raw_phys_speeds.iter().flatten().copied().collect();
            let mean_sp = if known_sp.is_empty() { 0.0 } else { known_sp.iter().sum::<f64>() / known_sp.len() as f64 };
            let phys_sz = z_scores(&raw_phys_speeds.iter().map(|s| s.unwrap_or(mean_sp)).collect::<Vec<_>>());
            let mom_z = z_scores(&raw_mom);
            let jsw_z = z_scores(&raw_jsw);
            let prof_z = z_scores(&raw_prof);
            let dist_dz = z_scores(&raw_dist_d);

            let race_x: Vec<[f32; NN_INPUT_DIM]> = (0..n_active)
                .map(|k| {
                    [
                        phys_sz[k] as f32,
                        wf_vec[k] as f32,
                        whd_vec[k] as f32,
                        going_score,
                        form_z[k] as f32,
                        speed_z[k] as f32,
                        conn_z[k] as f32,
                        apt_z[k] as f32,
                        layoff_scores[k] as f32,
                        mom_z[k] as f32,
                        jsw_z[k] as f32,
                        prof_z[k] as f32,
                        raw_mkt_mv[k] as f32,
                        dist_dz[k] as f32,
                        0.0_f32, // Combo neutrale su single-race context live
                        0.0_f32, // TrkBias neutrale senza storico gate completo
                    ]
                })
                .collect();
            let logits = nn.forward_logits(&race_x);
            let temp = params.softmax_temp.max(0.1);
            let ps = if n_active == 1 { vec![1.0] } else { softmax(&logits, temp) };
            let alpha = (1.0 - w_mkt) * temp;
            let pf = match &market_probs {
                Some(mp) => apply_market_residual(&logits, mp, alpha),
                None => ps.clone(),
            };
            (logits, ps, pf)
        }
        None => {
            let sc: Vec<f64> = (0..n_active)
                .map(|k| w_form * form_z[k] + w_speed * speed_z[k] + w_apt * apt_z[k] + w_conn * conn_z[k])
                .collect();
            let ps = if n_active == 1 { vec![1.0] } else { softmax(&sc, params.softmax_temp) };
            let pf = match &market_probs {
                Some(mp) => blend_residual_market_probs(&sc, mp, params.softmax_temp, w_mkt),
                None => ps.clone(),
            };
            (sc, ps, pf)
        }
    };
    let place_probs = harville_place_probabilities(&final_probs, place_slots as usize);

    let mut preds: Vec<RunnerPrediction> = (0..n_active)
        .map(|k| {
            let rf = &raws[k];
            let r = &race.runners[rf.idx];
            let (ps, pf) = (stat_probs[k], final_probs[k]);
            RunnerPrediction {
                race_db_id: ctx.race_db_id, race_date: race.meeting_date.clone(),
                track_code: race.track_code.clone(), track_name: race.track_name.clone(),
                discipline: race.discipline, is_foreign: race.is_foreign, race_number: race.race_number,
                scheduled_time: race.scheduled_time.clone(), race_name: race.race_name.clone(),
                horse_id: r.horse_id.clone(), horse_name: r.horse_name.clone(),
                saddle_number: r.saddle_number, draw_stall: r.draw_stall, is_scratched: false,
                driver_jockey_name: r.driver_jockey_name.clone(), trainer_name: r.trainer_name.clone(),
                recent_form_code: r.recent_form_code.clone(), odds_current: r.odds_current,
                odds_opening: r.odds_opening, weight_kg: r.weight_kg, entry_distance_m: r.entry_distance_m,
                rating_current: r.rating_current.or(r.rpr_rating), actual_finish: r.actual_finish.clone(),
                actual_finish_pos: r.actual_finish_pos, actual_time_or_margin: r.actual_time_or_margin.clone(),
                actual_tote_odds: r.actual_tote_odds, actual_place_payout_eur: r.actual_place_payout_eur,
                prob_win_stat: ps, prob_win_market: market_probs.as_ref().map(|m| m[k]),
                prob_win_final: pf, prob_place_final: place_probs[k], place_slots,
                fair_odds_stat: (ps > 1e-6).then_some(1.0 / ps),
                fair_odds_final: (pf > 1e-6).then_some(1.0 / pf),
                value_edge_pct: r.odds_current.map(|q| (pf * q - 1.0) * 100.0),
                rank_in_race: None, model_score: scores[k],
                features: FeatureBreakdown {
                    form_z: form_z[k], speed_class_z: speed_z[k], aptitude_z: apt_z[k],
                    connections_z: conn_z[k], est_km_sec: rf.km, eff_rating: rf.rt,
                    history_runs_used: rf.used, layoff_days: rf.layoff,
                },
            }
        })
        .collect();

    preds.sort_by(|a, b| b.prob_win_final.partial_cmp(&a.prob_win_final).unwrap_or(std::cmp::Ordering::Equal));
    for (i, p) in preds.iter_mut().enumerate() { p.rank_in_race = Some((i + 1) as u32); }
    for r in race.runners.iter().filter(|r| r.is_scratched) { preds.push(scratched_pred(ctx, r, place_slots)); }

    RacePrediction {
        race_db_id: ctx.race_db_id, meeting_date: race.meeting_date.clone(),
        track_code: race.track_code.clone(), track_name: race.track_name.clone(),
        discipline: race.discipline, is_foreign: race.is_foreign, race_number: race.race_number,
        scheduled_time: race.scheduled_time.clone(), is_tqq: race.is_tqq,
        race_name: race.race_name.clone(), race_category: race.race_category.clone(),
        prize_eur: race.prize_eur, distance_m: race.distance_m,
        track_type: race.track_type.clone(), going: race.going.clone(),
        has_result: race.has_result, win_payout_eur: race.win_payout_eur,
        place_payouts_text: race.place_payouts_text.clone(),
        exacta_payout_eur: race.exacta_payout_eur, trio_payout_eur: race.trio_payout_eur,
        active_runners: n_active, place_slots,
        market_weight_used: if market_probs.is_some() { w_mkt } else { 0.0 },
        predictions: preds,
    }
}

/// Costruisce la predizione nulla per un cavallo ritirato (`RT`).
fn scratched_pred(ctx: &RaceContext, r: &RunnerEntry, place_slots: u32) -> RunnerPrediction {
    let race = &ctx.race;
    RunnerPrediction {
        race_db_id: ctx.race_db_id, race_date: race.meeting_date.clone(),
        track_code: race.track_code.clone(), track_name: race.track_name.clone(),
        discipline: race.discipline, is_foreign: race.is_foreign, race_number: race.race_number,
        scheduled_time: race.scheduled_time.clone(), race_name: race.race_name.clone(),
        horse_id: r.horse_id.clone(), horse_name: r.horse_name.clone(),
        saddle_number: r.saddle_number, draw_stall: r.draw_stall, is_scratched: true,
        driver_jockey_name: r.driver_jockey_name.clone(), trainer_name: r.trainer_name.clone(),
        recent_form_code: r.recent_form_code.clone(), odds_current: r.odds_current,
        odds_opening: r.odds_opening, weight_kg: r.weight_kg, entry_distance_m: r.entry_distance_m,
        rating_current: r.rating_current.or(r.rpr_rating), actual_finish: r.actual_finish.clone(),
        actual_finish_pos: r.actual_finish_pos, actual_time_or_margin: r.actual_time_or_margin.clone(),
        actual_tote_odds: r.actual_tote_odds, actual_place_payout_eur: r.actual_place_payout_eur,
        prob_win_stat: 0.0, prob_win_market: None, prob_win_final: 0.0, prob_place_final: 0.0,
        place_slots, fair_odds_stat: None, fair_odds_final: None, value_edge_pct: None,
        rank_in_race: None, model_score: 0.0,
        features: FeatureBreakdown { form_z: 0.0, speed_class_z: 0.0, aptitude_z: 0.0, connections_z: 0.0, est_km_sec: None, eff_rating: None, history_runs_used: 0, layoff_days: None },
    }
}

/// Calcola il punteggio grezzo di forma recente e i giorni dall'ultima corsa.
fn form_feature(
    disc: Discipline, race_date: Option<NaiveDate>, today_prize: f64,
    code: Option<&str>, bds: &[StatBreakdownRow], perfs: &[&PastPerformanceRow],
) -> (f64, Option<i64>) {
    let (mut num, mut den, mut rp, mut checked, mut layoff) = (0.0, 0.0, 0usize, 0usize, None);
    for (idx, p) in perfs.iter().take(8).enumerate() {
        let fu = p.finish_raw.as_deref().unwrap_or("").trim().to_ascii_uppercase();
        if fu == "RT" || fu == "RIT" { continue; }
        let dd = race_date.zip(p.perf_date.as_deref().and_then(|s| NaiveDate::parse_from_str(s, "%Y-%m-%d").ok())).map(|(r, pd)| (r - pd).num_days().max(1));
        if layoff.is_none() { layoff = dd; }
        let w = dd.map(|d| (-(d as f64) / 90.0).exp()).unwrap_or_else(|| 0.80_f64.powi(idx as i32));
        let mult = p.prize_eur.filter(|&pr| pr > 0.0).map(|pr| ((1.0 + pr).ln() / (1.0 + today_prize).ln()).clamp(0.75, 1.35)).unwrap_or(1.0);
        let q = if let Some(pos) = p.finish_pos {
            let m = p.starters.unwrap_or(10).max(pos).max(2) as f64;
            let mut b = (1.0 - (pos - 1) as f64 / (m - 1.0)).max(0.0).powf(1.25);
            if pos == 1 { b += 0.15; } else if pos <= 3 { b += 0.06; }
            b
        } else {
            if matches!(fu.as_str(), "RP" | "RC" | "NP" | "ARR" | "CAD" | "SQ") { rp += 1; }
            0.05
        };
        if checked < 6 { checked += 1; }
        num += w * mult * q;
        den += w;
    }
    let mut score = if den > 0.0 { num / den } else if let Some(c) = code { parse_form_code(c) } else { 0.38 };
    if let Some(pr) = bds.iter().find(|b| b.dimension == "periodo" && b.runs > 0) {
        let p_sc = 0.55 * smoothed_rate(pr.wins as f64, pr.runs as f64, 0.11, 8.0) + 0.45 * smoothed_rate((pr.wins + pr.seconds + pr.thirds) as f64, pr.runs as f64, 0.34, 8.0);
        score = 0.72 * score + 0.28 * (p_sc * 1.9);
    }
    if disc == Discipline::Trotto && checked >= 2 { score -= 0.18 * (rp as f64 / checked as f64); }
    else if disc == Discipline::Galoppo && layoff.unwrap_or(0) > 90 { score -= 0.12; }
    (score, layoff)
}

/// Converte una stringa sintetica delle ultime corse (es. `"1-2-RP"`) in punteggio medio pesato.
fn parse_form_code(code: &str) -> f64 {
    let toks: Vec<&str> = code.split('-').map(str::trim).filter(|s| !s.is_empty()).collect();
    if toks.is_empty() { return 0.38; }
    let (mut s, mut w) = (0.0, 0.0);
    for (i, t) in toks.iter().enumerate() {
        let wi = 0.75_f64.powi(i as i32);
        let v = match t.parse::<u32>() { Ok(1) => 0.95, Ok(2) => 0.72, Ok(3) => 0.55, Ok(4) => 0.38, Ok(5..=9) => 0.20, Ok(_) => 0.12, Err(_) => 0.06 };
        s += wi * v; w += wi;
    }
    s / w
}

/// Calcola il punteggio grezzo di attitudine a distanza, terreno, pista e posizione di partenza.
#[allow(clippy::too_many_arguments)]
fn aptitude_feature(
    disc: Discipline, race_dist: u32, going: Option<&str>, track_type: Option<&str>, track_name: &str,
    is_nastri: bool, saddle: Option<u32>, stall: Option<u32>, mean_stall: f64,
    bds: &[StatBreakdownRow], perfs: &[&PastPerformanceRow],
) -> f64 {
    match disc {
        Discipline::Trotto => {
            let dim = if race_dist < 1850 { "partenza_1600" } else { "partenza_2000" };
            let bucket = if is_nastri { "Nastri" } else { match saddle.unwrap_or(5) { 1..=7 => "1° Fila Aut.", 8..=14 => "2° Fila Aut.", _ => "3° Fila Aut." } };
            let mut s = bds.iter().find(|b| b.dimension == dim && b.bucket.contains(bucket))
                .map(|b| 0.65 * smoothed_rate(b.wins as f64, b.runs as f64, 0.11, 6.0) + 0.35 * smoothed_rate((b.wins + b.seconds + b.thirds) as f64, b.runs as f64, 0.32, 6.0))
                .unwrap_or(0.1835);
            let tl = track_name.to_ascii_lowercase();
            let (tr, tw, tp) = perfs.iter().fold((0.0, 0.0, 0.0), |a, p| {
                if p.track_name.as_deref().map(|t| t.to_ascii_lowercase() == tl).unwrap_or(false) && p.finish_pos.is_some() {
                    let pos = p.finish_pos.unwrap();
                    (a.0 + 1.0, a.1 + if pos == 1 { 1.0 } else { 0.0 }, a.2 + if pos <= 3 { 1.0 } else { 0.0 })
                } else { a }
            });
            if tr > 0.0 {
                s = 0.65 * s + 0.35 * (0.60 * smoothed_rate(tw, tr, 0.11, 5.0) + 0.40 * smoothed_rate(tp, tr, 0.32, 5.0));
            }
            if !is_nastri { s += match saddle.unwrap_or(6) { 1..=5 => 0.08, 6..=7 => 0.0, 8..=14 => -0.08, _ => -0.14 }; }
            s
        }
        Discipline::Galoppo => {
            let db = if race_dist <= 1250 { "1000 - 1200" } else if race_dist <= 1650 { "1300 - 1600" } else if race_dist <= 2050 { "1700 - 2000" } else if race_dist <= 3000 { "2100 - 3000" } else { "> 3000" };
            let ds = bds.iter().find(|b| b.dimension == "distanza" && b.bucket == db)
                .map(|b| 0.65 * smoothed_rate(b.wins as f64, b.runs as f64, 0.11, 6.0) + 0.35 * smoothed_rate((b.wins + b.seconds + b.thirds) as f64, b.runs as f64, 0.32, 6.0))
                .unwrap_or(0.1835);
            let gc = format!("{} {}", going.unwrap_or(""), track_type.unwrap_or("")).to_ascii_lowercase();
            let gb = if gc.contains("all weather") { "All Weather" } else if gc.contains("sabbia") { "Sabbia" } else if gc.contains("pesante") || gc.contains("heavy") { "Pesante" } else { "Duro, Buono, Morbido" };
            let gs = bds.iter().find(|b| b.dimension == "terreno" && b.bucket == gb)
                .map(|b| 0.65 * smoothed_rate(b.wins as f64, b.runs as f64, 0.11, 6.0) + 0.35 * smoothed_rate((b.wins + b.seconds + b.thirds) as f64, b.runs as f64, 0.32, 6.0))
                .unwrap_or(0.1835);
            let mut s = 0.55 * ds + 0.45 * gs;
            if race_dist <= 1600 { if let Some(st) = stall { s += -0.015 * (st as f64 - mean_stall); } }
            s
        }
    }
}

/// Calcola la qualità di driver/fantino e allenatore dalle statistiche aggregate.
fn connections_feature(ctx: &RaceContext, r: &RunnerEntry, track_name: &str, disc: Discipline, is_nastri: bool) -> f64 {
    let neutral = 0.1835;
    let tl = track_name.to_ascii_lowercase();
    let d_sc = if let (Some(role), Some(slug)) = (r.driver_jockey_role.as_deref(), r.driver_jockey_slug.as_deref()) {
        ctx.person_stats.get(&format!("{role}:{}:{slug}", disc.as_code())).map(|rows| {
            let mut s = rows.iter().find(|x| x.dimension == "totale").map(|x| 0.65 * smoothed_rate(x.wins as f64, x.runs as f64, 0.11, 15.0) + 0.35 * smoothed_rate(x.placed as f64, x.runs as f64, 0.32, 15.0)).unwrap_or(neutral);
            if let Some(tr) = rows.iter().find(|x| x.dimension == "ippodromo" && x.bucket.to_ascii_lowercase() == tl) {
                s = 0.70 * s + 0.30 * (0.65 * smoothed_rate(tr.wins as f64, tr.runs as f64, 0.11, 10.0) + 0.35 * smoothed_rate(tr.placed as f64, tr.runs as f64, 0.32, 10.0));
            }
            if disc == Discipline::Trotto {
                let target = if is_nastri { "nastri" } else { "autostart" };
                if let Some(st) = rows.iter().find(|x| x.dimension == "partenza" && x.bucket.to_ascii_lowercase().contains(target)) {
                    s = 0.85 * s + 0.15 * (0.65 * smoothed_rate(st.wins as f64, st.runs as f64, 0.11, 12.0) + 0.35 * smoothed_rate(st.placed as f64, st.runs as f64, 0.32, 12.0));
                }
            }
            s
        }).unwrap_or(neutral)
    } else { neutral };
    let t_sc = r.trainer_slug.as_deref()
        .and_then(|slug| ctx.person_stats.get(&format!("allenatore:{}:{slug}", disc.as_code())))
        .and_then(|rows| rows.iter().find(|x| x.dimension == "totale"))
        .map(|x| 0.65 * smoothed_rate(x.wins as f64, x.runs as f64, 0.11, 15.0) + 0.35 * smoothed_rate(x.placed as f64, x.runs as f64, 0.32, 15.0))
        .unwrap_or(neutral);
    0.65 * d_sc + 0.35 * t_sc
}

#[cfg(test)]
mod tests {
    use super::*;
    use ippica_contracts::RaceDetail;
    use std::collections::HashMap;

    /// Verifica la normalizzazione delle probabilità e la guardia `>= 90%` sulle quote.
    #[test]
    fn test_predictor_normalizes_and_guards_odds() {
        let mk = |id: &str, s: u32, rt: f64, q: Option<f64>| RunnerEntry {
            horse_id: id.into(), horse_name: id.into(), horse_bio_code: None, sex: None, coat: None, age: None,
            prestazioni_url: None, saddle_number: Some(s), draw_stall: Some(s), is_scratched: false,
            recent_form_code: Some("1-2-1".into()), entry_distance_m: None, weight_kg: Some(57.0),
            equipment: None, rating_current: Some(rt), rating_prev: Some(rt), rpr_rating: None,
            odds_current: q, odds_opening: q, driver_jockey_name: None, driver_jockey_role: None,
            driver_jockey_slug: None, driver_jockey_url: None, is_apprentice: false, trainer_name: None,
            trainer_slug: None, trainer_url: None, owner_name: None, sire: None, dam: None,
            actual_finish: None, actual_finish_pos: None, actual_time_or_margin: None,
            actual_tote_odds: None, actual_place_payout_eur: None,
        };
        let ctx = RaceContext {
            race_db_id: 1,
            race: RaceDetail {
                meeting_date: "2026-12-27".into(), track_code: "IT11".into(), track_name: "Napoli".into(),
                discipline: Discipline::Galoppo, is_foreign: false, snai_race_id: "1".into(),
                race_number: 1, scheduled_time: "14:00".into(), is_tqq: false, race_name: "T".into(),
                race_category: None, conditions_text: None, prize_eur: Some(6000.0), distance_m: Some(1500),
                track_type: None, specialty: None, going: Some("Buono".into()), commentary: None,
                source_url: "".into(), has_result: false, win_payout_eur: None, place_payouts_text: None,
                exacta_payout_eur: None, trio_payout_eur: None, result_url: None, result_updated_at: None,
                runners: vec![mk("H1", 1, 85.0, Some(2.0)), mk("H2", 2, 70.0, None)],
            },
            horses: HashMap::new(), horse_breakdowns: HashMap::new(), horse_performances: HashMap::new(), person_stats: HashMap::new(),
        };
        let rp = compute_race_predictions(&ctx, &ModelParams::default());
        assert_eq!(rp.market_weight_used, 0.0);
        let sum: f64 = rp.predictions.iter().map(|p| p.prob_win_final).sum();
        assert!((sum - 1.0).abs() < 1e-9);
    }
}
