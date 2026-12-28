//! Costruttore cronologico Point-In-Time (PIT) delle 16 feature validate:
//! `[speed_z, weight_field, weight_hist_delta, going_score, form_z, class_rating_z,
//!   connections_z, aptitude_z, layoff_score, momentum_z, jockey_switch_z, profile_signal_z,
//!   market_move, dist_going_delta_z, combo_synergy_z, track_gate_bias_z]`
//! senza alcun data leakage.

use chrono::NaiveDate;
use ippica_contracts::{
    encode_going_score, encode_layoff_score, encode_sex_bonus, parse_galoppo_margin_lengths,
    parse_iso_date, parse_trotto_km_time_sec, smoothed_rate, weighted_decay_avg, z_scores,
    Discipline, HistoricalRaceRecord, NN_INPUT_DIM,
};
use std::collections::HashMap;

const HIST_LEN: usize = 8;
const DECAY: f64 = 0.78;

/// Statistiche cumulative rigorosamente antecedenti alla giornata corrente per un cavallo.
#[derive(Default, Clone)]
struct RunningStats {
    recent_speeds: Vec<f64>,
    recent_weights: Vec<f64>,
    recent_scores: Vec<f64>,
    recent_log_prizes: Vec<f64>,
    recent_dists: Vec<f64>,
    recent_goings: Vec<f64>,
    runs: u32,
    wins: u32,
    rp_count: u32,
    by_track: HashMap<String, (u32, u32)>,
    last_rating: Option<f64>,
    last_race_date: Option<NaiveDate>,
    last_driver_key: Option<String>,
    last_equipment: Option<String>,
}

impl RunningStats {
    /// Registra la velocità stimata (m/s nel Trotto o `-ln(1 + distacco_cum)` nel Galoppo).
    fn push_speed(&mut self, speed: f64) {
        self.recent_speeds.push(speed);
        if self.recent_speeds.len() > HIST_LEN {
            self.recent_speeds.remove(0);
        }
    }

    /// Registra il peso portato in kg per il calcolo del differenziale storico.
    fn push_weight(&mut self, weight_kg: f64) {
        self.recent_weights.push(weight_kg);
        if self.recent_weights.len() > HIST_LEN {
            self.recent_weights.remove(0);
        }
    }

    /// Registra la distanza corsa in metri per il calcolo dello scarto di distanza.
    fn push_dist(&mut self, dist_m: f64) {
        self.recent_dists.push(dist_m);
        if self.recent_dists.len() > HIST_LEN {
            self.recent_dists.remove(0);
        }
    }

    /// Registra il punteggio terreno/superficie per il calcolo dello scarto di superficie.
    fn push_going(&mut self, going_score: f64) {
        self.recent_goings.push(going_score);
        if self.recent_goings.len() > HIST_LEN {
            self.recent_goings.remove(0);
        }
    }

    /// Registra l'esito normalizzato della corsa, il montepremi, le rotture `RP`/`NP` e lo stato dell'ultima uscita.
    fn push_outcome(
        &mut self,
        track_low: &str,
        race_date: Option<NaiveDate>,
        finish_pos: Option<u32>,
        starters: usize,
        prize_eur: Option<f64>,
        driver_key: Option<&str>,
        equipment: Option<&str>,
        rating: Option<f64>,
    ) {
        self.runs += 1;
        let won = finish_pos == Some(1);
        if won {
            self.wins += 1;
        }
        if finish_pos.is_none() {
            self.rp_count += 1;
        }
        let m = starters.max(2) as f64;
        let q = finish_pos
            .map(|p| (1.0 - (p.saturating_sub(1) as f64) / (m - 1.0)).max(0.0).powf(1.2))
            .unwrap_or(0.05);
        self.recent_scores.push(q);
        if self.recent_scores.len() > HIST_LEN {
            self.recent_scores.remove(0);
        }
        if let Some(pr) = prize_eur.filter(|&v| v > 0.0) {
            self.recent_log_prizes.push((1.0 + pr).ln());
            if self.recent_log_prizes.len() > HIST_LEN {
                self.recent_log_prizes.remove(0);
            }
        }
        let e = self.by_track.entry(track_low.to_string()).or_insert((0, 0));
        e.0 += 1;
        if won {
            e.1 += 1;
        }
        if let Some(d) = race_date {
            self.last_race_date = Some(d);
        }
        if let Some(dk) = driver_key {
            self.last_driver_key = Some(dk.to_string());
        }
        if let Some(eq) = equipment {
            self.last_equipment = Some(eq.to_string());
        }
        if let Some(rt) = rating {
            self.last_rating = Some(rt);
        }
    }

    /// Media esponenziale delle ultime velocità (dalla più recente alla più vecchia).
    fn avg_speed(&self) -> Option<f64> {
        if self.recent_speeds.is_empty() {
            return None;
        }
        let rev: Vec<f64> = self.recent_speeds.iter().copied().rev().collect();
        Some(weighted_decay_avg(&rev, DECAY))
    }

    /// Media esponenziale degli ultimi pesi portati in kg.
    fn avg_weight(&self) -> Option<f64> {
        if self.recent_weights.is_empty() {
            return None;
        }
        let rev: Vec<f64> = self.recent_weights.iter().copied().rev().collect();
        Some(weighted_decay_avg(&rev, DECAY))
    }

    /// Media esponenziale dei punteggi di forma recente.
    fn avg_score(&self) -> Option<f64> {
        if self.recent_scores.is_empty() {
            return None;
        }
        let rev: Vec<f64> = self.recent_scores.iter().copied().rev().collect();
        Some(weighted_decay_avg(&rev, DECAY))
    }

    /// Scarto tra l'ultima uscita e la media delle uscite precedenti (`>= 2` corse storiche).
    fn momentum(&self) -> f64 {
        if self.recent_scores.len() < 2 {
            return 0.0;
        }
        let last = *self.recent_scores.last().unwrap();
        let prev = &self.recent_scores[..self.recent_scores.len() - 1];
        let mean_prev = prev.iter().sum::<f64>() / prev.len() as f64;
        last - mean_prev
    }

    /// Media esponenziale del log-montepremi delle ultime gare disputate.
    fn avg_log_prize(&self) -> Option<f64> {
        if self.recent_log_prizes.is_empty() {
            return None;
        }
        let rev: Vec<f64> = self.recent_log_prizes.iter().copied().rev().collect();
        Some(weighted_decay_avg(&rev, DECAY))
    }

    /// Media esponenziale delle ultime distanze disputate in metri.
    fn avg_dist(&self) -> Option<f64> {
        if self.recent_dists.is_empty() {
            return None;
        }
        let rev: Vec<f64> = self.recent_dists.iter().copied().rev().collect();
        Some(weighted_decay_avg(&rev, DECAY))
    }

    /// Media esponenziale degli ultimi punteggi terreno/superficie disputati.
    fn avg_going(&self) -> Option<f64> {
        if self.recent_goings.is_empty() {
            return None;
        }
        let rev: Vec<f64> = self.recent_goings.iter().copied().rev().collect();
        Some(weighted_decay_avg(&rev, DECAY))
    }
}

/// Raggruppa numero di partenza o steccato in 3 fasce (`0`: interno `1..=4`, `1`: centrale `5..=8`, `2`: esterno `9+`).
fn gate_bucket(num: u32) -> u8 {
    match num {
        1..=4 => 0,
        5..=8 => 1,
        _ => 2,
    }
}

/// Statistiche cumulative Point-In-Time per driver/fantino e allenatore.
#[derive(Default, Clone)]
struct PersonStats {
    runs: u32,
    wins: u32,
    placed: u32,
}

impl PersonStats {
    /// Aggiorna i contatori a fine giornata dopo l'emissione delle feature.
    fn record(&mut self, finish_pos: Option<u32>) {
        self.runs += 1;
        if finish_pos == Some(1) {
            self.wins += 1;
        }
        if finish_pos.map(|p| p <= 3).unwrap_or(false) {
            self.placed += 1;
        }
    }

    /// Restituisce l'indice composito smorzato tra vittorie (60%) e piazzamenti (40%).
    fn quality_rate(&self) -> f64 {
        0.6 * smoothed_rate(self.wins as f64, self.runs as f64, 0.11, 14.0)
            + 0.4 * smoothed_rate(self.placed as f64, self.runs as f64, 0.32, 14.0)
    }
}

/// Decodifica una stringa sintetica di forma (`1-2-3`) come fallback iniziale per corse pre-gara.
fn parse_short_form(code: &str) -> f64 {
    let toks: Vec<&str> = code.split('-').map(str::trim).filter(|s| !s.is_empty()).collect();
    if toks.is_empty() {
        return 0.35;
    }
    let (mut s, mut w) = (0.0, 0.0);
    for (i, t) in toks.iter().enumerate() {
        let wi = 0.75_f64.powi(i as i32);
        let v = match t.parse::<u32>() {
            Ok(1) => 0.9,
            Ok(2) => 0.7,
            Ok(3) => 0.5,
            Ok(4..=6) => 0.25,
            _ => 0.08,
        };
        s += wi * v;
        w += wi;
    }
    s / w
}

/// Calcola la matrice PIT 16D strettamente pre-giorno per ogni partente di ogni corsa.
/// Nessuna corsa del giorno `d` vede esiti, rating, driver precedenti, coppie o bias del giorno `>= d`.
pub fn build_pit_feature_matrix(races: &[HistoricalRaceRecord]) -> Vec<Vec<[f64; NN_INPUT_DIM]>> {
    let mut out = vec![Vec::new(); races.len()];
    let mut horses: HashMap<String, RunningStats> = HashMap::new();
    let mut drivers: HashMap<String, PersonStats> = HashMap::new();
    let mut trainers: HashMap<String, PersonStats> = HashMap::new();
    let mut combos: HashMap<(String, String), PersonStats> = HashMap::new();
    let mut track_gates: HashMap<(String, Discipline, u8), (u32, u32)> = HashMap::new();
    let mut track_totals: HashMap<(String, Discipline), (u32, u32)> = HashMap::new();

    let mut i = 0;
    while i < races.len() {
        let day = races[i].meeting_date.as_str();
        let day_date = parse_iso_date(day).ok();
        let day_start = i;
        while i < races.len() && races[i].meeting_date == day {
            i += 1;
        }
        let day_end = i;

        // 1) Fase di estrazione feature strettamente pre-giorno
        for (race_idx, race) in races.iter().enumerate().take(day_end).skip(day_start) {
            let n = race.runners.len();
            if n == 0 {
                continue;
            }
            let track_low = race.track_name.to_ascii_lowercase();
            let active_idx: Vec<usize> = race
                .runners
                .iter()
                .enumerate()
                .filter(|(_, r)| !r.is_scratched)
                .map(|(idx, _)| idx)
                .collect();
            let active_count = active_idx.len().max(1);

            let mean_wt = {
                let ws: Vec<f64> = active_idx.iter().filter_map(|&idx| race.runners[idx].weight_kg).collect();
                if ws.is_empty() { 57.0 } else { ws.iter().sum::<f64>() / ws.len() as f64 }
            };
            let min_dist = active_idx
                .iter()
                .filter_map(|&idx| race.runners[idx].entry_distance_m.or(race.distance_m))
                .min()
                .unwrap_or(1600);
            let going_score = encode_going_score(race.going.as_deref(), race.track_type.as_deref());
            let today_log_prize = race.prize_eur.filter(|&v| v > 0.0).map(|v| (1.0 + v).ln());
            let tc_upper = race.track_code.trim().to_ascii_uppercase();
            let trk_tot = track_totals.get(&(tc_upper.clone(), race.discipline)).copied().unwrap_or((0, 0));
            let gate_cov_ok = {
                let g_cnt = active_idx
                    .iter()
                    .filter(|&&idx| match race.discipline {
                        Discipline::Trotto => race.runners[idx].saddle_number.is_some(),
                        Discipline::Galoppo => race.runners[idx].draw_stall.is_some(),
                    })
                    .count();
                g_cnt as f64 / active_count as f64 >= 0.90
            };

            let pit_ratings: Vec<Option<f64>> = active_idx
                .iter()
                .map(|&idx| {
                    let r = &race.runners[idx];
                    horses
                        .get(&r.horse_id)
                        .and_then(|s| s.last_rating)
                        .or_else(|| if r.odds_pre_race.is_some() { r.rating_current } else { None })
                })
                .collect();
            let mean_rt = {
                let rs: Vec<f64> = pit_ratings.iter().copied().flatten().collect();
                if rs.is_empty() { 70.0 } else { rs.iter().sum::<f64>() / rs.len() as f64 }
            };

            let trotto_mean_gate_bias: Option<f64> = if race.discipline == Discipline::Trotto {
                let biases: Vec<f64> = active_idx
                    .iter()
                    .filter_map(|&idx| {
                        race.runners[idx]
                            .saddle_number
                            .map(|sn| match sn { 1..=5 => 0.07, 6..=8 => 0.0, _ => -0.07 })
                    })
                    .collect();
                (biases.len() as f64 / active_count as f64 >= 0.90 && !biases.is_empty())
                    .then(|| biases.iter().sum::<f64>() / biases.len() as f64)
            } else {
                None
            };
            let galoppo_mean_stall: Option<f64> = if race.discipline == Discipline::Galoppo {
                let stalls: Vec<f64> = active_idx
                    .iter()
                    .filter_map(|&idx| race.runners[idx].draw_stall.map(|v| v as f64))
                    .collect();
                (stalls.len() as f64 / active_count as f64 >= 0.90 && !stalls.is_empty())
                    .then(|| stalls.iter().sum::<f64>() / stalls.len() as f64)
            } else {
                None
            };

            let active_known_speeds: Vec<f64> = active_idx
                .iter()
                .filter_map(|&idx| horses.get(&race.runners[idx].horse_id).and_then(|s| s.avg_speed()))
                .collect();
            let mean_speed = if active_known_speeds.is_empty() {
                0.0
            } else {
                active_known_speeds.iter().sum::<f64>() / active_known_speeds.len() as f64
            };

            let m = active_idx.len();
            let (mut f_speed, mut f_form, mut f_class, mut f_conn, mut f_apt) =
                (Vec::with_capacity(m), Vec::with_capacity(m), Vec::with_capacity(m), Vec::with_capacity(m), Vec::with_capacity(m));
            let (mut f_wf, mut f_whd, mut f_layoff, mut f_mom, mut f_jsw, mut f_prof) =
                (Vec::with_capacity(m), Vec::with_capacity(m), Vec::with_capacity(m), Vec::with_capacity(m), Vec::with_capacity(m), Vec::with_capacity(m));
            let (mut f_mkt_mv, mut f_dist_d, mut f_combo, mut f_trk_bias) =
                (Vec::with_capacity(m), Vec::with_capacity(m), Vec::with_capacity(m), Vec::with_capacity(m));

            for (pos, &idx) in active_idx.iter().enumerate() {
                let r = &race.runners[idx];
                let hs = horses.get(&r.horse_id);
                let hist_wr = hs
                    .map(|s| smoothed_rate(s.wins as f64, s.runs as f64, 0.11, 8.0))
                    .unwrap_or(0.11);

                f_speed.push(hs.and_then(|s| s.avg_speed()).unwrap_or(mean_speed));
                f_wf.push(match race.discipline {
                    Discipline::Galoppo => (-(r.weight_kg.unwrap_or(mean_wt) - mean_wt) / 4.0).clamp(-2.8, 2.8),
                    Discipline::Trotto => {
                        let ed = r.entry_distance_m.unwrap_or(min_dist);
                        (-((ed.saturating_sub(min_dist)) as f64) / 20.0).clamp(-2.8, 0.0)
                    }
                });
                f_whd.push(match race.discipline {
                    Discipline::Galoppo => match (r.weight_kg, hs.and_then(|s| s.avg_weight())) {
                        (Some(w), Some(prev_w)) => (-(w - prev_w) / 4.0).clamp(-2.8, 2.8),
                        _ => 0.0,
                    },
                    Discipline::Trotto => 0.0,
                });

                let recent_form = hs
                    .and_then(|s| s.avg_score())
                    .or_else(|| {
                        if r.odds_pre_race.is_some() {
                            r.recent_form_code.as_deref().map(parse_short_form)
                        } else {
                            None
                        }
                    })
                    .unwrap_or(0.35);
                f_form.push(0.65 * recent_form + 0.35 * (2.5 * hist_wr));

                let prize_delta = match (hs.and_then(|s| s.avg_log_prize()), today_log_prize) {
                    (Some(prev_lp), Some(cur_lp)) => (prev_lp - cur_lp).clamp(-2.0, 2.0) * 0.35,
                    _ => 0.0,
                };
                f_class.push(match race.discipline {
                    Discipline::Galoppo => prize_delta + (pit_ratings[pos].unwrap_or(mean_rt) - mean_rt) * 0.05,
                    Discipline::Trotto => prize_delta + hist_wr * 2.0,
                });

                let d_rate = r
                    .driver_jockey_key
                    .as_deref()
                    .and_then(|k| drivers.get(k))
                    .map(PersonStats::quality_rate)
                    .unwrap_or(0.19);
                let t_rate = r
                    .trainer_key
                    .as_deref()
                    .and_then(|k| trainers.get(k))
                    .map(PersonStats::quality_rate)
                    .unwrap_or(0.19);
                f_conn.push(0.65 * d_rate + 0.35 * t_rate);

                let track_apt = hs
                    .and_then(|s| s.by_track.get(&track_low))
                    .map(|&(tr, tw)| smoothed_rate(tw as f64, tr as f64, 0.11, 5.0))
                    .unwrap_or(0.11);
                let gate_bias = match race.discipline {
                    Discipline::Trotto => match trotto_mean_gate_bias {
                        Some(mean_b) => r
                            .saddle_number
                            .map(|sn| match sn { 1..=5 => 0.07, 6..=8 => 0.0, _ => -0.07 })
                            .unwrap_or(mean_b),
                        None => 0.0,
                    },
                    Discipline::Galoppo => match galoppo_mean_stall {
                        Some(mean_s) => -0.012 * (r.draw_stall.map(|v| v as f64).unwrap_or(mean_s) - mean_s),
                        None => 0.0,
                    },
                };
                f_apt.push(track_apt + gate_bias);

                let layoff_days = day_date
                    .zip(hs.and_then(|s| s.last_race_date))
                    .map(|(cur, prev)| (cur - prev).num_days().max(1));
                f_layoff.push(encode_layoff_score(layoff_days));
                f_mom.push(hs.map(RunningStats::momentum).unwrap_or(0.0));

                let jsw = match (r.driver_jockey_key.as_deref(), hs.and_then(|s| s.last_driver_key.as_deref())) {
                    (Some(cur_d), Some(prev_d)) if cur_d != prev_d => {
                        let prev_rate = drivers.get(prev_d).map(PersonStats::quality_rate).unwrap_or(0.19);
                        d_rate - prev_rate
                    }
                    _ => 0.0,
                };
                f_jsw.push(jsw);

                let age_val = r.age.unwrap_or(if race.discipline == Discipline::Trotto { 5 } else { 4 }) as f64;
                let sex_b = encode_sex_bonus(r.sex.as_deref(), race.discipline);
                let prof = match race.discipline {
                    Discipline::Trotto => {
                        let rp_rate = hs
                            .map(|s| smoothed_rate(s.rp_count as f64, s.runs as f64, 0.22, 6.0))
                            .unwrap_or(0.22);
                        -1.5 * rp_rate - 0.08 * (age_val - 5.0).abs() + sex_b
                    }
                    Discipline::Galoppo => {
                        let eq_cur = r.equipment.as_deref().unwrap_or("").trim().to_ascii_uppercase();
                        let has_hg = eq_cur.contains('P') || eq_cur.contains('C') || eq_cur.contains('L');
                        let eq_prev = hs.and_then(|s| s.last_equipment.as_deref()).unwrap_or("").trim().to_ascii_uppercase();
                        let eq_bonus = if has_hg && eq_cur != eq_prev {
                            0.35
                        } else if !eq_cur.is_empty() {
                            0.10
                        } else {
                            0.0
                        };
                        eq_bonus - 0.08 * (age_val - 4.0).abs() + sex_b
                    }
                };
                f_prof.push(prof);

                // Feature 12: movimento quota (steam/drift pre-gara)
                let mkt_mv = match (r.odds_opening, r.odds_pre_race) {
                    (Some(oo), Some(op)) if oo > 1.0 && op > 1.0 => (oo / op).ln().clamp(-2.0, 2.0),
                    _ => 0.0,
                };
                f_mkt_mv.push(mkt_mv);

                // Feature 13: scarto distanza e terreno rispetto alla media storica del cavallo
                let cur_dist = r.entry_distance_m.or(race.distance_m).map(|d| d as f64);
                let dist_pen = match (cur_dist, hs.and_then(|s| s.avg_dist())) {
                    (Some(cd), Some(ad)) => (-(cd - ad).abs() / 400.0).clamp(-2.5, 0.0),
                    _ => 0.0,
                };
                let going_pen = hs
                    .and_then(|s| s.avg_going())
                    .map(|ag| -0.30 * (going_score - ag).abs())
                    .unwrap_or(0.0);
                f_dist_d.push(dist_pen + going_pen);

                // Feature 14: sinergia storica coppia (driver/fantino, allenatore)
                let combo_rate = match (r.driver_jockey_key.as_deref(), r.trainer_key.as_deref()) {
                    (Some(dk), Some(tk)) => combos
                        .get(&(dk.to_string(), tk.to_string()))
                        .map(PersonStats::quality_rate)
                        .unwrap_or(0.19),
                    _ => 0.19,
                };
                f_combo.push(combo_rate);

                // Feature 15: bias corda/steccato appreso per singolo ippodromo (min 10 partenti storici, cov >= 90%)
                let tb = if trk_tot.0 >= 10 && gate_cov_ok {
                    let base_wr = smoothed_rate(trk_tot.1 as f64, trk_tot.0 as f64, 0.11, 10.0);
                    let g_opt = match race.discipline {
                        Discipline::Trotto => r.saddle_number,
                        Discipline::Galoppo => r.draw_stall,
                    };
                    match g_opt {
                        Some(gn) => {
                            let (br, bw) = track_gates
                                .get(&(tc_upper.clone(), race.discipline, gate_bucket(gn)))
                                .copied()
                                .unwrap_or((0, 0));
                            smoothed_rate(bw as f64, br as f64, base_wr, 10.0) - base_wr
                        }
                        None => 0.0,
                    }
                } else {
                    0.0
                };
                f_trk_bias.push(tb);
            }

            let zs = z_scores(&f_speed);
            let zf = z_scores(&f_form);
            let zcl = z_scores(&f_class);
            let zco = z_scores(&f_conn);
            let za = z_scores(&f_apt);
            let zm = z_scores(&f_mom);
            let zj = z_scores(&f_jsw);
            let zp = z_scores(&f_prof);
            let zdd = z_scores(&f_dist_d);
            let zcb = z_scores(&f_combo);
            let ztb = z_scores(&f_trk_bias);

            let mut row = vec![[0.0_f64; NN_INPUT_DIM]; n];
            for (pos, &idx) in active_idx.iter().enumerate() {
                row[idx] = [
                    zs[pos], f_wf[pos], f_whd[pos], going_score,
                    zf[pos], zcl[pos], zco[pos], za[pos],
                    f_layoff[pos], zm[pos], zj[pos], zp[pos],
                    f_mkt_mv[pos], zdd[pos], zcb[pos], ztb[pos],
                ];
            }
            out[race_idx] = row;
        }

        // 2) Aggiornamento stato a fine giornata con esiti, velocità, pesi, distanze, terreni, coppie e bias ippodromo
        for race in &races[day_start..day_end] {
            let track_low = race.track_name.to_ascii_lowercase();
            let tc_upper = race.track_code.trim().to_ascii_uppercase();
            let going_sc = encode_going_score(race.going.as_deref(), race.track_type.as_deref());
            let starters = race.runners.iter().filter(|r| !r.is_scratched).count();
            match race.discipline {
                Discipline::Trotto => {
                    for r in &race.runners {
                        if r.is_scratched {
                            continue;
                        }
                        let won = r.actual_finish_pos == Some(1);
                        let hs = horses.entry(r.horse_id.clone()).or_default();
                        if let Some(km_sec) = r.actual_time_or_margin.as_deref().and_then(parse_trotto_km_time_sec) {
                            hs.push_speed(1000.0 / km_sec);
                        }
                        if let Some(d) = r.entry_distance_m.or(race.distance_m) {
                            hs.push_dist(d as f64);
                        }
                        hs.push_going(going_sc);
                        hs.push_outcome(
                            &track_low, day_date, r.actual_finish_pos, starters, race.prize_eur,
                            r.driver_jockey_key.as_deref(), r.equipment.as_deref(), r.rating_current,
                        );
                        if let Some(ref k) = r.driver_jockey_key {
                            drivers.entry(k.clone()).or_default().record(r.actual_finish_pos);
                        }
                        if let Some(ref k) = r.trainer_key {
                            trainers.entry(k.clone()).or_default().record(r.actual_finish_pos);
                        }
                        if let (Some(ref dk), Some(ref tk)) = (&r.driver_jockey_key, &r.trainer_key) {
                            combos.entry((dk.clone(), tk.clone())).or_default().record(r.actual_finish_pos);
                        }
                        let tt = track_totals.entry((tc_upper.clone(), race.discipline)).or_insert((0, 0));
                        tt.0 += 1;
                        if won { tt.1 += 1; }
                        if let Some(sn) = r.saddle_number {
                            let tg = track_gates.entry((tc_upper.clone(), race.discipline, gate_bucket(sn))).or_insert((0, 0));
                            tg.0 += 1;
                            if won { tg.1 += 1; }
                        }
                    }
                }
                Discipline::Galoppo => {
                    let mut finishers: Vec<(u32, usize)> = race
                        .runners
                        .iter()
                        .enumerate()
                        .filter(|(_, r)| !r.is_scratched)
                        .filter_map(|(idx, r)| r.actual_finish_pos.map(|p| (p, idx)))
                        .collect();
                    finishers.sort_by_key(|&(p, _)| p);

                    let mut cum_lengths = 0.0_f64;
                    let mut last_pos = 0u32;
                    for (pos, idx) in finishers {
                        let r = &race.runners[idx];
                        let won = pos == 1;
                        if pos == 1 {
                            cum_lengths = 0.0;
                        } else if pos > last_pos {
                            let gap = r
                                .actual_time_or_margin
                                .as_deref()
                                .and_then(parse_galoppo_margin_lengths)
                                .unwrap_or(1.25);
                            cum_lengths += gap;
                        }
                        last_pos = pos;
                        let score = -(1.0 + cum_lengths.clamp(0.0, 25.0)).ln();
                        let hs = horses.entry(r.horse_id.clone()).or_default();
                        hs.push_speed(score);
                        if let Some(w) = r.weight_kg {
                            hs.push_weight(w);
                        }
                        if let Some(d) = r.entry_distance_m.or(race.distance_m) {
                            hs.push_dist(d as f64);
                        }
                        hs.push_going(going_sc);
                        hs.push_outcome(
                            &track_low, day_date, r.actual_finish_pos, starters, race.prize_eur,
                            r.driver_jockey_key.as_deref(), r.equipment.as_deref(), r.rating_current,
                        );
                        if let Some(ref k) = r.driver_jockey_key {
                            drivers.entry(k.clone()).or_default().record(r.actual_finish_pos);
                        }
                        if let Some(ref k) = r.trainer_key {
                            trainers.entry(k.clone()).or_default().record(r.actual_finish_pos);
                        }
                        if let (Some(ref dk), Some(ref tk)) = (&r.driver_jockey_key, &r.trainer_key) {
                            combos.entry((dk.clone(), tk.clone())).or_default().record(r.actual_finish_pos);
                        }
                        let tt = track_totals.entry((tc_upper.clone(), race.discipline)).or_insert((0, 0));
                        tt.0 += 1;
                        if won { tt.1 += 1; }
                        if let Some(ds) = r.draw_stall {
                            let tg = track_gates.entry((tc_upper.clone(), race.discipline, gate_bucket(ds))).or_insert((0, 0));
                            tg.0 += 1;
                            if won { tg.1 += 1; }
                        }
                    }

                    let np_score = -(1.0 + (cum_lengths + 5.0).clamp(12.0, 25.0)).ln();
                    for r in &race.runners {
                        if r.is_scratched || r.actual_finish_pos.is_some() {
                            continue;
                        }
                        let hs = horses.entry(r.horse_id.clone()).or_default();
                        hs.push_speed(np_score);
                        if let Some(w) = r.weight_kg {
                            hs.push_weight(w);
                        }
                        if let Some(d) = r.entry_distance_m.or(race.distance_m) {
                            hs.push_dist(d as f64);
                        }
                        hs.push_going(going_sc);
                        hs.push_outcome(
                            &track_low, day_date, None, starters, race.prize_eur,
                            r.driver_jockey_key.as_deref(), r.equipment.as_deref(), r.rating_current,
                        );
                        if let Some(ref k) = r.driver_jockey_key {
                            drivers.entry(k.clone()).or_default().record(None);
                        }
                        if let Some(ref k) = r.trainer_key {
                            trainers.entry(k.clone()).or_default().record(None);
                        }
                        if let (Some(ref dk), Some(ref tk)) = (&r.driver_jockey_key, &r.trainer_key) {
                            combos.entry((dk.clone(), tk.clone())).or_default().record(None);
                        }
                        let tt = track_totals.entry((tc_upper.clone(), race.discipline)).or_insert((0, 0));
                        tt.0 += 1;
                        if let Some(ds) = r.draw_stall {
                            let tg = track_gates.entry((tc_upper.clone(), race.discipline, gate_bucket(ds))).or_insert((0, 0));
                            tg.0 += 1;
                        }
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ippica_contracts::HistoricalRunnerRecord;

    /// Verifica che al giorno 1 tutte le nuove feature PIT 16D siano neutrali e al giorno 2+ siano causali.
    #[test]
    fn test_pit_no_same_day_leakage() {
        let mk_run = |id: &str, t: &str, pos: Option<u32>, dj: &str, tr: &str, oo: Option<f64>, op: Option<f64>| HistoricalRunnerRecord {
            horse_id: id.into(), horse_name: id.into(), saddle_number: Some(1), draw_stall: None,
            is_scratched: false, entry_distance_m: Some(1600), weight_kg: None, rating_current: None,
            odds_pre_race: op, odds_opening: oo, actual_tote_odds: Some(2.5), actual_place_payout_eur: None,
            actual_finish_pos: pos, actual_time_or_margin: Some(t.into()), driver_jockey_key: Some(dj.into()),
            trainer_key: Some(tr.into()), recent_form_code: None, age: Some(5), sex: Some("c".into()), equipment: None,
        };
        let r1 = HistoricalRaceRecord {
            race_db_id: 1, meeting_date: "2026-01-01".into(), track_code: "IT1".into(), track_name: "Roma".into(),
            discipline: Discipline::Trotto, is_foreign: false, race_number: 1, prize_eur: Some(5000.0),
            distance_m: Some(1600), track_type: None, going: None, win_payout_eur: Some(2.5),
            runners: vec![mk_run("A", "13.0", Some(1), "dA", "tA", None, None), mk_run("B", "16.5", None, "dB", "tB", None, None)],
        };
        let r2 = HistoricalRaceRecord {
            race_db_id: 2, meeting_date: "2026-01-12".into(), distance_m: Some(2000),
            runners: vec![
                mk_run("A", "13.1", Some(1), "dA", "tA", Some(3.0), Some(2.0)),
                mk_run("B", "16.0", Some(2), "dA", "tB", Some(2.0), Some(3.0)),
            ],
            ..r1.clone()
        };
        let feats = build_pit_feature_matrix(&[r1, r2]);
        // Giorno 1: tutte le feature storiche (incluso combo e track bias) neutrali
        assert!((feats[0][0][0] - feats[0][1][0]).abs() < 1e-9);
        assert!((feats[0][0][4] - feats[0][1][4]).abs() < 1e-9);
        assert!((feats[0][0][6] - feats[0][1][6]).abs() < 1e-9);
        assert!(feats[0][0][8].abs() < 1e-9);
        assert!(feats[0][0][10].abs() < 1e-9);
        assert!(feats[0][0][11].abs() < 1e-9);
        assert!(feats[0][0][12].abs() < 1e-9);
        assert!(feats[0][0][14].abs() < 1e-9);
        assert!(feats[0][0][15].abs() < 1e-9);
        // Giorno 2: layoff (+0.6), speed/form/no-RP, steam positivo su A e drift negativo su B, sinergia (dA,tA) > (dA,tB)
        assert!((feats[1][0][8] - 0.6).abs() < 1e-9);
        assert!(feats[1][0][0] > feats[1][1][0]);
        assert!(feats[1][0][4] > feats[1][1][4]);
        assert!(feats[1][1][10] > feats[1][0][10]);
        assert!(feats[1][0][11] > feats[1][1][11]);
        assert!(feats[1][0][12] > 0.0 && feats[1][1][12] < 0.0, "MktMv deve rilevare steam su A e drift su B");
        assert!(feats[1][0][14] > feats[1][1][14], "Combo (dA,tA) vincente deve battere (dA,tB)");
    }

    /// Verifica che nel Galoppo i distacchi cumulati, il delta peso storico e il rating PIT siano causali.
    #[test]
    fn test_pit_galoppo_cumulative_margins_and_weight_delta() {
        let mk = |id: &str, wt: f64, rt: f64, pos: u32, tm: &str, eq: Option<&str>| HistoricalRunnerRecord {
            horse_id: id.into(), horse_name: id.into(), saddle_number: Some(pos), draw_stall: Some(pos),
            is_scratched: false, entry_distance_m: None, weight_kg: Some(wt), rating_current: Some(rt),
            odds_pre_race: None, odds_opening: None, actual_tote_odds: Some(3.0), actual_place_payout_eur: None,
            actual_finish_pos: Some(pos), actual_time_or_margin: Some(tm.into()), driver_jockey_key: None, trainer_key: None,
            recent_form_code: None, age: Some(4), sex: Some("c".into()), equipment: eq.map(str::to_string),
        };
        let r1 = HistoricalRaceRecord {
            race_db_id: 1, meeting_date: "2026-01-01".into(), track_code: "IT1".into(), track_name: "Roma".into(),
            discipline: Discipline::Galoppo, is_foreign: false, race_number: 1, prize_eur: Some(8000.0),
            distance_m: Some(1600), track_type: None, going: Some("Pesante".into()), win_payout_eur: Some(3.0),
            runners: vec![
                mk("A", 60.0, 95.0, 1, "1.36.0", None),
                mk("B", 56.0, 60.0, 2, "1 1/2", None),
                mk("C", 56.0, 58.0, 3, "4", None),
            ],
        };
        let r2 = HistoricalRaceRecord {
            race_db_id: 2, meeting_date: "2026-01-02".into(),
            runners: vec![
                mk("A", 56.0, 60.0, 2, "1", Some("P")),
                mk("B", 60.0, 95.0, 1, "1.35.0", None),
                mk("C", 56.0, 58.0, 3, "2", None),
            ],
            ..r1.clone()
        };
        let feats = build_pit_feature_matrix(&[r1, r2]);
        assert!(feats[0][0][2].abs() < 1e-9);
        assert!((feats[0][0][3] - 1.0).abs() < 1e-9);
        assert!(feats[0][0][5].abs() < 1e-9);
        assert!(feats[1][0][0] > feats[1][1][0] && feats[1][1][0] > feats[1][2][0]);
        assert!((feats[1][0][2] - 1.0).abs() < 1e-9);
        assert!((feats[1][1][2] - (-1.0)).abs() < 1e-9);
        assert!(feats[1][0][5] > feats[1][1][5]);
        assert!(feats[1][0][11] > feats[1][1][11], "Prima volta con paraocchi P deve dare bonus");
    }

    /// Verifica che rating post-gara e missingness parziale (< 90%) su sottosella/steccato siano neutralizzati.
    #[test]
    fn test_pit_ignores_post_race_rating_and_missing_gate() {
        let mk = |id: &str, saddle: Option<u32>, rt: f64, pos: Option<u32>| HistoricalRunnerRecord {
            horse_id: id.into(), horse_name: id.into(), saddle_number: saddle, draw_stall: None,
            is_scratched: false, entry_distance_m: Some(1600), weight_kg: Some(57.0), rating_current: Some(rt),
            odds_pre_race: None, odds_opening: None, actual_tote_odds: Some(3.0), actual_place_payout_eur: None,
            actual_finish_pos: pos, actual_time_or_margin: None, driver_jockey_key: None, trainer_key: None,
            recent_form_code: Some("1-1-1".into()), age: Some(5), sex: Some("c".into()), equipment: None,
        };
        let race = HistoricalRaceRecord {
            race_db_id: 1, meeting_date: "2026-01-01".into(), track_code: "FR1".into(), track_name: "Vincennes".into(),
            discipline: Discipline::Trotto, is_foreign: true, race_number: 1, prize_eur: Some(10000.0),
            distance_m: Some(2100), track_type: None, going: None, win_payout_eur: None,
            runners: vec![
                mk("H1", Some(1), 110.0, Some(1)),
                mk("H2", Some(2), 50.0, Some(2)),
                mk("H3", Some(3), 50.0, Some(3)),
                mk("H4", None, 40.0, None),
            ],
        };
        let feats = build_pit_feature_matrix(&[race]);
        for k in 0..4 {
            assert!(feats[0][k][0].abs() < 1e-9);
            assert!(feats[0][k][4].abs() < 1e-9);
            assert!(feats[0][k][5].abs() < 1e-9);
            assert!(feats[0][k][7].abs() < 1e-9, "Con copertura < 90% aptitude_z deve essere neutrale");
            assert!(feats[0][k][15].abs() < 1e-9, "Con copertura < 90% track_gate_bias_z deve essere neutrale");
        }
    }
}
