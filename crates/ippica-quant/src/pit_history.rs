//! Costruttore cronologico Point-In-Time (PIT) delle 8 feature validate
//! `[speed_z, weight_field, weight_hist_delta, going_score, form_z, class_rating_z, connections_z, aptitude_z]`
//! senza alcun data leakage.

use ippica_contracts::{
    encode_going_score, parse_galoppo_margin_lengths, parse_trotto_km_time_sec, smoothed_rate,
    weighted_decay_avg, z_scores, Discipline, HistoricalRaceRecord, NN_INPUT_DIM,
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
    runs: u32,
    wins: u32,
    by_track: HashMap<String, (u32, u32)>,
    last_rating: Option<f64>,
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

    /// Registra l'esito normalizzato della corsa, il montepremi e il bilancio per ippodromo.
    fn push_outcome(&mut self, track_low: &str, finish_pos: Option<u32>, starters: usize, prize_eur: Option<f64>) {
        self.runs += 1;
        let won = finish_pos == Some(1);
        if won {
            self.wins += 1;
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

    /// Media esponenziale del log-montepremi delle ultime gare disputate.
    fn avg_log_prize(&self) -> Option<f64> {
        if self.recent_log_prizes.is_empty() {
            return None;
        }
        let rev: Vec<f64> = self.recent_log_prizes.iter().copied().rev().collect();
        Some(weighted_decay_avg(&rev, DECAY))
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

/// Calcola la matrice `[speed_z, weight_field, weight_hist_delta, going_score, form_z, class_rating_z, connections_z, aptitude_z]`.
/// L'aggiornamento dello stato avviene a fine giornata: nessuna corsa del giorno `d` vede esiti o rating del giorno `>= d`.
pub fn build_pit_feature_matrix(races: &[HistoricalRaceRecord]) -> Vec<Vec<[f64; NN_INPUT_DIM]>> {
    let mut out = vec![Vec::new(); races.len()];
    let mut horses: HashMap<String, RunningStats> = HashMap::new();
    let mut drivers: HashMap<String, PersonStats> = HashMap::new();
    let mut trainers: HashMap<String, PersonStats> = HashMap::new();

    let mut i = 0;
    while i < races.len() {
        let day = races[i].meeting_date.as_str();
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
            let going_score = encode_going_score(race.going.as_deref(), None);
            let today_log_prize = race.prize_eur.filter(|&v| v > 0.0).map(|v| (1.0 + v).ln());

            // Rating rigorosamente PIT: mai rating_current da righe d'archivio prive di odds_pre_race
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

            let mut f_speed = Vec::with_capacity(active_idx.len());
            let mut f_form = Vec::with_capacity(active_idx.len());
            let mut f_class = Vec::with_capacity(active_idx.len());
            let mut f_conn = Vec::with_capacity(active_idx.len());
            let mut f_apt = Vec::with_capacity(active_idx.len());
            let mut f_wf = Vec::with_capacity(active_idx.len());
            let mut f_whd = Vec::with_capacity(active_idx.len());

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
                let class_raw = match race.discipline {
                    Discipline::Galoppo => {
                        let rt_term = (pit_ratings[pos].unwrap_or(mean_rt) - mean_rt) * 0.05;
                        prize_delta + rt_term
                    }
                    Discipline::Trotto => prize_delta + hist_wr * 2.0,
                };
                f_class.push(class_raw);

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
                        Some(mean_s) => {
                            let st = r.draw_stall.map(|v| v as f64).unwrap_or(mean_s);
                            -0.012 * (st - mean_s)
                        }
                        None => 0.0,
                    },
                };
                f_apt.push(track_apt + gate_bias);
            }

            let zs = z_scores(&f_speed);
            let zf = z_scores(&f_form);
            let zcl = z_scores(&f_class);
            let zco = z_scores(&f_conn);
            let za = z_scores(&f_apt);

            let mut row = vec![[0.0_f64; NN_INPUT_DIM]; n];
            for (pos, &idx) in active_idx.iter().enumerate() {
                row[idx] = [zs[pos], f_wf[pos], f_whd[pos], going_score, zf[pos], zcl[pos], zco[pos], za[pos]];
            }
            out[race_idx] = row;
        }

        // 2) Aggiornamento stato a fine giornata con esiti, velocità, pesi, rating e connessioni
        for race in &races[day_start..day_end] {
            let track_low = race.track_name.to_ascii_lowercase();
            let starters = race.runners.iter().filter(|r| !r.is_scratched).count();
            match race.discipline {
                Discipline::Trotto => {
                    for r in &race.runners {
                        if r.is_scratched {
                            continue;
                        }
                        let hs = horses.entry(r.horse_id.clone()).or_default();
                        if let Some(km_sec) = r.actual_time_or_margin.as_deref().and_then(parse_trotto_km_time_sec) {
                            hs.push_speed(1000.0 / km_sec);
                        }
                        hs.push_outcome(&track_low, r.actual_finish_pos, starters, race.prize_eur);
                        if let Some(rt) = r.rating_current {
                            hs.last_rating = Some(rt);
                        }
                        if let Some(ref k) = r.driver_jockey_key {
                            drivers.entry(k.clone()).or_default().record(r.actual_finish_pos);
                        }
                        if let Some(ref k) = r.trainer_key {
                            trainers.entry(k.clone()).or_default().record(r.actual_finish_pos);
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
                        hs.push_outcome(&track_low, r.actual_finish_pos, starters, race.prize_eur);
                        if let Some(rt) = r.rating_current {
                            hs.last_rating = Some(rt);
                        }
                        if let Some(ref k) = r.driver_jockey_key {
                            drivers.entry(k.clone()).or_default().record(r.actual_finish_pos);
                        }
                        if let Some(ref k) = r.trainer_key {
                            trainers.entry(k.clone()).or_default().record(r.actual_finish_pos);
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
                        hs.push_outcome(&track_low, None, starters, race.prize_eur);
                        if let Some(rt) = r.rating_current {
                            hs.last_rating = Some(rt);
                        }
                        if let Some(ref k) = r.driver_jockey_key {
                            drivers.entry(k.clone()).or_default().record(None);
                        }
                        if let Some(ref k) = r.trainer_key {
                            trainers.entry(k.clone()).or_default().record(None);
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

    /// Verifica che al giorno 1 velocità, forma e connessioni siano neutrali e al giorno 2 premino i dati precedenti.
    #[test]
    fn test_pit_no_same_day_leakage() {
        let mk_run = |id: &str, t: &str, pos: u32, dj: &str| HistoricalRunnerRecord {
            horse_id: id.into(), horse_name: id.into(), saddle_number: Some(pos), draw_stall: None,
            is_scratched: false, entry_distance_m: Some(1600), weight_kg: None, rating_current: None,
            odds_pre_race: None, actual_tote_odds: Some(2.5), actual_finish_pos: Some(pos),
            actual_time_or_margin: Some(t.into()), driver_jockey_key: Some(dj.into()), trainer_key: None, recent_form_code: None,
        };
        let r1 = HistoricalRaceRecord {
            race_db_id: 1, meeting_date: "2026-01-01".into(), track_code: "IT1".into(), track_name: "Roma".into(),
            discipline: Discipline::Trotto, is_foreign: false, race_number: 1, prize_eur: Some(5000.0),
            distance_m: Some(1600), going: None, win_payout_eur: Some(2.5),
            runners: vec![mk_run("A", "13.0", 1, "dA"), mk_run("B", "16.5", 2, "dB")],
        };
        let r2 = HistoricalRaceRecord { race_db_id: 2, meeting_date: "2026-01-02".into(), ..r1.clone() };
        let feats = build_pit_feature_matrix(&[r1, r2]);
        // Giorno 1: speed_z, form_z e connections_z devono essere strettamente neutrali
        assert!((feats[0][0][0] - feats[0][1][0]).abs() < 1e-9);
        assert!((feats[0][0][4] - feats[0][1][4]).abs() < 1e-9);
        assert!((feats[0][0][6] - feats[0][1][6]).abs() < 1e-9);
        // Giorno 2: A ha velocità, forma e driver migliori di B
        assert!(feats[1][0][0] > feats[1][1][0]);
        assert!(feats[1][0][4] > feats[1][1][4]);
        assert!(feats[1][0][6] > feats[1][1][6]);
    }

    /// Verifica che nel Galoppo i distacchi cumulati, il delta peso storico e il rating PIT siano causali.
    #[test]
    fn test_pit_galoppo_cumulative_margins_and_weight_delta() {
        let mk = |id: &str, wt: f64, rt: f64, pos: u32, tm: &str| HistoricalRunnerRecord {
            horse_id: id.into(), horse_name: id.into(), saddle_number: Some(pos), draw_stall: Some(pos),
            is_scratched: false, entry_distance_m: None, weight_kg: Some(wt), rating_current: Some(rt),
            odds_pre_race: None, actual_tote_odds: Some(3.0), actual_finish_pos: Some(pos),
            actual_time_or_margin: Some(tm.into()), driver_jockey_key: None, trainer_key: None, recent_form_code: None,
        };
        let r1 = HistoricalRaceRecord {
            race_db_id: 1, meeting_date: "2026-01-01".into(), track_code: "IT1".into(), track_name: "Roma".into(),
            discipline: Discipline::Galoppo, is_foreign: false, race_number: 1, prize_eur: Some(8000.0),
            distance_m: Some(1600), going: Some("Pesante".into()), win_payout_eur: Some(3.0),
            runners: vec![
                mk("A", 60.0, 95.0, 1, "1.36.0"),
                mk("B", 56.0, 60.0, 2, "1 1/2"),
                mk("C", 56.0, 58.0, 3, "4"),
            ],
        };
        let r2 = HistoricalRaceRecord {
            race_db_id: 2, meeting_date: "2026-01-02".into(),
            runners: vec![
                mk("A", 56.0, 60.0, 2, "1"),
                mk("B", 60.0, 95.0, 1, "1.35.0"),
                mk("C", 56.0, 58.0, 3, "2"),
            ],
            ..r1.clone()
        };
        let feats = build_pit_feature_matrix(&[r1, r2]);
        // Giorno 1: rating d'archivio bloccato (class_rating_z == 0), weight_hist_delta == 0, terreno == +1.0
        assert!(feats[0][0][2].abs() < 1e-9);
        assert!((feats[0][0][3] - 1.0).abs() < 1e-9);
        assert!(feats[0][0][5].abs() < 1e-9);
        // Giorno 2: velocità A > B > C, delta peso A (+1.0) > B (-1.0), class_rating_z eredita A (95) > B (60)
        assert!(feats[1][0][0] > feats[1][1][0] && feats[1][1][0] > feats[1][2][0]);
        assert!((feats[1][0][2] - 1.0).abs() < 1e-9);
        assert!((feats[1][1][2] - (-1.0)).abs() < 1e-9);
        assert!(feats[1][0][5] > feats[1][1][5]);
    }

    /// Verifica che rating post-gara e missingness parziale (< 90%) su sottosella/steccato siano neutralizzati.
    #[test]
    fn test_pit_ignores_post_race_rating_and_missing_gate() {
        let mk = |id: &str, saddle: Option<u32>, rt: f64, pos: Option<u32>| HistoricalRunnerRecord {
            horse_id: id.into(), horse_name: id.into(), saddle_number: saddle, draw_stall: None,
            is_scratched: false, entry_distance_m: Some(1600), weight_kg: Some(57.0), rating_current: Some(rt),
            odds_pre_race: None, actual_tote_odds: Some(3.0), actual_finish_pos: pos,
            actual_time_or_margin: None, driver_jockey_key: None, trainer_key: None, recent_form_code: Some("1-1-1".into()),
        };
        let race = HistoricalRaceRecord {
            race_db_id: 1, meeting_date: "2026-01-01".into(), track_code: "FR1".into(), track_name: "Vincennes".into(),
            discipline: Discipline::Trotto, is_foreign: true, race_number: 1, prize_eur: Some(10000.0),
            distance_m: Some(2100), going: None, win_payout_eur: None,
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
        }
    }
}
