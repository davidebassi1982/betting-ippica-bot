//! Costruttore cronologico Point-In-Time (PIT) di feature storiche senza data leakage.

use ippica_contracts::{smoothed_rate, z_scores, Discipline, HistoricalRaceRecord};
use std::collections::HashMap;

/// Statistiche cumulative rigorosamente antecedenti alla giornata corrente.
#[derive(Default, Clone)]
struct RunningStats {
    runs: u32,
    wins: u32,
    placed: u32,
    recent_scores: Vec<f64>,
    by_track: HashMap<String, (u32, u32)>,
}

impl RunningStats {
    /// Aggiorna i contatori al termine della giornata (dopo che tutte le feature del giorno sono state emesse).
    fn record(&mut self, track: &str, finish_pos: Option<u32>, starters: usize) {
        self.runs += 1;
        let won = finish_pos == Some(1);
        let placed = finish_pos.map(|p| p <= 3).unwrap_or(false);
        if won { self.wins += 1; }
        if placed { self.placed += 1; }
        let m = starters.max(2) as f64;
        let q = finish_pos
            .map(|p| (1.0 - (p.saturating_sub(1) as f64) / (m - 1.0)).max(0.0).powf(1.2))
            .unwrap_or(0.05);
        self.recent_scores.push(q);
        if self.recent_scores.len() > 8 {
            self.recent_scores.remove(0);
        }
        let e = self.by_track.entry(track.to_ascii_lowercase()).or_insert((0, 0));
        e.0 += 1;
        if won { e.1 += 1; }
    }
}

/// Calcola la matrice `[form_z, speed_class_z, aptitude_z, connections_z]` per ogni partente di ogni corsa.
/// L'aggiornamento dello stato avviene a fine giornata: nessuna corsa del giorno `d` vede esiti del giorno `>= d`.
pub fn build_pit_feature_matrix(races: &[HistoricalRaceRecord]) -> Vec<Vec<[f64; 4]>> {
    let mut out = vec![Vec::new(); races.len()];
    let mut horses: HashMap<String, RunningStats> = HashMap::new();
    let mut drivers: HashMap<String, RunningStats> = HashMap::new();
    let mut trainers: HashMap<String, RunningStats> = HashMap::new();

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
            let active_count = race.runners.iter().filter(|r| !r.is_scratched).count().max(1);
            let mean_wt = {
                let ws: Vec<f64> = race.runners.iter().filter(|r| !r.is_scratched).filter_map(|r| r.weight_kg).collect();
                if ws.is_empty() { 57.0 } else { ws.iter().sum::<f64>() / ws.len() as f64 }
            };
            let mean_rt = {
                let rs: Vec<f64> = race.runners.iter().filter(|r| !r.is_scratched).filter_map(|r| r.rating_current).collect();
                if rs.is_empty() { 70.0 } else { rs.iter().sum::<f64>() / rs.len() as f64 }
            };

            let mut f_form = Vec::with_capacity(n);
            let mut f_speed = Vec::with_capacity(n);
            let mut f_apt = Vec::with_capacity(n);
            let mut f_conn = Vec::with_capacity(n);

            for r in &race.runners {
                let hs = horses.get(&r.horse_id);
                let form_raw = hs
                    .filter(|s| !s.recent_scores.is_empty())
                    .map(|s| {
                        let (mut num, mut den) = (0.0, 0.0);
                        for (k, &v) in s.recent_scores.iter().rev().enumerate() {
                            let w = 0.78_f64.powi(k as i32);
                            num += w * v;
                            den += w;
                        }
                        num / den.max(1e-9)
                    })
                    .or_else(|| r.recent_form_code.as_deref().map(parse_short_form))
                    .unwrap_or(0.35);

                let hist_wr = hs
                    .map(|s| smoothed_rate(s.wins as f64, s.runs as f64, 0.11, 8.0))
                    .unwrap_or(0.11);
                let speed_raw = match race.discipline {
                    Discipline::Galoppo => {
                        let rt = r.rating_current.unwrap_or(mean_rt) - 1.2 * (r.weight_kg.unwrap_or(mean_wt) - mean_wt);
                        0.04 * (rt - mean_rt) + hist_wr * 2.5
                    }
                    Discipline::Trotto => {
                        let pen = r.entry_distance_m.zip(race.distance_m).map(|(ed, rd)| (ed.saturating_sub(rd)) as f64 / 40.0).unwrap_or(0.0);
                        hist_wr * 3.0 - 0.15 * pen
                    }
                };

                let track_apt = hs
                    .and_then(|s| s.by_track.get(&track_low))
                    .map(|&(tr, tw)| smoothed_rate(tw as f64, tr as f64, 0.11, 5.0))
                    .unwrap_or(0.11);
                let gate_bias = match race.discipline {
                    Discipline::Trotto => match r.saddle_number.unwrap_or(6) { 1..=5 => 0.07, 6..=8 => 0.0, _ => -0.07 },
                    Discipline::Galoppo => {
                        let st = r.draw_stall.unwrap_or(5) as f64;
                        let mid = (active_count as f64 + 1.0) / 2.0;
                        -0.012 * (st - mid)
                    }
                };
                let apt_raw = track_apt + gate_bias;

                let d_rate = r.driver_jockey_key.as_deref()
                    .and_then(|k| drivers.get(k))
                    .map(|s| 0.6 * smoothed_rate(s.wins as f64, s.runs as f64, 0.11, 14.0) + 0.4 * smoothed_rate(s.placed as f64, s.runs as f64, 0.32, 14.0))
                    .unwrap_or(0.19);
                let t_rate = r.trainer_key.as_deref()
                    .and_then(|k| trainers.get(k))
                    .map(|s| 0.6 * smoothed_rate(s.wins as f64, s.runs as f64, 0.11, 14.0) + 0.4 * smoothed_rate(s.placed as f64, s.runs as f64, 0.32, 14.0))
                    .unwrap_or(0.19);
                let conn_raw = 0.65 * d_rate + 0.35 * t_rate;

                f_form.push(form_raw);
                f_speed.push(speed_raw);
                f_apt.push(apt_raw);
                f_conn.push(conn_raw);
            }

            let zf = z_scores(&f_form);
            let zs = z_scores(&f_speed);
            let za = z_scores(&f_apt);
            let zc = z_scores(&f_conn);
            out[race_idx] = (0..n).map(|k| [zf[k], zs[k], za[k], zc[k]]).collect();
        }

        // 2) Aggiornamento stato con gli esiti del giorno appena concluso
        for race in &races[day_start..day_end] {
            let starters = race.runners.iter().filter(|r| !r.is_scratched).count();
            for r in &race.runners {
                if r.is_scratched { continue; }
                horses.entry(r.horse_id.clone()).or_default().record(&race.track_name, r.actual_finish_pos, starters);
                if let Some(ref k) = r.driver_jockey_key {
                    drivers.entry(k.clone()).or_default().record(&race.track_name, r.actual_finish_pos, starters);
                }
                if let Some(ref k) = r.trainer_key {
                    trainers.entry(k.clone()).or_default().record(&race.track_name, r.actual_finish_pos, starters);
                }
            }
        }
    }
    out
}

/// Decodifica una stringa sintetica di forma (`1-2-3`) come fallback iniziale.
fn parse_short_form(code: &str) -> f64 {
    let toks: Vec<&str> = code.split('-').map(str::trim).filter(|s| !s.is_empty()).collect();
    if toks.is_empty() { return 0.35; }
    let (mut s, mut w) = (0.0, 0.0);
    for (i, t) in toks.iter().enumerate() {
        let wi = 0.75_f64.powi(i as i32);
        let v = match t.parse::<u32>() { Ok(1) => 0.9, Ok(2) => 0.7, Ok(3) => 0.5, Ok(4..=6) => 0.25, _ => 0.08 };
        s += wi * v;
        w += wi;
    }
    s / w
}

#[cfg(test)]
mod tests {
    use super::*;
    use ippica_contracts::HistoricalRunnerRecord;

    /// Verifica che il giorno 1 non veda il proprio risultato, mentre il giorno 2 sì.
    #[test]
    fn test_pit_no_same_day_leakage() {
        let mk_run = |id: &str, pos: u32| HistoricalRunnerRecord {
            horse_id: id.into(), horse_name: id.into(), saddle_number: Some(pos), draw_stall: Some(pos),
            is_scratched: false, entry_distance_m: Some(1600), weight_kg: Some(57.0), rating_current: Some(70.0),
            odds_pre_race: None, actual_tote_odds: Some(2.5), actual_finish_pos: Some(pos),
            driver_jockey_key: Some("d1".into()), trainer_key: None, recent_form_code: None,
        };
        let r1 = HistoricalRaceRecord {
            race_db_id: 1, meeting_date: "2026-01-01".into(), track_code: "IT1".into(), track_name: "Roma".into(),
            discipline: Discipline::Trotto, is_foreign: false, race_number: 1, prize_eur: Some(5000.0),
            distance_m: Some(1600), going: None, win_payout_eur: Some(2.5), runners: vec![mk_run("A", 1), mk_run("B", 2)],
        };
        let r2 = HistoricalRaceRecord { race_db_id: 2, meeting_date: "2026-01-02".into(), ..r1.clone() };
        let feats = build_pit_feature_matrix(&[r1, r2]);
        assert!((feats[0][0][0] - feats[0][1][0]).abs() < 1e-9, "Giorno 1 deve essere neutrale");
        assert!(feats[1][0][0] > feats[1][1][0], "Giorno 2 deve premiare il vincitore del giorno 1");
    }
}
