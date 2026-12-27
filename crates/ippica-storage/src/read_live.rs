//! Query di lettura per la giornata corrente, storico cavallo e statistiche generali del DB.

use anyhow::Result;
use ippica_contracts::{
    DbFilter, DbStatsSummary, Discipline, HorseDetails, PastPerformanceRow, PersonStatRow,
    RaceContext, RaceDetail, RunnerEntry, ScopeKind, StatBreakdownRow,
};
use rusqlite::{params, Connection, OptionalExtension};
use std::collections::HashMap;

/// Restituisce fino a 60 date distinte presenti nella tabella `races` in ordine decrescente.
pub fn available_dates(conn: &Connection) -> Result<Vec<String>> {
    let mut stmt = conn.prepare("SELECT DISTINCT meeting_date FROM races ORDER BY meeting_date DESC LIMIT 60")?;
    let out = stmt.query_map([], |r| r.get(0))?.collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(out)
}

/// Restituisce la data più recente presente nel database.
pub fn latest_race_date(conn: &Connection) -> Result<Option<String>> {
    Ok(conn.query_row("SELECT MAX(meeting_date) FROM races", [], |r| r.get(0)).optional()?.flatten())
}

/// Conta quante riunioni sono salvate per una data specifica.
pub fn count_meetings_for_date(conn: &Connection, date: &str) -> Result<i64> {
    Ok(conn.query_row("SELECT COUNT(*) FROM meetings WHERE meeting_date=?1", params![date], |r| r.get(0))?)
}

/// Mappa una riga SQL di `races` nella coppia `(race_id, RaceDetail)`.
fn map_race_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<(i64, RaceDetail)> {
    let disc = Discipline::from_code(&r.get::<_, String>(4)?).unwrap_or(Discipline::Galoppo);
    Ok((r.get::<_, i64>(0)?, RaceDetail {
        meeting_date: r.get(1)?, track_code: r.get(2)?, track_name: r.get(3)?, discipline: disc,
        is_foreign: r.get::<_, i32>(5)? != 0, snai_race_id: r.get(6)?, race_number: r.get::<_, i64>(7)? as u32,
        scheduled_time: r.get(8)?, is_tqq: r.get::<_, i32>(9)? != 0, race_name: r.get(10)?,
        race_category: r.get(11)?, conditions_text: r.get(12)?, prize_eur: r.get(13)?,
        distance_m: r.get::<_, Option<i64>>(14)?.map(|v| v as u32), track_type: r.get(15)?,
        specialty: r.get(16)?, going: r.get(17)?, commentary: r.get(18)?, source_url: r.get(19)?,
        has_result: r.get::<_, i32>(20)? != 0, win_payout_eur: r.get(21)?, place_payouts_text: r.get(22)?,
        exacta_payout_eur: r.get(23)?, trio_payout_eur: r.get(24)?, result_url: r.get(25)?,
        result_updated_at: r.get(26)?, runners: Vec::new(),
    }))
}

/// Completa ciascuna corsa con partenti, anagrafiche cavalli, breakdown, prestazioni e statistiche persone.
fn hydrate_race_contexts(conn: &Connection, raw_races: Vec<(i64, RaceDetail)>, track_q: Option<&str>) -> Result<Vec<RaceContext>> {
    let mut contexts = Vec::new();
    for (race_db_id, mut race) in raw_races {
        if let Some(q) = track_q {
            if !race.track_name.to_ascii_lowercase().contains(q) && !race.track_code.to_ascii_lowercase().contains(q) {
                continue;
            }
        }
        race.runners = load_runners(conn, race_db_id)?;
        let (mut horses, mut bds, mut perfs, mut pstats) = (HashMap::new(), HashMap::new(), HashMap::new(), HashMap::new());
        for run in &race.runners {
            if let Some(h) = load_horse(conn, &run.horse_id)? { horses.insert(run.horse_id.clone(), h); }
            let b = load_breakdowns(conn, &run.horse_id)?;
            if !b.is_empty() { bds.insert(run.horse_id.clone(), b); }
            let hp = load_horse_recent_performances(conn, &run.horse_id, "9999-12-31", 40)?;
            if !hp.is_empty() { perfs.insert(run.horse_id.clone(), hp); }
            if let (Some(role), Some(slug)) = (run.driver_jockey_role.as_deref(), run.driver_jockey_slug.as_deref()) {
                let key = format!("{role}:{}:{slug}", race.discipline.as_code());
                if !pstats.contains_key(&key) {
                    let ps = load_person(conn, role, race.discipline, slug)?;
                    if !ps.is_empty() { pstats.insert(key, ps); }
                }
            }
            if let Some(slug) = run.trainer_slug.as_deref() {
                let key = format!("allenatore:{}:{slug}", race.discipline.as_code());
                if !pstats.contains_key(&key) {
                    let ps = load_person(conn, "allenatore", race.discipline, slug)?;
                    if !ps.is_empty() { pstats.insert(key, ps); }
                }
            }
        }
        contexts.push(RaceContext { race_db_id, race, horses, horse_breakdowns: bds, horse_performances: perfs, person_stats: pstats });
    }
    Ok(contexts)
}

/// Appende i filtri di ambito geografico e disciplina a una query SQL sulle corse.
fn append_scope_disc_filters(sql: &mut String, filter: &DbFilter) {
    match filter.scope {
        ScopeKind::Italia => sql.push_str(" AND is_foreign=0"),
        ScopeKind::Estero => sql.push_str(" AND is_foreign=1"),
        ScopeKind::All => {}
    }
    match filter.discipline {
        Some(Discipline::Trotto) => sql.push_str(" AND discipline='T'"),
        Some(Discipline::Galoppo) => sql.push_str(" AND discipline='G'"),
        None => {}
    }
}

/// Carica tutti i contesti completi (`RaceContext`) per il calcolo pronostici di una data.
pub fn load_race_contexts(conn: &Connection, date: &str, filter: &DbFilter) -> Result<Vec<RaceContext>> {
    let mut sql = String::from(
        "SELECT id, meeting_date, track_code, track_name, discipline, is_foreign, snai_race_id,
                race_number, scheduled_time, is_tqq, race_name, race_category, conditions_text,
                prize_eur, distance_m, track_type, specialty, going, commentary, source_url,
                has_result, win_payout_eur, place_payouts_text, exacta_payout_eur,
                trio_payout_eur, result_url, result_updated_at
         FROM races WHERE meeting_date=?1",
    );
    append_scope_disc_filters(&mut sql, filter);
    sql.push_str(" ORDER BY is_foreign ASC, track_name ASC, race_number ASC");

    let track_q = filter.track_query.as_deref().map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty());
    let mut stmt = conn.prepare(&sql)?;
    let raw_races = stmt.query_map(params![date], map_race_row)?.collect::<std::result::Result<Vec<_>, _>>()?;
    hydrate_race_contexts(conn, raw_races, track_q.as_deref())
}

/// Carica tutte le corse presenti e future (`meeting_date >= from_date` e `has_result = 0`).
pub fn load_upcoming_race_contexts(conn: &Connection, from_date: &str, filter: &DbFilter) -> Result<Vec<RaceContext>> {
    let mut sql = String::from(
        "SELECT id, meeting_date, track_code, track_name, discipline, is_foreign, snai_race_id,
                race_number, scheduled_time, is_tqq, race_name, race_category, conditions_text,
                prize_eur, distance_m, track_type, specialty, going, commentary, source_url,
                has_result, win_payout_eur, place_payouts_text, exacta_payout_eur,
                trio_payout_eur, result_url, result_updated_at
         FROM races WHERE meeting_date >= ?1 AND has_result = 0
         AND EXISTS (SELECT 1 FROM race_entries e WHERE e.race_id = races.id)",
    );
    append_scope_disc_filters(&mut sql, filter);
    sql.push_str(" ORDER BY meeting_date ASC, CASE WHEN scheduled_time='' THEN '99:99' WHEN length(scheduled_time)=4 THEN '0' || scheduled_time ELSE scheduled_time END ASC, is_foreign ASC, track_name ASC, race_number ASC");

    let track_q = filter.track_query.as_deref().map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty());
    let mut stmt = conn.prepare(&sql)?;
    let raw_races = stmt.query_map(params![from_date], map_race_row)?.collect::<std::result::Result<Vec<_>, _>>()?;
    hydrate_race_contexts(conn, raw_races, track_q.as_deref())
}

/// Carica tutti i partenti di una corsa ordinati per stato ritiro e numero di sottosella.
fn load_runners(conn: &Connection, race_id: i64) -> Result<Vec<RunnerEntry>> {
    let mut stmt = conn.prepare(
        "SELECT horse_id, horse_name, horse_bio_code, sex, coat, age, prestazioni_url, saddle_number,
                draw_stall, is_scratched, recent_form_code, entry_distance_m, weight_kg, equipment,
                rating_current, rating_prev, rpr_rating, odds_current, odds_opening, driver_jockey_name,
                driver_jockey_role, driver_jockey_slug, driver_jockey_url, is_apprentice, trainer_name,
                trainer_slug, trainer_url, owner_name, sire, dam, actual_finish, actual_finish_pos,
                actual_time_or_margin, actual_tote_odds, actual_place_payout_eur
         FROM race_entries WHERE race_id=?1 ORDER BY is_scratched ASC, COALESCE(saddle_number,999) ASC, horse_name ASC",
    )?;
    let out = stmt.query_map(params![race_id], |r| {
        let af: Option<String> = r.get(30)?;
        let afp = r.get::<_, Option<i64>>(31)?.map(|v| v as u32).or_else(|| af.as_deref().and_then(|s| s.parse::<u32>().ok()).filter(|&p| p > 0));
        Ok(RunnerEntry {
            horse_id: r.get(0)?, horse_name: r.get(1)?, horse_bio_code: r.get(2)?, sex: r.get(3)?,
            coat: r.get(4)?, age: r.get::<_, Option<i64>>(5)?.map(|v| v as u32), prestazioni_url: r.get(6)?,
            saddle_number: r.get::<_, Option<i64>>(7)?.map(|v| v as u32), draw_stall: r.get::<_, Option<i64>>(8)?.map(|v| v as u32),
            is_scratched: r.get::<_, i32>(9)? != 0, recent_form_code: r.get(10)?,
            entry_distance_m: r.get::<_, Option<i64>>(11)?.map(|v| v as u32), weight_kg: r.get(12)?,
            equipment: r.get(13)?, rating_current: r.get(14)?, rating_prev: r.get(15)?, rpr_rating: r.get(16)?,
            odds_current: r.get(17)?, odds_opening: r.get(18)?, driver_jockey_name: r.get(19)?,
            driver_jockey_role: r.get(20)?, driver_jockey_slug: r.get(21)?, driver_jockey_url: r.get(22)?,
            is_apprentice: r.get::<_, i32>(23)? != 0, trainer_name: r.get(24)?, trainer_slug: r.get(25)?,
            trainer_url: r.get(26)?, owner_name: r.get(27)?, sire: r.get(28)?, dam: r.get(29)?,
            actual_finish: af, actual_finish_pos: afp, actual_time_or_margin: r.get(32)?,
            actual_tote_odds: r.get(33)?, actual_place_payout_eur: r.get(34)?,
        })
    })?.collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(out)
}

/// Carica il profilo carriera di un cavallo.
fn load_horse(conn: &Connection, horse_id: &str) -> Result<Option<HorseDetails>> {
    Ok(conn.query_row(
        "SELECT horse_id, discipline, name, country, sex, coat, age, sire, dam, breeder,
                rating_current, rec_1600_sec, rec_2000_sec, career_runs, career_wins,
                career_seconds, career_thirds, career_earnings_eur FROM horses WHERE horse_id=?1",
        params![horse_id],
        |r| Ok(HorseDetails {
            horse_id: r.get(0)?, discipline: Discipline::from_code(&r.get::<_, String>(1)?).unwrap_or(Discipline::Galoppo),
            name: r.get(2)?, country: r.get(3)?, sex: r.get(4)?, coat: r.get(5)?,
            age: r.get::<_, Option<i64>>(6)?.map(|v| v as u32), sire: r.get(7)?, dam: r.get(8)?,
            breeder: r.get(9)?, rating_current: r.get(10)?, rec_1600_sec: r.get(11)?, rec_2000_sec: r.get(12)?,
            career_runs: r.get(13)?, career_wins: r.get(14)?, career_seconds: r.get(15)?,
            career_thirds: r.get(16)?, career_earnings_eur: r.get(17)?,
        }),
    ).optional()?)
}

/// Carica le suddivisioni statistiche di un cavallo.
fn load_breakdowns(conn: &Connection, horse_id: &str) -> Result<Vec<StatBreakdownRow>> {
    let mut stmt = conn.prepare("SELECT dimension, bucket, runs, wins, seconds, thirds, earnings_eur, rec_1600_sec, rec_2000_sec FROM horse_stat_breakdowns WHERE horse_id=?1")?;
    let out = stmt.query_map(params![horse_id], |r| Ok(StatBreakdownRow {
        dimension: r.get(0)?, bucket: r.get(1)?, runs: r.get(2)?, wins: r.get(3)?, seconds: r.get(4)?,
        thirds: r.get(5)?, earnings_eur: r.get(6)?, rec_1600_sec: r.get(7)?, rec_2000_sec: r.get(8)?,
    }))?.collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(out)
}

/// Carica le prestazioni passate di un cavallo rigorosamente anteriori a `before_date`.
pub fn load_horse_recent_performances(conn: &Connection, horse_id: &str, before_date: &str, limit: usize) -> Result<Vec<PastPerformanceRow>> {
    let mut stmt = conn.prepare(
        "SELECT prestazione_key, perf_date, perf_date_raw, finish_raw, finish_pos, starters, track_name,
                prize_eur, race_category, distance_m, track_type, specialty, going, km_time_sec,
                margin_text, saddle_number, draw_stall, shoes, equipment, weight_kg, tote_odds, driver_jockey_name
         FROM horse_performances WHERE horse_id=?1 AND (perf_date IS NULL OR perf_date<?2)
         ORDER BY COALESCE(perf_date,'0000-00-00') DESC LIMIT ?3",
    )?;
    let out = stmt.query_map(params![horse_id, before_date, limit as i64], |r| Ok(PastPerformanceRow {
        prestazione_key: r.get(0)?, perf_date: r.get(1)?, perf_date_raw: r.get(2)?, finish_raw: r.get(3)?,
        finish_pos: r.get(4)?, starters: r.get(5)?, track_name: r.get(6)?, prize_eur: r.get(7)?,
        race_category: r.get(8)?, distance_m: r.get(9)?, track_type: r.get(10)?, specialty: r.get(11)?,
        going: r.get(12)?, km_time_sec: r.get(13)?, margin_text: r.get(14)?, saddle_number: r.get(15)?,
        draw_stall: r.get(16)?, shoes: r.get(17)?, equipment: r.get(18)?, weight_kg: r.get(19)?,
        tote_odds: r.get(20)?, driver_jockey_name: r.get(21)?,
    }))?.collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(out)
}

/// Carica le statistiche storiche di un driver, fantino o allenatore.
fn load_person(conn: &Connection, role: &str, disc: Discipline, slug: &str) -> Result<Vec<PersonStatRow>> {
    let mut stmt = conn.prepare("SELECT dimension, bucket, runs, wins, placed, earnings_eur, win_rate_pct, gp_1eur FROM person_stats WHERE role=?1 AND discipline=?2 AND slug=?3")?;
    let out = stmt.query_map(params![role, disc.as_code(), slug], |r| Ok(PersonStatRow {
        dimension: r.get(0)?, bucket: r.get(1)?, runs: r.get(2)?, wins: r.get(3)?,
        placed: r.get(4)?, earnings_eur: r.get(5)?, win_rate_pct: r.get(6)?, gp_1eur: r.get(7)?,
    }))?.collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(out)
}

/// Calcola il riepilogo complessivo dei record presenti in SQLite e della calibrazione post-corsa.
pub fn stats_summary(conn: &Connection) -> Result<DbStatsSummary> {
    let cnt = |sql: &str| -> Result<i64> { Ok(conn.query_row(sql, [], |r| r.get(0))?) };
    let mut stmt = conn.prepare(
        "SELECT p.race_id, p.prob_win_final, p.rank_in_race, e.actual_finish_pos
         FROM race_predictions p JOIN race_entries e ON e.race_id=p.race_id AND e.horse_id=p.horse_id
         WHERE e.is_scratched=0 AND EXISTS (SELECT 1 FROM race_entries e2 WHERE e2.race_id=p.race_id AND e2.actual_finish_pos=1)",
    )?;
    let mut by_race: HashMap<i64, Vec<(f64, Option<i64>, bool)>> = HashMap::new();
    for row in stmt.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?, r.get::<_, Option<i64>>(2)?, r.get::<_, Option<i64>>(3)? == Some(1))))? {
        let (rid, p, rk, w) = row?;
        by_race.entry(rid).or_default().push((p, rk, w));
    }
    let (mut top1, mut top3, mut brier_sum) = (0usize, 0usize, 0.0f64);
    for rs in by_race.values() {
        for (p, rk, w) in rs {
            if *w { if *rk == Some(1) { top1 += 1; } if matches!(rk, Some(1..=3)) { top3 += 1; } }
            brier_sum += (p - if *w { 1.0 } else { 0.0 }).powi(2);
        }
    }
    let eval = by_race.len();
    Ok(DbStatsSummary {
        meetings: cnt("SELECT COUNT(*) FROM meetings")?,
        meetings_italia: cnt("SELECT COUNT(*) FROM meetings WHERE is_foreign=0")?,
        meetings_estero: cnt("SELECT COUNT(*) FROM meetings WHERE is_foreign=1")?,
        races: cnt("SELECT COUNT(*) FROM races")?,
        races_completed: cnt("SELECT COUNT(*) FROM races WHERE has_result=1")?,
        horses: cnt("SELECT COUNT(*) FROM horses")?,
        race_entries: cnt("SELECT COUNT(*) FROM race_entries")?,
        horse_stat_breakdowns: cnt("SELECT COUNT(*) FROM horse_stat_breakdowns")?,
        horse_performances: cnt("SELECT COUNT(*) FROM horse_performances")?,
        person_stats: cnt("SELECT COUNT(*) FROM person_stats")?,
        race_predictions: cnt("SELECT COUNT(*) FROM race_predictions")?,
        evaluated_races: eval, top1_win_hits: top1, top3_win_hits: top3,
        mean_brier_score: (eval > 0).then_some(brier_sum / eval as f64),
        dates: available_dates(conn)?,
    })
}
