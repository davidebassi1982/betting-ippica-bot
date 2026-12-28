//! Repository per la sincronizzazione incrementale dell'archivio 5 anni e la persistenza dei run WFO.

use anyhow::Result;
use chrono::Duration;
use ippica_contracts::{
    country_from_track_code, parse_iso_date, ArchiveDayStatus, ArchiveOverview, Discipline,
    HistoricalRaceRecord, HistoricalRunnerRecord, ScopeKind, WfoResult, WfoRunRecord,
};
use rusqlite::{params, Connection, OptionalExtension};
use std::collections::{HashMap, HashSet};

/// Calcola la lista delle date mancanti o da aggiornare da `to_date` (oggi) a ritroso fino a `from_date`.
pub fn get_unsynced_archive_dates(
    conn: &Connection,
    today_str: &str,
    from_date: &str,
    to_date: &str,
    force_from_zero: bool,
) -> Result<Vec<String>> {
    let today = parse_iso_date(today_str)?;
    let start = parse_iso_date(from_date)?;
    let end = parse_iso_date(to_date)?.min(today);
    if start > end {
        return Ok(Vec::new());
    }

    let mut done_set = HashSet::new();
    if !force_from_zero {
        let mut stmt = conn.prepare(
            "SELECT day_date FROM archive_sync_days WHERE status IN ('ok', 'empty') AND day_date < ?1",
        )?;
        for row in stmt.query_map(params![today_str], |r| r.get::<_, String>(0))? {
            done_set.insert(row?);
        }
    }

    let mut out = Vec::new();
    let mut cur = end;
    while cur >= start {
        let s = cur.format("%Y-%m-%d").to_string();
        if force_from_zero || s == today_str || !done_set.contains(&s) {
            out.push(s);
        }
        cur -= Duration::days(1);
    }
    Ok(out)
}

/// Registra lo stato di avanzamento della sincronizzazione di un singolo giorno storico.
#[allow(clippy::too_many_arguments)]
pub fn mark_archive_day(
    conn: &Connection,
    day_date: &str,
    status: &str,
    meetings_count: i64,
    races_count: i64,
    completed_count: i64,
    quotes_count: i64,
    synced_at: &str,
) -> Result<()> {
    conn.execute(
        "INSERT INTO archive_sync_days (
            day_date, status, meetings_count, races_count, completed_count, quotes_count, synced_at
         ) VALUES (?1,?2,?3,?4,?5,?6,?7)
         ON CONFLICT(day_date) DO UPDATE SET
            status=excluded.status, meetings_count=excluded.meetings_count,
            races_count=excluded.races_count, completed_count=excluded.completed_count,
            quotes_count=excluded.quotes_count, synced_at=excluded.synced_at",
        params![day_date, status, meetings_count, races_count, completed_count, quotes_count, synced_at],
    )?;
    Ok(())
}

/// Costruisce la panoramica di copertura dell'archivio storico nell'intervallo `[from_date ..= to_date]`.
pub fn get_archive_overview(conn: &Connection, from_date: &str, to_date: &str) -> Result<ArchiveOverview> {
    let start = parse_iso_date(from_date)?;
    let end = parse_iso_date(to_date)?;
    let target_days = if end >= start { ((end - start).num_days() + 1) as usize } else { 0 };

    let count_status = |st: &str| -> Result<usize> {
        let c: i64 = conn.query_row(
            "SELECT COUNT(*) FROM archive_sync_days WHERE status=?1 AND day_date BETWEEN ?2 AND ?3",
            params![st, from_date, to_date],
            |r| r.get(0),
        )?;
        Ok(c as usize)
    };
    let ok_days = count_status("ok")?;
    let empty_days = count_status("empty")?;
    let error_days = count_status("error")?;

    let mut stmt = conn.prepare(
        "SELECT day_date, status, meetings_count, races_count, completed_count, quotes_count, synced_at
         FROM archive_sync_days ORDER BY day_date DESC",
    )?;
    let recent_days = stmt
        .query_map([], |r| {
            Ok(ArchiveDayStatus {
                day_date: r.get(0)?,
                status: r.get(1)?,
                meetings_count: r.get(2)?,
                races_count: r.get(3)?,
                completed_count: r.get(4)?,
                quotes_count: r.get(5)?,
                synced_at: r.get(6)?,
            })
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;

    let mut sd_stmt = conn.prepare(
        "SELECT day_date FROM archive_sync_days WHERE status IN ('ok','empty') ORDER BY day_date ASC",
    )?;
    let synced_dates = sd_stmt
        .query_map([], |r| r.get::<_, String>(0))?
        .collect::<std::result::Result<Vec<_>, _>>()?;

    let total_races: i64 = conn.query_row("SELECT COUNT(*) FROM races", [], |r| r.get(0))?;
    let completed_races: i64 = conn.query_row("SELECT COUNT(*) FROM races WHERE has_result=1", [], |r| r.get(0))?;
    let runners_with_odds: i64 = conn.query_row(
        "SELECT COUNT(*) FROM race_entries WHERE odds_current IS NOT NULL OR actual_tote_odds IS NOT NULL",
        [],
        |r| r.get(0),
    )?;
    let oldest_race_date: Option<String> = conn.query_row("SELECT MIN(meeting_date) FROM races", [], |r| r.get(0)).optional()?.flatten();
    let newest_race_date: Option<String> = conn.query_row("SELECT MAX(meeting_date) FROM races", [], |r| r.get(0)).optional()?.flatten();

    Ok(ArchiveOverview {
        target_start_date: from_date.to_string(),
        target_end_date: to_date.to_string(),
        target_days,
        synced_days: ok_days + empty_days,
        ok_days,
        empty_days,
        error_days,
        total_races,
        completed_races,
        runners_with_odds,
        oldest_race_date,
        newest_race_date,
        recent_days,
        synced_dates,
    })
}

/// Carica in ordine cronologico tutte le corse concluse per il motore Walk-Forward Optimization.
pub fn load_historical_races(
    conn: &Connection,
    scope: ScopeKind,
    discipline: Option<Discipline>,
    country: Option<&str>,
    from_date: Option<&str>,
    to_date: Option<&str>,
) -> Result<Vec<HistoricalRaceRecord>> {
    let mut sql = String::from(
        "SELECT id, meeting_date, track_code, track_name, discipline, is_foreign,
                race_number, prize_eur, distance_m, track_type, going, win_payout_eur
         FROM races WHERE has_result=1",
    );
    match scope {
        ScopeKind::Italia => sql.push_str(" AND is_foreign=0"),
        ScopeKind::Estero => sql.push_str(" AND is_foreign=1"),
        ScopeKind::All => {}
    }
    match discipline {
        Some(Discipline::Trotto) => sql.push_str(" AND discipline='T'"),
        Some(Discipline::Galoppo) => sql.push_str(" AND discipline='G'"),
        None => {}
    }
    if let Some(f) = from_date {
        sql.push_str(&format!(" AND meeting_date >= '{f}'"));
    }
    if let Some(t) = to_date {
        sql.push_str(&format!(" AND meeting_date <= '{t}'"));
    }
    sql.push_str(" ORDER BY meeting_date ASC, id ASC");

    let mut stmt = conn.prepare(&sql)?;
    let mut races: Vec<HistoricalRaceRecord> = stmt
        .query_map([], |r| {
            let disc = Discipline::from_code(&r.get::<_, String>(4)?).unwrap_or(Discipline::Galoppo);
            Ok(HistoricalRaceRecord {
                race_db_id: r.get(0)?,
                meeting_date: r.get(1)?,
                track_code: r.get(2)?,
                track_name: r.get(3)?,
                discipline: disc,
                is_foreign: r.get::<_, i32>(5)? != 0,
                race_number: r.get::<_, i64>(6)? as u32,
                prize_eur: r.get(7)?,
                distance_m: r.get::<_, Option<i64>>(8)?.map(|v| v as u32),
                track_type: r.get(9)?,
                going: r.get(10)?,
                win_payout_eur: r.get(11)?,
                runners: Vec::new(),
            })
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;

    if let Some(c) = country.map(str::trim).filter(|s| !s.is_empty()) {
        races.retain(|r| country_from_track_code(&r.track_code, r.is_foreign).eq_ignore_ascii_case(c));
    }

    if races.is_empty() {
        return Ok(races);
    }

    let mut map_idx: HashMap<i64, usize> = HashMap::with_capacity(races.len());
    for (i, r) in races.iter().enumerate() {
        map_idx.insert(r.race_db_id, i);
    }

    let mut r_stmt = conn.prepare(
        "SELECT race_id, horse_id, horse_name, saddle_number, draw_stall, is_scratched,
                entry_distance_m, weight_kg, rating_current, odds_current, actual_tote_odds,
                actual_finish_pos, driver_jockey_slug, driver_jockey_name, trainer_slug,
                trainer_name, recent_form_code, actual_time_or_margin, age, sex, equipment,
                odds_opening, actual_place_payout_eur
         FROM race_entries
         ORDER BY race_id ASC, horse_id ASC",
    )?;
    for row in r_stmt.query_map([], |r| {
        let rid: i64 = r.get(0)?;
        let dj_key = r.get::<_, Option<String>>(12)?.or(r.get::<_, Option<String>>(13)?);
        let tr_key = r.get::<_, Option<String>>(14)?.or(r.get::<_, Option<String>>(15)?);
        Ok((rid, HistoricalRunnerRecord {
            horse_id: r.get(1)?, horse_name: r.get(2)?,
            saddle_number: r.get::<_, Option<i64>>(3)?.map(|v| v as u32),
            draw_stall: r.get::<_, Option<i64>>(4)?.map(|v| v as u32),
            is_scratched: r.get::<_, i32>(5)? != 0,
            entry_distance_m: r.get::<_, Option<i64>>(6)?.map(|v| v as u32),
            weight_kg: r.get(7)?, rating_current: r.get(8)?,
            odds_pre_race: r.get(9)?,
            odds_opening: r.get(21)?,
            actual_tote_odds: r.get(10)?,
            actual_place_payout_eur: r.get(22)?,
            actual_finish_pos: r.get::<_, Option<i64>>(11)?.map(|v| v as u32),
            actual_time_or_margin: r.get(17)?,
            driver_jockey_key: dj_key, trainer_key: tr_key, recent_form_code: r.get(16)?,
            age: r.get::<_, Option<i64>>(18)?.map(|v| v as u32),
            sex: r.get(19)?,
            equipment: r.get(20)?,
        }))
    })? {
        let (rid, rec) = row?;
        if let Some(&idx) = map_idx.get(&rid) {
            races[idx].runners.push(rec);
        }
    }
    Ok(races)
}

/// Persiste una simulazione WFO completa e ne restituisce l'identificativo autoincrementale.
pub fn save_wfo_run(conn: &Connection, result: &WfoResult) -> Result<i64> {
    let json = serde_json::to_string(result)?;
    conn.execute(
        "INSERT INTO wfo_runs (
            created_at, backtest_window_days, prediction_window_days,
            net_profit_eur, roi_pct, sharpe, max_drawdown_eur, folds_count, result_json
         ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9)",
        params![
            result.created_at, result.config.backtest_window_days as i64,
            result.config.prediction_window_days as i64, result.metrics.net_profit_eur,
            result.metrics.roi_pct, result.metrics.sharpe_annualized,
            result.metrics.max_drawdown_eur, result.folds.len() as i64, json
        ],
    )?;
    Ok(conn.last_insert_rowid())
}

/// Restituisce gli ultimi 20 run WFO salvati in SQLite.
pub fn list_wfo_runs(conn: &Connection) -> Result<Vec<WfoRunRecord>> {
    let mut stmt = conn.prepare(
        "SELECT id, created_at, backtest_window_days, prediction_window_days,
                net_profit_eur, roi_pct, sharpe, max_drawdown_eur, folds_count
         FROM wfo_runs ORDER BY id DESC LIMIT 20",
    )?;
    let out = stmt.query_map([], |r| Ok(WfoRunRecord {
        id: r.get(0)?, created_at: r.get(1)?,
        backtest_window_days: r.get::<_, i64>(2)? as u32,
        prediction_window_days: r.get::<_, i64>(3)? as u32,
        net_profit_eur: r.get(4)?, roi_pct: r.get(5)?, sharpe: r.get(6)?,
        max_drawdown_eur: r.get(7)?, folds_count: r.get::<_, i64>(8)? as usize,
    }))?.collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(out)
}

/// Carica il risultato completo dell'ultimo run WFO salvato.
pub fn load_latest_wfo_result(conn: &Connection) -> Result<Option<WfoResult>> {
    let raw: Option<String> = conn
        .query_row("SELECT result_json FROM wfo_runs ORDER BY id DESC LIMIT 1", [], |r| r.get(0))
        .optional()?;
    match raw {
        Some(s) => Ok(Some(serde_json::from_str(&s)?)),
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifica l'ordine a ritroso da `to_date` verso `from_date` e il salto incrementale.
    #[test]
    fn test_archive_dates_and_reset() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch("CREATE TABLE archive_sync_days (day_date TEXT PRIMARY KEY, status TEXT NOT NULL, meetings_count INT, races_count INT, completed_count INT, quotes_count INT, synced_at TEXT);").unwrap();
        let all = get_unsynced_archive_dates(&conn, "2026-12-27", "2026-12-20", "2026-12-27", true).unwrap();
        assert_eq!(all.len(), 8);
        assert_eq!(all.first().map(String::as_str), Some("2026-12-27"));
        assert_eq!(all.last().map(String::as_str), Some("2026-12-20"));

        mark_archive_day(&conn, "2026-12-26", "ok", 5, 30, 30, 250, "now").unwrap();
        let inc = get_unsynced_archive_dates(&conn, "2026-12-27", "2026-12-20", "2026-12-27", false).unwrap();
        assert_eq!(inc.len(), 7);
        assert!(!inc.contains(&"2026-12-26".to_string()));
        assert!(inc.contains(&"2026-12-27".to_string()));
    }
}
