//! Schema SQLite completo (11 tabelle), migrazioni retrocompatibili, reset e configurazioni modello.

use anyhow::{Context, Result};
use ippica_contracts::{ModelParams, WfoUiSettings};
use rusqlite::{params, Connection, OptionalExtension};
use std::path::Path;

/// Apre il database SQLite creando eventuali directory mancanti e applica schema/migrazioni.
pub fn open_database(path: &Path) -> Result<Connection> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("Impossibile creare directory {}", parent.display()))?;
        }
    }
    let conn = Connection::open(path)
        .with_context(|| format!("Impossibile aprire SQLite su {}", path.display()))?;
    conn.busy_timeout(std::time::Duration::from_secs(10))?;
    conn.execute_batch(
        "PRAGMA journal_mode = WAL;
         PRAGMA foreign_keys = ON;
         PRAGMA synchronous = NORMAL;",
    )?;
    init_schema(&conn)?;
    Ok(conn)
}

/// Crea tutte le 11 tabelle richieste e gli indici, mantenendo compatibilità con DB preesistenti.
pub fn init_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS meetings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            meeting_date TEXT NOT NULL, track_code TEXT NOT NULL, track_name TEXT NOT NULL,
            discipline TEXT NOT NULL, is_foreign INTEGER NOT NULL DEFAULT 0, section TEXT NOT NULL,
            url TEXT NOT NULL, pdf_url TEXT, updated_at TEXT NOT NULL,
            UNIQUE(meeting_date, track_code, discipline)
        );
        CREATE TABLE IF NOT EXISTS races (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            meeting_id INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
            meeting_date TEXT NOT NULL, track_code TEXT NOT NULL, track_name TEXT NOT NULL,
            discipline TEXT NOT NULL, is_foreign INTEGER NOT NULL DEFAULT 0,
            snai_race_id TEXT NOT NULL, race_number INTEGER NOT NULL, scheduled_time TEXT NOT NULL,
            is_tqq INTEGER NOT NULL DEFAULT 0, race_name TEXT NOT NULL, race_category TEXT,
            conditions_text TEXT, prize_eur REAL, distance_m INTEGER, track_type TEXT,
            specialty TEXT, going TEXT, commentary TEXT, source_url TEXT NOT NULL,
            has_result INTEGER NOT NULL DEFAULT 0, win_payout_eur REAL, place_payouts_text TEXT,
            exacta_payout_eur REAL, trio_payout_eur REAL, result_url TEXT,
            result_updated_at TEXT, updated_at TEXT NOT NULL,
            UNIQUE(meeting_date, track_code, discipline, snai_race_id)
        );
        CREATE TABLE IF NOT EXISTS horses (
            horse_id TEXT PRIMARY KEY, discipline TEXT NOT NULL, name TEXT, country TEXT,
            sex TEXT, coat TEXT, age INTEGER, sire TEXT, dam TEXT, breeder TEXT,
            rating_current REAL, rec_1600_sec REAL, rec_2000_sec REAL,
            career_runs INTEGER NOT NULL DEFAULT 0, career_wins INTEGER NOT NULL DEFAULT 0,
            career_seconds INTEGER NOT NULL DEFAULT 0, career_thirds INTEGER NOT NULL DEFAULT 0,
            career_earnings_eur REAL NOT NULL DEFAULT 0.0, stats_updated_on TEXT, updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS race_entries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            race_id INTEGER NOT NULL REFERENCES races(id) ON DELETE CASCADE,
            horse_id TEXT NOT NULL, horse_name TEXT NOT NULL, horse_bio_code TEXT,
            sex TEXT, coat TEXT, age INTEGER, prestazioni_url TEXT, saddle_number INTEGER,
            draw_stall INTEGER, is_scratched INTEGER NOT NULL DEFAULT 0, recent_form_code TEXT,
            entry_distance_m INTEGER, weight_kg REAL, equipment TEXT, rating_current REAL,
            rating_prev REAL, rpr_rating REAL, odds_current REAL, odds_opening REAL,
            driver_jockey_name TEXT, driver_jockey_role TEXT, driver_jockey_slug TEXT,
            driver_jockey_url TEXT, is_apprentice INTEGER NOT NULL DEFAULT 0, trainer_name TEXT,
            trainer_slug TEXT, trainer_url TEXT, owner_name TEXT, sire TEXT, dam TEXT,
            actual_finish TEXT, actual_finish_pos INTEGER, actual_time_or_margin TEXT,
            actual_tote_odds REAL, actual_place_payout_eur REAL, updated_at TEXT NOT NULL,
            UNIQUE(race_id, horse_id)
        );
        CREATE TABLE IF NOT EXISTS horse_stat_breakdowns (
            horse_id TEXT NOT NULL, dimension TEXT NOT NULL, bucket TEXT NOT NULL,
            runs INTEGER NOT NULL DEFAULT 0, wins INTEGER NOT NULL DEFAULT 0,
            seconds INTEGER NOT NULL DEFAULT 0, thirds INTEGER NOT NULL DEFAULT 0,
            earnings_eur REAL, rec_1600_sec REAL, rec_2000_sec REAL,
            PRIMARY KEY (horse_id, dimension, bucket)
        );
        CREATE TABLE IF NOT EXISTS horse_performances (
            horse_id TEXT NOT NULL, prestazione_key TEXT NOT NULL, perf_date TEXT,
            perf_date_raw TEXT, finish_raw TEXT, finish_pos INTEGER, starters INTEGER,
            track_name TEXT, prize_eur REAL, race_category TEXT, distance_m INTEGER,
            track_type TEXT, specialty TEXT, going TEXT, km_time_sec REAL, margin_text TEXT,
            saddle_number INTEGER, draw_stall INTEGER, shoes TEXT, equipment TEXT,
            weight_kg REAL, tote_odds REAL, driver_jockey_name TEXT,
            PRIMARY KEY (horse_id, prestazione_key)
        );
        CREATE TABLE IF NOT EXISTS person_stats (
            role TEXT NOT NULL, discipline TEXT NOT NULL, slug TEXT NOT NULL,
            dimension TEXT NOT NULL, bucket TEXT NOT NULL, display_name TEXT,
            runs INTEGER NOT NULL DEFAULT 0, wins INTEGER NOT NULL DEFAULT 0,
            placed INTEGER NOT NULL DEFAULT 0, earnings_eur REAL NOT NULL DEFAULT 0.0,
            win_rate_pct REAL, gp_1eur REAL, updated_on TEXT NOT NULL,
            PRIMARY KEY (role, discipline, slug, dimension, bucket)
        );
        CREATE TABLE IF NOT EXISTS race_predictions (
            race_id INTEGER NOT NULL REFERENCES races(id) ON DELETE CASCADE,
            horse_id TEXT NOT NULL, computed_at TEXT NOT NULL, market_weight REAL NOT NULL,
            prob_win_stat REAL NOT NULL, prob_win_market REAL, prob_win_final REAL NOT NULL,
            prob_place_final REAL NOT NULL, place_slots INTEGER NOT NULL,
            fair_odds_stat REAL, fair_odds_final REAL, value_edge_pct REAL,
            rank_in_race INTEGER, model_score REAL NOT NULL, form_z REAL NOT NULL,
            speed_class_z REAL NOT NULL, aptitude_z REAL NOT NULL, connections_z REAL NOT NULL,
            est_km_sec REAL, eff_rating REAL, history_runs_used INTEGER NOT NULL DEFAULT 0,
            layoff_days INTEGER, PRIMARY KEY (race_id, horse_id)
        );
        CREATE TABLE IF NOT EXISTS archive_sync_days (
            day_date TEXT PRIMARY KEY,
            status TEXT NOT NULL,
            meetings_count INTEGER NOT NULL DEFAULT 0,
            races_count INTEGER NOT NULL DEFAULT 0,
            completed_count INTEGER NOT NULL DEFAULT 0,
            quotes_count INTEGER NOT NULL DEFAULT 0,
            synced_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS wfo_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            backtest_window_days INTEGER NOT NULL,
            prediction_window_days INTEGER NOT NULL,
            net_profit_eur REAL NOT NULL,
            roi_pct REAL NOT NULL,
            sharpe REAL,
            max_drawdown_eur REAL NOT NULL,
            folds_count INTEGER NOT NULL,
            result_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS model_configs (
            name TEXT PRIMARY KEY,
            params_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_races_date ON races(meeting_date);
        CREATE INDEX IF NOT EXISTS idx_races_completed ON races(has_result, meeting_date);
        CREATE INDEX IF NOT EXISTS idx_entries_race ON race_entries(race_id);
        CREATE INDEX IF NOT EXISTS idx_perf_horse_date ON horse_performances(horse_id, perf_date);
        CREATE INDEX IF NOT EXISTS idx_person_lookup ON person_stats(role, discipline, slug);
        ",
    )?;
    for (col, def) in [
        ("has_result", "INTEGER NOT NULL DEFAULT 0"),
        ("win_payout_eur", "REAL"),
        ("place_payouts_text", "TEXT"),
        ("exacta_payout_eur", "REAL"),
        ("trio_payout_eur", "REAL"),
        ("result_url", "TEXT"),
        ("result_updated_at", "TEXT"),
    ] {
        ensure_column(conn, "races", col, def)?;
    }
    for (col, def) in [
        ("actual_finish_pos", "INTEGER"),
        ("actual_time_or_margin", "TEXT"),
        ("actual_tote_odds", "REAL"),
        ("actual_place_payout_eur", "REAL"),
    ] {
        ensure_column(conn, "race_entries", col, def)?;
    }
    Ok(())
}

/// Aggiunge in modo idempotente una colonna mancante ad una tabella esistente.
fn ensure_column(conn: &Connection, table: &str, col: &str, col_def: &str) -> Result<()> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let exists = stmt
        .query_map([], |r| r.get::<_, String>(1))?
        .filter_map(std::result::Result::ok)
        .any(|name| name.eq_ignore_ascii_case(col));
    if !exists {
        conn.execute(&format!("ALTER TABLE {table} ADD COLUMN {col} {col_def}"), [])?;
    }
    Ok(())
}

/// Azzera completamente tutte le tabelle del database e compatta il file con `VACUUM`.
pub fn reset_database(conn: &mut Connection) -> Result<()> {
    let tx = conn.transaction()?;
    for tbl in [
        "race_predictions",
        "race_entries",
        "races",
        "meetings",
        "horse_stat_breakdowns",
        "horse_performances",
        "horses",
        "person_stats",
        "archive_sync_days",
        "wfo_runs",
        "model_configs",
    ] {
        tx.execute(&format!("DELETE FROM {tbl}"), [])?;
    }
    tx.commit()?;
    conn.execute_batch("VACUUM;")?;
    Ok(())
}

/// Ripristina lo storico dei run WFO e i parametri `active_today`/`wfo_ui_settings` lasciando intatto l'archivio corse.
pub fn reset_wfo_state(conn: &mut Connection) -> Result<()> {
    let tx = conn.transaction()?;
    tx.execute("DELETE FROM wfo_runs", [])?;
    tx.execute("DELETE FROM model_configs WHERE name IN ('active_today', 'wfo_ui_settings')", [])?;
    tx.commit()?;
    Ok(())
}

/// Salva o aggiorna una configurazione di parametri del modello (es. `active_today`).
pub fn save_model_params(
    conn: &Connection,
    name: &str,
    params: &ModelParams,
    now_iso: &str,
) -> Result<()> {
    let json = serde_json::to_string(params)?;
    conn.execute(
        "INSERT INTO model_configs (name, params_json, updated_at) VALUES (?1, ?2, ?3)
         ON CONFLICT(name) DO UPDATE SET params_json = excluded.params_json, updated_at = excluded.updated_at",
        params![name, json, now_iso],
    )?;
    Ok(())
}

/// Carica i parametri del modello salvati per nome, restituendo `None` se assenti.
pub fn load_model_params(conn: &Connection, name: &str) -> Result<Option<ModelParams>> {
    let raw: Option<String> = conn
        .query_row(
            "SELECT params_json FROM model_configs WHERE name = ?1",
            params![name],
            |r| r.get(0),
        )
        .optional()?;
    match raw {
        Some(s) => Ok(Some(serde_json::from_str(&s)?)),
        None => Ok(None),
    }
}

/// Salva in modo persistente gli iperparametri WFO della GUI nella tabella `model_configs`.
pub fn save_wfo_settings(
    conn: &Connection,
    settings: &WfoUiSettings,
    now_iso: &str,
) -> Result<()> {
    let json = serde_json::to_string(settings)?;
    conn.execute(
        "INSERT INTO model_configs (name, params_json, updated_at) VALUES ('wfo_ui_settings', ?1, ?2)
         ON CONFLICT(name) DO UPDATE SET params_json = excluded.params_json, updated_at = excluded.updated_at",
        params![json, now_iso],
    )?;
    Ok(())
}

/// Carica gli iperparametri WFO salvati dalla GUI, restituendo `None` se non ancora presenti.
pub fn load_wfo_settings(conn: &Connection) -> Result<Option<WfoUiSettings>> {
    let raw: Option<String> = conn
        .query_row(
            "SELECT params_json FROM model_configs WHERE name = 'wfo_ui_settings'",
            [],
            |r| r.get(0),
        )
        .optional()?;
    match raw {
        Some(s) => Ok(Some(serde_json::from_str(&s)?)),
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ippica_contracts::{BetMarketKind, Discipline, ScopeKind, StakingMode, WfoModelKind};

    /// Verifica persistenza e reset di Backtest, Test, Stake, Epoche e flag linea EV in SQLite.
    #[test]
    fn test_wfo_settings_roundtrip() {
        let mut conn = Connection::open_in_memory().unwrap();
        init_schema(&conn).unwrap();
        assert!(load_wfo_settings(&conn).unwrap().is_none());
        let saved = WfoUiSettings {
            backtest_window_days: 45,
            prediction_window_days: 12,
            stake_eur: 25.0,
            nn_epochs: 180,
            start_date: Some("2026-09-01".into()),
            model_kind: WfoModelKind::NeuralGpu,
            scope: ScopeKind::Italia,
            country: Some("ITALIA".into()),
            discipline: Some(Discipline::Trotto),
            only_value_bets: true,
            show_ev_line: false,
            max_market_weight: 0.85,
            max_bets_per_race: 3,
            bet_market: BetMarketKind::Place,
            staking_mode: StakingMode::FractionalKelly,
            kelly_fraction: 0.15,
            edge_odds_slope: 4.5,
            enable_skill_gate: true,
            enable_causal_blacklist: true,
            min_fit_races: 40,
            max_prob_pct: 40.0,
            max_edge_pct: 60.0,
            only_real_place_payouts: true,
        };
        save_wfo_settings(&conn, &saved, "2026-12-27T22:50:00Z").unwrap();
        let loaded = load_wfo_settings(&conn).unwrap().unwrap();
        assert_eq!(loaded, saved);
        assert!(!loaded.show_ev_line);
        reset_wfo_state(&mut conn).unwrap();
        assert!(load_wfo_settings(&conn).unwrap().is_none());
    }
}
