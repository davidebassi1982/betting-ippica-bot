use crate::cli::{DisciplinaArg, FilterArgs, ScopeArg};
use crate::models::{
    DbStatsSummary, Discipline, HorseDetails, HorsePrestazioniBundle, MeetingSummary,
    ParsedRaceResult, PastPerformanceRow, PersonStatRow, PersonStatsBundle, RaceContext,
    RaceDetail, RacePrediction, RunnerEntry, StatBreakdownRow,
};
use anyhow::{Context, Result};
use rusqlite::{params, Connection, OptionalExtension};
use std::collections::HashMap;
use std::path::Path;

pub struct Database {
    conn: Connection,
}

impl Database {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!("Impossibile creare la directory {}", parent.display())
                })?;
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
        let db = Self { conn };
        db.init_schema()?;
        Ok(db)
    }

    #[cfg(test)]
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        conn.execute_batch("PRAGMA foreign_keys = ON;")?;
        let db = Self { conn };
        db.init_schema()?;
        Ok(db)
    }

    pub fn init_schema(&self) -> Result<()> {
        self.conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS meetings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                meeting_date TEXT NOT NULL,
                track_code TEXT NOT NULL,
                track_name TEXT NOT NULL,
                discipline TEXT NOT NULL,
                is_foreign INTEGER NOT NULL DEFAULT 0,
                section TEXT NOT NULL,
                url TEXT NOT NULL,
                pdf_url TEXT,
                updated_at TEXT NOT NULL,
                UNIQUE(meeting_date, track_code, discipline)
            );

            CREATE TABLE IF NOT EXISTS races (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                meeting_id INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
                meeting_date TEXT NOT NULL,
                track_code TEXT NOT NULL,
                track_name TEXT NOT NULL,
                discipline TEXT NOT NULL,
                is_foreign INTEGER NOT NULL DEFAULT 0,
                snai_race_id TEXT NOT NULL,
                race_number INTEGER NOT NULL,
                scheduled_time TEXT NOT NULL,
                is_tqq INTEGER NOT NULL DEFAULT 0,
                race_name TEXT NOT NULL,
                race_category TEXT,
                conditions_text TEXT,
                prize_eur REAL,
                distance_m INTEGER,
                track_type TEXT,
                specialty TEXT,
                going TEXT,
                commentary TEXT,
                source_url TEXT NOT NULL,
                has_result INTEGER NOT NULL DEFAULT 0,
                win_payout_eur REAL,
                place_payouts_text TEXT,
                exacta_payout_eur REAL,
                trio_payout_eur REAL,
                result_url TEXT,
                result_updated_at TEXT,
                updated_at TEXT NOT NULL,
                UNIQUE(meeting_date, track_code, discipline, snai_race_id)
            );

            CREATE TABLE IF NOT EXISTS horses (
                horse_id TEXT PRIMARY KEY,
                discipline TEXT NOT NULL,
                name TEXT,
                country TEXT,
                sex TEXT,
                coat TEXT,
                age INTEGER,
                sire TEXT,
                dam TEXT,
                breeder TEXT,
                rating_current REAL,
                rec_1600_sec REAL,
                rec_2000_sec REAL,
                career_runs INTEGER NOT NULL DEFAULT 0,
                career_wins INTEGER NOT NULL DEFAULT 0,
                career_seconds INTEGER NOT NULL DEFAULT 0,
                career_thirds INTEGER NOT NULL DEFAULT 0,
                career_earnings_eur REAL NOT NULL DEFAULT 0.0,
                stats_updated_on TEXT,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS race_entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                race_id INTEGER NOT NULL REFERENCES races(id) ON DELETE CASCADE,
                horse_id TEXT NOT NULL,
                horse_name TEXT NOT NULL,
                horse_bio_code TEXT,
                sex TEXT,
                coat TEXT,
                age INTEGER,
                prestazioni_url TEXT,
                saddle_number INTEGER,
                draw_stall INTEGER,
                is_scratched INTEGER NOT NULL DEFAULT 0,
                recent_form_code TEXT,
                entry_distance_m INTEGER,
                weight_kg REAL,
                equipment TEXT,
                rating_current REAL,
                rating_prev REAL,
                rpr_rating REAL,
                odds_current REAL,
                odds_opening REAL,
                driver_jockey_name TEXT,
                driver_jockey_role TEXT,
                driver_jockey_slug TEXT,
                driver_jockey_url TEXT,
                is_apprentice INTEGER NOT NULL DEFAULT 0,
                trainer_name TEXT,
                trainer_slug TEXT,
                trainer_url TEXT,
                owner_name TEXT,
                sire TEXT,
                dam TEXT,
                actual_finish TEXT,
                actual_finish_pos INTEGER,
                actual_time_or_margin TEXT,
                actual_tote_odds REAL,
                actual_place_payout_eur REAL,
                updated_at TEXT NOT NULL,
                UNIQUE(race_id, horse_id)
            );

            CREATE TABLE IF NOT EXISTS horse_stat_breakdowns (
                horse_id TEXT NOT NULL,
                dimension TEXT NOT NULL,
                bucket TEXT NOT NULL,
                runs INTEGER NOT NULL DEFAULT 0,
                wins INTEGER NOT NULL DEFAULT 0,
                seconds INTEGER NOT NULL DEFAULT 0,
                thirds INTEGER NOT NULL DEFAULT 0,
                earnings_eur REAL,
                rec_1600_sec REAL,
                rec_2000_sec REAL,
                PRIMARY KEY (horse_id, dimension, bucket)
            );

            CREATE TABLE IF NOT EXISTS horse_performances (
                horse_id TEXT NOT NULL,
                prestazione_key TEXT NOT NULL,
                perf_date TEXT,
                perf_date_raw TEXT,
                finish_raw TEXT,
                finish_pos INTEGER,
                starters INTEGER,
                track_name TEXT,
                prize_eur REAL,
                race_category TEXT,
                distance_m INTEGER,
                track_type TEXT,
                specialty TEXT,
                going TEXT,
                km_time_sec REAL,
                margin_text TEXT,
                saddle_number INTEGER,
                draw_stall INTEGER,
                shoes TEXT,
                equipment TEXT,
                weight_kg REAL,
                tote_odds REAL,
                driver_jockey_name TEXT,
                PRIMARY KEY (horse_id, prestazione_key)
            );

            CREATE TABLE IF NOT EXISTS person_stats (
                role TEXT NOT NULL,
                discipline TEXT NOT NULL,
                slug TEXT NOT NULL,
                dimension TEXT NOT NULL,
                bucket TEXT NOT NULL,
                display_name TEXT,
                runs INTEGER NOT NULL DEFAULT 0,
                wins INTEGER NOT NULL DEFAULT 0,
                placed INTEGER NOT NULL DEFAULT 0,
                earnings_eur REAL NOT NULL DEFAULT 0.0,
                win_rate_pct REAL,
                gp_1eur REAL,
                updated_on TEXT NOT NULL,
                PRIMARY KEY (role, discipline, slug, dimension, bucket)
            );

            CREATE TABLE IF NOT EXISTS race_predictions (
                race_id INTEGER NOT NULL REFERENCES races(id) ON DELETE CASCADE,
                horse_id TEXT NOT NULL,
                computed_at TEXT NOT NULL,
                market_weight REAL NOT NULL,
                prob_win_stat REAL NOT NULL,
                prob_win_market REAL,
                prob_win_final REAL NOT NULL,
                prob_place_final REAL NOT NULL,
                place_slots INTEGER NOT NULL,
                fair_odds_stat REAL,
                fair_odds_final REAL,
                value_edge_pct REAL,
                rank_in_race INTEGER,
                model_score REAL NOT NULL,
                form_z REAL NOT NULL,
                speed_class_z REAL NOT NULL,
                aptitude_z REAL NOT NULL,
                connections_z REAL NOT NULL,
                est_km_sec REAL,
                eff_rating REAL,
                history_runs_used INTEGER NOT NULL DEFAULT 0,
                layoff_days INTEGER,
                PRIMARY KEY (race_id, horse_id)
            );

            CREATE INDEX IF NOT EXISTS idx_races_date ON races(meeting_date);
            CREATE INDEX IF NOT EXISTS idx_entries_race ON race_entries(race_id);
            CREATE INDEX IF NOT EXISTS idx_perf_horse_date ON horse_performances(horse_id, perf_date);
            CREATE INDEX IF NOT EXISTS idx_person_lookup ON person_stats(role, discipline, slug);
            ",
        )?;

        // Migrazione retrocompatibile per database esistenti
        for (col, def) in [
            ("has_result", "INTEGER NOT NULL DEFAULT 0"),
            ("win_payout_eur", "REAL"),
            ("place_payouts_text", "TEXT"),
            ("exacta_payout_eur", "REAL"),
            ("trio_payout_eur", "REAL"),
            ("result_url", "TEXT"),
            ("result_updated_at", "TEXT"),
        ] {
            self.ensure_column("races", col, def)?;
        }
        for (col, def) in [
            ("actual_finish_pos", "INTEGER"),
            ("actual_time_or_margin", "TEXT"),
            ("actual_tote_odds", "REAL"),
            ("actual_place_payout_eur", "REAL"),
        ] {
            self.ensure_column("race_entries", col, def)?;
        }

        Ok(())
    }

    fn ensure_column(&self, table: &str, col: &str, col_def: &str) -> Result<()> {
        let mut stmt = self.conn.prepare(&format!("PRAGMA table_info({table})"))?;
        let exists = stmt
            .query_map([], |r| r.get::<_, String>(1))?
            .filter_map(|r| r.ok())
            .any(|name| name.eq_ignore_ascii_case(col));
        if !exists {
            self.conn
                .execute(&format!("ALTER TABLE {table} ADD COLUMN {col} {col_def}"), [])?;
        }
        Ok(())
    }

    pub fn upsert_meeting(&self, m: &MeetingSummary, now_iso: &str) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO meetings (meeting_date, track_code, track_name, discipline, is_foreign, section, url, pdf_url, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
             ON CONFLICT(meeting_date, track_code, discipline) DO UPDATE SET
               track_name = excluded.track_name,
               is_foreign = excluded.is_foreign,
               section = excluded.section,
               url = excluded.url,
               pdf_url = COALESCE(excluded.pdf_url, meetings.pdf_url),
               updated_at = excluded.updated_at",
            params![
                m.meeting_date,
                m.track_code,
                m.track_name,
                m.discipline.as_code(),
                m.is_foreign as i32,
                m.section,
                m.url,
                m.pdf_url,
                now_iso
            ],
        )?;
        let id: i64 = self.conn.query_row(
            "SELECT id FROM meetings WHERE meeting_date = ?1 AND track_code = ?2 AND discipline = ?3",
            params![m.meeting_date, m.track_code, m.discipline.as_code()],
            |r| r.get(0),
        )?;
        Ok(id)
    }

    pub fn upsert_race_and_entries(
        &mut self,
        meeting_id: i64,
        race: &RaceDetail,
        now_iso: &str,
    ) -> Result<i64> {
        let tx = self.conn.transaction()?;
        tx.execute(
            "INSERT INTO races (
                meeting_id, meeting_date, track_code, track_name, discipline, is_foreign,
                snai_race_id, race_number, scheduled_time, is_tqq, race_name, race_category,
                conditions_text, prize_eur, distance_m, track_type, specialty, going,
                commentary, source_url, updated_at
             ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21)
             ON CONFLICT(meeting_date, track_code, discipline, snai_race_id) DO UPDATE SET
                meeting_id = excluded.meeting_id,
                track_name = excluded.track_name,
                race_number = excluded.race_number,
                scheduled_time = CASE WHEN excluded.scheduled_time <> '' THEN excluded.scheduled_time ELSE races.scheduled_time END,
                is_tqq = CASE WHEN excluded.is_tqq <> 0 THEN 1 ELSE races.is_tqq END,
                race_name = excluded.race_name,
                race_category = COALESCE(excluded.race_category, races.race_category),
                conditions_text = COALESCE(excluded.conditions_text, races.conditions_text),
                prize_eur = COALESCE(excluded.prize_eur, races.prize_eur),
                distance_m = COALESCE(excluded.distance_m, races.distance_m),
                track_type = COALESCE(excluded.track_type, races.track_type),
                specialty = COALESCE(excluded.specialty, races.specialty),
                going = COALESCE(excluded.going, races.going),
                commentary = COALESCE(excluded.commentary, races.commentary),
                source_url = excluded.source_url,
                updated_at = excluded.updated_at",
            params![
                meeting_id,
                race.meeting_date,
                race.track_code,
                race.track_name,
                race.discipline.as_code(),
                race.is_foreign as i32,
                race.snai_race_id,
                race.race_number as i64,
                race.scheduled_time,
                race.is_tqq as i32,
                race.race_name,
                race.race_category,
                race.conditions_text,
                race.prize_eur,
                race.distance_m.map(|v| v as i64),
                race.track_type,
                race.specialty,
                race.going,
                race.commentary,
                race.source_url,
                now_iso
            ],
        )?;

        let race_id: i64 = tx.query_row(
            "SELECT id FROM races WHERE meeting_date = ?1 AND track_code = ?2 AND discipline = ?3 AND snai_race_id = ?4",
            params![
                race.meeting_date,
                race.track_code,
                race.discipline.as_code(),
                race.snai_race_id
            ],
            |r| r.get(0),
        )?;

        for r in &race.runners {
            tx.execute(
                "INSERT INTO horses (horse_id, discipline, name, sex, coat, age, sire, dam, rating_current, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
                 ON CONFLICT(horse_id) DO UPDATE SET
                    name = COALESCE(excluded.name, horses.name),
                    sex = COALESCE(excluded.sex, horses.sex),
                    coat = COALESCE(excluded.coat, horses.coat),
                    age = COALESCE(excluded.age, horses.age),
                    sire = COALESCE(excluded.sire, horses.sire),
                    dam = COALESCE(excluded.dam, horses.dam),
                    rating_current = COALESCE(excluded.rating_current, horses.rating_current),
                    updated_at = excluded.updated_at",
                params![
                    r.horse_id,
                    race.discipline.as_code(),
                    r.horse_name,
                    r.sex,
                    r.coat,
                    r.age.map(|v| v as i64),
                    r.sire,
                    r.dam,
                    r.rating_current,
                    now_iso
                ],
            )?;

            tx.execute(
                "INSERT INTO race_entries (
                    race_id, horse_id, horse_name, horse_bio_code, sex, coat, age,
                    prestazioni_url, saddle_number, draw_stall, is_scratched, recent_form_code,
                    entry_distance_m, weight_kg, equipment, rating_current, rating_prev, rpr_rating,
                    odds_current, odds_opening, driver_jockey_name, driver_jockey_role,
                    driver_jockey_slug, driver_jockey_url, is_apprentice, trainer_name,
                    trainer_slug, trainer_url, owner_name, sire, dam, updated_at
                 ) VALUES (
                    ?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,?22,?23,?24,?25,?26,?27,?28,?29,?30,?31,?32
                 )
                 ON CONFLICT(race_id, horse_id) DO UPDATE SET
                    horse_name = excluded.horse_name,
                    horse_bio_code = COALESCE(excluded.horse_bio_code, race_entries.horse_bio_code),
                    sex = COALESCE(excluded.sex, race_entries.sex),
                    coat = COALESCE(excluded.coat, race_entries.coat),
                    age = COALESCE(excluded.age, race_entries.age),
                    prestazioni_url = COALESCE(excluded.prestazioni_url, race_entries.prestazioni_url),
                    saddle_number = COALESCE(excluded.saddle_number, race_entries.saddle_number),
                    draw_stall = COALESCE(excluded.draw_stall, race_entries.draw_stall),
                    is_scratched = CASE WHEN excluded.is_scratched = 1 THEN 1 ELSE race_entries.is_scratched END,
                    recent_form_code = COALESCE(excluded.recent_form_code, race_entries.recent_form_code),
                    entry_distance_m = COALESCE(excluded.entry_distance_m, race_entries.entry_distance_m),
                    weight_kg = COALESCE(excluded.weight_kg, race_entries.weight_kg),
                    equipment = COALESCE(excluded.equipment, race_entries.equipment),
                    rating_current = COALESCE(excluded.rating_current, race_entries.rating_current),
                    rating_prev = COALESCE(excluded.rating_prev, race_entries.rating_prev),
                    rpr_rating = COALESCE(excluded.rpr_rating, race_entries.rpr_rating),
                    odds_current = COALESCE(excluded.odds_current, race_entries.odds_current),
                    odds_opening = COALESCE(excluded.odds_opening, race_entries.odds_opening),
                    driver_jockey_name = COALESCE(excluded.driver_jockey_name, race_entries.driver_jockey_name),
                    driver_jockey_role = COALESCE(excluded.driver_jockey_role, race_entries.driver_jockey_role),
                    driver_jockey_slug = COALESCE(excluded.driver_jockey_slug, race_entries.driver_jockey_slug),
                    driver_jockey_url = COALESCE(excluded.driver_jockey_url, race_entries.driver_jockey_url),
                    is_apprentice = excluded.is_apprentice,
                    trainer_name = COALESCE(excluded.trainer_name, race_entries.trainer_name),
                    trainer_slug = COALESCE(excluded.trainer_slug, race_entries.trainer_slug),
                    trainer_url = COALESCE(excluded.trainer_url, race_entries.trainer_url),
                    owner_name = COALESCE(excluded.owner_name, race_entries.owner_name),
                    sire = COALESCE(excluded.sire, race_entries.sire),
                    dam = COALESCE(excluded.dam, race_entries.dam),
                    updated_at = excluded.updated_at",
                params![
                    race_id,
                    r.horse_id,
                    r.horse_name,
                    r.horse_bio_code,
                    r.sex,
                    r.coat,
                    r.age.map(|v| v as i64),
                    r.prestazioni_url,
                    r.saddle_number.map(|v| v as i64),
                    r.draw_stall.map(|v| v as i64),
                    r.is_scratched as i32,
                    r.recent_form_code,
                    r.entry_distance_m.map(|v| v as i64),
                    r.weight_kg,
                    r.equipment,
                    r.rating_current,
                    r.rating_prev,
                    r.rpr_rating,
                    r.odds_current,
                    r.odds_opening,
                    r.driver_jockey_name,
                    r.driver_jockey_role,
                    r.driver_jockey_slug,
                    r.driver_jockey_url,
                    r.is_apprentice as i32,
                    r.trainer_name,
                    r.trainer_slug,
                    r.trainer_url,
                    r.owner_name,
                    r.sire,
                    r.dam,
                    now_iso
                ],
            )?;
        }

        tx.commit()?;
        Ok(race_id)
    }

    pub fn upsert_race_result(
        &mut self,
        meeting_id: i64,
        res: &ParsedRaceResult,
        now_iso: &str,
    ) -> Result<i64> {
        let tx = self.conn.transaction()?;

        // Trova corsa esistente per snai_race_id, fallback per race_number
        let existing_id: Option<i64> = tx
            .query_row(
                "SELECT id FROM races WHERE meeting_date = ?1 AND track_code = ?2 AND discipline = ?3 AND snai_race_id = ?4",
                params![
                    res.meeting_date,
                    res.track_code,
                    res.discipline.as_code(),
                    res.snai_race_id
                ],
                |r| r.get(0),
            )
            .optional()?
            .or_else(|| {
                tx.query_row(
                    "SELECT id FROM races WHERE meeting_date = ?1 AND track_code = ?2 AND discipline = ?3 AND race_number = ?4",
                    params![
                        res.meeting_date,
                        res.track_code,
                        res.discipline.as_code(),
                        res.race_number as i64
                    ],
                    |r| r.get(0),
                )
                .optional()
                .ok()
                .flatten()
            });

        let race_id = if let Some(id) = existing_id {
            tx.execute(
                "UPDATE races SET
                   has_result = CASE WHEN ?1 = 1 THEN 1 ELSE has_result END,
                   win_payout_eur = COALESCE(?2, win_payout_eur),
                   place_payouts_text = COALESCE(?3, place_payouts_text),
                   exacta_payout_eur = COALESCE(?4, exacta_payout_eur),
                   trio_payout_eur = COALESCE(?5, trio_payout_eur),
                   result_url = ?6,
                   result_updated_at = ?7,
                   going = COALESCE(?8, going),
                   track_type = COALESCE(?9, track_type),
                   prize_eur = COALESCE(prize_eur, ?10),
                   distance_m = COALESCE(distance_m, ?11)
                 WHERE id = ?12",
                params![
                    res.has_result as i32,
                    res.win_payout_eur,
                    res.place_payouts_text,
                    res.exacta_payout_eur,
                    res.trio_payout_eur,
                    res.result_url,
                    now_iso,
                    res.going,
                    res.track_type,
                    res.prize_eur,
                    res.distance_m.map(|v| v as i64),
                    id
                ],
            )?;
            id
        } else {
            tx.execute(
                "INSERT INTO races (
                    meeting_id, meeting_date, track_code, track_name, discipline, is_foreign,
                    snai_race_id, race_number, scheduled_time, is_tqq, race_name, race_category,
                    conditions_text, prize_eur, distance_m, track_type, going, source_url,
                    has_result, win_payout_eur, place_payouts_text, exacta_payout_eur,
                    trio_payout_eur, result_url, result_updated_at, updated_at
                 ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,?22,?23,?24,?25,?26)",
                params![
                    meeting_id,
                    res.meeting_date,
                    res.track_code,
                    res.track_name,
                    res.discipline.as_code(),
                    res.is_foreign as i32,
                    res.snai_race_id,
                    res.race_number as i64,
                    res.scheduled_time,
                    res.is_tqq as i32,
                    res.race_name,
                    res.race_category,
                    res.conditions_text,
                    res.prize_eur,
                    res.distance_m.map(|v| v as i64),
                    res.track_type,
                    res.going,
                    res.result_url,
                    res.has_result as i32,
                    res.win_payout_eur,
                    res.place_payouts_text,
                    res.exacta_payout_eur,
                    res.trio_payout_eur,
                    res.result_url,
                    now_iso,
                    now_iso
                ],
            )?;
            tx.last_insert_rowid()
        };

        for r in &res.runners {
            tx.execute(
                "INSERT INTO horses (horse_id, discipline, name, sex, coat, age, rating_current, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
                 ON CONFLICT(horse_id) DO UPDATE SET
                    name = COALESCE(excluded.name, horses.name),
                    rating_current = COALESCE(horses.rating_current, excluded.rating_current),
                    updated_at = excluded.updated_at",
                params![
                    r.horse_id,
                    res.discipline.as_code(),
                    r.horse_name,
                    r.sex,
                    r.coat,
                    r.age.map(|v| v as i64),
                    r.rating_current,
                    now_iso
                ],
            )?;

            // Match entry per (race_id, horse_id) o fallback per (race_id, saddle_number)
            let entry_id: Option<i64> = tx
                .query_row(
                    "SELECT id FROM race_entries WHERE race_id = ?1 AND horse_id = ?2",
                    params![race_id, r.horse_id],
                    |row| row.get(0),
                )
                .optional()?
                .or_else(|| {
                    r.saddle_number.and_then(|sn| {
                        tx.query_row(
                            "SELECT id FROM race_entries WHERE race_id = ?1 AND saddle_number = ?2",
                            params![race_id, sn as i64],
                            |row| row.get(0),
                        )
                        .optional()
                        .ok()
                        .flatten()
                    })
                });

            if let Some(eid) = entry_id {
                if r.is_scratched {
                    tx.execute(
                        "UPDATE race_entries SET
                           is_scratched = 1,
                           actual_finish = COALESCE(?1, actual_finish)
                         WHERE id = ?2",
                        params![r.finish_raw, eid],
                    )?;
                } else if res.has_result {
                    tx.execute(
                        "UPDATE race_entries SET
                           saddle_number = COALESCE(saddle_number, ?1),
                           draw_stall = COALESCE(draw_stall, ?2),
                           actual_finish = COALESCE(?3, actual_finish),
                           actual_finish_pos = COALESCE(?4, actual_finish_pos),
                           actual_time_or_margin = COALESCE(?5, actual_time_or_margin),
                           actual_tote_odds = COALESCE(?6, actual_tote_odds),
                           actual_place_payout_eur = COALESCE(?7, actual_place_payout_eur)
                         WHERE id = ?8",
                        params![
                            r.saddle_number.map(|v| v as i64),
                            r.draw_stall.map(|v| v as i64),
                            r.finish_raw,
                            r.finish_pos.map(|v| v as i64),
                            r.actual_time_or_margin,
                            r.actual_tote_odds,
                            r.actual_place_payout_eur,
                            eid
                        ],
                    )?;
                }
            } else {
                // Non inserire actual_tote_odds in odds_current per evitare data leakage!
                tx.execute(
                    "INSERT INTO race_entries (
                        race_id, horse_id, horse_name, horse_bio_code, sex, coat, age,
                        prestazioni_url, saddle_number, draw_stall, is_scratched,
                        entry_distance_m, weight_kg, equipment, rating_current,
                        driver_jockey_name, driver_jockey_role, driver_jockey_slug, driver_jockey_url,
                        trainer_name, trainer_slug, trainer_url, owner_name,
                        actual_finish, actual_finish_pos, actual_time_or_margin,
                        actual_tote_odds, actual_place_payout_eur, updated_at
                     ) VALUES (
                        ?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,?22,?23,?24,?25,?26,?27,?28,?29
                     )",
                    params![
                        race_id,
                        r.horse_id,
                        r.horse_name,
                        r.horse_bio_code,
                        r.sex,
                        r.coat,
                        r.age.map(|v| v as i64),
                        r.prestazioni_url,
                        r.saddle_number.map(|v| v as i64),
                        r.draw_stall.map(|v| v as i64),
                        r.is_scratched as i32,
                        r.entry_distance_m.map(|v| v as i64),
                        r.weight_kg,
                        r.equipment,
                        r.rating_current,
                        r.driver_jockey_name,
                        r.driver_jockey_role,
                        r.driver_jockey_slug,
                        r.driver_jockey_url,
                        r.trainer_name,
                        r.trainer_slug,
                        r.trainer_url,
                        r.owner_name,
                        if res.has_result || r.is_scratched {
                            r.finish_raw.as_deref()
                        } else {
                            None
                        },
                        if res.has_result {
                            r.finish_pos.map(|v| v as i64)
                        } else {
                            None
                        },
                        if res.has_result {
                            r.actual_time_or_margin.as_deref()
                        } else {
                            None
                        },
                        if res.has_result {
                            r.actual_tote_odds
                        } else {
                            None
                        },
                        if res.has_result {
                            r.actual_place_payout_eur
                        } else {
                            None
                        },
                        now_iso
                    ],
                )?;
            }
        }

        if res.has_result {
            tx.execute(
                "UPDATE race_entries SET actual_finish = 'NP'
                 WHERE race_id = ?1 AND is_scratched = 0 AND actual_finish IS NULL",
                params![race_id],
            )?;
        }

        tx.commit()?;
        Ok(race_id)
    }

    pub fn update_race_going_metadata(
        &self,
        race_id: i64,
        going: Option<&str>,
        category: Option<&str>,
        track_type: Option<&str>,
        specialty: Option<&str>,
    ) -> Result<()> {
        self.conn.execute(
            "UPDATE races SET
               going = COALESCE(?1, going),
               race_category = COALESCE(?2, race_category),
               track_type = COALESCE(?3, track_type),
               specialty = COALESCE(?4, specialty)
             WHERE id = ?5",
            params![going, category, track_type, specialty, race_id],
        )?;
        Ok(())
    }

    pub fn upsert_horse_prestazioni(
        &mut self,
        bundle: &HorsePrestazioniBundle,
        today: &str,
        now_iso: &str,
    ) -> Result<()> {
        let tx = self.conn.transaction()?;
        let h = &bundle.horse;
        tx.execute(
            "INSERT INTO horses (
                horse_id, discipline, name, country, sex, coat, age, sire, dam, breeder,
                rating_current, rec_1600_sec, rec_2000_sec, career_runs, career_wins,
                career_seconds, career_thirds, career_earnings_eur, stats_updated_on, updated_at
             ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20)
             ON CONFLICT(horse_id) DO UPDATE SET
                name = COALESCE(excluded.name, horses.name),
                country = COALESCE(excluded.country, horses.country),
                sire = COALESCE(excluded.sire, horses.sire),
                dam = COALESCE(excluded.dam, horses.dam),
                breeder = COALESCE(excluded.breeder, horses.breeder),
                rating_current = COALESCE(excluded.rating_current, horses.rating_current),
                rec_1600_sec = COALESCE(excluded.rec_1600_sec, horses.rec_1600_sec),
                rec_2000_sec = COALESCE(excluded.rec_2000_sec, horses.rec_2000_sec),
                career_runs = excluded.career_runs,
                career_wins = excluded.career_wins,
                career_seconds = excluded.career_seconds,
                career_thirds = excluded.career_thirds,
                career_earnings_eur = excluded.career_earnings_eur,
                stats_updated_on = excluded.stats_updated_on,
                updated_at = excluded.updated_at",
            params![
                h.horse_id,
                h.discipline.as_code(),
                h.name,
                h.country,
                h.sex,
                h.coat,
                h.age.map(|v| v as i64),
                h.sire,
                h.dam,
                h.breeder,
                h.rating_current,
                h.rec_1600_sec,
                h.rec_2000_sec,
                h.career_runs,
                h.career_wins,
                h.career_seconds,
                h.career_thirds,
                h.career_earnings_eur,
                today,
                now_iso
            ],
        )?;

        tx.execute(
            "DELETE FROM horse_stat_breakdowns WHERE horse_id = ?1",
            params![h.horse_id],
        )?;
        for b in &bundle.breakdowns {
            tx.execute(
                "INSERT INTO horse_stat_breakdowns (
                    horse_id, dimension, bucket, runs, wins, seconds, thirds,
                    earnings_eur, rec_1600_sec, rec_2000_sec
                 ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)
                 ON CONFLICT(horse_id, dimension, bucket) DO UPDATE SET
                    runs = excluded.runs,
                    wins = excluded.wins,
                    seconds = excluded.seconds,
                    thirds = excluded.thirds,
                    earnings_eur = excluded.earnings_eur,
                    rec_1600_sec = excluded.rec_1600_sec,
                    rec_2000_sec = excluded.rec_2000_sec",
                params![
                    h.horse_id,
                    b.dimension,
                    b.bucket,
                    b.runs,
                    b.wins,
                    b.seconds,
                    b.thirds,
                    b.earnings_eur,
                    b.rec_1600_sec,
                    b.rec_2000_sec
                ],
            )?;
        }

        for p in &bundle.performances {
            tx.execute(
                "INSERT INTO horse_performances (
                    horse_id, prestazione_key, perf_date, perf_date_raw, finish_raw, finish_pos,
                    starters, track_name, prize_eur, race_category, distance_m, track_type,
                    specialty, going, km_time_sec, margin_text, saddle_number, draw_stall,
                    shoes, equipment, weight_kg, tote_odds, driver_jockey_name
                 ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,?22,?23)
                 ON CONFLICT(horse_id, prestazione_key) DO UPDATE SET
                    perf_date = COALESCE(excluded.perf_date, horse_performances.perf_date),
                    finish_raw = COALESCE(excluded.finish_raw, horse_performances.finish_raw),
                    finish_pos = COALESCE(excluded.finish_pos, horse_performances.finish_pos),
                    starters = COALESCE(excluded.starters, horse_performances.starters),
                    track_name = COALESCE(excluded.track_name, horse_performances.track_name),
                    prize_eur = COALESCE(excluded.prize_eur, horse_performances.prize_eur),
                    race_category = COALESCE(excluded.race_category, horse_performances.race_category),
                    distance_m = COALESCE(excluded.distance_m, horse_performances.distance_m),
                    track_type = COALESCE(excluded.track_type, horse_performances.track_type),
                    specialty = COALESCE(excluded.specialty, horse_performances.specialty),
                    going = COALESCE(excluded.going, horse_performances.going),
                    km_time_sec = COALESCE(excluded.km_time_sec, horse_performances.km_time_sec),
                    margin_text = COALESCE(excluded.margin_text, horse_performances.margin_text),
                    saddle_number = COALESCE(excluded.saddle_number, horse_performances.saddle_number),
                    draw_stall = COALESCE(excluded.draw_stall, horse_performances.draw_stall),
                    shoes = COALESCE(excluded.shoes, horse_performances.shoes),
                    equipment = COALESCE(excluded.equipment, horse_performances.equipment),
                    weight_kg = COALESCE(excluded.weight_kg, horse_performances.weight_kg),
                    tote_odds = COALESCE(excluded.tote_odds, horse_performances.tote_odds),
                    driver_jockey_name = COALESCE(excluded.driver_jockey_name, horse_performances.driver_jockey_name)",
                params![
                    h.horse_id,
                    p.prestazione_key,
                    p.perf_date,
                    p.perf_date_raw,
                    p.finish_raw,
                    p.finish_pos,
                    p.starters,
                    p.track_name,
                    p.prize_eur,
                    p.race_category,
                    p.distance_m,
                    p.track_type,
                    p.specialty,
                    p.going,
                    p.km_time_sec,
                    p.margin_text,
                    p.saddle_number,
                    p.draw_stall,
                    p.shoes,
                    p.equipment,
                    p.weight_kg,
                    p.tote_odds,
                    p.driver_jockey_name
                ],
            )?;
        }

        tx.commit()?;
        Ok(())
    }

    pub fn upsert_person_stats(&mut self, bundle: &PersonStatsBundle, today: &str) -> Result<()> {
        let tx = self.conn.transaction()?;
        tx.execute(
            "DELETE FROM person_stats WHERE role = ?1 AND discipline = ?2 AND slug = ?3",
            params![bundle.role, bundle.discipline.as_code(), bundle.slug],
        )?;
        for r in &bundle.rows {
            tx.execute(
                "INSERT INTO person_stats (
                    role, discipline, slug, dimension, bucket, display_name,
                    runs, wins, placed, earnings_eur, win_rate_pct, gp_1eur, updated_on
                 ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)
                 ON CONFLICT(role, discipline, slug, dimension, bucket) DO UPDATE SET
                    display_name = excluded.display_name,
                    runs = excluded.runs,
                    wins = excluded.wins,
                    placed = excluded.placed,
                    earnings_eur = excluded.earnings_eur,
                    win_rate_pct = excluded.win_rate_pct,
                    gp_1eur = excluded.gp_1eur,
                    updated_on = excluded.updated_on",
                params![
                    bundle.role,
                    bundle.discipline.as_code(),
                    bundle.slug,
                    r.dimension,
                    r.bucket,
                    bundle.display_name,
                    r.runs,
                    r.wins,
                    r.placed,
                    r.earnings_eur,
                    r.win_rate_pct,
                    r.gp_1eur,
                    today
                ],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn record_actual_finish(&self, race_id: i64, horse_id: &str, finish_raw: &str) -> Result<()> {
        let finish_pos = finish_raw.trim().parse::<i64>().ok().filter(|&p| p > 0);
        self.conn.execute(
            "UPDATE race_entries SET
               actual_finish = COALESCE(actual_finish, ?1),
               actual_finish_pos = COALESCE(actual_finish_pos, ?2)
             WHERE race_id = ?3 AND horse_id = ?4",
            params![finish_raw, finish_pos, race_id, horse_id],
        )?;
        if finish_pos == Some(1) {
            self.conn.execute(
                "UPDATE races SET has_result = 1 WHERE id = ?1",
                params![race_id],
            )?;
        }
        Ok(())
    }

    pub fn sync_race_metadata_from_performances(&self, date: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE races SET
               going = COALESCE(going, (
                   SELECT hp.going FROM horse_performances hp
                   WHERE hp.prestazione_key = races.track_code || '_' || races.meeting_date || '_' || races.snai_race_id
                     AND hp.going IS NOT NULL
                   LIMIT 1
               )),
               specialty = COALESCE(specialty, (
                   SELECT hp.specialty FROM horse_performances hp
                   WHERE hp.prestazione_key = races.track_code || '_' || races.meeting_date || '_' || races.snai_race_id
                     AND hp.specialty IS NOT NULL
                   LIMIT 1
               )),
               track_type = COALESCE(track_type, (
                   SELECT hp.track_type FROM horse_performances hp
                   WHERE hp.prestazione_key = races.track_code || '_' || races.meeting_date || '_' || races.snai_race_id
                     AND hp.track_type IS NOT NULL
                   LIMIT 1
               )),
               race_category = COALESCE(race_category, (
                   SELECT hp.race_category FROM horse_performances hp
                   WHERE hp.prestazione_key = races.track_code || '_' || races.meeting_date || '_' || races.snai_race_id
                     AND hp.race_category IS NOT NULL
                   LIMIT 1
               ))
             WHERE meeting_date = ?1",
            params![date],
        )?;

        self.conn.execute(
            "UPDATE race_entries SET
               actual_finish = COALESCE(actual_finish, (
                   SELECT hp.finish_raw FROM horse_performances hp
                   JOIN races r ON r.id = race_entries.race_id
                   WHERE hp.horse_id = race_entries.horse_id
                     AND hp.prestazione_key = r.track_code || '_' || r.meeting_date || '_' || r.snai_race_id
                     AND hp.finish_raw IS NOT NULL
                   LIMIT 1
               )),
               actual_finish_pos = COALESCE(actual_finish_pos, (
                   SELECT hp.finish_pos FROM horse_performances hp
                   JOIN races r ON r.id = race_entries.race_id
                   WHERE hp.horse_id = race_entries.horse_id
                     AND hp.prestazione_key = r.track_code || '_' || r.meeting_date || '_' || r.snai_race_id
                     AND hp.finish_pos IS NOT NULL
                   LIMIT 1
               ))
             WHERE race_id IN (SELECT id FROM races WHERE meeting_date = ?1)",
            params![date],
        )?;

        self.conn.execute(
            "UPDATE races SET has_result = 1
             WHERE meeting_date = ?1
               AND EXISTS (
                 SELECT 1 FROM race_entries e
                 WHERE e.race_id = races.id AND (e.actual_finish_pos = 1 OR e.actual_finish = '1')
               )",
            params![date],
        )?;
        Ok(())
    }

    pub fn is_horse_fresh(&self, horse_id: &str, today: &str) -> Result<bool> {
        let updated: Option<Option<String>> = self
            .conn
            .query_row(
                "SELECT stats_updated_on FROM horses WHERE horse_id = ?1",
                params![horse_id],
                |r| r.get(0),
            )
            .optional()?;
        Ok(matches!(updated, Some(Some(ref d)) if d == today))
    }

    pub fn is_person_fresh(
        &self,
        role: &str,
        discipline: Discipline,
        slug: &str,
        today: &str,
    ) -> Result<bool> {
        let found: Option<i64> = self
            .conn
            .query_row(
                "SELECT 1 FROM person_stats WHERE role = ?1 AND discipline = ?2 AND slug = ?3 AND updated_on = ?4 LIMIT 1",
                params![role, discipline.as_code(), slug, today],
                |r| r.get(0),
            )
            .optional()?;
        Ok(found.is_some())
    }

    pub fn count_meetings_for_date(&self, date: &str) -> Result<i64> {
        let cnt: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM meetings WHERE meeting_date = ?1",
            params![date],
            |r| r.get(0),
        )?;
        Ok(cnt)
    }

    pub fn available_dates(&self) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare("SELECT DISTINCT meeting_date FROM races ORDER BY meeting_date DESC LIMIT 30")?;
        let dates: Vec<String> = stmt
            .query_map([], |r| r.get(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(dates)
    }

    pub fn save_race_predictions(&mut self, rp: &RacePrediction, computed_at: &str) -> Result<()> {
        let tx = self.conn.transaction()?;
        tx.execute(
            "DELETE FROM race_predictions WHERE race_id = ?1",
            params![rp.race_db_id],
        )?;
        for p in &rp.predictions {
            tx.execute(
                "INSERT INTO race_predictions (
                    race_id, horse_id, computed_at, market_weight,
                    prob_win_stat, prob_win_market, prob_win_final, prob_place_final,
                    place_slots, fair_odds_stat, fair_odds_final, value_edge_pct,
                    rank_in_race, model_score, form_z, speed_class_z, aptitude_z,
                    connections_z, est_km_sec, eff_rating, history_runs_used, layoff_days
                 ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,?22)",
                params![
                    rp.race_db_id,
                    p.horse_id,
                    computed_at,
                    rp.market_weight_used,
                    p.prob_win_stat,
                    p.prob_win_market,
                    p.prob_win_final,
                    p.prob_place_final,
                    p.place_slots as i64,
                    p.fair_odds_stat,
                    p.fair_odds_final,
                    p.value_edge_pct,
                    p.rank_in_race.map(|v| v as i64),
                    p.model_score,
                    p.features.form_z,
                    p.features.speed_class_z,
                    p.features.aptitude_z,
                    p.features.connections_z,
                    p.features.est_km_sec,
                    p.features.eff_rating,
                    p.features.history_runs_used as i64,
                    p.features.layoff_days
                ],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn latest_race_date(&self) -> Result<Option<String>> {
        let d: Option<String> = self
            .conn
            .query_row("SELECT MAX(meeting_date) FROM races", [], |r| r.get(0))
            .optional()?
            .flatten();
        Ok(d)
    }

    pub fn load_race_contexts(&self, date: &str, filter: &FilterArgs) -> Result<Vec<RaceContext>> {
        let mut sql = String::from(
            "SELECT id, meeting_date, track_code, track_name, discipline, is_foreign,
                    snai_race_id, race_number, scheduled_time, is_tqq, race_name,
                    race_category, conditions_text, prize_eur, distance_m, track_type,
                    specialty, going, commentary, source_url,
                    has_result, win_payout_eur, place_payouts_text, exacta_payout_eur,
                    trio_payout_eur, result_url, result_updated_at
             FROM races
             WHERE meeting_date = ?1",
        );

        match filter.effective_scope() {
            ScopeArg::Italia => sql.push_str(" AND is_foreign = 0"),
            ScopeArg::Esteri => sql.push_str(" AND is_foreign = 1"),
            ScopeArg::Tutte => {}
        }
        match filter.disciplina {
            DisciplinaArg::Trotto => sql.push_str(" AND discipline = 'T'"),
            DisciplinaArg::Galoppo => sql.push_str(" AND discipline = 'G'"),
            DisciplinaArg::Tutte => {}
        }
        sql.push_str(" ORDER BY is_foreign ASC, track_name ASC, race_number ASC");

        let track_filter = filter
            .ippodromo
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());

        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(params![date], |r| {
            let disc_code: String = r.get(4)?;
            let discipline = Discipline::from_code(&disc_code).unwrap_or(Discipline::Galoppo);
            Ok((
                r.get::<_, i64>(0)?,
                RaceDetail {
                    meeting_date: r.get(1)?,
                    track_code: r.get(2)?,
                    track_name: r.get(3)?,
                    discipline,
                    is_foreign: r.get::<_, i32>(5)? != 0,
                    snai_race_id: r.get(6)?,
                    race_number: r.get::<_, i64>(7)? as u32,
                    scheduled_time: r.get(8)?,
                    is_tqq: r.get::<_, i32>(9)? != 0,
                    race_name: r.get(10)?,
                    race_category: r.get(11)?,
                    conditions_text: r.get(12)?,
                    prize_eur: r.get(13)?,
                    distance_m: r.get::<_, Option<i64>>(14)?.map(|v| v as u32),
                    track_type: r.get(15)?,
                    specialty: r.get(16)?,
                    going: r.get(17)?,
                    commentary: r.get(18)?,
                    source_url: r.get(19)?,
                    has_result: r.get::<_, i32>(20)? != 0,
                    win_payout_eur: r.get(21)?,
                    place_payouts_text: r.get(22)?,
                    exacta_payout_eur: r.get(23)?,
                    trio_payout_eur: r.get(24)?,
                    result_url: r.get(25)?,
                    result_updated_at: r.get(26)?,
                    runners: Vec::new(),
                },
            ))
        })?;

        let mut contexts = Vec::new();
        for res in rows {
            let (race_db_id, mut race) = res?;
            if let Some(ref tf) = track_filter {
                if !race.track_name.to_ascii_lowercase().contains(tf)
                    && !race.track_code.to_ascii_lowercase().contains(tf)
                {
                    continue;
                }
            }
            race.runners = self.load_runners_for_race(race_db_id)?;

            let mut horses = HashMap::new();
            let mut horse_breakdowns = HashMap::new();
            let mut horse_performances = HashMap::new();
            let mut person_stats = HashMap::new();

            for runner in &race.runners {
                if let Some(h) = self.load_horse(&runner.horse_id)? {
                    horses.insert(runner.horse_id.clone(), h);
                }
                let bds = self.load_horse_breakdowns(&runner.horse_id)?;
                if !bds.is_empty() {
                    horse_breakdowns.insert(runner.horse_id.clone(), bds);
                }
                let perfs = self.load_horse_performances(&runner.horse_id)?;
                if !perfs.is_empty() {
                    horse_performances.insert(runner.horse_id.clone(), perfs);
                }

                if let (Some(role), Some(slug)) = (
                    runner.driver_jockey_role.as_deref(),
                    runner.driver_jockey_slug.as_deref(),
                ) {
                    let key = (
                        role.to_string(),
                        race.discipline.as_code().to_string(),
                        slug.to_string(),
                    );
                    if !person_stats.contains_key(&key) {
                        let ps = self.load_person_stats(role, race.discipline, slug)?;
                        if !ps.is_empty() {
                            person_stats.insert(key, ps);
                        }
                    }
                }
                if let Some(slug) = runner.trainer_slug.as_deref() {
                    let key = (
                        "allenatore".to_string(),
                        race.discipline.as_code().to_string(),
                        slug.to_string(),
                    );
                    if !person_stats.contains_key(&key) {
                        let ps = self.load_person_stats("allenatore", race.discipline, slug)?;
                        if !ps.is_empty() {
                            person_stats.insert(key, ps);
                        }
                    }
                }
            }

            contexts.push(RaceContext {
                race_db_id,
                race,
                horses,
                horse_breakdowns,
                horse_performances,
                person_stats,
            });
        }

        Ok(contexts)
    }

    pub fn load_horse_recent_performances(
        &self,
        horse_id: &str,
        before_date: &str,
        limit: usize,
    ) -> Result<Vec<PastPerformanceRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT prestazione_key, perf_date, perf_date_raw, finish_raw, finish_pos, starters,
                    track_name, prize_eur, race_category, distance_m, track_type, specialty,
                    going, km_time_sec, margin_text, saddle_number, draw_stall, shoes,
                    equipment, weight_kg, tote_odds, driver_jockey_name
             FROM horse_performances
             WHERE horse_id = ?1 AND (perf_date IS NULL OR perf_date < ?2)
             ORDER BY COALESCE(perf_date, '0000-00-00') DESC
             LIMIT ?3",
        )?;
        let rows = stmt.query_map(params![horse_id, before_date, limit as i64], |r| {
            Ok(PastPerformanceRow {
                prestazione_key: r.get(0)?,
                perf_date: r.get(1)?,
                perf_date_raw: r.get(2)?,
                finish_raw: r.get(3)?,
                finish_pos: r.get(4)?,
                starters: r.get(5)?,
                track_name: r.get(6)?,
                prize_eur: r.get(7)?,
                race_category: r.get(8)?,
                distance_m: r.get(9)?,
                track_type: r.get(10)?,
                specialty: r.get(11)?,
                going: r.get(12)?,
                km_time_sec: r.get(13)?,
                margin_text: r.get(14)?,
                saddle_number: r.get(15)?,
                draw_stall: r.get(16)?,
                shoes: r.get(17)?,
                equipment: r.get(18)?,
                weight_kg: r.get(19)?,
                tote_odds: r.get(20)?,
                driver_jockey_name: r.get(21)?,
            })
        })?;
        let mut out = Vec::new();
        for res in rows {
            out.push(res?);
        }
        Ok(out)
    }

    fn load_runners_for_race(&self, race_id: i64) -> Result<Vec<RunnerEntry>> {
        let mut stmt = self.conn.prepare(
            "SELECT horse_id, horse_name, horse_bio_code, sex, coat, age, prestazioni_url,
                    saddle_number, draw_stall, is_scratched, recent_form_code, entry_distance_m,
                    weight_kg, equipment, rating_current, rating_prev, rpr_rating, odds_current,
                    odds_opening, driver_jockey_name, driver_jockey_role, driver_jockey_slug,
                    driver_jockey_url, is_apprentice, trainer_name, trainer_slug, trainer_url,
                    owner_name, sire, dam, actual_finish, actual_finish_pos,
                    actual_time_or_margin, actual_tote_odds, actual_place_payout_eur
             FROM race_entries
             WHERE race_id = ?1
             ORDER BY is_scratched ASC, COALESCE(saddle_number, 999) ASC, horse_name ASC",
        )?;
        let rows = stmt.query_map(params![race_id], |r| {
            let actual_finish: Option<String> = r.get(30)?;
            let actual_finish_pos: Option<u32> = r
                .get::<_, Option<i64>>(31)?
                .map(|v| v as u32)
                .or_else(|| {
                    actual_finish
                        .as_deref()
                        .and_then(|s| s.parse::<u32>().ok())
                        .filter(|&p| p > 0)
                });
            Ok(RunnerEntry {
                horse_id: r.get(0)?,
                horse_name: r.get(1)?,
                horse_bio_code: r.get(2)?,
                sex: r.get(3)?,
                coat: r.get(4)?,
                age: r.get::<_, Option<i64>>(5)?.map(|v| v as u32),
                prestazioni_url: r.get(6)?,
                saddle_number: r.get::<_, Option<i64>>(7)?.map(|v| v as u32),
                draw_stall: r.get::<_, Option<i64>>(8)?.map(|v| v as u32),
                is_scratched: r.get::<_, i32>(9)? != 0,
                recent_form_code: r.get(10)?,
                entry_distance_m: r.get::<_, Option<i64>>(11)?.map(|v| v as u32),
                weight_kg: r.get(12)?,
                equipment: r.get(13)?,
                rating_current: r.get(14)?,
                rating_prev: r.get(15)?,
                rpr_rating: r.get(16)?,
                odds_current: r.get(17)?,
                odds_opening: r.get(18)?,
                driver_jockey_name: r.get(19)?,
                driver_jockey_role: r.get(20)?,
                driver_jockey_slug: r.get(21)?,
                driver_jockey_url: r.get(22)?,
                is_apprentice: r.get::<_, i32>(23)? != 0,
                trainer_name: r.get(24)?,
                trainer_slug: r.get(25)?,
                trainer_url: r.get(26)?,
                owner_name: r.get(27)?,
                sire: r.get(28)?,
                dam: r.get(29)?,
                actual_finish,
                actual_finish_pos,
                actual_time_or_margin: r.get(32)?,
                actual_tote_odds: r.get(33)?,
                actual_place_payout_eur: r.get(34)?,
            })
        })?;
        let mut out = Vec::new();
        for res in rows {
            out.push(res?);
        }
        Ok(out)
    }

    fn load_horse(&self, horse_id: &str) -> Result<Option<HorseDetails>> {
        let h = self
            .conn
            .query_row(
                "SELECT horse_id, discipline, name, country, sex, coat, age, sire, dam, breeder,
                        rating_current, rec_1600_sec, rec_2000_sec, career_runs, career_wins,
                        career_seconds, career_thirds, career_earnings_eur
                 FROM horses WHERE horse_id = ?1",
                params![horse_id],
                |r| {
                    let disc: String = r.get(1)?;
                    Ok(HorseDetails {
                        horse_id: r.get(0)?,
                        discipline: Discipline::from_code(&disc).unwrap_or(Discipline::Galoppo),
                        name: r.get(2)?,
                        country: r.get(3)?,
                        sex: r.get(4)?,
                        coat: r.get(5)?,
                        age: r.get::<_, Option<i64>>(6)?.map(|v| v as u32),
                        sire: r.get(7)?,
                        dam: r.get(8)?,
                        breeder: r.get(9)?,
                        rating_current: r.get(10)?,
                        rec_1600_sec: r.get(11)?,
                        rec_2000_sec: r.get(12)?,
                        career_runs: r.get(13)?,
                        career_wins: r.get(14)?,
                        career_seconds: r.get(15)?,
                        career_thirds: r.get(16)?,
                        career_earnings_eur: r.get(17)?,
                    })
                },
            )
            .optional()?;
        Ok(h)
    }

    fn load_horse_breakdowns(&self, horse_id: &str) -> Result<Vec<StatBreakdownRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT dimension, bucket, runs, wins, seconds, thirds, earnings_eur, rec_1600_sec, rec_2000_sec
             FROM horse_stat_breakdowns WHERE horse_id = ?1",
        )?;
        let rows = stmt.query_map(params![horse_id], |r| {
            Ok(StatBreakdownRow {
                dimension: r.get(0)?,
                bucket: r.get(1)?,
                runs: r.get(2)?,
                wins: r.get(3)?,
                seconds: r.get(4)?,
                thirds: r.get(5)?,
                earnings_eur: r.get(6)?,
                rec_1600_sec: r.get(7)?,
                rec_2000_sec: r.get(8)?,
            })
        })?;
        let mut out = Vec::new();
        for res in rows {
            out.push(res?);
        }
        Ok(out)
    }

    fn load_horse_performances(&self, horse_id: &str) -> Result<Vec<PastPerformanceRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT prestazione_key, perf_date, perf_date_raw, finish_raw, finish_pos, starters,
                    track_name, prize_eur, race_category, distance_m, track_type, specialty,
                    going, km_time_sec, margin_text, saddle_number, draw_stall, shoes,
                    equipment, weight_kg, tote_odds, driver_jockey_name
             FROM horse_performances
             WHERE horse_id = ?1
             ORDER BY COALESCE(perf_date, '0000-00-00') DESC",
        )?;
        let rows = stmt.query_map(params![horse_id], |r| {
            Ok(PastPerformanceRow {
                prestazione_key: r.get(0)?,
                perf_date: r.get(1)?,
                perf_date_raw: r.get(2)?,
                finish_raw: r.get(3)?,
                finish_pos: r.get(4)?,
                starters: r.get(5)?,
                track_name: r.get(6)?,
                prize_eur: r.get(7)?,
                race_category: r.get(8)?,
                distance_m: r.get(9)?,
                track_type: r.get(10)?,
                specialty: r.get(11)?,
                going: r.get(12)?,
                km_time_sec: r.get(13)?,
                margin_text: r.get(14)?,
                saddle_number: r.get(15)?,
                draw_stall: r.get(16)?,
                shoes: r.get(17)?,
                equipment: r.get(18)?,
                weight_kg: r.get(19)?,
                tote_odds: r.get(20)?,
                driver_jockey_name: r.get(21)?,
            })
        })?;
        let mut out = Vec::new();
        for res in rows {
            out.push(res?);
        }
        Ok(out)
    }

    fn load_person_stats(
        &self,
        role: &str,
        discipline: Discipline,
        slug: &str,
    ) -> Result<Vec<PersonStatRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT dimension, bucket, runs, wins, placed, earnings_eur, win_rate_pct, gp_1eur
             FROM person_stats
             WHERE role = ?1 AND discipline = ?2 AND slug = ?3",
        )?;
        let rows = stmt.query_map(params![role, discipline.as_code(), slug], |r| {
            Ok(PersonStatRow {
                dimension: r.get(0)?,
                bucket: r.get(1)?,
                runs: r.get(2)?,
                wins: r.get(3)?,
                placed: r.get(4)?,
                earnings_eur: r.get(5)?,
                win_rate_pct: r.get(6)?,
                gp_1eur: r.get(7)?,
            })
        })?;
        let mut out = Vec::new();
        for res in rows {
            out.push(res?);
        }
        Ok(out)
    }

    pub fn stats_summary(&self) -> Result<DbStatsSummary> {
        let count = |sql: &str| -> Result<i64> {
            Ok(self.conn.query_row(sql, [], |r| r.get(0))?)
        };

        let dates = self.available_dates()?;

        let mut eval_stmt = self.conn.prepare(
            "SELECT p.race_id, p.prob_win_final, p.rank_in_race, e.actual_finish, e.actual_finish_pos
             FROM race_predictions p
             JOIN race_entries e ON e.race_id = p.race_id AND e.horse_id = p.horse_id
             WHERE e.is_scratched = 0
               AND EXISTS (
                 SELECT 1 FROM race_entries e2
                 WHERE e2.race_id = p.race_id AND (e2.actual_finish = '1' OR e2.actual_finish_pos = 1)
               )",
        )?;

        let mut by_race: HashMap<i64, Vec<(f64, Option<i64>, bool)>> = HashMap::new();
        let eval_rows = eval_stmt.query_map([], |r| {
            let fin: Option<String> = r.get(3)?;
            let fin_pos: Option<i64> = r.get(4)?;
            let won = fin_pos == Some(1) || fin.as_deref() == Some("1");
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, f64>(1)?,
                r.get::<_, Option<i64>>(2)?,
                won,
            ))
        })?;
        for res in eval_rows {
            let (rid, prob, rank, won) = res?;
            by_race.entry(rid).or_default().push((prob, rank, won));
        }

        let evaluated_races = by_race.len();
        let mut top1_win_hits = 0usize;
        let mut top3_win_hits = 0usize;
        let mut brier_sum = 0.0f64;

        for runners in by_race.values() {
            let mut race_brier = 0.0;
            for (prob, rank, won) in runners {
                if *won {
                    if *rank == Some(1) {
                        top1_win_hits += 1;
                    }
                    if matches!(rank, Some(1..=3)) {
                        top3_win_hits += 1;
                    }
                }
                let y = if *won { 1.0 } else { 0.0 };
                race_brier += (prob - y).powi(2);
            }
            brier_sum += race_brier;
        }

        let mean_brier_score = if evaluated_races > 0 {
            Some(brier_sum / evaluated_races as f64)
        } else {
            None
        };

        Ok(DbStatsSummary {
            meetings: count("SELECT COUNT(*) FROM meetings")?,
            meetings_italia: count("SELECT COUNT(*) FROM meetings WHERE is_foreign = 0")?,
            meetings_estero: count("SELECT COUNT(*) FROM meetings WHERE is_foreign = 1")?,
            races: count("SELECT COUNT(*) FROM races")?,
            races_completed: count("SELECT COUNT(*) FROM races WHERE has_result = 1")?,
            horses: count("SELECT COUNT(*) FROM horses")?,
            race_entries: count("SELECT COUNT(*) FROM race_entries")?,
            horse_stat_breakdowns: count("SELECT COUNT(*) FROM horse_stat_breakdowns")?,
            horse_performances: count("SELECT COUNT(*) FROM horse_performances")?,
            person_stats: count("SELECT COUNT(*) FROM person_stats")?,
            race_predictions: count("SELECT COUNT(*) FROM race_predictions")?,
            evaluated_races,
            top1_win_hits,
            top3_win_hits,
            mean_brier_score,
            dates,
        })
    }
}
