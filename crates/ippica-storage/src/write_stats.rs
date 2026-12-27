//! Operazioni di scrittura e controllo cache giornaliera per statistiche cavalli e persone.

use anyhow::Result;
use ippica_contracts::{Discipline, HorsePrestazioniBundle, PersonStatsBundle};
use rusqlite::{params, Connection, OptionalExtension};

/// Salva il profilo carriera, le suddivisioni statistiche e lo storico prestazioni di un cavallo.
pub fn upsert_horse_prestazioni(
    conn: &mut Connection,
    bundle: &HorsePrestazioniBundle,
    today: &str,
    now_iso: &str,
) -> Result<()> {
    let tx = conn.transaction()?;
    let h = &bundle.horse;
    tx.execute(
        "INSERT INTO horses (
            horse_id, discipline, name, country, sex, coat, age, sire, dam, breeder,
            rating_current, rec_1600_sec, rec_2000_sec, career_runs, career_wins,
            career_seconds, career_thirds, career_earnings_eur, stats_updated_on, updated_at
         ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20)
         ON CONFLICT(horse_id) DO UPDATE SET
            name=COALESCE(excluded.name, horses.name), country=COALESCE(excluded.country, horses.country),
            sire=COALESCE(excluded.sire, horses.sire), dam=COALESCE(excluded.dam, horses.dam),
            breeder=COALESCE(excluded.breeder, horses.breeder),
            rating_current=COALESCE(excluded.rating_current, horses.rating_current),
            rec_1600_sec=COALESCE(excluded.rec_1600_sec, horses.rec_1600_sec),
            rec_2000_sec=COALESCE(excluded.rec_2000_sec, horses.rec_2000_sec),
            career_runs=excluded.career_runs, career_wins=excluded.career_wins,
            career_seconds=excluded.career_seconds, career_thirds=excluded.career_thirds,
            career_earnings_eur=excluded.career_earnings_eur,
            stats_updated_on=excluded.stats_updated_on, updated_at=excluded.updated_at",
        params![
            h.horse_id, h.discipline.as_code(), h.name, h.country, h.sex, h.coat, h.age.map(|v| v as i64),
            h.sire, h.dam, h.breeder, h.rating_current, h.rec_1600_sec, h.rec_2000_sec,
            h.career_runs, h.career_wins, h.career_seconds, h.career_thirds, h.career_earnings_eur,
            today, now_iso
        ],
    )?;
    tx.execute("DELETE FROM horse_stat_breakdowns WHERE horse_id=?1", params![h.horse_id])?;
    for b in &bundle.breakdowns {
        tx.execute(
            "INSERT INTO horse_stat_breakdowns (
                horse_id, dimension, bucket, runs, wins, seconds, thirds, earnings_eur, rec_1600_sec, rec_2000_sec
             ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)",
            params![h.horse_id, b.dimension, b.bucket, b.runs, b.wins, b.seconds, b.thirds, b.earnings_eur, b.rec_1600_sec, b.rec_2000_sec],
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
                perf_date=COALESCE(excluded.perf_date, horse_performances.perf_date),
                finish_raw=COALESCE(excluded.finish_raw, horse_performances.finish_raw),
                finish_pos=COALESCE(excluded.finish_pos, horse_performances.finish_pos),
                starters=COALESCE(excluded.starters, horse_performances.starters),
                track_name=COALESCE(excluded.track_name, horse_performances.track_name),
                prize_eur=COALESCE(excluded.prize_eur, horse_performances.prize_eur),
                race_category=COALESCE(excluded.race_category, horse_performances.race_category),
                distance_m=COALESCE(excluded.distance_m, horse_performances.distance_m),
                track_type=COALESCE(excluded.track_type, horse_performances.track_type),
                specialty=COALESCE(excluded.specialty, horse_performances.specialty),
                going=COALESCE(excluded.going, horse_performances.going),
                km_time_sec=COALESCE(excluded.km_time_sec, horse_performances.km_time_sec),
                margin_text=COALESCE(excluded.margin_text, horse_performances.margin_text),
                saddle_number=COALESCE(excluded.saddle_number, horse_performances.saddle_number),
                draw_stall=COALESCE(excluded.draw_stall, horse_performances.draw_stall),
                shoes=COALESCE(excluded.shoes, horse_performances.shoes),
                equipment=COALESCE(excluded.equipment, horse_performances.equipment),
                weight_kg=COALESCE(excluded.weight_kg, horse_performances.weight_kg),
                tote_odds=COALESCE(excluded.tote_odds, horse_performances.tote_odds),
                driver_jockey_name=COALESCE(excluded.driver_jockey_name, horse_performances.driver_jockey_name)",
            params![
                h.horse_id, p.prestazione_key, p.perf_date, p.perf_date_raw, p.finish_raw, p.finish_pos,
                p.starters, p.track_name, p.prize_eur, p.race_category, p.distance_m, p.track_type,
                p.specialty, p.going, p.km_time_sec, p.margin_text, p.saddle_number, p.draw_stall,
                p.shoes, p.equipment, p.weight_kg, p.tote_odds, p.driver_jockey_name
            ],
        )?;
    }
    tx.commit()?;
    Ok(())
}

/// Aggiorna le statistiche di un driver, fantino o allenatore.
pub fn upsert_person_stats(conn: &mut Connection, bundle: &PersonStatsBundle, today: &str) -> Result<()> {
    let tx = conn.transaction()?;
    tx.execute(
        "DELETE FROM person_stats WHERE role=?1 AND discipline=?2 AND slug=?3",
        params![bundle.role, bundle.discipline.as_code(), bundle.slug],
    )?;
    for r in &bundle.rows {
        tx.execute(
            "INSERT INTO person_stats (
                role, discipline, slug, dimension, bucket, display_name,
                runs, wins, placed, earnings_eur, win_rate_pct, gp_1eur, updated_on
             ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)",
            params![
                bundle.role, bundle.discipline.as_code(), bundle.slug, r.dimension, r.bucket,
                bundle.display_name, r.runs, r.wins, r.placed, r.earnings_eur, r.win_rate_pct, r.gp_1eur, today
            ],
        )?;
    }
    tx.commit()?;
    Ok(())
}

/// Verifica se le statistiche del cavallo sono già state aggiornate nella data odierna.
pub fn is_horse_fresh(conn: &Connection, horse_id: &str, today: &str) -> Result<bool> {
    let updated: Option<Option<String>> = conn
        .query_row("SELECT stats_updated_on FROM horses WHERE horse_id=?1", params![horse_id], |r| r.get(0))
        .optional()?;
    Ok(matches!(updated, Some(Some(ref d)) if d == today))
}

/// Verifica se le statistiche della persona sono già state aggiornate nella data odierna.
pub fn is_person_fresh(conn: &Connection, role: &str, disc: Discipline, slug: &str, today: &str) -> Result<bool> {
    let found: Option<i64> = conn
        .query_row(
            "SELECT 1 FROM person_stats WHERE role=?1 AND discipline=?2 AND slug=?3 AND updated_on=?4 LIMIT 1",
            params![role, disc.as_code(), slug, today],
            |r| r.get(0),
        )
        .optional()?;
    Ok(found.is_some())
}
