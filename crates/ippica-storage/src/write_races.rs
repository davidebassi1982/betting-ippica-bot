//! Operazioni di scrittura per riunioni, corse, partenti, risultati ufficiali e pronostici.

use anyhow::Result;
use ippica_contracts::{MeetingSummary, ParsedRaceResult, RaceDetail, RacePrediction};
use rusqlite::{params, Connection, OptionalExtension};

/// Inserisce o aggiorna una riunione ippica restituendone l'identificativo SQLite.
pub fn upsert_meeting(conn: &Connection, m: &MeetingSummary, now_iso: &str) -> Result<i64> {
    conn.execute(
        "INSERT INTO meetings (meeting_date, track_code, track_name, discipline, is_foreign, section, url, pdf_url, updated_at)
         VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9)
         ON CONFLICT(meeting_date, track_code, discipline) DO UPDATE SET
           track_name = excluded.track_name, is_foreign = excluded.is_foreign,
           section = excluded.section, url = excluded.url,
           pdf_url = COALESCE(excluded.pdf_url, meetings.pdf_url), updated_at = excluded.updated_at",
        params![m.meeting_date, m.track_code, m.track_name, m.discipline.as_code(), m.is_foreign as i32, m.section, m.url, m.pdf_url, now_iso],
    )?;
    let id = conn.query_row(
        "SELECT id FROM meetings WHERE meeting_date=?1 AND track_code=?2 AND discipline=?3",
        params![m.meeting_date, m.track_code, m.discipline.as_code()],
        |r| r.get(0),
    )?;
    Ok(id)
}

/// Inserisce o aggiorna una corsa e tutti i suoi partenti in un'unica transazione.
pub fn upsert_race_and_entries(
    conn: &mut Connection,
    meeting_id: i64,
    race: &RaceDetail,
    now_iso: &str,
) -> Result<i64> {
    let tx = conn.transaction()?;
    tx.execute(
        "INSERT INTO races (
            meeting_id, meeting_date, track_code, track_name, discipline, is_foreign,
            snai_race_id, race_number, scheduled_time, is_tqq, race_name, race_category,
            conditions_text, prize_eur, distance_m, track_type, specialty, going,
            commentary, source_url, updated_at
         ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21)
         ON CONFLICT(meeting_date, track_code, discipline, snai_race_id) DO UPDATE SET
            meeting_id=excluded.meeting_id, track_name=excluded.track_name, race_number=excluded.race_number,
            scheduled_time=CASE WHEN excluded.scheduled_time<>'' THEN excluded.scheduled_time ELSE races.scheduled_time END,
            is_tqq=CASE WHEN excluded.is_tqq<>0 THEN 1 ELSE races.is_tqq END, race_name=excluded.race_name,
            race_category=COALESCE(excluded.race_category, races.race_category),
            conditions_text=COALESCE(excluded.conditions_text, races.conditions_text),
            prize_eur=COALESCE(excluded.prize_eur, races.prize_eur),
            distance_m=COALESCE(excluded.distance_m, races.distance_m),
            track_type=COALESCE(excluded.track_type, races.track_type),
            specialty=COALESCE(excluded.specialty, races.specialty),
            going=COALESCE(excluded.going, races.going),
            commentary=COALESCE(excluded.commentary, races.commentary),
            source_url=excluded.source_url, updated_at=excluded.updated_at",
        params![
            meeting_id, race.meeting_date, race.track_code, race.track_name, race.discipline.as_code(),
            race.is_foreign as i32, race.snai_race_id, race.race_number as i64, race.scheduled_time,
            race.is_tqq as i32, race.race_name, race.race_category, race.conditions_text, race.prize_eur,
            race.distance_m.map(|v| v as i64), race.track_type, race.specialty, race.going,
            race.commentary, race.source_url, now_iso
        ],
    )?;
    let race_id: i64 = tx.query_row(
        "SELECT id FROM races WHERE meeting_date=?1 AND track_code=?2 AND discipline=?3 AND snai_race_id=?4",
        params![race.meeting_date, race.track_code, race.discipline.as_code(), race.snai_race_id],
        |r| r.get(0),
    )?;
    for r in &race.runners {
        tx.execute(
            "INSERT INTO horses (horse_id, discipline, name, sex, coat, age, sire, dam, rating_current, updated_at)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)
             ON CONFLICT(horse_id) DO UPDATE SET
                name=COALESCE(excluded.name, horses.name), sex=COALESCE(excluded.sex, horses.sex),
                coat=COALESCE(excluded.coat, horses.coat), age=COALESCE(excluded.age, horses.age),
                sire=COALESCE(excluded.sire, horses.sire), dam=COALESCE(excluded.dam, horses.dam),
                rating_current=COALESCE(excluded.rating_current, horses.rating_current),
                updated_at=excluded.updated_at",
            params![r.horse_id, race.discipline.as_code(), r.horse_name, r.sex, r.coat, r.age.map(|v| v as i64), r.sire, r.dam, r.rating_current, now_iso],
        )?;
        tx.execute(
            "INSERT INTO race_entries (
                race_id, horse_id, horse_name, horse_bio_code, sex, coat, age, prestazioni_url,
                saddle_number, draw_stall, is_scratched, recent_form_code, entry_distance_m,
                weight_kg, equipment, rating_current, rating_prev, rpr_rating, odds_current,
                odds_opening, driver_jockey_name, driver_jockey_role, driver_jockey_slug,
                driver_jockey_url, is_apprentice, trainer_name, trainer_slug, trainer_url,
                owner_name, sire, dam, updated_at
             ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,?22,?23,?24,?25,?26,?27,?28,?29,?30,?31,?32)
             ON CONFLICT(race_id, horse_id) DO UPDATE SET
                horse_name=excluded.horse_name, horse_bio_code=COALESCE(excluded.horse_bio_code, race_entries.horse_bio_code),
                sex=COALESCE(excluded.sex, race_entries.sex), coat=COALESCE(excluded.coat, race_entries.coat),
                age=COALESCE(excluded.age, race_entries.age), prestazioni_url=COALESCE(excluded.prestazioni_url, race_entries.prestazioni_url),
                saddle_number=COALESCE(excluded.saddle_number, race_entries.saddle_number),
                draw_stall=COALESCE(excluded.draw_stall, race_entries.draw_stall),
                is_scratched=CASE WHEN excluded.is_scratched=1 THEN 1 ELSE race_entries.is_scratched END,
                recent_form_code=COALESCE(excluded.recent_form_code, race_entries.recent_form_code),
                entry_distance_m=COALESCE(excluded.entry_distance_m, race_entries.entry_distance_m),
                weight_kg=COALESCE(excluded.weight_kg, race_entries.weight_kg),
                equipment=COALESCE(excluded.equipment, race_entries.equipment),
                rating_current=COALESCE(excluded.rating_current, race_entries.rating_current),
                rating_prev=COALESCE(excluded.rating_prev, race_entries.rating_prev),
                rpr_rating=COALESCE(excluded.rpr_rating, race_entries.rpr_rating),
                odds_current=COALESCE(excluded.odds_current, race_entries.odds_current),
                odds_opening=COALESCE(excluded.odds_opening, race_entries.odds_opening),
                driver_jockey_name=COALESCE(excluded.driver_jockey_name, race_entries.driver_jockey_name),
                driver_jockey_role=COALESCE(excluded.driver_jockey_role, race_entries.driver_jockey_role),
                driver_jockey_slug=COALESCE(excluded.driver_jockey_slug, race_entries.driver_jockey_slug),
                driver_jockey_url=COALESCE(excluded.driver_jockey_url, race_entries.driver_jockey_url),
                is_apprentice=excluded.is_apprentice,
                trainer_name=COALESCE(excluded.trainer_name, race_entries.trainer_name),
                trainer_slug=COALESCE(excluded.trainer_slug, race_entries.trainer_slug),
                trainer_url=COALESCE(excluded.trainer_url, race_entries.trainer_url),
                owner_name=COALESCE(excluded.owner_name, race_entries.owner_name),
                sire=COALESCE(excluded.sire, race_entries.sire), dam=COALESCE(excluded.dam, race_entries.dam),
                updated_at=excluded.updated_at",
            params![
                race_id, r.horse_id, r.horse_name, r.horse_bio_code, r.sex, r.coat, r.age.map(|v| v as i64),
                r.prestazioni_url, r.saddle_number.map(|v| v as i64), r.draw_stall.map(|v| v as i64),
                r.is_scratched as i32, r.recent_form_code, r.entry_distance_m.map(|v| v as i64),
                r.weight_kg, r.equipment, r.rating_current, r.rating_prev, r.rpr_rating,
                r.odds_current, r.odds_opening, r.driver_jockey_name, r.driver_jockey_role,
                r.driver_jockey_slug, r.driver_jockey_url, r.is_apprentice as i32,
                r.trainer_name, r.trainer_slug, r.trainer_url, r.owner_name, r.sire, r.dam, now_iso
            ],
        )?;
    }
    tx.commit()?;
    Ok(race_id)
}

/// Inserisce o aggiorna i risultati ufficiali di una corsa senza mai contaminare `odds_current`.
pub fn upsert_race_result(
    conn: &mut Connection,
    meeting_id: i64,
    res: &ParsedRaceResult,
    now_iso: &str,
) -> Result<i64> {
    let tx = conn.transaction()?;
    let existing_id: Option<i64> = tx
        .query_row(
            "SELECT id FROM races WHERE meeting_date=?1 AND track_code=?2 AND discipline=?3 AND snai_race_id=?4",
            params![res.meeting_date, res.track_code, res.discipline.as_code(), res.snai_race_id],
            |r| r.get(0),
        )
        .optional()?
        .or_else(|| {
            tx.query_row(
                "SELECT id FROM races WHERE meeting_date=?1 AND track_code=?2 AND discipline=?3 AND race_number=?4",
                params![res.meeting_date, res.track_code, res.discipline.as_code(), res.race_number as i64],
                |r| r.get(0),
            ).optional().ok().flatten()
        });

    let race_id = if let Some(id) = existing_id {
        tx.execute(
            "UPDATE races SET
               has_result=CASE WHEN ?1=1 THEN 1 ELSE has_result END,
               win_payout_eur=COALESCE(?2, win_payout_eur),
               place_payouts_text=COALESCE(?3, place_payouts_text),
               exacta_payout_eur=COALESCE(?4, exacta_payout_eur),
               trio_payout_eur=COALESCE(?5, trio_payout_eur),
               result_url=?6, result_updated_at=?7,
               going=COALESCE(?8, going), track_type=COALESCE(?9, track_type),
               prize_eur=COALESCE(prize_eur, ?10), distance_m=COALESCE(distance_m, ?11)
             WHERE id=?12",
            params![res.has_result as i32, res.win_payout_eur, res.place_payouts_text, res.exacta_payout_eur, res.trio_payout_eur, res.result_url, now_iso, res.going, res.track_type, res.prize_eur, res.distance_m.map(|v| v as i64), id],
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
                meeting_id, res.meeting_date, res.track_code, res.track_name, res.discipline.as_code(),
                res.is_foreign as i32, res.snai_race_id, res.race_number as i64, res.scheduled_time,
                res.is_tqq as i32, res.race_name, res.race_category, res.conditions_text, res.prize_eur,
                res.distance_m.map(|v| v as i64), res.track_type, res.going, res.result_url,
                res.has_result as i32, res.win_payout_eur, res.place_payouts_text, res.exacta_payout_eur,
                res.trio_payout_eur, res.result_url, now_iso, now_iso
            ],
        )?;
        tx.last_insert_rowid()
    };

    for r in &res.runners {
        tx.execute(
            "INSERT INTO horses (horse_id, discipline, name, sex, coat, age, rating_current, updated_at)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8)
             ON CONFLICT(horse_id) DO UPDATE SET name=COALESCE(excluded.name, horses.name), updated_at=excluded.updated_at",
            params![r.horse_id, res.discipline.as_code(), r.horse_name, r.sex, r.coat, r.age.map(|v| v as i64), r.rating_current, now_iso],
        )?;
        let eid: Option<i64> = tx
            .query_row("SELECT id FROM race_entries WHERE race_id=?1 AND horse_id=?2", params![race_id, r.horse_id], |row| row.get(0))
            .optional()?
            .or_else(|| r.saddle_number.and_then(|sn| tx.query_row("SELECT id FROM race_entries WHERE race_id=?1 AND saddle_number=?2", params![race_id, sn as i64], |row| row.get(0)).optional().ok().flatten()));
        if let Some(id) = eid {
            if r.is_scratched {
                tx.execute("UPDATE race_entries SET is_scratched=1, actual_finish=COALESCE(?1, actual_finish) WHERE id=?2", params![r.finish_raw, id])?;
            } else if res.has_result {
                tx.execute(
                    "UPDATE race_entries SET saddle_number=COALESCE(saddle_number,?1), draw_stall=COALESCE(draw_stall,?2),
                     actual_finish=COALESCE(?3, actual_finish), actual_finish_pos=COALESCE(?4, actual_finish_pos),
                     actual_time_or_margin=COALESCE(?5, actual_time_or_margin),
                     actual_tote_odds=COALESCE(?6, actual_tote_odds),
                     actual_place_payout_eur=COALESCE(?7, actual_place_payout_eur) WHERE id=?8",
                    params![r.saddle_number.map(|v| v as i64), r.draw_stall.map(|v| v as i64), r.finish_raw, r.finish_pos.map(|v| v as i64), r.actual_time_or_margin, r.actual_tote_odds, r.actual_place_payout_eur, id],
                )?;
            }
        } else {
            tx.execute(
                "INSERT INTO race_entries (
                    race_id, horse_id, horse_name, horse_bio_code, sex, coat, age, prestazioni_url,
                    saddle_number, draw_stall, is_scratched, entry_distance_m, weight_kg, equipment,
                    rating_current, driver_jockey_name, driver_jockey_role, driver_jockey_slug,
                    driver_jockey_url, trainer_name, trainer_slug, trainer_url, owner_name,
                    actual_finish, actual_finish_pos, actual_time_or_margin, actual_tote_odds,
                    actual_place_payout_eur, updated_at
                 ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,?22,?23,?24,?25,?26,?27,?28,?29)",
                params![
                    race_id, r.horse_id, r.horse_name, r.horse_bio_code, r.sex, r.coat, r.age.map(|v| v as i64),
                    r.prestazioni_url, r.saddle_number.map(|v| v as i64), r.draw_stall.map(|v| v as i64),
                    r.is_scratched as i32, r.entry_distance_m.map(|v| v as i64), r.weight_kg, r.equipment,
                    r.rating_current, r.driver_jockey_name, r.driver_jockey_role, r.driver_jockey_slug,
                    r.driver_jockey_url, r.trainer_name, r.trainer_slug, r.trainer_url, r.owner_name,
                    if res.has_result || r.is_scratched { r.finish_raw.as_deref() } else { None },
                    if res.has_result { r.finish_pos.map(|v| v as i64) } else { None },
                    if res.has_result { r.actual_time_or_margin.as_deref() } else { None },
                    if res.has_result { r.actual_tote_odds } else { None },
                    if res.has_result { r.actual_place_payout_eur } else { None },
                    now_iso
                ],
            )?;
        }
    }
    if res.has_result {
        tx.execute("UPDATE race_entries SET actual_finish='NP' WHERE race_id=?1 AND is_scratched=0 AND actual_finish IS NULL", params![race_id])?;
    }
    tx.commit()?;
    Ok(race_id)
}

/// Riempie `going`, `specialty`, `track_type`, `race_category` dalle prestazioni scaricate.
pub fn sync_race_metadata_from_performances(conn: &Connection, date: &str) -> Result<()> {
    conn.execute(
        "UPDATE races SET
           going=COALESCE(going,(SELECT hp.going FROM horse_performances hp WHERE hp.prestazione_key=races.track_code||'_'||races.meeting_date||'_'||races.snai_race_id AND hp.going IS NOT NULL LIMIT 1)),
           specialty=COALESCE(specialty,(SELECT hp.specialty FROM horse_performances hp WHERE hp.prestazione_key=races.track_code||'_'||races.meeting_date||'_'||races.snai_race_id AND hp.specialty IS NOT NULL LIMIT 1)),
           track_type=COALESCE(track_type,(SELECT hp.track_type FROM horse_performances hp WHERE hp.prestazione_key=races.track_code||'_'||races.meeting_date||'_'||races.snai_race_id AND hp.track_type IS NOT NULL LIMIT 1)),
           race_category=COALESCE(race_category,(SELECT hp.race_category FROM horse_performances hp WHERE hp.prestazione_key=races.track_code||'_'||races.meeting_date||'_'||races.snai_race_id AND hp.race_category IS NOT NULL LIMIT 1))
         WHERE meeting_date=?1",
        params![date],
    )?;
    Ok(())
}

/// Salva i pronostici calcolati per una singola corsa sostituendo quelli precedenti.
pub fn save_race_predictions(conn: &mut Connection, rp: &RacePrediction, computed_at: &str) -> Result<()> {
    let tx = conn.transaction()?;
    tx.execute("DELETE FROM race_predictions WHERE race_id=?1", params![rp.race_db_id])?;
    for p in &rp.predictions {
        tx.execute(
            "INSERT INTO race_predictions (
                race_id, horse_id, computed_at, market_weight, prob_win_stat, prob_win_market,
                prob_win_final, prob_place_final, place_slots, fair_odds_stat, fair_odds_final,
                value_edge_pct, rank_in_race, model_score, form_z, speed_class_z, aptitude_z,
                connections_z, est_km_sec, eff_rating, history_runs_used, layoff_days
             ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,?22)",
            params![
                rp.race_db_id, p.horse_id, computed_at, rp.market_weight_used, p.prob_win_stat,
                p.prob_win_market, p.prob_win_final, p.prob_place_final, p.place_slots as i64,
                p.fair_odds_stat, p.fair_odds_final, p.value_edge_pct, p.rank_in_race.map(|v| v as i64),
                p.model_score, p.features.form_z, p.features.speed_class_z, p.features.aptitude_z,
                p.features.connections_z, p.features.est_km_sec, p.features.eff_rating,
                p.features.history_runs_used as i64, p.features.layoff_days
            ],
        )?;
    }
    tx.commit()?;
    Ok(())
}
