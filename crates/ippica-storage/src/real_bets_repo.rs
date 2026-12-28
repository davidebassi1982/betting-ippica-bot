//! Repository SQLite indipendente (`ippica_real_bets.db`) per le puntate reali effettuate dall'utente.
//! Separato fisicamente da `ippica.db` affinché reset archivio e reset WFO non alterino mai lo storico reale.

use anyhow::{Context, Result};
use ippica_contracts::{place_slots_for_field, BetMarketKind, Discipline, NewRealBet, RealBetRecord, RealBetStatus};
use rusqlite::{params, Connection, OptionalExtension};
use std::path::Path;

/// Apre (o crea) il database indipendente delle puntate reali e inizializza lo schema.
pub fn open_real_bets_db(path: &Path) -> Result<Connection> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("Impossibile creare directory {}", parent.display()))?;
        }
    }
    let conn = Connection::open(path)
        .with_context(|| format!("Impossibile aprire DB puntate reali su {}", path.display()))?;
    conn.busy_timeout(std::time::Duration::from_secs(10))?;
    conn.execute_batch(
        "PRAGMA journal_mode = WAL;
         PRAGMA synchronous = NORMAL;",
    )?;
    init_real_bets_schema(&conn)?;
    Ok(conn)
}

/// Crea in modo idempotente la tabella `real_bets` e gli indici di ricerca per data e stato.
pub fn init_real_bets_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS real_bets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            race_db_id INTEGER,
            race_date TEXT NOT NULL,
            track_code TEXT NOT NULL,
            track_name TEXT NOT NULL,
            country TEXT NOT NULL,
            discipline TEXT NOT NULL,
            race_number INTEGER NOT NULL,
            horse_id TEXT NOT NULL,
            horse_name TEXT NOT NULL,
            saddle_number INTEGER,
            model_prob_win REAL NOT NULL DEFAULT 0.0,
            model_edge_pct REAL,
            odds_played REAL NOT NULL,
            stake_eur REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            payout_eur REAL,
            net_profit_eur REAL NOT NULL DEFAULT 0.0,
            expected_profit_eur REAL NOT NULL DEFAULT 0.0,
            notes TEXT NOT NULL DEFAULT '',
            settled_at TEXT,
            bet_market TEXT NOT NULL DEFAULT 'win'
        );
        CREATE INDEX IF NOT EXISTS idx_real_bets_date ON real_bets(race_date);
        CREATE INDEX IF NOT EXISTS idx_real_bets_status ON real_bets(status);
        ",
    )?;
    let _ = conn.execute(
        "ALTER TABLE real_bets ADD COLUMN bet_market TEXT NOT NULL DEFAULT 'win'",
        [],
    );
    Ok(())
}

/// Inserisce un batch di puntate reali valide (`stake_eur > 0`) in una singola transazione.
pub fn insert_real_bets(conn: &mut Connection, bets: &[NewRealBet], now_iso: &str) -> Result<usize> {
    let tx = conn.transaction()?;
    let mut inserted = 0usize;
    for b in bets {
        if !b.stake_eur.is_finite() || b.stake_eur <= 0.0 {
            continue;
        }
        let odds = if b.odds_played.is_finite() && b.odds_played > 1.0 { b.odds_played } else { 1.0 };
        let exp_pl = if b.model_prob_win > 0.0 && odds > 1.0 {
            b.stake_eur * (b.model_prob_win * odds - 1.0)
        } else {
            0.0
        };
        tx.execute(
            "INSERT INTO real_bets (
                created_at, race_db_id, race_date, track_code, track_name, country,
                discipline, race_number, horse_id, horse_name, saddle_number,
                model_prob_win, model_edge_pct, odds_played, stake_eur,
                status, payout_eur, net_profit_eur, expected_profit_eur, notes, settled_at, bet_market
            ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,'pending',NULL,0.0,?16,?17,NULL,?18)",
            params![
                now_iso,
                b.race_db_id,
                b.race_date,
                b.track_code,
                b.track_name,
                b.country,
                b.discipline.as_code(),
                b.race_number as i64,
                b.horse_id,
                b.horse_name,
                b.saddle_number.map(|v| v as i64),
                b.model_prob_win,
                b.model_edge_pct,
                odds,
                b.stake_eur,
                exp_pl,
                b.notes,
                b.bet_market.as_str(),
            ],
        )?;
        inserted += 1;
    }
    tx.commit()?;
    Ok(inserted)
}

/// Restituisce tutte le puntate reali registrate ordinate dalla più recente.
pub fn list_real_bets(conn: &Connection) -> Result<Vec<RealBetRecord>> {
    let mut stmt = conn.prepare(
        "SELECT id, created_at, race_db_id, race_date, track_code, track_name, country,
                discipline, race_number, horse_id, horse_name, saddle_number,
                model_prob_win, model_edge_pct, odds_played, stake_eur,
                status, payout_eur, net_profit_eur, expected_profit_eur, notes, settled_at, bet_market
         FROM real_bets ORDER BY race_date DESC, id DESC",
    )?;
    let out = stmt
        .query_map([], |r| {
            let disc = Discipline::from_code(&r.get::<_, String>(7)?).unwrap_or(Discipline::Galoppo);
            let st = RealBetStatus::from_db_str(&r.get::<_, String>(16)?);
            let bet_market = BetMarketKind::from_db_str(&r.get::<_, String>(22)?);
            Ok(RealBetRecord {
                id: r.get(0)?,
                created_at: r.get(1)?,
                race_db_id: r.get(2)?,
                race_date: r.get(3)?,
                track_code: r.get(4)?,
                track_name: r.get(5)?,
                country: r.get(6)?,
                discipline: disc,
                race_number: r.get::<_, i64>(8)? as u32,
                horse_id: r.get(9)?,
                horse_name: r.get(10)?,
                saddle_number: r.get::<_, Option<i64>>(11)?.map(|v| v as u32),
                model_prob_win: r.get(12)?,
                model_edge_pct: r.get(13)?,
                odds_played: r.get(14)?,
                stake_eur: r.get(15)?,
                status: st,
                payout_eur: r.get(17)?,
                net_profit_eur: r.get(18)?,
                expected_profit_eur: r.get(19)?,
                notes: r.get(20)?,
                settled_at: r.get(21)?,
                bet_market,
            })
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(out)
}

/// Aggiorna manualmente (o da liquidazione automatica) stato, vincita lorda e profitto netto di una puntata reale.
pub fn update_real_bet_status(
    conn: &Connection,
    id: i64,
    status: RealBetStatus,
    payout_override: Option<f64>,
    now_iso: &str,
) -> Result<()> {
    let row: Option<(f64, f64)> = conn
        .query_row(
            "SELECT stake_eur, odds_played FROM real_bets WHERE id = ?1",
            params![id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()?;
    let Some((stake, odds)) = row else {
        return Ok(());
    };
    let (payout, pnl, settled_at) = match status {
        RealBetStatus::Pending => (None, 0.0, None),
        RealBetStatus::Void => (Some(stake), 0.0, Some(now_iso)),
        RealBetStatus::Lost => (Some(0.0), -stake, Some(now_iso)),
        RealBetStatus::Won => {
            let pay = payout_override.unwrap_or(stake * odds.max(1.0));
            (Some(pay), pay - stake, Some(now_iso))
        }
    };
    conn.execute(
        "UPDATE real_bets SET status=?1, payout_eur=?2, net_profit_eur=?3, settled_at=?4 WHERE id=?5",
        params![status.as_str(), payout, pnl, settled_at, id],
    )?;
    Ok(())
}

/// Elimina una puntata reale dal registro indipendente.
pub fn delete_real_bet(conn: &Connection, id: i64) -> Result<()> {
    conn.execute("DELETE FROM real_bets WHERE id = ?1", params![id])?;
    Ok(())
}

/// Liquida automaticamente le puntate reali `pending` incrociandole con gli esiti ufficiali in `ippica.db`.
pub fn settle_pending_from_main_db(
    main_conn: &Connection,
    rb_conn: &mut Connection,
    now_iso: &str,
) -> Result<usize> {
    let pending: Vec<RealBetRecord> = list_real_bets(rb_conn)?
        .into_iter()
        .filter(|r| r.status == RealBetStatus::Pending)
        .collect();
    let mut settled_count = 0usize;

    for bet in pending {
        let race_info: Option<(i64, bool)> = if let Some(rid) = bet.race_db_id {
            main_conn
                .query_row(
                    "SELECT id, has_result FROM races WHERE id = ?1",
                    params![rid],
                    |r| Ok((r.get(0)?, r.get::<_, i32>(1)? != 0)),
                )
                .optional()?
        } else {
            None
        }
        .or_else(|| {
            main_conn
                .query_row(
                    "SELECT id, has_result FROM races
                     WHERE meeting_date = ?1 AND lower(track_name) = lower(?2) AND race_number = ?3
                     LIMIT 1",
                    params![bet.race_date, bet.track_name, bet.race_number as i64],
                    |r| Ok((r.get(0)?, r.get::<_, i32>(1)? != 0)),
                )
                .optional()
                .ok()
                .flatten()
        });

        let Some((race_id, has_result)) = race_info else {
            continue;
        };

        let entry_row: Option<(bool, Option<i64>, Option<f64>, Option<f64>)> = main_conn
            .query_row(
                "SELECT is_scratched, actual_finish_pos, actual_tote_odds, actual_place_payout_eur FROM race_entries
                 WHERE race_id = ?1 AND horse_id = ?2 LIMIT 1",
                params![race_id, bet.horse_id],
                |r| Ok((r.get::<_, i32>(0)? != 0, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()?
            .or_else(|| {
                let s_num = bet.saddle_number.map(|v| v as i64);
                main_conn
                    .query_row(
                        "SELECT is_scratched, actual_finish_pos, actual_tote_odds, actual_place_payout_eur FROM race_entries
                         WHERE race_id = ?1 AND ((?2 IS NOT NULL AND saddle_number = ?2) OR lower(horse_name) = lower(?3))
                         LIMIT 1",
                        params![race_id, s_num, bet.horse_name],
                        |r| Ok((r.get::<_, i32>(0)? != 0, r.get(1)?, r.get(2)?, r.get(3)?)),
                    )
                    .optional()
                    .ok()
                    .flatten()
            });

        let Some((is_scratched, finish_pos, tote_odds, place_payout)) = entry_row else {
            continue;
        };

        if is_scratched {
            update_real_bet_status(rb_conn, bet.id, RealBetStatus::Void, None, now_iso)?;
            settled_count += 1;
            continue;
        }
        if !has_result {
            continue;
        }

        let is_win = match bet.bet_market {
            BetMarketKind::Win => finish_pos == Some(1),
            BetMarketKind::Place => {
                let active_count: i64 = main_conn.query_row(
                    "SELECT COUNT(*) FROM race_entries WHERE race_id = ?1 AND is_scratched = 0",
                    params![race_id],
                    |r| r.get(0),
                )?;
                let slots = place_slots_for_field(active_count.max(0) as usize) as i64;
                finish_pos.is_some_and(|p| p >= 1 && p <= slots)
            }
        };
        if is_win {
            let eff_odds = if bet.odds_played > 1.0 {
                bet.odds_played
            } else {
                let fallback_q = if bet.bet_market == BetMarketKind::Place { place_payout } else { tote_odds };
                fallback_q.filter(|&q| q > 1.0).unwrap_or(1.0)
            };
            update_real_bet_status(
                rb_conn,
                bet.id,
                RealBetStatus::Won,
                Some(bet.stake_eur * eff_odds),
                now_iso,
            )?;
            settled_count += 1;
        } else {
            let has_winner: i64 = main_conn.query_row(
                "SELECT COUNT(*) FROM race_entries WHERE race_id = ?1 AND actual_finish_pos = 1",
                params![race_id],
                |r| r.get(0),
            )?;
            if has_winner > 0 {
                update_real_bet_status(rb_conn, bet.id, RealBetStatus::Lost, Some(0.0), now_iso)?;
                settled_count += 1;
            }
        }
    }
    Ok(settled_count)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifica che le puntate reali vivano in un DB SQLite separato e vengano liquidate correttamente.
    #[test]
    fn test_real_bets_independent_db_and_settlement() {
        let main = Connection::open_in_memory().unwrap();
        main.execute_batch(
            "CREATE TABLE races (id INTEGER PRIMARY KEY, meeting_date TEXT, track_name TEXT, race_number INT, has_result INT);
             CREATE TABLE race_entries (race_id INT, horse_id TEXT, horse_name TEXT, saddle_number INT, is_scratched INT, actual_finish_pos INT, actual_tote_odds REAL, actual_place_payout_eur REAL);
             INSERT INTO races VALUES (10, '2026-12-27', 'Roma', 1, 1);
             INSERT INTO race_entries VALUES (10, 'h1', 'ALPHA', 1, 0, 1, 3.5, 1.8);
             INSERT INTO race_entries VALUES (10, 'h2', 'BETA', 2, 0, 2, 2.0, 1.45);
             INSERT INTO race_entries VALUES (10, 'h3', 'GAMMA', 3, 1, NULL, NULL, NULL);
             INSERT INTO race_entries VALUES (10, 'h4', 'DELTA', 4, 0, 3, 5.0, NULL);
             INSERT INTO race_entries VALUES (10, 'h5', 'EPSILON', 5, 0, 4, 7.0, NULL);",
        )
        .unwrap();

        let mut rb = Connection::open_in_memory().unwrap();
        init_real_bets_schema(&rb).unwrap();
        let mk = |hid: &str, name: &str, num: u32, odds: f64, market: BetMarketKind| NewRealBet {
            race_db_id: Some(10),
            race_date: "2026-12-27".into(),
            track_code: "IT40".into(),
            track_name: "Roma".into(),
            country: "ITALIA".into(),
            discipline: Discipline::Trotto,
            race_number: 1,
            horse_id: hid.into(),
            horse_name: name.into(),
            saddle_number: Some(num),
            model_prob_win: 0.35,
            model_edge_pct: Some(5.0),
            odds_played: odds,
            stake_eur: 10.0,
            notes: String::new(),
            bet_market: market,
        };
        let n = insert_real_bets(
            &mut rb,
            &[
                mk("h1", "ALPHA", 1, 3.2, BetMarketKind::Win),
                mk("h2", "BETA", 2, 2.0, BetMarketKind::Win),
                mk("h2", "BETA", 2, 1.5, BetMarketKind::Place),
                mk("h3", "GAMMA", 3, 4.0, BetMarketKind::Win),
            ],
            "now",
        )
        .unwrap();
        assert_eq!(n, 4);
        let settled = settle_pending_from_main_db(&main, &mut rb, "now2").unwrap();
        assert_eq!(settled, 4);

        // Azzera il DB principale e verifica che il DB indipendente resti intatto
        main.execute_batch("DELETE FROM race_entries; DELETE FROM races;").unwrap();
        let rows = list_real_bets(&rb).unwrap();
        assert_eq!(rows.len(), 4);
        assert_eq!(rows.iter().find(|r| r.horse_id == "h1").unwrap().status, RealBetStatus::Won);
        assert!((rows.iter().find(|r| r.horse_id == "h1").unwrap().net_profit_eur - 22.0).abs() < 1e-9);
        assert_eq!(rows.iter().find(|r| r.horse_id == "h2" && r.bet_market == BetMarketKind::Win).unwrap().status, RealBetStatus::Lost);
        assert!((rows.iter().find(|r| r.horse_id == "h2" && r.bet_market == BetMarketKind::Win).unwrap().net_profit_eur + 10.0).abs() < 1e-9);
        assert_eq!(rows.iter().find(|r| r.horse_id == "h2" && r.bet_market == BetMarketKind::Place).unwrap().status, RealBetStatus::Won);
        assert!((rows.iter().find(|r| r.horse_id == "h2" && r.bet_market == BetMarketKind::Place).unwrap().net_profit_eur - 5.0).abs() < 1e-9);
        assert_eq!(rows.iter().find(|r| r.horse_id == "h3").unwrap().status, RealBetStatus::Void);
    }
}
