//! Data model indipendente per il registro delle puntate reali e le relative metriche di performance.

use crate::archive_wfo::BetMarketKind;
use crate::domain::Discipline;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Stato di liquidazione di una puntata reale registrata dall'utente.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum RealBetStatus {
    #[default]
    Pending,
    Won,
    Lost,
    Void,
}

impl RealBetStatus {
    /// Restituisce la rappresentazione testuale salvata in SQLite.
    pub fn as_str(self) -> &'static str {
        match self {
            RealBetStatus::Pending => "pending",
            RealBetStatus::Won => "won",
            RealBetStatus::Lost => "lost",
            RealBetStatus::Void => "void",
        }
    }

    /// Converte una stringa SQLite nello stato `RealBetStatus`.
    pub fn from_db_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "won" => RealBetStatus::Won,
            "lost" => RealBetStatus::Lost,
            "void" => RealBetStatus::Void,
            _ => RealBetStatus::Pending,
        }
    }

    /// Restituisce l'etichetta leggibile in italiano per la GUI.
    pub fn label(self) -> &'static str {
        match self {
            RealBetStatus::Pending => "In attesa",
            RealBetStatus::Won => "Vinta",
            RealBetStatus::Lost => "Persa",
            RealBetStatus::Void => "Rimborso",
        }
    }
}

/// Dati in ingresso per registrare una nuova puntata reale nel database indipendente.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewRealBet {
    pub race_db_id: Option<i64>,
    pub race_date: String,
    pub track_code: String,
    pub track_name: String,
    pub country: String,
    pub discipline: Discipline,
    pub race_number: u32,
    pub horse_id: String,
    pub horse_name: String,
    pub saddle_number: Option<u32>,
    pub model_prob_win: f64,
    pub model_edge_pct: Option<f64>,
    pub odds_played: f64,
    pub stake_eur: f64,
    pub notes: String,
    #[serde(default)]
    pub bet_market: BetMarketKind,
}

/// Record completo di una puntata reale salvata in `ippica_real_bets.db`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RealBetRecord {
    pub id: i64,
    pub created_at: String,
    pub race_db_id: Option<i64>,
    pub race_date: String,
    pub track_code: String,
    pub track_name: String,
    pub country: String,
    pub discipline: Discipline,
    pub race_number: u32,
    pub horse_id: String,
    pub horse_name: String,
    pub saddle_number: Option<u32>,
    pub model_prob_win: f64,
    pub model_edge_pct: Option<f64>,
    pub odds_played: f64,
    pub stake_eur: f64,
    pub status: RealBetStatus,
    pub payout_eur: Option<f64>,
    pub net_profit_eur: f64,
    pub expected_profit_eur: f64,
    pub notes: String,
    pub settled_at: Option<String>,
    #[serde(default)]
    pub bet_market: BetMarketKind,
}

/// Punto giornaliero della curva equity delle puntate reali liquidate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RealEquityPoint {
    pub date: String,
    pub daily_profit_eur: f64,
    pub cum_profit_eur: f64,
    pub daily_expected_profit_eur: f64,
    pub cum_expected_profit_eur: f64,
    pub high_water_eur: f64,
    pub drawdown_eur: f64,
    pub daily_bets: usize,
    pub daily_wins: usize,
}

/// Indicatori tecnici aggregati calcolati sulle sole puntate reali liquidate (`Won`/`Lost`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RealBetMetrics {
    pub total_bets: usize,
    pub pending_bets: usize,
    pub settled_bets: usize,
    pub void_bets: usize,
    pub won_bets: usize,
    pub lost_bets: usize,
    pub total_stake_eur: f64,
    pub settled_stake_eur: f64,
    pub net_profit_eur: f64,
    pub expected_profit_eur: f64,
    pub roi_pct: f64,
    pub expected_roi_pct: f64,
    pub win_rate_pct: f64,
    pub profit_factor: Option<f64>,
    pub max_drawdown_eur: f64,
    pub expectancy_per_bet_eur: f64,
    pub avg_winning_odds: Option<f64>,
}

/// Riepilogo completo delle performance reali affiancabile al backtesting WFO.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RealBetPerformanceSummary {
    pub records: Vec<RealBetRecord>,
    pub equity_curve: Vec<RealEquityPoint>,
    pub metrics: RealBetMetrics,
}

impl RealBetPerformanceSummary {
    /// Calcola equity curve giornaliera e metriche di profittabilità a partire dai record salvati.
    pub fn from_records(records: Vec<RealBetRecord>) -> Self {
        let mut metrics = RealBetMetrics {
            total_bets: records.len(),
            ..Default::default()
        };
        let mut daily: BTreeMap<String, (f64, f64, usize, usize)> = BTreeMap::new();
        let mut gross_win = 0.0_f64;
        let mut gross_loss = 0.0_f64;
        let mut win_odds_sum = 0.0_f64;

        for r in &records {
            metrics.total_stake_eur += r.stake_eur;
            match r.status {
                RealBetStatus::Pending => metrics.pending_bets += 1,
                RealBetStatus::Void => metrics.void_bets += 1,
                RealBetStatus::Won | RealBetStatus::Lost => {
                    metrics.settled_bets += 1;
                    metrics.settled_stake_eur += r.stake_eur;
                    metrics.net_profit_eur += r.net_profit_eur;
                    metrics.expected_profit_eur += r.expected_profit_eur;
                    let is_win = r.status == RealBetStatus::Won;
                    if is_win {
                        metrics.won_bets += 1;
                        if r.net_profit_eur > 0.0 {
                            gross_win += r.net_profit_eur;
                        }
                        win_odds_sum += r.odds_played;
                    } else {
                        metrics.lost_bets += 1;
                        if r.net_profit_eur < 0.0 {
                            gross_loss += r.net_profit_eur.abs();
                        }
                    }
                    let e = daily.entry(r.race_date.clone()).or_insert((0.0, 0.0, 0, 0));
                    e.0 += r.net_profit_eur;
                    e.1 += r.expected_profit_eur;
                    e.2 += 1;
                    if is_win {
                        e.3 += 1;
                    }
                }
            }
        }

        let mut equity_curve = Vec::with_capacity(daily.len());
        let (mut cum, mut cum_exp, mut hwm, mut max_dd) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for (date, (dp, de, db, dw)) in daily {
            cum += dp;
            cum_exp += de;
            if cum > hwm {
                hwm = cum;
            }
            let dd = hwm - cum;
            if dd > max_dd {
                max_dd = dd;
            }
            equity_curve.push(RealEquityPoint {
                date,
                daily_profit_eur: dp,
                cum_profit_eur: cum,
                daily_expected_profit_eur: de,
                cum_expected_profit_eur: cum_exp,
                high_water_eur: hwm,
                drawdown_eur: dd,
                daily_bets: db,
                daily_wins: dw,
            });
        }

        if metrics.settled_stake_eur > 0.0 {
            metrics.roi_pct = (metrics.net_profit_eur / metrics.settled_stake_eur) * 100.0;
            metrics.expected_roi_pct = (metrics.expected_profit_eur / metrics.settled_stake_eur) * 100.0;
        }
        if metrics.settled_bets > 0 {
            metrics.win_rate_pct = (metrics.won_bets as f64 / metrics.settled_bets as f64) * 100.0;
            metrics.expectancy_per_bet_eur = metrics.net_profit_eur / metrics.settled_bets as f64;
        }
        metrics.profit_factor = (gross_loss > 1e-9).then_some(gross_win / gross_loss);
        metrics.max_drawdown_eur = max_dd;
        metrics.avg_winning_odds = (metrics.won_bets > 0).then_some(win_odds_sum / metrics.won_bets as f64);

        Self {
            records,
            equity_curve,
            metrics,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifica il calcolo corretto di P&L, EV, ROI, Profit Factor e Drawdown su stati misti.
    #[test]
    fn test_real_bets_summary_metrics() {
        let mk = |id: i64, date: &str, status: RealBetStatus, stake: f64, odds: f64, pnl: f64, ev: f64| RealBetRecord {
            id,
            created_at: "now".into(),
            race_db_id: Some(id),
            race_date: date.into(),
            track_code: "IT11".into(),
            track_name: "Napoli".into(),
            country: "ITALIA".into(),
            discipline: Discipline::Galoppo,
            race_number: 1,
            horse_id: format!("h{id}"),
            horse_name: format!("H{id}"),
            saddle_number: Some(1),
            model_prob_win: 0.4,
            model_edge_pct: Some(10.0),
            odds_played: odds,
            stake_eur: stake,
            status,
            payout_eur: if status == RealBetStatus::Won { Some(stake + pnl) } else { None },
            net_profit_eur: pnl,
            expected_profit_eur: ev,
            notes: String::new(),
            settled_at: None,
            bet_market: BetMarketKind::Win,
        };
        let recs = vec![
            mk(1, "2026-12-25", RealBetStatus::Won, 10.0, 3.0, 20.0, 2.0),
            mk(2, "2026-12-26", RealBetStatus::Lost, 10.0, 2.5, -10.0, 1.0),
            mk(3, "2026-12-27", RealBetStatus::Void, 10.0, 4.0, 0.0, 5.0),
            mk(4, "2026-12-27", RealBetStatus::Pending, 15.0, 3.0, 0.0, 3.0),
        ];
        let s = RealBetPerformanceSummary::from_records(recs);
        assert_eq!(s.metrics.total_bets, 4);
        assert_eq!(s.metrics.settled_bets, 2);
        assert_eq!(s.metrics.pending_bets, 1);
        assert_eq!(s.metrics.void_bets, 1);
        assert!((s.metrics.settled_stake_eur - 20.0).abs() < 1e-9);
        assert!((s.metrics.net_profit_eur - 10.0).abs() < 1e-9);
        assert!((s.metrics.expected_profit_eur - 3.0).abs() < 1e-9);
        assert!((s.metrics.roi_pct - 50.0).abs() < 1e-9);
        assert!((s.metrics.max_drawdown_eur - 10.0).abs() < 1e-9);
        assert!((s.metrics.profit_factor.unwrap() - 2.0).abs() < 1e-9);
        assert_eq!(s.equity_curve.len(), 2);
    }
}
