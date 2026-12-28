//! Visualizzazione compatta in terminale (tabelle `comfy-table`) ed esportazione CSV/JSON.

use anyhow::Result;
use comfy_table::{presets::UTF8_FULL_CONDENSED, Table};
use ippica_contracts::{DbStatsSummary, EvaluationSummary, RacePrediction, WfoResult};
use std::path::Path;

/// Stampa il riepilogo sintetico dei pronostici di una giornata con il favorito #1 per corsa.
pub fn print_races_summary(races: &[RacePrediction], eval: &EvaluationSummary) {
    let mut table = Table::new();
    table.load_preset(UTF8_FULL_CONDENSED);
    table.set_header(["Ora", "Amb", "Ippodromo", "C#", "Favorito #1", "P.Win", "Quota", "Esito"]);
    for r in races.iter().take(40) {
        let fav = r.predictions.iter().find(|p| p.rank_in_race == Some(1));
        table.add_row([
            r.scheduled_time.as_str(),
            if r.is_foreign { "EST" } else { "ITA" },
            r.track_name.as_str(),
            &r.race_number.to_string(),
            fav.map(|f| f.horse_name.as_str()).unwrap_or("-"),
            &fav.map(|f| format!("{:.1}%", f.prob_win_final * 100.0)).unwrap_or_else(|| "-".into()),
            &fav.and_then(|f| f.odds_current.or(f.actual_tote_odds)).map(|q| format!("{q:.2}")).unwrap_or_else(|| "-".into()),
            if r.has_result { "OK" } else { "--" },
        ]);
    }
    println!("{table}");
    println!(
        "Riepilogo: {}/{} corse concluse | Fav#1 Win {:.1}% | Top3 {:.1}% | Brier {}",
        eval.total.completed_races,
        eval.total.total_races,
        eval.total.top1_win_pct(),
        eval.total.top3_win_pct(),
        eval.total.mean_brier_score().map(|v| format!("{v:.3}")).unwrap_or_else(|| "-".into())
    );
}

/// Stampa il riepilogo globale del database SQLite.
pub fn print_db_stats(s: &DbStatsSummary) {
    println!("=== Stato Database SQLite ===");
    println!("Riunioni: {} (Italia: {}, Estero: {})", s.meetings, s.meetings_italia, s.meetings_estero);
    println!("Corse: {} (Concluse: {}) | Partenti: {}", s.races, s.races_completed, s.race_entries);
    println!("Cavalli: {} | Breakdown: {} | Prestazioni: {} | PersonStats: {}", s.horses, s.horse_stat_breakdowns, s.horse_performances, s.person_stats);
    println!("Pronostici salvati: {} | Valutate: {} (Top1: {}, Top3: {})", s.race_predictions, s.evaluated_races, s.top1_win_hits, s.top3_win_hits);
}

/// Stampa i risultati completi e la tabella dei fold di una simulazione Walk-Forward Optimization.
pub fn print_wfo_report(res: &WfoResult) {
    let m = &res.metrics;
    println!("=== Walk-Forward Optimization ===");
    if !res.compute_device.is_empty() {
        println!("Motore: {}", res.compute_device);
    }
    println!("Dati: {} / {} | Finestra oggi ({}): Backtest [{} / {}] -> Previsione [{} / {}]",
        res.data_start_date.as_deref().unwrap_or("-"),
        res.data_end_date.as_deref().unwrap_or("-"),
        res.config.today_date,
        res.today_backtest_start, res.today_backtest_end,
        res.today_prediction_start, res.today_prediction_end
    );
    let delta = m.net_profit_eur - m.expected_profit_eur;
    println!(
        "Profitto Reale: {:+.2} € (ROI {:+.2}%) | Profitto Atteso (EV): {:+.2} € (ROI {:+.2}%) | Scostamento (R-A): {:+.2} € | Bets: {}/{} (WR {:.1}%)",
        m.net_profit_eur, m.roi_pct, m.expected_profit_eur, m.expected_roi_pct, delta, m.total_wins, m.total_bets, m.win_rate_pct
    );
    println!("Profit Factor: {} | Sharpe: {} | Sortino: {} | Max DD: -{:.2} € ({:.1}%) | Calmar: {}",
        m.profit_factor.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into()),
        m.sharpe_annualized.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into()),
        m.sortino_annualized.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into()),
        m.max_drawdown_eur, m.max_drawdown_pct,
        m.calmar_ratio.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into()),
    );
    let active_trks = res.recommended_today_params.track_models.values().filter(|t| t.skill_passed).count();
    let total_trks = res.recommended_today_params.track_models.len();
    let real_pay_note = if res.config.bet_market == ippica_contracts::BetMarketKind::Place && res.config.only_real_place_payouts {
        " | SoloPayReali: ON"
    } else {
        ""
    };
    println!(
        "Mercato: {} | Staking: {} | Slope Q: {:.1} | MinFit: {} | MaxP: {:.0}% | MaxEdge: {:.0}% | Gate Skill: {} | Blacklist OOS: {}{real_pay_note} | Ipp. attivi: {active_trks}/{total_trks}",
        res.config.bet_market.label(),
        res.config.staking_mode.label(),
        res.config.edge_odds_slope,
        res.config.min_fit_races,
        res.config.max_prob_pct,
        res.config.max_edge_pct,
        if res.config.enable_skill_gate { "ON" } else { "OFF" },
        if res.config.enable_causal_blacklist { "ON" } else { "OFF" },
    );
    println!("Expectancy/Bet: {:+.2} € | Shape R²: {:+.2} | Ippodromi totali: {} | Streak W/L: {}/{} | OOS Brier: {} | OOS LogLoss: {}",
        m.expectancy_per_bet_eur, m.equity_shape_score,
        total_trks,
        m.max_win_streak, m.max_loss_streak,
        m.oos_brier_score.map(|v| format!("{v:.4}")).unwrap_or_else(|| "-".into()),
        m.oos_log_loss.map(|v| format!("{v:.4}")).unwrap_or_else(|| "-".into()),
    );

    if !res.segment_summaries.is_empty() {
        println!("\n=== Statistiche per Disciplina & Paese (OOS) ===");
        let mut st = Table::new();
        st.load_preset(UTF8_FULL_CONDENSED);
        st.set_header(["Paese", "Disc.", "Modello", "Train/Test", "Win/Bets", "EV €", "Reale €", "ROI R/A", "Max DD", "Shape R²", "Brier"]);
        for s in &res.segment_summaries {
            let mdl = if s.model_label.is_empty() {
                if s.has_dedicated_model { "Dedicato" } else { "Fallback" }
            } else {
                s.model_label.as_str()
            };
            st.add_row([
                s.country.clone(),
                s.discipline.label().to_string(),
                mdl.to_string(),
                format!("{}/{}", s.train_races, s.test_races),
                format!("{}/{}", s.wins, s.bets),
                format!("{:+.2}", s.expected_profit_eur),
                format!("{:+.2}", s.profit_eur),
                format!("{:+.1}/{:+.1}%", s.roi_pct, s.expected_roi_pct),
                format!("-{:.2}", s.max_drawdown_eur),
                format!("{:+.2}", s.equity_shape_score),
                format!("{:.3}", s.oos_brier),
            ]);
        }
        println!("{st}");

        let mut all_tracks: Vec<_> = res.segment_summaries.iter().flat_map(|s| s.tracks.iter()).collect();
        all_tracks.sort_by(|a, b| {
            b.bets.cmp(&a.bets)
                .then_with(|| b.profit_eur.partial_cmp(&a.profit_eur).unwrap_or(std::cmp::Ordering::Equal))
        });
        if !all_tracks.is_empty() {
            println!("\n=== Top 12 Ippodromi per Puntate (OOS) ===");
            let mut tt = Table::new();
            tt.load_preset(UTF8_FULL_CONDENSED);
            tt.set_header(["Ippodromo", "Paese", "Disc.", "Modello", "Win/Bets", "EV €", "Reale €", "ROI R/A", "Shape R²", "Brier"]);
            for t in all_tracks.into_iter().take(12) {
                tt.add_row([
                    t.track_name.clone().unwrap_or_else(|| t.track_code.clone().unwrap_or_default()),
                    t.country.clone(),
                    t.discipline.short_label().to_string(),
                    t.model_label.clone(),
                    format!("{}/{}", t.wins, t.bets),
                    format!("{:+.2}", t.expected_profit_eur),
                    format!("{:+.2}", t.profit_eur),
                    format!("{:+.1}/{:+.1}%", t.roi_pct, t.expected_roi_pct),
                    format!("{:+.2}", t.equity_shape_score),
                    format!("{:.3}", t.oos_brier),
                ]);
            }
            println!("{tt}");
        }
    }

    let mut table = Table::new();
    table.load_preset(UTF8_FULL_CONDENSED);
    table.set_header(["Fold", "Backtest", "Previsione OOS", "Gare", "Win/Bets", "Atteso EV", "Reale", "ROI R/A", "Shape", "Brier"]);
    for f in &res.folds {
        table.add_row([
            if f.is_today_window { format!("#{} *", f.fold_index + 1) } else { format!("#{}", f.fold_index + 1) },
            format!("{} / {}", f.train_start, f.train_end),
            format!("{} / {}", f.test_start, f.test_end),
            f.test_races.to_string(),
            format!("{}/{}", f.wins, f.bets),
            format!("{:+.2} €", f.expected_profit_eur),
            format!("{:+.2} €", f.profit_eur),
            format!("{:+.1}/{:+.1}%", f.roi_pct, f.expected_roi_pct),
            format!("{:+.2}", f.equity_shape_score),
            format!("{:.3}", f.oos_brier),
        ]);
    }
    println!("{table}");
}

/// Esporta i pronostici della giornata in formato CSV piatto.
pub fn export_csv(path: &Path, races: &[RacePrediction]) -> Result<()> {
    let mut wtr = csv::Writer::from_path(path)?;
    wtr.write_record(["date", "track", "discipline", "race_no", "horse", "rank", "prob_win", "prob_place", "odds", "edge_pct", "actual"])?;
    for r in races {
        for p in &r.predictions {
            wtr.write_record([
                &r.meeting_date,
                &r.track_name,
                r.discipline.as_code(),
                &r.race_number.to_string(),
                &p.horse_name,
                &p.rank_in_race.map(|v| v.to_string()).unwrap_or_default(),
                &format!("{:.4}", p.prob_win_final),
                &format!("{:.4}", p.prob_place_final),
                &p.odds_current.or(p.actual_tote_odds).map(|q| format!("{q:.2}")).unwrap_or_default(),
                &p.value_edge_pct.map(|e| format!("{e:.2}")).unwrap_or_default(),
                p.actual_finish.as_deref().unwrap_or(""),
            ])?;
        }
    }
    wtr.flush()?;
    Ok(())
}

/// Esporta i pronostici della giornata in formato JSON leggibile.
pub fn export_json(path: &Path, races: &[RacePrediction]) -> Result<()> {
    let data = serde_json::to_string_pretty(races)?;
    std::fs::write(path, data)?;
    Ok(())
}
