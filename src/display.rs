use crate::evaluation;
use crate::models::{
    DbStatsSummary, Discipline, PredictionOutcome, RacePrediction, RunnerPrediction,
};
use anyhow::{Context, Result};
use comfy_table::modifiers::UTF8_ROUND_CORNERS;
use comfy_table::presets::UTF8_FULL;
use comfy_table::{Cell, CellAlignment, ContentArrangement, Table};
use std::path::Path;

pub fn print_predictions(races: &[RacePrediction]) {
    if races.is_empty() {
        println!("Nessuna corsa trovata per i filtri selezionati.");
        return;
    }

    for rp in races {
        let scope_tag = if rp.is_foreign { "EST" } else { "ITA" };
        let tqq_tag = if rp.is_tqq { " [TQQ]" } else { "" };
        let res_tag = if rp.has_result { " [CONCLUSA]" } else { "" };
        let dist = rp
            .distance_m
            .map(|d| format!("{d}m"))
            .unwrap_or_else(|| "n/d".into());
        let prize = rp
            .prize_eur
            .map(|p| format!("€{:.0}", p))
            .unwrap_or_else(|| "n/d".into());
        let going = rp.going.as_deref().unwrap_or("n/d");
        let cat = rp.race_category.as_deref().unwrap_or("-");

        println!();
        println!(
            "=== {} {} [{}] | Corsa {} ({}) | {}{}{} ===",
            rp.track_name,
            rp.discipline.label().to_uppercase(),
            scope_tag,
            rp.race_number,
            rp.scheduled_time,
            rp.race_name,
            tqq_tag,
            res_tag
        );
        println!(
            "Data: {} | Cat: {} | Dist: {} | Premio: {} | Terreno: {} | Attivi: {} (Piazz. top {}) | Peso mercato: {:.0}%",
            rp.meeting_date,
            cat,
            dist,
            prize,
            going,
            rp.active_runners,
            rp.place_slots,
            rp.market_weight_used * 100.0
        );

        let mut table = Table::new();
        table
            .load_preset(UTF8_FULL)
            .apply_modifier(UTF8_ROUND_CORNERS)
            .set_content_arrangement(ContentArrangement::Dynamic);

        let metric_hdr = if rp.discipline == Discipline::Trotto {
            "km/s"
        } else {
            "Rat"
        };

        table.set_header(vec![
            "Arr",
            "#",
            "Cavallo",
            "Forma",
            "Guida/Fantino",
            metric_hdr,
            "P(Stat)",
            "P(Mkt)",
            "P(Fin)",
            "P(Piaz)",
            "Q.Fair",
            "Q.SNAI",
            "Edge%",
        ]);

        for p in &rp.predictions {
            let arr_cell = p
                .actual_finish
                .as_deref()
                .map(|a| if a.parse::<u32>().is_ok() { format!("{a}°") } else { a.to_string() })
                .unwrap_or_else(|| "-".into());
            let num_cell = if p.is_scratched {
                "RT".to_string()
            } else {
                match (p.saddle_number, p.draw_stall) {
                    (Some(s), Some(st)) if rp.discipline == Discipline::Galoppo => {
                        format!("{s}({st})")
                    }
                    (Some(s), _) => s.to_string(),
                    _ => "-".to_string(),
                }
            };

            let name = if p.is_scratched {
                format!("{} [RITIRATO]", p.horse_name)
            } else {
                p.horse_name.clone()
            };

            let form = p.recent_form_code.as_deref().unwrap_or("-");
            let jockey = p
                .driver_jockey_name
                .as_deref()
                .map(|s| shorten(s, 18))
                .unwrap_or_else(|| "-".into());

            let metric_val = if rp.discipline == Discipline::Trotto {
                p.features
                    .est_km_sec
                    .map(format_km_time)
                    .unwrap_or_else(|| "-".into())
            } else {
                p.features
                    .eff_rating
                    .map(|r| format!("{r:.0}"))
                    .or_else(|| p.rating_current.map(|r| format!("{r:.0}")))
                    .unwrap_or_else(|| "-".into())
            };

            if p.is_scratched {
                table.add_row(vec![
                    Cell::new("RT"),
                    Cell::new(num_cell),
                    Cell::new(name),
                    Cell::new(form),
                    Cell::new(jockey),
                    Cell::new("-"),
                    Cell::new("0.0%"),
                    Cell::new("-"),
                    Cell::new("0.0%"),
                    Cell::new("0.0%"),
                    Cell::new("-"),
                    Cell::new("-"),
                    Cell::new("-"),
                ]);
                continue;
            }

            table.add_row(vec![
                Cell::new(arr_cell).set_alignment(CellAlignment::Center),
                Cell::new(num_cell).set_alignment(CellAlignment::Right),
                Cell::new(name),
                Cell::new(form),
                Cell::new(jockey),
                Cell::new(metric_val).set_alignment(CellAlignment::Right),
                Cell::new(format!("{:.1}%", p.prob_win_stat * 100.0)).set_alignment(CellAlignment::Right),
                Cell::new(
                    p.prob_win_market
                        .map(|m| format!("{:.1}%", m * 100.0))
                        .unwrap_or_else(|| "-".into()),
                )
                .set_alignment(CellAlignment::Right),
                Cell::new(format!("{:.1}%", p.prob_win_final * 100.0)).set_alignment(CellAlignment::Right),
                Cell::new(format!("{:.1}%", p.prob_place_final * 100.0)).set_alignment(CellAlignment::Right),
                Cell::new(
                    p.fair_odds_final
                        .map(|q| format!("{q:.2}"))
                        .unwrap_or_else(|| "-".into()),
                )
                .set_alignment(CellAlignment::Right),
                Cell::new(
                    p.odds_current
                        .map(|q| format!("{q:.2}"))
                        .unwrap_or_else(|| "-".into()),
                )
                .set_alignment(CellAlignment::Right),
                Cell::new(
                    p.value_edge_pct
                        .map(|e| format!("{e:+.1}%"))
                        .unwrap_or_else(|| "-".into()),
                )
                .set_alignment(CellAlignment::Right),
            ]);
        }

        println!("{table}");
    }

    print_daily_highlights(races);
    print_results_vs_predictions(races);
}

pub fn print_results_vs_predictions(races: &[RacePrediction]) {
    let ev = evaluation::evaluate_predictions(races);

    println!("\n=== Riepilogo Pronostici vs Risultati Reali ===");
    let mut sum_t = Table::new();
    sum_t
        .load_preset(UTF8_FULL)
        .apply_modifier(UTF8_ROUND_CORNERS)
        .set_header(vec![
            "Segmento",
            "Concluse / Tot",
            "Top-1 Vinc.",
            "Top-3 Vinc.",
            "Top-1 Piaz.",
            "Brier",
            "ROI €1 Top-1",
        ]);

    for g in [&ev.total, &ev.italia, &ev.estero, &ev.trotto, &ev.galoppo] {
        if g.total_races == 0 {
            continue;
        }
        let brier = g
            .mean_brier_score()
            .map(|b| format!("{b:.4}"))
            .unwrap_or_else(|| "-".into());
        let roi = g
            .top1_roi_pct()
            .map(|r| format!("{:+.1}% (€{:+.2})", r, g.top1_roi_profit_eur))
            .unwrap_or_else(|| "-".into());
        sum_t.add_row(vec![
            Cell::new(&g.label),
            Cell::new(format!("{}/{}", g.completed_races, g.total_races)),
            Cell::new(format!("{}/{} ({:.1}%)", g.top1_wins, g.completed_races, g.top1_win_pct())),
            Cell::new(format!("{}/{} ({:.1}%)", g.top3_wins, g.completed_races, g.top3_win_pct())),
            Cell::new(format!("{}/{} ({:.1}%)", g.top1_placed, g.completed_races, g.top1_place_pct())),
            Cell::new(brier),
            Cell::new(roi),
        ]);
    }
    println!("{sum_t}");

    if !ev.comparisons.is_empty() {
        println!("\n--- Confronto Corsa per Corsa (prime 30) ---");
        let mut ct = Table::new();
        ct.load_preset(UTF8_FULL)
            .apply_modifier(UTF8_ROUND_CORNERS)
            .set_header(vec![
                "Ora",
                "Ippodromo",
                "Amb",
                "Disc",
                "C",
                "1° Pronosticato (P%)",
                "Arr.Fav",
                "Vincitore Reale",
                "Rank",
                "Quota",
                "Esito",
            ]);
        for c in ev.comparisons.iter().take(30) {
            let esito = match c.outcome {
                PredictionOutcome::HitTop1 => "TOP-1",
                PredictionOutcome::HitTop3 => "TOP-3",
                PredictionOutcome::Miss => "MISS",
            };
            ct.add_row(vec![
                Cell::new(&c.scheduled_time),
                Cell::new(shorten(&c.track_name, 16)),
                Cell::new(if c.is_foreign { "EST" } else { "ITA" }),
                Cell::new(c.discipline.short_label()),
                Cell::new(c.race_number.to_string()),
                Cell::new(format!("{} ({:.0}%)", shorten(&c.fav_horse_name, 16), c.fav_prob_pct)),
                Cell::new(&c.fav_actual_finish),
                Cell::new(shorten(&c.winner_horse_name, 18)),
                Cell::new(c.winner_pred_rank.map(|r| format!("#{r}")).unwrap_or_else(|| "-".into())),
                Cell::new(c.winner_payout.map(|q| format!("{q:.2}")).unwrap_or_else(|| "-".into())),
                Cell::new(esito),
            ]);
        }
        println!("{ct}");
    }
}

fn print_daily_highlights(races: &[RacePrediction]) {
    let mut favorites: Vec<&RunnerPrediction> = Vec::new();
    let mut value_picks: Vec<&RunnerPrediction> = Vec::new();

    for rp in races {
        if rp.active_runners < 3 {
            continue;
        }
        if let Some(fav) = rp
            .predictions
            .iter()
            .find(|p| !p.is_scratched && p.rank_in_race == Some(1))
        {
            favorites.push(fav);
        }
        for p in &rp.predictions {
            if !p.is_scratched
                && p.features.history_runs_used >= 2
                && p.prob_win_stat >= 0.12
                && p.value_edge_pct.unwrap_or(-999.0) >= 10.0
            {
                value_picks.push(p);
            }
        }
    }

    favorites.sort_by(|a, b| {
        b.prob_win_final
            .partial_cmp(&a.prob_win_final)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    value_picks.sort_by(|a, b| {
        b.value_edge_pct
            .unwrap_or(-999.0)
            .partial_cmp(&a.value_edge_pct.unwrap_or(-999.0))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    if !favorites.is_empty() {
        println!("\n--- Top Favoriti della Giornata (Probabilità Finale) ---");
        let mut t = Table::new();
        t.load_preset(UTF8_FULL)
            .apply_modifier(UTF8_ROUND_CORNERS)
            .set_header(vec!["Ippodromo", "Corsa", "Cavallo", "P(Fin)", "P(Piaz)", "Q.SNAI", "Arr"]);
        for f in favorites.iter().take(10) {
            t.add_row(vec![
                Cell::new(&f.track_name),
                Cell::new(format!("C{} {}", f.race_number, f.scheduled_time)),
                Cell::new(&f.horse_name),
                Cell::new(format!("{:.1}%", f.prob_win_final * 100.0)),
                Cell::new(format!("{:.1}%", f.prob_place_final * 100.0)),
                Cell::new(
                    f.odds_current
                        .map(|q| format!("{q:.2}"))
                        .unwrap_or_else(|| "-".into()),
                ),
                Cell::new(f.actual_finish.as_deref().unwrap_or("-")),
            ]);
        }
        println!("{t}");
    }

    if !value_picks.is_empty() {
        println!("\n--- Segnalazioni Value (P(Stat) >= 12%, storico >= 2 corse, Edge >= +10%) ---");
        let mut t = Table::new();
        t.load_preset(UTF8_FULL)
            .apply_modifier(UTF8_ROUND_CORNERS)
            .set_header(vec![
                "Ippodromo",
                "Corsa",
                "Cavallo",
                "P(Stat)",
                "Q.Fair",
                "Q.SNAI",
                "Edge%",
                "Arr",
            ]);
        for v in value_picks.iter().take(10) {
            t.add_row(vec![
                Cell::new(&v.track_name),
                Cell::new(format!("C{} {}", v.race_number, v.scheduled_time)),
                Cell::new(&v.horse_name),
                Cell::new(format!("{:.1}%", v.prob_win_stat * 100.0)),
                Cell::new(
                    v.fair_odds_stat
                        .map(|q| format!("{q:.2}"))
                        .unwrap_or_else(|| "-".into()),
                ),
                Cell::new(
                    v.odds_current
                        .map(|q| format!("{q:.2}"))
                        .unwrap_or_else(|| "-".into()),
                ),
                Cell::new(
                    v.value_edge_pct
                        .map(|e| format!("{e:+.1}%"))
                        .unwrap_or_else(|| "-".into()),
                ),
                Cell::new(v.actual_finish.as_deref().unwrap_or("-")),
            ]);
        }
        println!("{t}");
    }
}

pub fn print_db_stats(summary: &DbStatsSummary, db_path: &Path) {
    println!("Database SQLite: {}", db_path.display());
    let mut t = Table::new();
    t.load_preset(UTF8_FULL)
        .apply_modifier(UTF8_ROUND_CORNERS)
        .set_header(vec!["Tabella", "Record"]);
    t.add_row(vec![
        "meetings",
        &format!(
            "{} (Italia: {}, Estero: {})",
            summary.meetings, summary.meetings_italia, summary.meetings_estero
        ),
    ]);
    t.add_row(vec![
        "races",
        &format!(
            "{} (Concluse: {})",
            summary.races, summary.races_completed
        ),
    ]);
    t.add_row(vec!["horses", &summary.horses.to_string()]);
    t.add_row(vec!["race_entries", &summary.race_entries.to_string()]);
    t.add_row(vec![
        "horse_stat_breakdowns",
        &summary.horse_stat_breakdowns.to_string(),
    ]);
    t.add_row(vec![
        "horse_performances",
        &summary.horse_performances.to_string(),
    ]);
    t.add_row(vec!["person_stats", &summary.person_stats.to_string()]);
    t.add_row(vec![
        "race_predictions",
        &summary.race_predictions.to_string(),
    ]);
    println!("{t}");

    if !summary.dates.is_empty() {
        println!("Date disponibili: {}", summary.dates.join(", "));
    }

    if summary.evaluated_races > 0 {
        let top1_pct = (summary.top1_win_hits as f64 / summary.evaluated_races as f64) * 100.0;
        let top3_pct = (summary.top3_win_hits as f64 / summary.evaluated_races as f64) * 100.0;
        println!(
            "\nValidazione post-corsa ({} corse con arrivo registrato):",
            summary.evaluated_races
        );
        println!(
            "  - Top-1 Favorito vincente: {}/{} ({:.1}%)",
            summary.top1_win_hits, summary.evaluated_races, top1_pct
        );
        println!(
            "  - Vincitore nei Top-3 pronosticati: {}/{} ({:.1}%)",
            summary.top3_win_hits, summary.evaluated_races, top3_pct
        );
        if let Some(bs) = summary.mean_brier_score {
            println!("  - Brier Score medio per corsa: {:.4}", bs);
        }
    } else {
        println!("\nNessun ordine d'arrivo post-corsa ancora registrato nel database per la validazione.");
    }
}

pub fn export_json(races: &[RacePrediction], path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let json = serde_json::to_string_pretty(races)?;
    std::fs::write(path, json)
        .with_context(|| format!("Impossibile scrivere JSON su {}", path.display()))?;
    Ok(())
}

pub fn export_csv(races: &[RacePrediction], path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut wtr = csv::Writer::from_path(path)
        .with_context(|| format!("Impossibile creare CSV su {}", path.display()))?;
    wtr.write_record([
        "date",
        "track_code",
        "track_name",
        "discipline",
        "is_foreign",
        "race_number",
        "scheduled_time",
        "race_name",
        "has_result",
        "rank",
        "actual_finish",
        "actual_tote_odds",
        "actual_place_payout",
        "saddle_number",
        "draw_stall",
        "is_scratched",
        "horse_id",
        "horse_name",
        "driver_jockey",
        "trainer",
        "recent_form",
        "odds_current",
        "odds_opening",
        "prob_win_stat",
        "prob_win_market",
        "prob_win_final",
        "prob_place_final",
        "place_slots",
        "fair_odds_stat",
        "fair_odds_final",
        "value_edge_pct",
        "model_score",
        "form_z",
        "speed_class_z",
        "aptitude_z",
        "connections_z",
        "history_runs_used",
    ])?;

    for rp in races {
        for p in &rp.predictions {
            wtr.write_record([
                p.race_date.as_str(),
                p.track_code.as_str(),
                p.track_name.as_str(),
                p.discipline.as_code(),
                if p.is_foreign { "1" } else { "0" },
                &p.race_number.to_string(),
                p.scheduled_time.as_str(),
                p.race_name.as_str(),
                if rp.has_result { "1" } else { "0" },
                &p.rank_in_race.map(|v| v.to_string()).unwrap_or_default(),
                p.actual_finish.as_deref().unwrap_or(""),
                &p.actual_tote_odds
                    .map(|v| format!("{v:.2}"))
                    .unwrap_or_default(),
                &p.actual_place_payout_eur
                    .map(|v| format!("{v:.2}"))
                    .unwrap_or_default(),
                &p.saddle_number.map(|v| v.to_string()).unwrap_or_default(),
                &p.draw_stall.map(|v| v.to_string()).unwrap_or_default(),
                if p.is_scratched { "1" } else { "0" },
                p.horse_id.as_str(),
                p.horse_name.as_str(),
                p.driver_jockey_name.as_deref().unwrap_or(""),
                p.trainer_name.as_deref().unwrap_or(""),
                p.recent_form_code.as_deref().unwrap_or(""),
                &p.odds_current.map(|v| format!("{v:.2}")).unwrap_or_default(),
                &p.odds_opening.map(|v| format!("{v:.2}")).unwrap_or_default(),
                &format!("{:.6}", p.prob_win_stat),
                &p.prob_win_market
                    .map(|v| format!("{v:.6}"))
                    .unwrap_or_default(),
                &format!("{:.6}", p.prob_win_final),
                &format!("{:.6}", p.prob_place_final),
                &p.place_slots.to_string(),
                &p.fair_odds_stat
                    .map(|v| format!("{v:.2}"))
                    .unwrap_or_default(),
                &p.fair_odds_final
                    .map(|v| format!("{v:.2}"))
                    .unwrap_or_default(),
                &p.value_edge_pct
                    .map(|v| format!("{v:.2}"))
                    .unwrap_or_default(),
                &format!("{:.4}", p.model_score),
                &format!("{:.4}", p.features.form_z),
                &format!("{:.4}", p.features.speed_class_z),
                &format!("{:.4}", p.features.aptitude_z),
                &format!("{:.4}", p.features.connections_z),
                &p.features.history_runs_used.to_string(),
            ])?;
        }
    }
    wtr.flush()?;
    Ok(())
}

fn format_km_time(sec: f64) -> String {
    let mins = (sec / 60.0).floor() as u32;
    let rem = sec - (mins as f64 * 60.0);
    format!("{mins}.{rem:04.1}")
}

fn shorten(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}
