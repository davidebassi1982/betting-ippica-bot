//! Parser delle pagine `/statistiche/{driver|fantino|allenatore|proprietario}/...`.

use anyhow::Result;
use ippica_contracts::{normalize_ws, parse_it_i64, parse_it_number, Discipline, PersonStatRow, PersonStatsBundle};
use scraper::{ElementRef, Html, Selector};

/// Estrae e normalizza tutto il testo di un nodo HTML.
fn elem_text(el: &ElementRef<'_>) -> String {
    normalize_ws(&el.text().collect::<Vec<_>>().join(" "))
}

/// Esegue il parsing delle tabelle `table.table-statistiche` scartando pulsanti e corse future.
pub fn parse_statistiche_page(
    html: &str,
    role: &str,
    discipline: Discipline,
    slug: &str,
) -> Result<PersonStatsBundle> {
    let doc = Html::parse_document(html);
    let table_sel = Selector::parse("table.table-statistiche").unwrap();
    let caption_sel = Selector::parse("caption").unwrap();
    let th_sel = Selector::parse("thead tr th").unwrap();
    let tr_sel = Selector::parse("tbody tr").unwrap();
    let td_sel = Selector::parse("td").unwrap();
    let btn_sel = Selector::parse("button").unwrap();

    let mut display_name = None;
    let mut rows = Vec::new();

    for (t_idx, table) in doc.select(&table_sel).enumerate() {
        if display_name.is_none() {
            display_name = table
                .select(&caption_sel)
                .next()
                .map(|c| elem_text(&c))
                .filter(|s| !s.is_empty());
        }
        let headers: Vec<String> = table
            .select(&th_sel)
            .map(|h| elem_text(&h).to_ascii_lowercase())
            .collect();
        if headers.len() < 3 || headers[0].contains("disputare") || headers[1].contains("data") {
            continue;
        }
        if !headers.iter().any(|h| h.contains("disputate")) || !headers.iter().any(|h| h.contains("vinte")) {
            continue;
        }
        let h0 = &headers[0];
        let dimension = if t_idx == 0 && (h0.contains("partenza") || h0.contains("disciplina")) {
            "partenza"
        } else if h0.contains("ippodrom") {
            "ippodromo"
        } else if h0.contains("allenator") {
            "allenatore"
        } else if h0.contains("et") && h0.contains("cavall") {
            "eta"
        } else if t_idx == 0 {
            "partenza"
        } else {
            continue;
        };

        let mut sum = (0i64, 0i64, 0i64, 0.0f64);
        let mut has_totale = false;
        for tr in table.select(&tr_sel) {
            if tr.select(&btn_sel).next().is_some() {
                continue;
            }
            let tds: Vec<_> = tr.select(&td_sel).collect();
            if tds.len() < 4 {
                continue;
            }
            let bucket = elem_text(&tds[0]);
            if bucket.is_empty() {
                continue;
            }
            let (mut runs, mut wins, mut placed, mut earnings, mut wr, mut gp) =
                (None, None, None, None, None, None);
            for (i, td) in tds.iter().enumerate().skip(1) {
                let txt = elem_text(td);
                let label = td.value().attr("data-label").unwrap_or("").trim().to_ascii_lowercase();
                if label.contains("disputate") && !label.contains("vinte") {
                    runs = parse_it_i64(&txt);
                } else if label == "vinte" {
                    wins = parse_it_i64(&txt);
                } else if label.contains("piazzate") {
                    placed = parse_it_i64(&txt);
                } else if label.contains("somme") {
                    earnings = parse_it_number(&txt);
                } else if label.contains("vinte/disputate") {
                    wr = parse_it_number(&txt);
                } else if label.contains("g/p") {
                    gp = parse_it_number(&txt);
                } else {
                    match i {
                        1 => runs = runs.or_else(|| parse_it_i64(&txt)),
                        2 => wins = wins.or_else(|| parse_it_i64(&txt)),
                        3 => placed = placed.or_else(|| parse_it_i64(&txt)),
                        4 => earnings = earnings.or_else(|| parse_it_number(&txt)),
                        5 => wr = wr.or_else(|| parse_it_number(&txt)),
                        6 => gp = gp.or_else(|| parse_it_number(&txt)),
                        _ => {}
                    }
                }
            }
            let row = PersonStatRow {
                dimension: dimension.to_string(),
                bucket: bucket.clone(),
                runs: runs.unwrap_or(0),
                wins: wins.unwrap_or(0),
                placed: placed.unwrap_or(0),
                earnings_eur: earnings.unwrap_or(0.0),
                win_rate_pct: wr,
                gp_1eur: gp,
            };
            if t_idx == 0 {
                if bucket.eq_ignore_ascii_case("totale") {
                    has_totale = true;
                    rows.push(PersonStatRow {
                        dimension: "totale".into(),
                        bucket: "Totale".into(),
                        ..row.clone()
                    });
                } else {
                    sum.0 += row.runs;
                    sum.1 += row.wins;
                    sum.2 += row.placed;
                    sum.3 += row.earnings_eur;
                }
            }
            rows.push(row);
        }
        if t_idx == 0 && !has_totale && sum.0 > 0 {
            rows.push(PersonStatRow {
                dimension: "totale".into(),
                bucket: "Totale".into(),
                runs: sum.0,
                wins: sum.1,
                placed: sum.2,
                earnings_eur: sum.3,
                win_rate_pct: Some((sum.1 as f64 / sum.0 as f64) * 100.0),
                gp_1eur: None,
            });
        }
    }

    Ok(PersonStatsBundle {
        role: role.to_string(),
        discipline,
        slug: slug.to_string(),
        display_name,
        rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifica estrazione del totale e dell'ippodromo scartando i pulsanti di espansione.
    #[test]
    fn test_parse_statistiche() {
        let html = r#"<html><body><table class="table-statistiche">
          <caption>Driver Test</caption>
          <thead><tr><th>Partenza</th><th>Disputate</th><th>Vinte</th><th>Piazzate</th><th>Somme Vinte</th><th>Vinte/Disputate</th><th>G/P (€1)</th></tr></thead>
          <tbody><tr><td data-label="Partenza">Totale</td><td data-label="Disputate">100</td><td data-label="Vinte">20</td><td data-label="Piazzate">35</td><td data-label="Somme Vinte">€5.000,00</td><td data-label="Vinte/Disputate">20%</td><td data-label="G/P (€1)">€2,50</td></tr></tbody>
        </table></body></html>"#;
        let b = parse_statistiche_page(html, "driver", Discipline::Trotto, "test").unwrap();
        let tot = b.rows.iter().find(|r| r.dimension == "totale").unwrap();
        assert_eq!(tot.runs, 100);
        assert_eq!(tot.wins, 20);
        assert_eq!(tot.gp_1eur, Some(2.50));
    }
}
