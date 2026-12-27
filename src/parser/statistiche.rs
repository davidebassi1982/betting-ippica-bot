use crate::models::{Discipline, PersonStatRow, PersonStatsBundle};
use crate::parser::utils::{element_text, parse_it_i64, parse_it_number};
use anyhow::Result;
use scraper::{Html, Selector};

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
    let mut has_totale = false;

    for (t_idx, table) in doc.select(&table_sel).enumerate() {
        if display_name.is_none() {
            if let Some(cap) = table.select(&caption_sel).next() {
                let c = element_text(&cap);
                if !c.is_empty() {
                    display_name = Some(c);
                }
            }
        }

        let headers: Vec<String> = table
            .select(&th_sel)
            .map(|h| element_text(&h).to_ascii_lowercase())
            .collect();
        if headers.len() < 3 {
            continue;
        }
        // Ignora "Corse da Disputare"
        if headers[0].contains("disputare") || headers[1].contains("data") {
            continue;
        }
        if !headers.iter().any(|h| h.contains("disputate"))
            || !headers.iter().any(|h| h.contains("vinte"))
        {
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
            // Salta tabelle secondarie ridondanti (mesi, proprietari, cavalli, rilievo)
            continue;
        };

        let mut first_table_sum = (0i64, 0i64, 0i64, 0.0f64);
        let mut first_table_has_totale = false;

        for tr in table.select(&tr_sel) {
            if tr.select(&btn_sel).next().is_some() {
                continue;
            }
            let tds: Vec<_> = tr.select(&td_sel).collect();
            if tds.len() < 4 {
                continue;
            }
            let bucket = element_text(&tds[0]);
            if bucket.is_empty() {
                continue;
            }

            let mut runs = None;
            let mut wins = None;
            let mut placed = None;
            let mut earnings = None;
            let mut win_rate_pct = None;
            let mut gp_1eur = None;

            for (i, td) in tds.iter().enumerate().skip(1) {
                let val_txt = element_text(td);
                let label = td
                    .value()
                    .attr("data-label")
                    .unwrap_or("")
                    .trim()
                    .to_ascii_lowercase();
                if label.contains("disputate") && !label.contains("vinte") {
                    runs = parse_it_i64(&val_txt);
                } else if label == "vinte" {
                    wins = parse_it_i64(&val_txt);
                } else if label.contains("piazzate") {
                    placed = parse_it_i64(&val_txt);
                } else if label.contains("somme") {
                    earnings = parse_it_number(&val_txt);
                } else if label.contains("vinte/disputate") {
                    win_rate_pct = parse_it_number(&val_txt);
                } else if label.contains("g/p") {
                    gp_1eur = parse_it_number(&val_txt);
                } else {
                    // Fallback posizionale
                    match i {
                        1 => runs = runs.or_else(|| parse_it_i64(&val_txt)),
                        2 => wins = wins.or_else(|| parse_it_i64(&val_txt)),
                        3 => placed = placed.or_else(|| parse_it_i64(&val_txt)),
                        4 => earnings = earnings.or_else(|| parse_it_number(&val_txt)),
                        5 => win_rate_pct = win_rate_pct.or_else(|| parse_it_number(&val_txt)),
                        6 => gp_1eur = gp_1eur.or_else(|| parse_it_number(&val_txt)),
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
                win_rate_pct,
                gp_1eur,
            };

            if t_idx == 0 {
                if bucket.eq_ignore_ascii_case("totale") {
                    first_table_has_totale = true;
                    has_totale = true;
                    rows.push(PersonStatRow {
                        dimension: "totale".to_string(),
                        bucket: "Totale".to_string(),
                        ..row.clone()
                    });
                } else {
                    first_table_sum.0 += row.runs;
                    first_table_sum.1 += row.wins;
                    first_table_sum.2 += row.placed;
                    first_table_sum.3 += row.earnings_eur;
                }
            }

            rows.push(row);
        }

        if t_idx == 0 && !first_table_has_totale && first_table_sum.0 > 0 {
            has_totale = true;
            let wr = (first_table_sum.1 as f64 / first_table_sum.0 as f64) * 100.0;
            rows.push(PersonStatRow {
                dimension: "totale".to_string(),
                bucket: "Totale".to_string(),
                runs: first_table_sum.0,
                wins: first_table_sum.1,
                placed: first_table_sum.2,
                earnings_eur: first_table_sum.3,
                win_rate_pct: Some(wr),
                gp_1eur: None,
            });
        }
    }

    let _ = has_totale;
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

    #[test]
    fn test_parse_statistiche_page() {
        let html = r#"
        <html><body>
          <table class="table-statistiche">
            <caption>Statistiche driver De Filippis Giuseppe</caption>
            <thead>
              <tr><th>Partenza</th><th>Disputate</th><th>Vinte</th><th>Piazzate</th><th>Somme Vinte</th><th>Vinte/Disputate</th><th>G/P (€1)</th></tr>
            </thead>
            <tbody>
              <tr>
                <td data-label="Partenza">Autostart</td>
                <td data-label="Disputate">512</td>
                <td data-label="Vinte">74</td>
                <td data-label="Piazzate">128</td>
                <td data-label="Somme Vinte">€18.551,60</td>
                <td data-label="Vinte/Disputate">14,45%</td>
                <td data-label="G/P (€1)">-€96,34</td>
              </tr>
              <tr>
                <td data-label="Partenza">Totale</td>
                <td data-label="Disputate">577</td>
                <td data-label="Vinte">85</td>
                <td data-label="Piazzate">142</td>
                <td data-label="Somme Vinte">€21.871,35</td>
                <td data-label="Vinte/Disputate">14,73%</td>
                <td data-label="G/P (€1)">-€95,56</td>
              </tr>
            </tbody>
          </table>
          <table class="table-statistiche">
            <thead>
              <tr><th>Ippodromi</th><th>Disputate</th><th>Vinte</th><th>Piazzate</th><th>Somme Vinte</th><th>Vinte/Disputate</th><th>G/P (€1)</th></tr>
            </thead>
            <tbody>
              <tr>
                <td data-label="Ippodromi">Roma</td>
                <td data-label="Disputate">40</td>
                <td data-label="Vinte">8</td>
                <td data-label="Piazzate">11</td>
                <td data-label="Somme Vinte">€2.100,00</td>
                <td data-label="Vinte/Disputate">20,00%</td>
                <td data-label="G/P (€1)">€3,20</td>
              </tr>
              <tr><td colspan="7"><button>Mostra i dati completi</button></td></tr>
            </tbody>
          </table>
          <table class="table-statistiche">
            <thead><tr><th>Corse da Disputare</th><th>Data</th><th>Cavallo</th></tr></thead>
            <tbody><tr><td>1) Roma</td><td>28 Dic 26</td><td>TEST</td></tr></tbody>
          </table>
        </body></html>"#;

        let bundle =
            parse_statistiche_page(html, "driver", Discipline::Trotto, "de+filippis+giuseppe")
                .unwrap();
        assert_eq!(
            bundle.display_name.as_deref(),
            Some("Statistiche driver De Filippis Giuseppe")
        );
        let tot = bundle
            .rows
            .iter()
            .find(|r| r.dimension == "totale" && r.bucket == "Totale")
            .expect("riga totale mancante");
        assert_eq!(tot.runs, 577);
        assert_eq!(tot.wins, 85);
        assert_eq!(tot.placed, 142);
        assert_eq!(tot.earnings_eur, 21871.35);
        assert_eq!(tot.gp_1eur, Some(-95.56));

        let roma = bundle
            .rows
            .iter()
            .find(|r| r.dimension == "ippodromo" && r.bucket == "Roma")
            .expect("riga Roma mancante");
        assert_eq!(roma.wins, 8);
    }
}
