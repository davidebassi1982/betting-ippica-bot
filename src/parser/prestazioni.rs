use crate::models::{
    Discipline, HorseDetails, HorsePrestazioniBundle, PastPerformanceRow, StatBreakdownRow,
};
use crate::parser::utils::{
    element_text, normalize_ws, parse_it_i64, parse_it_number, parse_it_short_date,
    parse_trotto_km_time_sec, strip_role_prefix,
};
use anyhow::Result;
use regex::Regex;
use scraper::{Html, Selector};
use std::sync::OnceLock;

pub fn parse_prestazioni_page(
    html: &str,
    horse_id: &str,
    discipline: Discipline,
) -> Result<HorsePrestazioniBundle> {
    let doc = Html::parse_document(html);

    let info_sel = Selector::parse("#info-desc-corsa").unwrap();
    let span_title_sel = Selector::parse("span[title]").unwrap();
    let em_cat_sel = Selector::parse("em[title='tipo corsa']").unwrap();
    let track_type_sel = Selector::parse("span[title='tipo pista']").unwrap();
    let going_sel = Selector::parse("span[title='terreno']").unwrap();

    let mut race_going = None;
    let mut race_category = None;
    let mut race_track_type = None;
    let mut race_specialty = None;

    if let Some(info) = doc.select(&info_sel).next() {
        race_going = info
            .select(&going_sel)
            .next()
            .map(|e| element_text(&e))
            .filter(|s| !s.is_empty());
        race_category = info
            .select(&em_cat_sel)
            .next()
            .map(|e| element_text(&e))
            .filter(|s| !s.is_empty());
        race_track_type = info
            .select(&track_type_sel)
            .next()
            .map(|e| element_text(&e))
            .filter(|s| !s.is_empty());
        // PITFALL: SNAI usa NFD "specialita\u{0300}", quindi controlliamo starts_with("specialit")
        for sp in info.select(&span_title_sel) {
            if sp
                .value()
                .attr("title")
                .map(|t| t.to_ascii_lowercase().starts_with("specialit"))
                .unwrap_or(false)
            {
                let t = element_text(&sp);
                if !t.is_empty() {
                    race_specialty = Some(t);
                    break;
                }
            }
        }
    }

    // Nome e nazione dal <select title="Scelta cavallo">
    let opt_sel = Selector::parse("select[title='Scelta cavallo'] option[selected]").unwrap();
    static OPT_RE: OnceLock<Regex> = OnceLock::new();
    let opt_re = OPT_RE.get_or_init(|| Regex::new(r"^(.+?)\s*\(([A-Z]{2,4})\)\s*$").unwrap());

    let mut name = None;
    let mut country = None;
    if let Some(opt) = doc.select(&opt_sel).next() {
        let opt_txt = element_text(&opt);
        if let Some(c) = opt_re.captures(&opt_txt) {
            name = Some(normalize_ws(&c[1]));
            country = Some(c[2].to_string());
        } else if !opt_txt.is_empty() {
            name = Some(opt_txt);
        }
    }

    let sire_sel = Selector::parse("strong[title='padre del cavallo']").unwrap();
    let dam_sel = Selector::parse("strong[title='madre del cavallo']").unwrap();
    let msg_sel = Selector::parse(".message-prestazioni").unwrap();
    let p_sel = Selector::parse("p").unwrap();

    let sire = doc
        .select(&sire_sel)
        .next()
        .map(|e| element_text(&e))
        .filter(|s| !s.is_empty());
    let dam = doc
        .select(&dam_sel)
        .next()
        .map(|e| element_text(&e))
        .filter(|s| !s.is_empty());

    let mut breeder = None;
    let mut rating_current = None;
    static RATING_RE: OnceLock<Regex> = OnceLock::new();
    let rating_re = RATING_RE.get_or_init(|| Regex::new(r"(?i)Rating\s+(\d+(?:[.,]\d+)?)").unwrap());

    if let Some(card) = doc.select(&msg_sel).next() {
        for p in card.select(&p_sel) {
            let txt = element_text(&p);
            if let Some(rest) = txt.strip_prefix("Allevatore") {
                let b = rest.trim();
                if !b.is_empty() {
                    breeder = Some(b.to_string());
                }
            }
            if rating_current.is_none() {
                if let Some(c) = rating_re.captures(&txt) {
                    rating_current = parse_it_number(&c[1]);
                }
            }
        }
    }

    // Parsing tabelle riassuntive
    let table_sel = Selector::parse("table").unwrap();
    let thead_th_sel = Selector::parse("thead tr th").unwrap();
    let tbody_tr_sel = Selector::parse("tbody tr").unwrap();
    let th_sel = Selector::parse("th").unwrap();
    let td_sel = Selector::parse("td").unwrap();

    let mut breakdowns = Vec::new();
    let mut career_runs = 0i64;
    let mut career_wins = 0i64;
    let mut career_seconds = 0i64;
    let mut career_thirds = 0i64;
    let mut career_earnings_eur = 0.0f64;
    let mut rec_1600_sec = None;
    let mut rec_2000_sec = None;

    for table in doc.select(&table_sel) {
        let headers: Vec<String> = table
            .select(&thead_th_sel)
            .map(|h| element_text(&h).to_ascii_lowercase())
            .collect();
        let Some(first_hdr) = headers.first() else {
            continue;
        };

        if first_hdr.contains("partenza") && discipline == Discipline::Trotto {
            for tr in table.select(&tbody_tr_sel) {
                let Some(bucket) = tr.select(&th_sel).next().map(|e| element_text(&e)) else {
                    continue;
                };
                let tds: Vec<String> = tr.select(&td_sel).map(|e| element_text(&e)).collect();
                if tds.len() >= 8 {
                    breakdowns.push(StatBreakdownRow {
                        dimension: "partenza_1600".into(),
                        bucket: bucket.clone(),
                        runs: parse_it_i64(&tds[0]).unwrap_or(0),
                        wins: parse_it_i64(&tds[1]).unwrap_or(0),
                        seconds: parse_it_i64(&tds[2]).unwrap_or(0),
                        thirds: parse_it_i64(&tds[3]).unwrap_or(0),
                        earnings_eur: None,
                        rec_1600_sec: None,
                        rec_2000_sec: None,
                    });
                    breakdowns.push(StatBreakdownRow {
                        dimension: "partenza_2000".into(),
                        bucket,
                        runs: parse_it_i64(&tds[4]).unwrap_or(0),
                        wins: parse_it_i64(&tds[5]).unwrap_or(0),
                        seconds: parse_it_i64(&tds[6]).unwrap_or(0),
                        thirds: parse_it_i64(&tds[7]).unwrap_or(0),
                        earnings_eur: None,
                        rec_1600_sec: None,
                        rec_2000_sec: None,
                    });
                }
            }
        } else if first_hdr.contains("periodo") {
            for tr in table.select(&tbody_tr_sel) {
                let Some(bucket) = tr.select(&th_sel).next().map(|e| element_text(&e)) else {
                    continue;
                };
                let tds: Vec<String> = tr.select(&td_sel).map(|e| element_text(&e)).collect();
                if tds.len() >= 4 {
                    let runs = parse_it_i64(&tds[0]).unwrap_or(0);
                    let wins = parse_it_i64(&tds[1]).unwrap_or(0);
                    let seconds = parse_it_i64(&tds[2]).unwrap_or(0);
                    let thirds = parse_it_i64(&tds[3]).unwrap_or(0);
                    let earnings = tds.get(4).and_then(|s| parse_it_number(s));
                    let r1600 = tds.get(5).and_then(|s| parse_trotto_km_time_sec(s));
                    let r2000 = tds.get(6).and_then(|s| parse_trotto_km_time_sec(s));

                    if bucket.eq_ignore_ascii_case("carriera") {
                        career_runs = runs;
                        career_wins = wins;
                        career_seconds = seconds;
                        career_thirds = thirds;
                        career_earnings_eur = earnings.unwrap_or(0.0);
                        rec_1600_sec = r1600;
                        rec_2000_sec = r2000;
                    }

                    breakdowns.push(StatBreakdownRow {
                        dimension: "periodo".into(),
                        bucket,
                        runs,
                        wins,
                        seconds,
                        thirds,
                        earnings_eur: earnings,
                        rec_1600_sec: r1600,
                        rec_2000_sec: r2000,
                    });
                }
            }
        } else if first_hdr.contains("distanza")
            || first_hdr.contains("terreno")
            || first_hdr.contains("disciplina")
        {
            let dimension = if first_hdr.contains("distanza") {
                "distanza"
            } else if first_hdr.contains("terreno") {
                "terreno"
            } else {
                "disciplina"
            };
            for tr in table.select(&tbody_tr_sel) {
                let Some(bucket) = tr.select(&th_sel).next().map(|e| element_text(&e)) else {
                    continue;
                };
                let tds: Vec<String> = tr.select(&td_sel).map(|e| element_text(&e)).collect();
                if tds.len() >= 4 {
                    breakdowns.push(StatBreakdownRow {
                        dimension: dimension.into(),
                        bucket,
                        runs: parse_it_i64(&tds[0]).unwrap_or(0),
                        wins: parse_it_i64(&tds[1]).unwrap_or(0),
                        seconds: parse_it_i64(&tds[2]).unwrap_or(0),
                        thirds: parse_it_i64(&tds[3]).unwrap_or(0),
                        earnings_eur: None,
                        rec_1600_sec: None,
                        rec_2000_sec: None,
                    });
                }
            }
        } else if (first_hdr == "c" || first_hdr == "corse")
            && headers.iter().any(|h| h == "1°" || h == "1")
        {
            // Quarta tabella Galoppo: C | 1° | 2° | 3° | (opzionale Euro!)
            if let Some(tr) = table.select(&tbody_tr_sel).next() {
                let tds: Vec<String> = tr.select(&td_sel).map(|e| element_text(&e)).collect();
                if tds.len() >= 4 {
                    let runs = parse_it_i64(&tds[0]).unwrap_or(0);
                    let wins = parse_it_i64(&tds[1]).unwrap_or(0);
                    let seconds = parse_it_i64(&tds[2]).unwrap_or(0);
                    let thirds = parse_it_i64(&tds[3]).unwrap_or(0);
                    // Sui cavalli USA con 0 premi, la 5° cella Euro può essere vuota o assente
                    let earnings = tds.get(4).and_then(|s| parse_it_number(s)).unwrap_or(0.0);

                    career_runs = runs;
                    career_wins = wins;
                    career_seconds = seconds;
                    career_thirds = thirds;
                    career_earnings_eur = earnings;

                    breakdowns.push(StatBreakdownRow {
                        dimension: "periodo".into(),
                        bucket: "Carriera".into(),
                        runs,
                        wins,
                        seconds,
                        thirds,
                        earnings_eur: Some(earnings),
                        rec_1600_sec: None,
                        rec_2000_sec: None,
                    });
                }
            }
        }
    }

    // Parsing righe storico prestazioni
    let item_sel = Selector::parse(".list-group-item").unwrap();
    let ajax_btn_sel = Selector::parse("button.dettaglio-prestazione-ajax").unwrap();
    let arrivo_sel = Selector::parse("span.tag-arrivo").unwrap();
    let desc_sel = Selector::parse("p.prestazione-desc-corsa").unwrap();
    let track_sel = Selector::parse("strong[title='ippodromo']").unwrap();
    let prize_sel = Selector::parse("strong[title='montepremi']").unwrap();
    let dist_sel =
        Selector::parse("strong[title='distanza'], strong[title='metri']").unwrap();
    let tempo_sel = Selector::parse("span.tag-tempo").unwrap();
    let sottosella_sel = Selector::parse("span.tag-sottosella").unwrap();
    let ferri_sel = Selector::parse("span.tag-ferri").unwrap();
    let runner_dist_sel = Selector::parse("span.tag-distanza").unwrap();
    let quota_sel = Selector::parse("span.tag-quota").unwrap();
    let distacco_sel = Selector::parse("span.tag-distacco").unwrap();
    let steccato_sel = Selector::parse("span.tag-steccato").unwrap();
    let finimenti_sel = Selector::parse("span.tag-finimenti").unwrap();
    let peso_sel = Selector::parse("span.tag-peso").unwrap();
    let person_link_sel =
        Selector::parse("a[href*='/statistiche/driver/'], a[href*='/statistiche/fantino/']").unwrap();

    let mut performances = Vec::new();
    for (idx, item) in doc.select(&item_sel).enumerate() {
        let ajax_btn = item.select(&ajax_btn_sel).next();
        let arrivo_el = item.select(&arrivo_sel).next();
        if ajax_btn.is_none() && arrivo_el.is_none() {
            continue;
        }

        let (prestazione_key, perf_date_raw, perf_date) = if let Some(btn) = ajax_btn {
            let key = btn
                .value()
                .attr("data-prestazione-id")
                .map(|s| s.to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("{horse_id}_row_{idx}"));
            let raw = element_text(&btn);
            let iso = parse_it_short_date(&raw);
            (key, Some(raw), iso)
        } else {
            (format!("{horse_id}_row_{idx}"), None, None)
        };

        let mut finish_raw = None;
        let mut finish_pos = None;
        let mut starters = None;
        if let Some(ar) = arrivo_el {
            let txt = element_text(&ar);
            let mut split = txt.split('/');
            if let Some(f) = split.next() {
                let ft = f.trim();
                if !ft.is_empty() {
                    finish_raw = Some(ft.to_string());
                    if let Ok(pos) = ft.parse::<i64>() {
                        if pos > 0 {
                            finish_pos = Some(pos);
                        }
                    }
                }
            }
            if let Some(st) = split.next() {
                starters = st.trim().parse::<i64>().ok();
            }
        }

        let mut track_name = None;
        let mut prize_eur = None;
        let mut perf_category = None;
        let mut distance_m = None;
        let mut track_type = None;
        let mut specialty = None;
        let mut going = None;

        if let Some(desc) = item.select(&desc_sel).next() {
            track_name = desc
                .select(&track_sel)
                .next()
                .map(|e| element_text(&e))
                .filter(|s| !s.is_empty());
            prize_eur = desc
                .select(&prize_sel)
                .next()
                .and_then(|e| parse_it_number(&element_text(&e)));
            perf_category = desc
                .select(&em_cat_sel)
                .next()
                .map(|e| element_text(&e))
                .filter(|s| !s.is_empty());
            distance_m = desc
                .select(&dist_sel)
                .next()
                .and_then(|e| parse_it_i64(&element_text(&e)));
            track_type = desc
                .select(&track_type_sel)
                .next()
                .map(|e| element_text(&e))
                .filter(|s| !s.is_empty());
            going = desc
                .select(&going_sel)
                .next()
                .map(|e| element_text(&e))
                .filter(|s| !s.is_empty());
            for sp in desc.select(&span_title_sel) {
                if sp
                    .value()
                    .attr("title")
                    .map(|t| t.to_ascii_lowercase().starts_with("specialit"))
                    .unwrap_or(false)
                {
                    let t = element_text(&sp);
                    if !t.is_empty() {
                        specialty = Some(t);
                        break;
                    }
                }
            }
        }

        let km_time_sec = item
            .select(&tempo_sel)
            .next()
            .and_then(|e| parse_trotto_km_time_sec(&element_text(&e)));
        let saddle_number = item
            .select(&sottosella_sel)
            .next()
            .and_then(|e| parse_it_i64(&element_text(&e)));
        let shoes = item
            .select(&ferri_sel)
            .next()
            .map(|e| element_text(&e))
            .filter(|s| !s.is_empty());
        if distance_m.is_none() {
            distance_m = item
                .select(&runner_dist_sel)
                .next()
                .and_then(|e| parse_it_i64(&element_text(&e)));
        }
        let tote_odds = item
            .select(&quota_sel)
            .next()
            .and_then(|e| parse_it_number(&element_text(&e)))
            .filter(|&q| q >= 1.0);
        let margin_text = item
            .select(&distacco_sel)
            .next()
            .map(|e| element_text(&e))
            .filter(|s| !s.is_empty());
        let draw_stall = item
            .select(&steccato_sel)
            .next()
            .and_then(|e| parse_it_i64(&element_text(&e)));
        let equipment = item
            .select(&finimenti_sel)
            .next()
            .map(|e| element_text(&e))
            .filter(|s| !s.is_empty());
        let weight_kg = item
            .select(&peso_sel)
            .next()
            .and_then(|e| parse_it_number(&element_text(&e)));

        let mut driver_jockey_name = item
            .select(&person_link_sel)
            .next()
            .map(|a| element_text(&a))
            .filter(|s| !s.is_empty());
        if driver_jockey_name.is_none() {
            for sp in item.select(&span_title_sel) {
                let title = sp.value().attr("title").unwrap_or("").to_ascii_lowercase();
                if title.starts_with("fantino:") || title.starts_with("driver:") {
                    let t = element_text(&sp);
                    let fb = strip_role_prefix(sp.value().attr("title").unwrap_or(""));
                    let n = if !t.is_empty() { t } else { fb };
                    if !n.is_empty() {
                        driver_jockey_name = Some(n);
                        break;
                    }
                }
            }
        }

        performances.push(PastPerformanceRow {
            prestazione_key,
            perf_date,
            perf_date_raw,
            finish_raw,
            finish_pos,
            starters,
            track_name,
            prize_eur,
            race_category: perf_category,
            distance_m,
            track_type,
            specialty,
            going,
            km_time_sec,
            margin_text,
            saddle_number,
            draw_stall,
            shoes,
            equipment,
            weight_kg,
            tote_odds,
            driver_jockey_name,
        });
    }

    Ok(HorsePrestazioniBundle {
        horse: HorseDetails {
            horse_id: horse_id.to_string(),
            discipline,
            name,
            country,
            sex: None,
            coat: None,
            age: None,
            sire,
            dam,
            breeder,
            rating_current,
            rec_1600_sec,
            rec_2000_sec,
            career_runs,
            career_wins,
            career_seconds,
            career_thirds,
            career_earnings_eur,
        },
        breakdowns,
        performances,
        race_going,
        race_category,
        race_track_type,
        race_specialty,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_trotto_prestazioni() {
        let html = r#"
        <html><body>
          <div class="message-prestazioni">
            <div id="info-desc-corsa">
              <p>Corsa del <strong>27-12-2026</strong> a <strong title="ippodromo">Roma</strong>
                 <strong title="montepremi">€8.250</strong> <em title="tipo corsa">PROF COND</em>
                 <strong title="distanza">1640m</strong> <span title="terreno">Buono</span></p>
            </div>
            <select title="Scelta cavallo"><option selected="selected">LUCE FAD (ITA)</option></select>
            <p>padre <strong title="padre del cavallo">OASIS BI</strong> madre <strong title="madre del cavallo">ULENA DEL RIO</strong></p>
            <p>Allevatore Verdi Monti</p>
            <table>
              <thead><tr><th>Partenza</th><th>1600m</th><th>2000m</th></tr></thead>
              <tbody>
                <tr><th>1° Fila Aut.</th><td>1</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td></tr>
                <tr><th>2° Fila Aut.</th><td>1</td><td>0</td><td>0</td><td>0</td><td>1</td><td>0</td><td>1</td><td>0</td></tr>
              </tbody>
            </table>
            <table>
              <thead><tr><th>Periodo</th><th>C</th><th>1°</th><th>2°</th><th>3°</th><th>Euro</th><th>Rec 1600</th><th>Rec 2000</th></tr></thead>
              <tbody>
                <tr><th>Carriera</th><td>3</td><td>0</td><td>1</td><td>0</td><td>1.666</td><td>17.4</td><td>18.1</td></tr>
                <tr><th>12 Mesi</th><td>3</td><td>0</td><td>1</td><td>0</td><td>1.666</td><td>17.4</td><td>18.1</td></tr>
              </tbody>
            </table>
          </div>
          <div class="list-group-item">
            <button class="dettaglio-prestazione-ajax" data-prestazione-id="IT40_2026-12-27_228">27 Dic 26</button>
            <span class="tag tag-arrivo">1/6</span>
            <p class="prestazione-desc-corsa">
              <strong title="ippodromo">Roma</strong> <strong title="montepremi">€8.250</strong>
              <em title="tipo corsa">PROF COND</em> <strong title="distanza">1640m</strong> <span title="terreno">Buono</span>
            </p>
            <span class="tag tag-tempo">14.4</span>
            <span class="tag tag-sottosella">3</span>
            <span class="tag tag-ferri" title="senza ferri anteriori">A</span>
            <span class="tag tag-distanza">1640</span>
            <span class="tag tag-quota">2,28</span>
            <a href="/statistiche/driver/de+filippis+giuseppe">De Filippis Giuseppe</a>
          </div>
        </body></html>"#;

        let bundle = parse_prestazioni_page(html, "IT47997", Discipline::Trotto).unwrap();
        assert_eq!(bundle.race_going.as_deref(), Some("Buono"));
        assert_eq!(bundle.horse.name.as_deref(), Some("LUCE FAD"));
        assert_eq!(bundle.horse.country.as_deref(), Some("ITA"));
        assert_eq!(bundle.horse.sire.as_deref(), Some("OASIS BI"));
        assert_eq!(bundle.horse.career_runs, 3);
        assert_eq!(bundle.horse.career_seconds, 1);
        assert_eq!(bundle.horse.career_earnings_eur, 1666.0);
        assert_eq!(bundle.horse.rec_1600_sec, Some(77.4));
        assert_eq!(bundle.horse.rec_2000_sec, Some(78.1));
        assert_eq!(bundle.performances.len(), 1);
        let p = &bundle.performances[0];
        assert_eq!(p.prestazione_key, "IT40_2026-12-27_228");
        assert_eq!(p.perf_date.as_deref(), Some("2026-12-27"));
        assert_eq!(p.finish_pos, Some(1));
        assert_eq!(p.starters, Some(6));
        assert_eq!(p.km_time_sec, Some(74.4));
        assert_eq!(p.shoes.as_deref(), Some("A"));
        assert_eq!(p.tote_odds, Some(2.28));
    }

    #[test]
    fn test_parse_galoppo_prestazioni_nfd_and_missing_euro() {
        let html = "<html><body>
          <div class=\"message-prestazioni\">
            <div id=\"info-desc-corsa\">
              <p>Corsa del <strong>27-12-2026</strong> a <strong title=\"ippodromo\">Napoli</strong>
                 <strong title=\"montepremi\">€5.500</strong> <em title=\"tipo corsa\">RECLAMARE</em>
                 <strong title=\"metri\">1500m</strong> <span title=\"tipo pista\">P.Grande</span>
                 <span title=\"specialita\u{0300}\">Piana</span> <span title=\"terreno\">Morbido</span></p>
            </div>
            <p>Rating 71</p>
            <table>
              <thead><tr><th>Distanza</th><th>C</th><th>1°</th><th>2°</th><th>3°</th></tr></thead>
              <tbody><tr><th>1300 - 1600</th><td>21</td><td>4</td><td>5</td><td>6</td></tr></tbody>
            </table>
            <table>
              <thead><tr><th>Terreno</th><th>C</th><th>1°</th><th>2°</th><th>3°</th></tr></thead>
              <tbody><tr><th>Duro, Buono, Morbido</th><td>44</td><td>7</td><td>9</td><td>9</td></tr></tbody>
            </table>
            <table>
              <thead><tr><th>C</th><th>1°</th><th>2°</th><th>3°</th><th>Euro</th></tr></thead>
              <tbody><tr><td>6</td><td>0</td><td>1</td><td>0</td><td></td></tr></tbody>
            </table>
          </div>
          <div class=\"list-group-item\">
            <button class=\"dettaglio-prestazione-ajax\" data-prestazione-id=\"IT11_2026-12-02_210\">2 Dic 26</button>
            <span class=\"tag tag-arrivo\">2/7</span>
            <p class=\"prestazione-desc-corsa\">
              <strong title=\"ippodromo\">Napoli</strong> <strong title=\"montepremi\">€5.500</strong>
              <em title=\"tipo corsa\">RECLAMARE</em> <strong title=\"metri\">1500m</strong>
              <span title=\"tipo pista\">P.Grande</span> <span title=\"specialita\u{0300}\">Piana</span>
              <span title=\"terreno\">Morbido</span>
            </p>
            <span class=\"tag tag-distacco\">4</span>
            <span class=\"tag tag-steccato\">6</span>
            <span class=\"tag tag-finimenti\">PL</span>
            <span class=\"tag tag-peso\">56,5</span>
            <span class=\"tag tag-quota\">8,08</span>
            <span title=\"fantino: Fiori Alessandro\">Fiori Alessandro</span>
          </div>
        </body></html>";

        let bundle = parse_prestazioni_page(html, "IT35779", Discipline::Galoppo).unwrap();
        assert_eq!(bundle.race_going.as_deref(), Some("Morbido"));
        assert_eq!(bundle.race_specialty.as_deref(), Some("Piana"));
        assert_eq!(bundle.horse.rating_current, Some(71.0));
        assert_eq!(bundle.horse.career_runs, 6);
        assert_eq!(bundle.horse.career_earnings_eur, 0.0);
        assert_eq!(bundle.performances.len(), 1);
        let p = &bundle.performances[0];
        assert_eq!(p.specialty.as_deref(), Some("Piana"));
        assert_eq!(p.draw_stall, Some(6));
        assert_eq!(p.equipment.as_deref(), Some("PL"));
        assert_eq!(p.weight_kg, Some(56.5));
        assert_eq!(p.driver_jockey_name.as_deref(), Some("Fiori Alessandro"));
    }
}
