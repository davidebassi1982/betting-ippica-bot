//! Parser delle pagine `/prestazioni/` dei cavalli con tabelle riassuntive e storico corse.

use anyhow::Result;
use ippica_contracts::{
    normalize_ws, parse_it_i64, parse_it_number, parse_it_short_date, parse_trotto_km_time_sec,
    strip_role_prefix, Discipline, HorseDetails, HorsePrestazioniBundle, PastPerformanceRow,
    StatBreakdownRow,
};
use regex::Regex;
use scraper::{ElementRef, Html, Selector};
use std::sync::OnceLock;

/// Estrae e normalizza tutto il testo di un nodo HTML.
fn elem_text(el: &ElementRef<'_>) -> String {
    normalize_ws(&el.text().collect::<Vec<_>>().join(" "))
}

/// Estrae la specialità gestendo la codifica NFD `specialita\u{0300}` usata da SNAI.
fn find_specialty(root: &ElementRef<'_>, span_title_sel: &Selector) -> Option<String> {
    for sp in root.select(span_title_sel) {
        if sp
            .value()
            .attr("title")
            .map(|t| t.to_ascii_lowercase().starts_with("specialit"))
            .unwrap_or(false)
        {
            let t = elem_text(&sp);
            if !t.is_empty() {
                return Some(t);
            }
        }
    }
    None
}

/// Esegue il parsing delle tabelle statistiche di carriera, periodo, partenza, distanza e terreno.
#[allow(clippy::type_complexity)]
fn parse_summary_tables(
    doc: &Html,
    discipline: Discipline,
) -> (Vec<StatBreakdownRow>, i64, i64, i64, i64, f64, Option<f64>, Option<f64>) {
    let table_sel = Selector::parse("table").unwrap();
    let thead_th_sel = Selector::parse("thead tr th").unwrap();
    let tbody_tr_sel = Selector::parse("tbody tr").unwrap();
    let th_sel = Selector::parse("th").unwrap();
    let td_sel = Selector::parse("td").unwrap();

    let mut breakdowns = Vec::new();
    let (mut c_runs, mut c_wins, mut c_sec, mut c_thi, mut c_earn) = (0, 0, 0, 0, 0.0);
    let (mut rec_1600, mut rec_2000) = (None, None);

    for table in doc.select(&table_sel) {
        let headers: Vec<String> = table.select(&thead_th_sel).map(|h| elem_text(&h).to_ascii_lowercase()).collect();
        let Some(first) = headers.first() else { continue };
        if first.contains("partenza") && discipline == Discipline::Trotto {
            for tr in table.select(&tbody_tr_sel) {
                let Some(bucket) = tr.select(&th_sel).next().map(|e| elem_text(&e)) else { continue };
                let tds: Vec<String> = tr.select(&td_sel).map(|e| elem_text(&e)).collect();
                if tds.len() >= 8 {
                    breakdowns.push(StatBreakdownRow {
                        dimension: "partenza_1600".into(), bucket: bucket.clone(),
                        runs: parse_it_i64(&tds[0]).unwrap_or(0), wins: parse_it_i64(&tds[1]).unwrap_or(0),
                        seconds: parse_it_i64(&tds[2]).unwrap_or(0), thirds: parse_it_i64(&tds[3]).unwrap_or(0),
                        earnings_eur: None, rec_1600_sec: None, rec_2000_sec: None,
                    });
                    breakdowns.push(StatBreakdownRow {
                        dimension: "partenza_2000".into(), bucket,
                        runs: parse_it_i64(&tds[4]).unwrap_or(0), wins: parse_it_i64(&tds[5]).unwrap_or(0),
                        seconds: parse_it_i64(&tds[6]).unwrap_or(0), thirds: parse_it_i64(&tds[7]).unwrap_or(0),
                        earnings_eur: None, rec_1600_sec: None, rec_2000_sec: None,
                    });
                }
            }
        } else if first.contains("periodo") {
            for tr in table.select(&tbody_tr_sel) {
                let Some(bucket) = tr.select(&th_sel).next().map(|e| elem_text(&e)) else { continue };
                let tds: Vec<String> = tr.select(&td_sel).map(|e| elem_text(&e)).collect();
                if tds.len() >= 4 {
                    let (runs, wins, sec, thi) = (
                        parse_it_i64(&tds[0]).unwrap_or(0), parse_it_i64(&tds[1]).unwrap_or(0),
                        parse_it_i64(&tds[2]).unwrap_or(0), parse_it_i64(&tds[3]).unwrap_or(0),
                    );
                    let earn = tds.get(4).and_then(|s| parse_it_number(s));
                    let r16 = tds.get(5).and_then(|s| parse_trotto_km_time_sec(s));
                    let r20 = tds.get(6).and_then(|s| parse_trotto_km_time_sec(s));
                    if bucket.eq_ignore_ascii_case("carriera") {
                        c_runs = runs; c_wins = wins; c_sec = sec; c_thi = thi;
                        c_earn = earn.unwrap_or(0.0); rec_1600 = r16; rec_2000 = r20;
                    }
                    breakdowns.push(StatBreakdownRow {
                        dimension: "periodo".into(), bucket, runs, wins, seconds: sec, thirds: thi,
                        earnings_eur: earn, rec_1600_sec: r16, rec_2000_sec: r20,
                    });
                }
            }
        } else if first.contains("distanza") || first.contains("terreno") || first.contains("disciplina") {
            let dim = if first.contains("distanza") { "distanza" } else if first.contains("terreno") { "terreno" } else { "disciplina" };
            for tr in table.select(&tbody_tr_sel) {
                let Some(bucket) = tr.select(&th_sel).next().map(|e| elem_text(&e)) else { continue };
                let tds: Vec<String> = tr.select(&td_sel).map(|e| elem_text(&e)).collect();
                if tds.len() >= 4 {
                    breakdowns.push(StatBreakdownRow {
                        dimension: dim.into(), bucket,
                        runs: parse_it_i64(&tds[0]).unwrap_or(0), wins: parse_it_i64(&tds[1]).unwrap_or(0),
                        seconds: parse_it_i64(&tds[2]).unwrap_or(0), thirds: parse_it_i64(&tds[3]).unwrap_or(0),
                        earnings_eur: None, rec_1600_sec: None, rec_2000_sec: None,
                    });
                }
            }
        } else if (first == "c" || first == "corse") && headers.iter().any(|h| h == "1°" || h == "1") {
            if let Some(tr) = table.select(&tbody_tr_sel).next() {
                let tds: Vec<String> = tr.select(&td_sel).map(|e| elem_text(&e)).collect();
                if tds.len() >= 4 {
                    c_runs = parse_it_i64(&tds[0]).unwrap_or(0);
                    c_wins = parse_it_i64(&tds[1]).unwrap_or(0);
                    c_sec = parse_it_i64(&tds[2]).unwrap_or(0);
                    c_thi = parse_it_i64(&tds[3]).unwrap_or(0);
                    c_earn = tds.get(4).and_then(|s| parse_it_number(s)).unwrap_or(0.0);
                    breakdowns.push(StatBreakdownRow {
                        dimension: "periodo".into(), bucket: "Carriera".into(),
                        runs: c_runs, wins: c_wins, seconds: c_sec, thirds: c_thi,
                        earnings_eur: Some(c_earn), rec_1600_sec: None, rec_2000_sec: None,
                    });
                }
            }
        }
    }
    (breakdowns, c_runs, c_wins, c_sec, c_thi, c_earn, rec_1600, rec_2000)
}

/// Esegue il parsing delle righe storiche di corsa disputate dal cavallo.
fn parse_history_rows(doc: &Html, horse_id: &str) -> Vec<PastPerformanceRow> {
    let item_sel = Selector::parse(".list-group-item").unwrap();
    let ajax_sel = Selector::parse("button.dettaglio-prestazione-ajax").unwrap();
    let arr_sel = Selector::parse("span.tag-arrivo").unwrap();
    let desc_sel = Selector::parse("p.prestazione-desc-corsa").unwrap();
    let span_title_sel = Selector::parse("span[title]").unwrap();
    let em_cat_sel = Selector::parse("em[title='tipo corsa']").unwrap();
    let track_type_sel = Selector::parse("span[title='tipo pista']").unwrap();
    let going_sel = Selector::parse("span[title='terreno']").unwrap();
    let person_link_sel = Selector::parse("a[href*='/statistiche/driver/'], a[href*='/statistiche/fantino/']").unwrap();

    let mut performances = Vec::new();
    for (idx, item) in doc.select(&item_sel).enumerate() {
        let ajax_btn = item.select(&ajax_sel).next();
        let arrivo_el = item.select(&arr_sel).next();
        if ajax_btn.is_none() && arrivo_el.is_none() { continue; }
        let (prestazione_key, perf_date_raw, perf_date) = if let Some(btn) = ajax_btn {
            let key = btn.value().attr("data-prestazione-id").filter(|s| !s.is_empty()).map(str::to_string).unwrap_or_else(|| format!("{horse_id}_row_{idx}"));
            let raw = elem_text(&btn);
            let iso = parse_it_short_date(&raw);
            (key, Some(raw), iso)
        } else {
            (format!("{horse_id}_row_{idx}"), None, None)
        };
        let (mut finish_raw, mut finish_pos, mut starters) = (None, None, None);
        if let Some(ar) = arrivo_el {
            let txt = elem_text(&ar);
            let mut sp = txt.split('/');
            if let Some(f) = sp.next().map(str::trim).filter(|s| !s.is_empty()) {
                finish_raw = Some(f.to_string());
                finish_pos = f.parse::<i64>().ok().filter(|&p| p > 0);
            }
            starters = sp.next().and_then(|s| s.trim().parse::<i64>().ok());
        }
        let (mut track_name, mut prize_eur, mut perf_cat, mut distance_m, mut track_type, mut specialty, mut going) = (None, None, None, None, None, None, None);
        if let Some(desc) = item.select(&desc_sel).next() {
            track_name = desc.select(&Selector::parse("strong[title='ippodromo']").unwrap()).next().map(|e| elem_text(&e)).filter(|s| !s.is_empty());
            prize_eur = desc.select(&Selector::parse("strong[title='montepremi']").unwrap()).next().and_then(|e| parse_it_number(&elem_text(&e)));
            perf_cat = desc.select(&em_cat_sel).next().map(|e| elem_text(&e)).filter(|s| !s.is_empty());
            distance_m = desc.select(&Selector::parse("strong[title='distanza'], strong[title='metri']").unwrap()).next().and_then(|e| parse_it_i64(&elem_text(&e)));
            track_type = desc.select(&track_type_sel).next().map(|e| elem_text(&e)).filter(|s| !s.is_empty());
            going = desc.select(&going_sel).next().map(|e| elem_text(&e)).filter(|s| !s.is_empty());
            specialty = find_specialty(&desc, &span_title_sel);
        }
        if distance_m.is_none() {
            distance_m = item.select(&Selector::parse("span.tag-distanza").unwrap()).next().and_then(|e| parse_it_i64(&elem_text(&e)));
        }
        let mut driver_jockey_name = item.select(&person_link_sel).next().map(|a| elem_text(&a)).filter(|s| !s.is_empty());
        if driver_jockey_name.is_none() {
            for sp in item.select(&span_title_sel) {
                let low = sp.value().attr("title").unwrap_or("").to_ascii_lowercase();
                if low.starts_with("fantino:") || low.starts_with("driver:") {
                    let t = elem_text(&sp);
                    let n = if !t.is_empty() { t } else { strip_role_prefix(sp.value().attr("title").unwrap_or("")) };
                    if !n.is_empty() { driver_jockey_name = Some(n); break; }
                }
            }
        }
        performances.push(PastPerformanceRow {
            prestazione_key, perf_date, perf_date_raw, finish_raw, finish_pos, starters,
            track_name, prize_eur, race_category: perf_cat, distance_m, track_type, specialty, going,
            km_time_sec: item.select(&Selector::parse("span.tag-tempo").unwrap()).next().and_then(|e| parse_trotto_km_time_sec(&elem_text(&e))),
            margin_text: item.select(&Selector::parse("span.tag-distacco").unwrap()).next().map(|e| elem_text(&e)).filter(|s| !s.is_empty()),
            saddle_number: item.select(&Selector::parse("span.tag-sottosella").unwrap()).next().and_then(|e| parse_it_i64(&elem_text(&e))),
            draw_stall: item.select(&Selector::parse("span.tag-steccato").unwrap()).next().and_then(|e| parse_it_i64(&elem_text(&e))),
            shoes: item.select(&Selector::parse("span.tag-ferri").unwrap()).next().map(|e| elem_text(&e)).filter(|s| !s.is_empty()),
            equipment: item.select(&Selector::parse("span.tag-finimenti").unwrap()).next().map(|e| elem_text(&e)).filter(|s| !s.is_empty()),
            weight_kg: item.select(&Selector::parse("span.tag-peso").unwrap()).next().and_then(|e| parse_it_number(&elem_text(&e))),
            tote_odds: item.select(&Selector::parse("span.tag-quota").unwrap()).next().and_then(|e| parse_it_number(&elem_text(&e))).filter(|&q| q >= 1.0),
            driver_jockey_name,
        });
    }
    performances
}

/// Esegue il parsing completo di una pagina `/prestazioni/` di un cavallo.
pub fn parse_prestazioni_page(html: &str, horse_id: &str, discipline: Discipline) -> Result<HorsePrestazioniBundle> {
    static OPT_RE: OnceLock<Regex> = OnceLock::new();
    let opt_re = OPT_RE.get_or_init(|| Regex::new(r"^(.+?)\s*\(([A-Z]{2,4})\)\s*$").unwrap());
    static RATING_RE: OnceLock<Regex> = OnceLock::new();
    let rating_re = RATING_RE.get_or_init(|| Regex::new(r"(?i)Rating\s+(\d+(?:[.,]\d+)?)").unwrap());

    let doc = Html::parse_document(html);
    let span_title_sel = Selector::parse("span[title]").unwrap();
    let (mut race_going, mut race_category, mut race_track_type, mut race_specialty) = (None, None, None, None);
    if let Some(info) = doc.select(&Selector::parse("#info-desc-corsa").unwrap()).next() {
        race_going = info.select(&Selector::parse("span[title='terreno']").unwrap()).next().map(|e| elem_text(&e)).filter(|s| !s.is_empty());
        race_category = info.select(&Selector::parse("em[title='tipo corsa']").unwrap()).next().map(|e| elem_text(&e)).filter(|s| !s.is_empty());
        race_track_type = info.select(&Selector::parse("span[title='tipo pista']").unwrap()).next().map(|e| elem_text(&e)).filter(|s| !s.is_empty());
        race_specialty = find_specialty(&info, &span_title_sel);
    }

    let (mut name, mut country) = (None, None);
    if let Some(opt) = doc.select(&Selector::parse("select[title='Scelta cavallo'] option[selected]").unwrap()).next() {
        let t = elem_text(&opt);
        if let Some(c) = opt_re.captures(&t) { name = Some(normalize_ws(&c[1])); country = Some(c[2].to_string()); }
        else if !t.is_empty() { name = Some(t); }
    }
    let sire = doc.select(&Selector::parse("strong[title='padre del cavallo']").unwrap()).next().map(|e| elem_text(&e)).filter(|s| !s.is_empty());
    let dam = doc.select(&Selector::parse("strong[title='madre del cavallo']").unwrap()).next().map(|e| elem_text(&e)).filter(|s| !s.is_empty());
    let (mut breeder, mut rating_current) = (None, None);
    if let Some(card) = doc.select(&Selector::parse(".message-prestazioni").unwrap()).next() {
        for p in card.select(&Selector::parse("p").unwrap()) {
            let txt = elem_text(&p);
            if let Some(rest) = txt.strip_prefix("Allevatore") {
                if !rest.trim().is_empty() { breeder = Some(rest.trim().to_string()); }
            }
            if rating_current.is_none() {
                rating_current = rating_re.captures(&txt).and_then(|c| parse_it_number(&c[1]));
            }
        }
    }

    let (breakdowns, c_runs, c_wins, c_sec, c_thi, c_earn, rec_1600, rec_2000) = parse_summary_tables(&doc, discipline);
    let performances = parse_history_rows(&doc, horse_id);
    Ok(HorsePrestazioniBundle {
        horse: HorseDetails {
            horse_id: horse_id.to_string(), discipline, name, country, sex: None, coat: None, age: None,
            sire, dam, breeder, rating_current, rec_1600_sec: rec_1600, rec_2000_sec: rec_2000,
            career_runs: c_runs, career_wins: c_wins, career_seconds: c_sec, career_thirds: c_thi, career_earnings_eur: c_earn,
        },
        breakdowns, performances, race_going, race_category, race_track_type, race_specialty,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifica la gestione dell'accento NFD `specialita\u{0300}` e della cella Euro assente.
    #[test]
    fn test_prestazioni_nfd_and_missing_euro() {
        let html = "<html><body><div class=\"message-prestazioni\">
          <div id=\"info-desc-corsa\"><span title=\"terreno\">Morbido</span><span title=\"specialita\u{0300}\">Piana</span></div>
          <table><thead><tr><th>C</th><th>1°</th><th>2°</th><th>3°</th><th>Euro</th></tr></thead>
          <tbody><tr><td>6</td><td>1</td><td>1</td><td>0</td><td></td></tr></tbody></table>
        </div>
        <div class=\"list-group-item\">
          <button class=\"dettaglio-prestazione-ajax\" data-prestazione-id=\"IT11_2026-12-02_210\">2 Dic 26</button>
          <span class=\"tag tag-arrivo\">2/7</span>
          <span class=\"tag tag-tempo\">14.4</span>
          <span class=\"tag tag-quota\">3,50</span>
        </div></body></html>";
        let b = parse_prestazioni_page(html, "H1", Discipline::Galoppo).unwrap();
        assert_eq!(b.race_specialty.as_deref(), Some("Piana"));
        assert_eq!(b.horse.career_runs, 6);
        assert_eq!(b.horse.career_earnings_eur, 0.0);
        assert_eq!(b.performances[0].km_time_sec, Some(74.4));
    }
}
