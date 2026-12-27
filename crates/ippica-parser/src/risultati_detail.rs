//! Parser delle pagine riunione `/risultati/...` con quote totalizzatore, payout ed esiti ufficiali.

use anyhow::{Context, Result};
use ippica_contracts::{
    extract_last_path_segment, normalize_ws, parse_bio_code, parse_it_number, strip_role_prefix,
    MeetingSummary, ParsedRaceResult, ParsedRunnerResult,
};
use regex::Regex;
use scraper::{ElementRef, Html, Node, Selector};
use std::collections::HashMap;
use std::sync::OnceLock;
use url::Url;

/// Estrae e normalizza tutto il testo di un nodo HTML.
fn elem_text(el: &ElementRef<'_>) -> String {
    normalize_ws(&el.text().collect::<Vec<_>>().join(" "))
}

/// Estrae solo il testo diretto figlio del nodo escludendo tag annidati.
fn direct_txt(el: &ElementRef<'_>) -> String {
    let mut buf = String::new();
    for ch in el.children() {
        if let Some(t) = ch.value().as_text() {
            buf.push_str(t.text.as_ref());
            buf.push(' ');
        }
    }
    normalize_ws(&buf)
}

/// Risolve un collegamento relativo rispetto all'URL base.
fn resolve_href(base: &Url, href: &str) -> Option<String> {
    let t = href.trim();
    if t.is_empty() {
        return None;
    }
    if t.starts_with("http://") || t.starts_with("https://") {
        Url::parse(t).ok().map(|u| u.to_string())
    } else {
        base.join(t).ok().map(|u| u.to_string())
    }
}

/// Dati dei payout di corsa estratti dal paragrafo `tag-quota-*`.
struct PayoutInfo {
    win: Option<f64>,
    place_text: Option<String>,
    place_map: HashMap<u32, f64>,
    exacta: Option<f64>,
    trio: Option<f64>,
}

/// Esegue il parsing di Vincente, Piazzati, Accoppiata e Trio dai nodi testo dopo i tag `tag-quota-*`.
fn parse_payout_p(p: &ElementRef<'_>) -> PayoutInfo {
    static PAIR_RE: OnceLock<Regex> = OnceLock::new();
    let pair_re = PAIR_RE.get_or_init(|| Regex::new(r"([\d\.,]+)\s*\((\d+)\)").unwrap());
    let mut active = None;
    let mut bufs: HashMap<&str, String> = HashMap::new();
    for ch in p.children() {
        match ch.value() {
            Node::Element(el) if el.name() == "span" => {
                active = if el.classes().any(|c| c == "tag-quota-vinc") {
                    Some("vinc")
                } else if el.classes().any(|c| c == "tag-quota-piaz") {
                    Some("piaz")
                } else if el.classes().any(|c| c == "tag-quota-acco") {
                    Some("acco")
                } else if el.classes().any(|c| c == "tag-quota-trio") {
                    Some("trio")
                } else if el.classes().any(|c| c.starts_with("tag-quota-")) {
                    Some("other")
                } else {
                    active
                };
            }
            Node::Text(t) => {
                if let Some(tag) = active {
                    let entry = bufs.entry(tag).or_default();
                    entry.push_str(t.text.as_ref());
                    entry.push(' ');
                }
            }
            _ => {}
        }
    }
    let place_text = bufs.get("piaz").map(|s| normalize_ws(s)).filter(|s| !s.is_empty());
    let mut place_map = HashMap::new();
    if let Some(ref pt) = place_text {
        for c in pair_re.captures_iter(pt) {
            if let (Some(val), Ok(sn)) = (parse_it_number(&c[1]), c[2].parse::<u32>()) {
                place_map.insert(sn, val);
            }
        }
    }
    PayoutInfo {
        win: bufs.get("vinc").and_then(|s| parse_it_number(s)),
        place_text,
        place_map,
        exacta: bufs.get("acco").and_then(|s| parse_it_number(s)),
        trio: bufs.get("trio").and_then(|s| parse_it_number(s)),
    }
}

/// Estrae nome/ruolo/slug/url di una figura professionale dalla riga risultato.
fn extract_person(
    item: &ElementRef<'_>,
    base: &Url,
    link_sel: &Selector,
    span_title_sel: &Selector,
    prefixes: &[&str],
) -> (Option<String>, Option<String>, Option<String>, Option<String>) {
    if let Some(a) = item.select(link_sel).next() {
        let name = Some(elem_text(&a)).filter(|s| !s.is_empty());
        let (mut role, mut slug, mut url) = (None, None, None);
        if let Some(full) = a.value().attr("href").and_then(|h| resolve_href(base, h)) {
            if full.contains("/statistiche/driver/") { role = Some("driver".into()); }
            else if full.contains("/statistiche/fantino/") { role = Some("fantino".into()); }
            slug = extract_last_path_segment(&full);
            url = Some(full);
        }
        return (name, role, slug, url);
    }
    for sp in item.select(span_title_sel) {
        let tr = sp.value().attr("title").unwrap_or("");
        let low = tr.to_ascii_lowercase();
        if let Some(pref) = prefixes.iter().find(|p| low.starts_with(**p)) {
            let t = elem_text(&sp);
            let n = if !t.is_empty() { t } else { strip_role_prefix(tr) };
            if !n.is_empty() {
                let role = if pref.starts_with("driver") { Some("driver".into()) } else if pref.starts_with("fantino") { Some("fantino".into()) } else { None };
                return (Some(n), role, None, None);
            }
        }
    }
    (None, None, None, None)
}

/// Estrae l'esito ufficiale di un singolo partente nella pagina riunione risultati.
fn parse_runner(item: &ElementRef<'_>, base: &Url) -> Option<ParsedRunnerResult> {
    static HORSE_RE: OnceLock<Regex> = OnceLock::new();
    let horse_re = HORSE_RE.get_or_init(|| Regex::new(r"/prestazioni/([GT])/([^/?]+)").unwrap());
    let h_link = item.select(&Selector::parse("a[href*='/prestazioni/']").unwrap()).next()?;
    let prestazioni_url = resolve_href(base, h_link.value().attr("href")?)?;
    let horse_id = horse_re.captures(&prestazioni_url)?[2].to_string();
    let span_sel = Selector::parse("span").unwrap();
    let span_title_sel = Selector::parse("span[title]").unwrap();

    let horse_name = h_link.select(&span_sel).find(|s| !s.value().classes().any(|c| c == "tag")).map(|s| elem_text(&s)).filter(|s| !s.is_empty()).unwrap_or_else(|| horse_id.clone());
    let horse_bio_code = h_link.select(&Selector::parse("span.tag-info-cavallo").unwrap()).next().map(|s| elem_text(&s)).filter(|s| !s.is_empty());
    let (sex, coat, age) = horse_bio_code.as_deref().map(parse_bio_code).unwrap_or((None, None, None));

    let (mut finish_raw, mut finish_pos, mut saddle_number, mut draw_stall) = (None, None, None, None);
    let mut is_scratched = item.select(&Selector::parse("span.tag-ritiro").unwrap()).next().is_some();
    if let Some(h4) = item.select(&Selector::parse("h4.title.is-4").unwrap()).next() {
        saddle_number = h4.select(&Selector::parse("small[title='sottosella']").unwrap()).next().and_then(|s| elem_text(&s).parse::<u32>().ok());
        draw_stall = h4.select(&Selector::parse("small[title='steccato']").unwrap()).next().and_then(|s| elem_text(&s).trim_matches(|c: char| c == '(' || c == ')' || c.is_whitespace()).parse::<u32>().ok());
        let dt = direct_txt(&h4);
        if !dt.is_empty() {
            let up = dt.to_ascii_uppercase();
            if matches!(up.as_str(), "RT" | "RC" | "RIT") { is_scratched = true; }
            else if let Ok(p) = up.parse::<u32>() { if p > 0 { finish_pos = Some(p); } }
            finish_raw = Some(up);
        }
    }

    let (dj_name, dj_role, dj_slug, dj_url) = extract_person(item, base, &Selector::parse("a[href*='/statistiche/driver/'], a[href*='/statistiche/fantino/']").unwrap(), &span_title_sel, &["driver:", "fantino:"]);
    let (tr_name, _, tr_slug, tr_url) = extract_person(item, base, &Selector::parse("a[href*='/statistiche/allenatore/']").unwrap(), &span_title_sel, &["allenatore:"]);
    let (owner_name, _, _, _) = extract_person(item, base, &Selector::parse("a[href*='/statistiche/proprietario/']").unwrap(), &span_title_sel, &["proprietario:"]);

    Some(ParsedRunnerResult {
        horse_id, horse_name, horse_bio_code, sex, coat, age,
        prestazioni_url: Some(prestazioni_url), saddle_number, draw_stall, finish_raw, finish_pos, is_scratched,
        actual_time_or_margin: item.select(&Selector::parse("span.tag-tempo").unwrap()).next().or_else(|| item.select(&Selector::parse("span.tag-distacco").unwrap()).next()).map(|e| elem_text(&e)).filter(|s| !s.is_empty()),
        actual_tote_odds: item.select(&Selector::parse("span.tag-quota").unwrap()).next().and_then(|e| parse_it_number(&elem_text(&e))).filter(|&q| q >= 1.0),
        actual_place_payout_eur: None,
        entry_distance_m: item.select(&Selector::parse("span.tag-distanza").unwrap()).next().and_then(|s| parse_it_number(&elem_text(&s))).map(|v| v.round() as u32),
        weight_kg: item.select(&Selector::parse("span.tag-peso").unwrap()).next().and_then(|s| parse_it_number(&elem_text(&s))),
        equipment: item.select(&Selector::parse("span.tag-finimenti").unwrap()).next().map(|s| elem_text(&s)).filter(|s| !s.is_empty()),
        rating_current: item.select(&Selector::parse("span.tag-rating").unwrap()).next().and_then(|s| parse_it_number(&direct_txt(&s))),
        driver_jockey_name: dj_name, driver_jockey_role: dj_role, driver_jockey_slug: dj_slug, driver_jockey_url: dj_url,
        trainer_name: tr_name, trainer_slug: tr_slug, trainer_url: tr_url, owner_name,
    })
}

/// Finalizza il flag `has_result` (solo se esiste un 1° arrivato) e assegna i payout piazzato e `NP`.
fn finalize_result(res: &mut ParsedRaceResult, place_map: &HashMap<u32, f64>) {
    res.has_result = res.runners.iter().any(|r| r.finish_pos == Some(1));
    for r in &mut res.runners {
        if let Some(sn) = r.saddle_number {
            r.actual_place_payout_eur = place_map.get(&sn).copied();
        }
        if res.has_result && !r.is_scratched && r.finish_raw.is_none() {
            r.finish_raw = Some("NP".to_string());
        }
    }
}

/// Esegue il parsing completo di una pagina riunione `/risultati/...` (live o archivio storico).
pub fn parse_meeting_risultati_page(html: &str, base_url: &str, meeting: &MeetingSummary) -> Result<Vec<ParsedRaceResult>> {
    static RIS_RACE_RE: OnceLock<Regex> = OnceLock::new();
    let ris_re = RIS_RACE_RE.get_or_init(|| Regex::new(r"/risultati/(esteri/)?([GT])/([^/?]+)/(\d{4}-\d{2}-\d{2})/([^/?]+)").unwrap());
    static CORSA_RE: OnceLock<Regex> = OnceLock::new();
    let corsa_re = CORSA_RE.get_or_init(|| Regex::new(r"(?i)Corsa\s+(\d+)(?:\s+delle\s+(\d{1,2}:\d{2}))?").unwrap());
    static LEAD_RE: OnceLock<Regex> = OnceLock::new();
    let lead_re = LEAD_RE.get_or_init(|| Regex::new(r"^\s*(\d+)\)\s*").unwrap());
    static PRIZE_RE: OnceLock<Regex> = OnceLock::new();
    let prize_re = PRIZE_RE.get_or_init(|| Regex::new(r"(?i)(?:Euro|[€£$])\s*([\d\.,]+)").unwrap());
    static DIST_RE: OnceLock<Regex> = OnceLock::new();
    let dist_re = DIST_RE.get_or_init(|| Regex::new(r"(?i)Metri\s*(\d+)").unwrap());
    static GOING_RE: OnceLock<Regex> = OnceLock::new();
    let going_re = GOING_RE.get_or_init(|| Regex::new(r"(?i)\b(Duro|Buono|Morbido|M\.?\s*Pesante|L\.?\s*Pesante|Pesante|All Weather|Sabbia|Heavy|Soft|Good to Soft|Good|Firm|Standard)\b").unwrap());

    let base = Url::parse(base_url).context("base_url non valida")?;
    let doc = Html::parse_document(html);
    let item_sel = Selector::parse(".list-group-item").unwrap();
    let race_link_sel = Selector::parse("a[href*='/risultati/']").unwrap();
    let h4_sel = Selector::parse("h4.title.is-5").unwrap();
    let small_sel = Selector::parse("small").unwrap();
    let p_sel = Selector::parse("p").unwrap();

    let mut results = Vec::new();
    let mut current: Option<(ParsedRaceResult, HashMap<u32, f64>)> = None;

    for item in doc.select(&item_sel) {
        if item.value().classes().any(|c| c == "list-group-item-corsa") {
            if let Some((mut prev, pm)) = current.take() {
                finalize_result(&mut prev, &pm);
                results.push(prev);
            }
            let (mut snai_race_id, mut race_number, mut scheduled_time) = (String::new(), (results.len() + 1) as u32, String::new());
            let mut result_url = meeting.url.clone();
            if let Some(link) = item.select(&race_link_sel).next() {
                if let Some(full) = link.value().attr("href").and_then(|h| resolve_href(&base, h)) {
                    if let Some(c) = ris_re.captures(&full) { snai_race_id = c[5].to_string(); }
                    result_url = full;
                }
                if let Some(c) = corsa_re.captures(&elem_text(&link)) {
                    race_number = c[1].parse::<u32>().unwrap_or(race_number);
                    if let Some(tm) = c.get(2) { scheduled_time = tm.as_str().to_string(); }
                }
            }
            let (mut race_name, mut prize_eur, mut distance_m, mut track_type, mut going) = (format!("Corsa {race_number}"), None, None, None, None);
            if let Some(h4) = item.select(&h4_sel).next() {
                let d = direct_txt(&h4);
                if !d.is_empty() {
                    race_name = if let Some(c) = lead_re.captures(&d) { d[c.get(0).unwrap().end()..].trim().to_string() } else { d };
                }
                if let Some(sm) = h4.select(&small_sel).next() {
                    let st = elem_text(&sm);
                    prize_eur = prize_re.captures(&st).and_then(|c| parse_it_number(&c[1]));
                    if let Some(c) = dist_re.captures(&st) {
                        distance_m = c[1].parse::<u32>().ok();
                        for part in st[c.get(0).unwrap().end()..].split(" - ").map(str::trim) {
                            if going.is_none() { going = going_re.find(part).map(|m| m.as_str().to_string()); }
                            let low = part.to_ascii_lowercase();
                            if track_type.is_none() && (part.starts_with("P.") || low.contains("pista") || low.contains("weather") || low.contains("sabbia")) {
                                track_type = Some(part.to_string());
                            }
                        }
                    }
                }
            }
            let mut is_tqq = false;
            if let Some(rs) = meeting.races.iter().find(|rs| (!snai_race_id.is_empty() && rs.snai_race_id == snai_race_id) || rs.race_number == race_number) {
                is_tqq = rs.is_tqq;
                if snai_race_id.is_empty() { snai_race_id = rs.snai_race_id.clone(); }
                if scheduled_time.is_empty() { scheduled_time = rs.scheduled_time.clone(); }
            }
            if snai_race_id.is_empty() { snai_race_id = race_number.to_string(); }
            let (mut win_p, mut place_txt, mut ex_p, mut trio_p, mut place_map) = (None, None, None, None, HashMap::new());
            for p in item.select(&p_sel) {
                if p.children().any(|ch| matches!(ch.value(), Node::Element(el) if el.classes().any(|c| c.starts_with("tag-quota-")))) {
                    let info = parse_payout_p(&p);
                    win_p = win_p.or(info.win);
                    place_txt = place_txt.or(info.place_text);
                    ex_p = ex_p.or(info.exacta);
                    trio_p = trio_p.or(info.trio);
                    place_map.extend(info.place_map);
                }
            }
            current = Some((ParsedRaceResult {
                meeting_date: meeting.meeting_date.clone(), track_code: meeting.track_code.clone(),
                track_name: meeting.track_name.clone(), discipline: meeting.discipline,
                is_foreign: meeting.is_foreign, snai_race_id, race_number, scheduled_time, is_tqq,
                race_name, race_category: None, conditions_text: None, prize_eur, distance_m,
                track_type, going, result_url, has_result: false, win_payout_eur: win_p,
                place_payouts_text: place_txt, exacta_payout_eur: ex_p, trio_payout_eur: trio_p,
                runners: Vec::new(),
            }, place_map));
        } else if item.value().classes().any(|c| c == "list-group-item-condensed") {
            if let (Some((ref mut race_res, _)), Some(r)) = (current.as_mut(), parse_runner(&item, &base)) {
                race_res.runners.push(r);
            }
        }
    }
    if let Some((mut prev, pm)) = current.take() {
        finalize_result(&mut prev, &pm);
        results.push(prev);
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ippica_contracts::Discipline;

    /// Verifica estrazione quote totalizzatore, payout, NP e regola anti-falso positivo per `RT`.
    #[test]
    fn test_risultati_payouts_and_rt_rule() {
        let html = r#"<html><body>
          <div class="list-group-item list-group-item-corsa">
            <a href="https://ippica.snai.it/risultati/T/IT46/2026-12-27/276?signature=a">Corsa 1 delle 16:17</a>
            <h4 class="title is-5">PREMIO OK <small>- Euro 7.700 - Metri 1609</small></h4>
            <p><span class="tag tag-quota-vinc">V.</span> 2,28 <span class="tag tag-quota-piaz">P.</span> 1,64 (3) <span class="tag tag-quota-trio">T.</span> 30,45</p>
          </div>
          <div class="list-group-item list-group-item-condensed">
            <h4 class="title is-4">1 <small title="sottosella">3</small></h4>
            <a href="/prestazioni/T/IT1/IT46/2026-12-27/276"><span>WIN</span></a>
            <span class="tag tag-quota">2,28</span>
          </div>
          <div class="list-group-item list-group-item-condensed">
            <a href="/prestazioni/T/IT2/IT46/2026-12-27/276"><span>OUT</span></a>
            <span class="tag tag-quota">9,50</span>
          </div>
          <div class="list-group-item list-group-item-corsa">
            <a href="https://ippica.snai.it/risultati/T/IT46/2026-12-27/280?signature=b">Corsa 2 delle 18:05</a>
          </div>
          <div class="list-group-item list-group-item-condensed">
            <h4 class="title is-4">RT <small title="sottosella">5</small></h4>
            <a href="/prestazioni/T/IT3/IT46/2026-12-27/280"><span>SCR</span></a>
          </div>
        </body></html>"#;
        let m = MeetingSummary {
            section: "oggi".into(), meeting_date: "2026-12-27".into(), track_code: "IT46".into(),
            track_name: "Treviso".into(), discipline: Discipline::Trotto, is_foreign: false,
            url: "https://ippica.snai.it/risultati/T/IT46/2026-12-27".into(), pdf_url: None, races: vec![],
        };
        let rs = parse_meeting_risultati_page(html, "https://ippica.snai.it", &m).unwrap();
        assert!(rs[0].has_result);
        assert_eq!(rs[0].win_payout_eur, Some(2.28));
        assert_eq!(rs[0].runners[0].actual_place_payout_eur, Some(1.64));
        assert_eq!(rs[0].runners[1].finish_raw.as_deref(), Some("NP"));
        assert!(!rs[1].has_result);
    }
}
