//! Parser delle pagine riunione `/partenti/...` e delle righe partenti.

use anyhow::{Context, Result};
use ippica_contracts::{
    extract_last_path_segment, normalize_ws, parse_bio_code, parse_it_number, strip_role_prefix,
    MeetingSummary, RaceDetail, RunnerEntry,
};
use regex::Regex;
use scraper::{ElementRef, Html, Selector};
use std::sync::OnceLock;
use url::Url;

/// Estrae e normalizza tutto il testo di un nodo HTML.
fn elem_text(el: &ElementRef<'_>) -> String {
    normalize_ws(&el.text().collect::<Vec<_>>().join(" "))
}

/// Estrae solo il testo diretto figlio del nodo escludendo tag annidati.
fn direct_txt(el: &ElementRef<'_>) -> String {
    let mut buf = String::new();
    for child in el.children() {
        if let Some(txt) = child.value().as_text() {
            buf.push_str(txt.text.as_ref());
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

/// Estrae il nome/link/ruolo/slug di una persona (driver, fantino, allenatore, proprietario).
fn extract_person(
    item: &ElementRef<'_>,
    base: &Url,
    link_sel: &Selector,
    span_title_sel: &Selector,
    prefixes: &[&str],
) -> (Option<String>, Option<String>, Option<String>, Option<String>) {
    if let Some(a) = item.select(link_sel).next() {
        let name = Some(elem_text(&a)).filter(|s| !s.is_empty());
        let mut role = None;
        let mut slug = None;
        let mut url = None;
        if let Some(href) = a.value().attr("href") {
            if let Some(full) = resolve_href(base, href) {
                if full.contains("/statistiche/driver/") {
                    role = Some("driver".to_string());
                } else if full.contains("/statistiche/fantino/") {
                    role = Some("fantino".to_string());
                }
                slug = extract_last_path_segment(&full);
                url = Some(full);
            }
        }
        return (name, role, slug, url);
    }
    for sp in item.select(span_title_sel) {
        let title_raw = sp.value().attr("title").unwrap_or("");
        let title_low = title_raw.to_ascii_lowercase();
        if let Some(pref) = prefixes.iter().find(|p| title_low.starts_with(**p)) {
            let txt = elem_text(&sp);
            let name = if !txt.is_empty() { txt } else { strip_role_prefix(title_raw) };
            if !name.is_empty() {
                let role = if pref.starts_with("driver") {
                    Some("driver".to_string())
                } else if pref.starts_with("fantino") {
                    Some("fantino".to_string())
                } else {
                    None
                };
                return (Some(name), role, None, None);
            }
        }
    }
    (None, None, None, None)
}

/// Estrae nome corsa, montepremi, distanza, tipo pista e terreno dall'intestazione `h4.title.is-5`.
fn parse_corsa_header(
    corsa: &ElementRef<'_>,
    fallback_num: u32,
) -> (String, Option<f64>, Option<u32>, Option<String>, Option<String>) {
    static PRIZE_RE: OnceLock<Regex> = OnceLock::new();
    let prize_re = PRIZE_RE.get_or_init(|| Regex::new(r"(?i)(?:Euro|[€£$])\s*([\d\.,]+)").unwrap());
    static DIST_RE: OnceLock<Regex> = OnceLock::new();
    let dist_re = DIST_RE.get_or_init(|| Regex::new(r"(?i)Metri\s*(\d+)").unwrap());
    static GOING_RE: OnceLock<Regex> = OnceLock::new();
    let going_re = GOING_RE.get_or_init(|| {
        Regex::new(r"(?i)\b(Duro|Buono|Morbido|M\.?\s*Pesante|L\.?\s*Pesante|Pesante|All Weather|Sabbia|Heavy|Soft|Good to Soft|Good|Firm|Standard)\b").unwrap()
    });
    let h4_sel = Selector::parse("h4.title.is-5").unwrap();
    let small_sel = Selector::parse("small").unwrap();

    let mut race_name = format!("Corsa {fallback_num}");
    let (mut prize, mut dist, mut track_type, mut going) = (None, None, None, None);
    if let Some(h4) = corsa.select(&h4_sel).next() {
        let d = direct_txt(&h4);
        if !d.is_empty() {
            race_name = d;
        }
        if let Some(small) = h4.select(&small_sel).next() {
            let st = elem_text(&small);
            prize = prize_re.captures(&st).and_then(|c| parse_it_number(&c[1]));
            if let Some(c) = dist_re.captures(&st) {
                dist = c[1].parse::<u32>().ok();
                for part in st[c.get(0).unwrap().end()..].split(" - ").map(str::trim) {
                    if part.is_empty() { continue; }
                    if going.is_none() {
                        going = going_re.find(part).map(|m| m.as_str().to_string());
                    }
                    let low = part.to_ascii_lowercase();
                    if track_type.is_none()
                        && (part.starts_with("P.") || low.contains("pista") || low.contains("weather") || low.contains("sabbia") || low.contains("erba"))
                    {
                        track_type = Some(part.to_string());
                    }
                }
            }
        }
    }
    (race_name, prize, dist, track_type, going)
}

/// Crea uno slug sicuro e deterministico per cavalli esteri privi di link `/prestazioni/`.
fn fallback_horse_id(name: &str, saddle: Option<u32>) -> String {
    let mut slug = String::with_capacity(name.len());
    let mut prev_us = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_us = false;
        } else if !prev_us && !slug.is_empty() {
            slug.push('_');
            prev_us = true;
        }
    }
    let slug = slug.trim_matches('_');
    if slug.is_empty() {
        format!("ext_{}", saddle.unwrap_or(0))
    } else {
        format!("ext_{slug}")
    }
}

/// Estrae tutti i campi del singolo cavallo partente dal blocco `.list-group-item-condensed`.
fn parse_runner(item: &ElementRef<'_>, base: &Url) -> Option<RunnerEntry> {
    static HORSE_RE: OnceLock<Regex> = OnceLock::new();
    let horse_re = HORSE_RE.get_or_init(|| Regex::new(r"/prestazioni/([GT])/([^/?]+)").unwrap());
    static PEDIGREE_RE: OnceLock<Regex> = OnceLock::new();
    let pedigree_re = PEDIGREE_RE
        .get_or_init(|| Regex::new(r"([A-Za-z0-9'’\-\. ]+?)\s+e\s+([A-Za-z0-9'’\-\. ]+)").unwrap());

    let span_sel = Selector::parse("span").unwrap();
    let small_sel = Selector::parse("small").unwrap();
    let span_title_sel = Selector::parse("span[title]").unwrap();

    let (mut draw_stall, mut saddle_number, mut is_scratched) = (None, None, false);
    if let Some(h4) = item.select(&Selector::parse("h4.title.is-4").unwrap()).next() {
        draw_stall = h4
            .select(&Selector::parse("small[title='steccato']").unwrap())
            .next()
            .and_then(|s| elem_text(&s).trim_matches(|c: char| c == '(' || c == ')' || c.is_whitespace()).parse::<u32>().ok());
        let txt = direct_txt(&h4);
        let up = txt.to_ascii_uppercase();
        if up.contains("RT") || up.contains("RIT") {
            is_scratched = true;
            let digits: String = txt.chars().filter(|c| c.is_ascii_digit()).collect();
            saddle_number = digits.parse::<u32>().ok();
        } else {
            saddle_number = txt.parse::<u32>().ok();
        }
    }

    let (mut rating_current, mut rating_prev, mut rpr_rating) = (None, None, None);
    for el in item.select(&Selector::parse("span.tag-rating").unwrap()) {
        let title = el.value().attr("title").unwrap_or("").to_ascii_lowercase();
        let main_val = parse_it_number(&direct_txt(&el));
        let prev_val = el.select(&small_sel).next().and_then(|sm| {
            parse_it_number(elem_text(&sm).trim_matches(|c: char| c == '(' || c == ')'))
        });
        if title.contains("racing post") || title.contains("rpr") {
            rpr_rating = main_val;
            if rating_current.is_none() { rating_current = main_val; }
        } else {
            rating_current = main_val;
            rating_prev = prev_val;
        }
    }

    let (mut odds_current, mut odds_opening) = (None, None);
    if let Some(el) = item.select(&Selector::parse("span.tag-quota-fissa").unwrap()).next() {
        odds_current = parse_it_number(&direct_txt(&el)).filter(|&q| q >= 1.0);
        odds_opening = el.select(&small_sel).next().and_then(|sm| {
            parse_it_number(elem_text(&sm).trim_matches(|c: char| c == '(' || c == ')'))
        }).filter(|&q| q >= 1.0);
    }

    let weight_kg = item.select(&Selector::parse("span.tag-peso").unwrap()).next().and_then(|s| parse_it_number(&elem_text(&s)));

    let (horse_id, horse_name, horse_bio_code, prestazioni_url) =
        if let Some(h_link) = item.select(&Selector::parse("a[href*='/prestazioni/']").unwrap()).next() {
            let p_url = h_link.value().attr("href").and_then(|h| resolve_href(base, h))?;
            let hid = horse_re.captures(&p_url)?[2].to_string();
            let hname = h_link
                .select(&span_sel)
                .find(|s| !s.value().classes().any(|c| c == "tag"))
                .map(|s| elem_text(&s))
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| hid.clone());
            let bio = h_link
                .select(&Selector::parse("span.tag-info-cavallo").unwrap())
                .next()
                .map(|s| elem_text(&s))
                .filter(|s| !s.is_empty());
            (hid, hname, bio, Some(p_url))
        } else {
            // Priorità al bottone cavallo reale `<a disabled class="button ... is-snai-2"><span>NOME</span></a>`
            let mut hname = item
                .select(&Selector::parse("a.button.is-snai-2").unwrap())
                .next()
                .and_then(|a| {
                    a.select(&span_sel)
                        .find(|s| !s.value().classes().any(|c| c == "tag"))
                        .map(|s| elem_text(&s))
                        .filter(|s| !s.is_empty())
                        .or_else(|| Some(elem_text(&a)).filter(|s| !s.is_empty()))
                });
            let is_person_el = |el: &ElementRef<'_>| -> bool {
                el.select(&span_title_sel).any(|sp| {
                    let tl = sp.value().attr("title").unwrap_or("").to_ascii_lowercase();
                    tl.starts_with("fantino:")
                        || tl.starts_with("driver:")
                        || tl.starts_with("allenatore:")
                        || tl.starts_with("proprietario:")
                })
            };
            if hname.is_none() {
                let fb_sel = Selector::parse("h5, a.has-text-weight-bold, p.title").unwrap();
                hname = item
                    .select(&fb_sel)
                    .filter(|e| !is_person_el(e))
                    .map(|e| elem_text(&e))
                    .find(|s| !s.is_empty() && s.len() <= 64);
            }
            if hname.is_none() {
                hname = item
                    .select(&span_sel)
                    .find(|s| {
                        !s.value().classes().any(|c| c == "tag")
                            && s.value().attr("title").is_none()
                            && !s.ancestors().any(|a| {
                                a.value().as_element().map(|el| el.name() == "h4").unwrap_or(false)
                            })
                    })
                    .map(|s| elem_text(&s))
                    .filter(|s| !s.is_empty() && s.len() <= 64);
            }
            let hname = hname?;
            if saddle_number.is_none() && odds_current.is_none() && weight_kg.is_none() && rating_current.is_none() {
                return None;
            }
            let bio = item
                .select(&Selector::parse("span.tag-info-cavallo").unwrap())
                .next()
                .map(|s| elem_text(&s))
                .filter(|s| !s.is_empty());
            (fallback_horse_id(&hname, saddle_number), hname, bio, None)
        };
    let (sex, coat, age) = horse_bio_code.as_deref().map(parse_bio_code).unwrap_or((None, None, None));

    let (dj_name, dj_role, dj_slug, dj_url) = extract_person(
        item, base,
        &Selector::parse("a[href*='/statistiche/driver/'], a[href*='/statistiche/fantino/']").unwrap(),
        &span_title_sel, &["driver:", "fantino:"],
    );
    let (tr_name, _, tr_slug, tr_url) = extract_person(
        item, base,
        &Selector::parse("a[href*='/statistiche/allenatore/']").unwrap(),
        &span_title_sel, &["allenatore:"],
    );
    let (owner_name, _, _, _) = extract_person(
        item, base,
        &Selector::parse("a[href*='/statistiche/proprietario/']").unwrap(),
        &span_title_sel, &["proprietario:"],
    );

    let (mut sire, mut dam) = (None, None);
    for el in item.select(&Selector::parse("p, div").unwrap()) {
        let dt = direct_txt(&el);
        if dt.contains(" e ") && dt.len() < 120 && !dt.contains("Euro") {
            if let Some(c) = pedigree_re.captures(&dt) {
                sire = Some(normalize_ws(&c[1]));
                dam = Some(normalize_ws(&c[2]));
                break;
            }
        }
    }

    Some(RunnerEntry {
        horse_id, horse_name, horse_bio_code, sex, coat, age,
        prestazioni_url, saddle_number, draw_stall, is_scratched,
        recent_form_code: item.select(&Selector::parse("p[title='ultime 3 prestazioni']").unwrap()).next().map(|p| elem_text(&p)).filter(|s| !s.is_empty()),
        entry_distance_m: item.select(&Selector::parse("span.tag-distanza").unwrap()).next().and_then(|s| parse_it_number(&elem_text(&s))).map(|v| v.round() as u32),
        weight_kg,
        equipment: item.select(&Selector::parse("span.tag-finimenti").unwrap()).next().map(|s| elem_text(&s)).filter(|s| !s.is_empty()),
        rating_current, rating_prev, rpr_rating, odds_current, odds_opening,
        driver_jockey_name: dj_name, driver_jockey_role: dj_role, driver_jockey_slug: dj_slug, driver_jockey_url: dj_url,
        is_apprentice: elem_text(item).contains("(*)"),
        trainer_name: tr_name, trainer_slug: tr_slug, trainer_url: tr_url, owner_name, sire, dam,
        actual_finish: None, actual_finish_pos: None, actual_time_or_margin: None,
        actual_tote_odds: None, actual_place_payout_eur: None,
    })
}

/// Esegue il parsing completo di una pagina riunione `/partenti/...`.
pub fn parse_meeting_partenti_page(html: &str, base_url: &str, meeting: &MeetingSummary) -> Result<Vec<RaceDetail>> {
    static RACE_URL_RE: OnceLock<Regex> = OnceLock::new();
    let race_re = RACE_URL_RE.get_or_init(|| Regex::new(r"/partenti/(esteri/)?([GT])/([^/?]+)/(\d{4}-\d{2}-\d{2})/([^/?]+)").unwrap());
    static CORSA_LINK_RE: OnceLock<Regex> = OnceLock::new();
    let corsa_link_re = CORSA_LINK_RE.get_or_init(|| Regex::new(r"(?i)Corsa\s+(\d+)(?:\s+delle\s+(\d{1,2}:\d{2}))?").unwrap());
    static CAT_RE: OnceLock<Regex> = OnceLock::new();
    let cat_re = CAT_RE.get_or_init(|| Regex::new(r"\(([^()]+)\)\s*$").unwrap());

    let base = Url::parse(base_url).context("base_url non valida")?;
    let doc = Html::parse_document(html);
    let item_sel = Selector::parse(".list-group-item").unwrap();
    let corsa_link_sel = Selector::parse("a[href*='/partenti/']").unwrap();
    let sub_sel = Selector::parse("p.subtitle.is-6").unwrap();

    let mut races: Vec<RaceDetail> = Vec::new();
    let mut current: Option<RaceDetail> = None;

    for item in doc.select(&item_sel) {
        if item.value().classes().any(|c| c == "list-group-item-corsa") {
            if let Some(prev) = current.take() { races.push(prev); }
            let mut snai_race_id = String::new();
            let mut race_number = (races.len() + 1) as u32;
            let mut scheduled_time = String::new();
            let mut source_url = meeting.url.clone();
            if let Some(link) = item.select(&corsa_link_sel).next() {
                if let Some(full) = link.value().attr("href").and_then(|h| resolve_href(&base, h)) {
                    if let Some(c) = race_re.captures(&full) { snai_race_id = c[5].to_string(); }
                    source_url = full;
                }
                if let Some(c) = corsa_link_re.captures(&elem_text(&link)) {
                    race_number = c[1].parse::<u32>().unwrap_or(race_number);
                    if let Some(tm) = c.get(2) { scheduled_time = tm.as_str().to_string(); }
                }
            }
            let matched = meeting.races.iter().find(|rs| (!snai_race_id.is_empty() && rs.snai_race_id == snai_race_id) || rs.race_number == race_number);
            let mut is_tqq = false;
            if let Some(rs) = matched {
                is_tqq = rs.is_tqq;
                if snai_race_id.is_empty() { snai_race_id = rs.snai_race_id.clone(); }
                if scheduled_time.is_empty() { scheduled_time = rs.scheduled_time.clone(); }
                source_url = rs.url.clone();
            }
            if snai_race_id.is_empty() { snai_race_id = race_number.to_string(); }
            let (race_name, prize_eur, distance_m, track_type, going) = parse_corsa_header(&item, race_number);
            let conditions_text = item.select(&sub_sel).next().map(|s| elem_text(&s)).filter(|s| !s.is_empty());
            let race_category = conditions_text.as_deref().and_then(|t| cat_re.captures(t)).map(|c| c[1].trim().to_string());
            current = Some(RaceDetail {
                meeting_date: meeting.meeting_date.clone(), track_code: meeting.track_code.clone(),
                track_name: meeting.track_name.clone(), discipline: meeting.discipline,
                is_foreign: meeting.is_foreign, snai_race_id, race_number, scheduled_time, is_tqq,
                race_name, race_category, conditions_text, prize_eur, distance_m, track_type,
                specialty: None, going, commentary: None, source_url, has_result: false,
                win_payout_eur: None, place_payouts_text: None, exacta_payout_eur: None,
                trio_payout_eur: None, result_url: None, result_updated_at: None, runners: Vec::new(),
            });
        } else if item.value().classes().any(|c| c == "list-group-item-condensed") {
            if let (Some(ref mut race), Some(r)) = (current.as_mut(), parse_runner(&item, &base)) {
                race.runners.push(r);
            }
        }
    }
    if let Some(prev) = current.take() { races.push(prev); }
    Ok(races)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ippica_contracts::Discipline;

    /// Verifica il parsing di una riunione con cavallo attivo, quota fissa e cavallo ritirato.
    #[test]
    fn test_parse_meeting_partenti_runner_and_rt() {
        let html = r#"<html><body>
          <div class="list-group-item list-group-item-corsa">
            <a href="https://ippica.snai.it/partenti/G/IT11/2026-12-27/213?signature=x">Corsa 1 delle 14:23</a>
            <h4 class="title is-5">PREMIO TEST <small>- Euro 5.500 - Metri 1500 - P.Grande - Morbido</small></h4>
          </div>
          <div class="list-group-item list-group-item-condensed">
            <h4 class="title is-4">1 <small title="steccato">(4)</small></h4>
            <a href="/prestazioni/G/IT99/IT11/2026-12-27/213?signature=h1"><span>ALPHA</span><span class="tag tag-info-cavallo">mb4</span></a>
            <span class="tag tag-rating" title="Official Rating (OR)">80</span>
            <span class="tag tag-rating" title="Racing Post Rating (RPR)">86</span>
            <span class="tag tag-quota-fissa">2,75 <small>(3,00)</small></span>
            <span title="fantino: Smith John">Smith John</span>
          </div>
          <div class="list-group-item list-group-item-condensed">
            <h4 class="title is-4">RT</h4>
            <a href="/prestazioni/G/IT98/IT11/2026-12-27/213?signature=h2"><span>BETA</span></a>
          </div>
        </body></html>"#;
        let m = MeetingSummary {
            section: "oggi".into(), meeting_date: "2026-12-27".into(), track_code: "IT11".into(),
            track_name: "Napoli".into(), discipline: Discipline::Galoppo, is_foreign: false,
            url: "https://ippica.snai.it/partenti/G/IT11/2026-12-27".into(), pdf_url: None, races: vec![],
        };
        let races = parse_meeting_partenti_page(html, "https://ippica.snai.it", &m).unwrap();
        assert_eq!(races.len(), 1);
        assert_eq!(races[0].distance_m, Some(1500));
        assert_eq!(races[0].going.as_deref(), Some("Morbido"));
        assert_eq!(races[0].runners[0].draw_stall, Some(4));
        assert_eq!(races[0].runners[0].rating_current, Some(80.0));
        assert_eq!(races[0].runners[0].rpr_rating, Some(86.0));
        assert_eq!(races[0].runners[0].odds_current, Some(2.75));
        assert_eq!(races[0].runners[0].odds_opening, Some(3.0));
        assert!(races[0].runners[1].is_scratched);
    }

    /// Verifica che i partenti galoppo esteri privi di link `/prestazioni/` estraggano il cavallo e non il fantino.
    #[test]
    fn test_parse_foreign_galoppo_runner_without_prestazioni_link() {
        let html = r#"<html><body>
          <div class="list-group-item list-group-item-corsa">
            <a href="https://ippica.snai.it/partenti/esteri/G/AUGRG/2026-12-27/1?signature=x">Corsa 1 delle 5:50</a>
            <h4 class="title is-5">GERALDTON OPENER <small>- Euro 15.000 - Metri 1200</small></h4>
          </div>
          <div class="list-group-item list-group-item-condensed">
            <h4 class="title is-4">1</h4>
            <a disabled="disabled" class="button is-flex is-snai-2"><span>AUBURN</span></a>
            <span class="tag tag-peso">58</span>
            <span class="tag tag-quota-fissa">13,25 <small>(13,25)</small></span>
            <strong><span title="fantino: Kyra Yuill">Kyra Yuill</span></strong>
          </div>
        </body></html>"#;
        let m = MeetingSummary {
            section: "oggi".into(), meeting_date: "2026-12-27".into(), track_code: "AUGRG".into(),
            track_name: "Geraldton".into(), discipline: Discipline::Galoppo, is_foreign: true,
            url: "https://ippica.snai.it/partenti/esteri/G/AUGRG/2026-12-27".into(), pdf_url: None, races: vec![],
        };
        let races = parse_meeting_partenti_page(html, "https://ippica.snai.it", &m).unwrap();
        assert_eq!(races.len(), 1);
        assert_eq!(races[0].runners.len(), 1);
        let r = &races[0].runners[0];
        assert_eq!(r.horse_name, "AUBURN");
        assert_eq!(r.horse_id, "ext_auburn");
        assert_eq!(r.driver_jockey_name.as_deref(), Some("Kyra Yuill"));
        assert_eq!(r.saddle_number, Some(1));
        assert_eq!(r.odds_current, Some(13.25));
        assert!(r.prestazioni_url.is_none());
    }
}
