use crate::client::resolve_url_against;
use crate::models::{Discipline, MeetingSummary, RaceDetail, RaceSummary, RunnerEntry};
use crate::parser::utils::{
    direct_text, element_text, extract_last_path_segment, normalize_ws, parse_bio_code,
    parse_it_number, strip_role_prefix,
};
use anyhow::{Context, Result};
use regex::Regex;
use scraper::{ElementRef, Html, Selector};
use std::sync::OnceLock;
use url::Url;

fn meeting_url_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"/partenti/(esteri/)?([GT])/([^/?]+)/(\d{4}-\d{2}-\d{2})(?:/)?(?:\?|$)")
            .expect("regex meeting valida")
    })
}

fn race_url_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"/partenti/(esteri/)?([GT])/([^/?]+)/(\d{4}-\d{2}-\d{2})/([^/?]+)")
            .expect("regex corsa valida")
    })
}

fn horse_url_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"/prestazioni/([GT])/([^/?]+)").expect("regex cavallo valida"))
}

pub fn parse_partenti_index(html: &str, base_url: &str) -> Result<Vec<MeetingSummary>> {
    let base = Url::parse(base_url).context("base_url non valida")?;
    let doc = Html::parse_document(html);

    let msg_sel = Selector::parse("div.message.is-snai-1").unwrap();
    let header_sel = Selector::parse(".message-header").unwrap();
    let row_sel = Selector::parse(".message-body .list-group-item").unwrap();
    let meeting_link_sel = Selector::parse("a.button.is-snai-2[href*='/partenti/']").unwrap();
    let span_sel = Selector::parse("span").unwrap();
    let pdf_sel = Selector::parse("a[href*='.pdf']").unwrap();
    let race_link_sel = Selector::parse("a.button[href*='/partenti/']").unwrap();
    let race_num_sel = Selector::parse("span.tag-numero-corsa").unwrap();
    let race_time_sel = Selector::parse("span.tag-orario").unwrap();
    let tris_sel = Selector::parse("span.tag-tris").unwrap();

    let mut meetings = Vec::new();

    for msg in doc.select(&msg_sel) {
        let header_text = msg
            .select(&header_sel)
            .next()
            .map(|h| element_text(&h))
            .unwrap_or_default()
            .to_ascii_lowercase();

        let section = if header_text.contains("oggi") {
            "oggi"
        } else if header_text.contains("domani") {
            "domani"
        } else if header_text.contains("dichiarati") {
            "dichiarati"
        } else {
            continue;
        };

        for row in msg.select(&row_sel) {
            let Some(m_link) = row.select(&meeting_link_sel).next() else {
                continue;
            };
            let Some(href) = m_link.value().attr("href") else {
                continue;
            };
            let Ok(meeting_url) = resolve_url_against(&base, href) else {
                continue;
            };
            let Some(caps) = meeting_url_re().captures(&meeting_url) else {
                continue;
            };

            let Some(discipline) = Discipline::from_code(&caps[2]) else {
                continue;
            };
            let track_code = caps[3].to_string();
            let meeting_date = caps[4].to_string();
            let is_foreign = caps.get(1).is_some() || !track_code.starts_with("IT");

            let track_name = m_link
                .select(&span_sel)
                .find(|s| !s.value().classes().any(|c| c == "tag"))
                .map(|s| element_text(&s))
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| {
                    let raw = element_text(&m_link);
                    raw.trim_end_matches("GL")
                        .trim_end_matches("TR")
                        .trim()
                        .to_string()
                });

            let pdf_url = row
                .select(&pdf_sel)
                .next()
                .and_then(|a| a.value().attr("href"))
                .and_then(|h| resolve_url_against(&base, h).ok());

            let mut races = Vec::new();
            for r_link in row.select(&race_link_sel) {
                let Some(r_href) = r_link.value().attr("href") else {
                    continue;
                };
                let Ok(race_url) = resolve_url_against(&base, r_href) else {
                    continue;
                };
                let Some(r_caps) = race_url_re().captures(&race_url) else {
                    continue;
                };
                let snai_race_id = r_caps[5].to_string();
                let race_number = r_link
                    .select(&race_num_sel)
                    .next()
                    .and_then(|s| element_text(&s).parse::<u32>().ok())
                    .unwrap_or((races.len() + 1) as u32);
                let scheduled_time = r_link
                    .select(&race_time_sel)
                    .next()
                    .map(|s| element_text(&s))
                    .unwrap_or_default();
                let is_tqq = r_link.select(&tris_sel).next().is_some();

                races.push(RaceSummary {
                    snai_race_id,
                    race_number,
                    scheduled_time,
                    is_tqq,
                    url: race_url,
                });
            }

            meetings.push(MeetingSummary {
                section: section.to_string(),
                meeting_date,
                track_code,
                track_name,
                discipline,
                is_foreign,
                url: meeting_url,
                pdf_url,
                races,
            });
        }
    }

    Ok(meetings)
}

/// Parsing di una singola pagina riunione `/partenti/{G|T}/{track}/{date}` che contiene tutte le corse della giornata.
pub fn parse_meeting_partenti_page(
    html: &str,
    base_url: &str,
    meeting: &MeetingSummary,
) -> Result<Vec<RaceDetail>> {
    let base = Url::parse(base_url).context("base_url non valida")?;
    let doc = Html::parse_document(html);

    let item_sel = Selector::parse(".list-group-item").unwrap();
    let corsa_link_sel = Selector::parse("a[href*='/partenti/']").unwrap();
    let h4_title_sel = Selector::parse("h4.title.is-5").unwrap();
    let small_sel = Selector::parse("small").unwrap();
    let subtitle_sel = Selector::parse("p.subtitle.is-6").unwrap();

    static CORSA_LINK_RE: OnceLock<Regex> = OnceLock::new();
    let corsa_link_re = CORSA_LINK_RE
        .get_or_init(|| Regex::new(r"(?i)Corsa\s+(\d+)(?:\s+delle\s+(\d{1,2}:\d{2}))?").unwrap());

    let mut races: Vec<RaceDetail> = Vec::new();
    let mut current: Option<RaceDetail> = None;

    for item in doc.select(&item_sel) {
        let is_corsa = item.value().classes().any(|c| c == "list-group-item-corsa");
        let is_runner = item
            .value()
            .classes()
            .any(|c| c == "list-group-item-condensed");

        if is_corsa {
            if let Some(prev) = current.take() {
                races.push(prev);
            }

            let mut snai_race_id = String::new();
            let mut race_number = (races.len() + 1) as u32;
            let mut scheduled_time = String::new();
            let mut source_url = meeting.url.clone();

            if let Some(link) = item.select(&corsa_link_sel).next() {
                if let Some(href) = link.value().attr("href") {
                    if let Ok(full) = resolve_url_against(&base, href) {
                        if let Some(caps) = race_url_re().captures(&full) {
                            snai_race_id = caps[5].to_string();
                        }
                        source_url = full;
                    }
                }
                let ltxt = element_text(&link);
                if let Some(c) = corsa_link_re.captures(&ltxt) {
                    if let Ok(n) = c[1].parse::<u32>() {
                        race_number = n;
                    }
                    if let Some(tm) = c.get(2) {
                        scheduled_time = tm.as_str().to_string();
                    }
                }
            }

            let matched = meeting.races.iter().find(|rs| {
                (!snai_race_id.is_empty() && rs.snai_race_id == snai_race_id)
                    || rs.race_number == race_number
            });
            let mut is_tqq = false;
            if let Some(rs) = matched {
                is_tqq = rs.is_tqq;
                if snai_race_id.is_empty() {
                    snai_race_id = rs.snai_race_id.clone();
                }
                if scheduled_time.is_empty() {
                    scheduled_time = rs.scheduled_time.clone();
                }
                source_url = rs.url.clone();
            }
            if snai_race_id.is_empty() {
                snai_race_id = race_number.to_string();
            }

            let (race_name, prize_eur, distance_m, track_type, going) =
                parse_corsa_h4(&item, &h4_title_sel, &small_sel, race_number);
            let (conditions_text, race_category) = parse_corsa_subtitle(&item, &subtitle_sel);

            current = Some(RaceDetail {
                meeting_date: meeting.meeting_date.clone(),
                track_code: meeting.track_code.clone(),
                track_name: meeting.track_name.clone(),
                discipline: meeting.discipline,
                is_foreign: meeting.is_foreign,
                snai_race_id,
                race_number,
                scheduled_time,
                is_tqq,
                race_name,
                race_category,
                conditions_text,
                prize_eur,
                distance_m,
                track_type,
                specialty: None,
                going,
                commentary: None,
                source_url,
                has_result: false,
                win_payout_eur: None,
                place_payouts_text: None,
                exacta_payout_eur: None,
                trio_payout_eur: None,
                result_url: None,
                result_updated_at: None,
                runners: Vec::new(),
            });
        } else if is_runner {
            if let Some(ref mut race) = current {
                if let Some(runner) = parse_runner_element(&item, &base) {
                    race.runners.push(runner);
                }
            }
        }
    }

    if let Some(prev) = current.take() {
        races.push(prev);
    }

    Ok(races)
}

pub fn parse_race_page(
    html: &str,
    base_url: &str,
    meeting: &MeetingSummary,
    race_summary: &RaceSummary,
) -> Result<RaceDetail> {
    let base = Url::parse(base_url).context("base_url non valida")?;
    let doc = Html::parse_document(html);

    let corsa_sel = Selector::parse(".list-group-item-corsa").unwrap();
    let h4_title_sel = Selector::parse("h4.title.is-5").unwrap();
    let small_sel = Selector::parse("small").unwrap();
    let subtitle_sel = Selector::parse("p.subtitle.is-6").unwrap();
    let runner_sel = Selector::parse(".list-group-item.list-group-item-condensed").unwrap();

    let mut race_name = format!("Corsa {}", race_summary.race_number);
    let mut prize_eur = None;
    let mut distance_m = None;
    let mut track_type = None;
    let mut going = None;
    let mut conditions_text = None;
    let mut race_category = None;

    if let Some(corsa) = doc.select(&corsa_sel).next() {
        let (rn, pr, di, tt, go) =
            parse_corsa_h4(&corsa, &h4_title_sel, &small_sel, race_summary.race_number);
        race_name = rn;
        prize_eur = pr;
        distance_m = di;
        track_type = tt;
        going = go;
        let (ct, rc) = parse_corsa_subtitle(&corsa, &subtitle_sel);
        conditions_text = ct;
        race_category = rc;
    }

    let commentary = extract_commentary(&doc);

    let mut runners = Vec::new();
    for item in doc.select(&runner_sel) {
        if let Some(runner) = parse_runner_element(&item, &base) {
            runners.push(runner);
        }
    }

    Ok(RaceDetail {
        meeting_date: meeting.meeting_date.clone(),
        track_code: meeting.track_code.clone(),
        track_name: meeting.track_name.clone(),
        discipline: meeting.discipline,
        is_foreign: meeting.is_foreign,
        snai_race_id: race_summary.snai_race_id.clone(),
        race_number: race_summary.race_number,
        scheduled_time: race_summary.scheduled_time.clone(),
        is_tqq: race_summary.is_tqq,
        race_name,
        race_category,
        conditions_text,
        prize_eur,
        distance_m,
        track_type,
        specialty: None,
        going,
        commentary,
        source_url: race_summary.url.clone(),
        has_result: false,
        win_payout_eur: None,
        place_payouts_text: None,
        exacta_payout_eur: None,
        trio_payout_eur: None,
        result_url: None,
        result_updated_at: None,
        runners,
    })
}

fn parse_corsa_h4(
    corsa: &ElementRef<'_>,
    h4_title_sel: &Selector,
    small_sel: &Selector,
    fallback_race_number: u32,
) -> (String, Option<f64>, Option<u32>, Option<String>, Option<String>) {
    static PRIZE_RE: OnceLock<Regex> = OnceLock::new();
    let prize_re = PRIZE_RE.get_or_init(|| {
        Regex::new(r"(?i)(?:Euro|[€£$])\s*([\d\.,]+)").expect("regex prize valida")
    });
    static DIST_RE: OnceLock<Regex> = OnceLock::new();
    let dist_re =
        DIST_RE.get_or_init(|| Regex::new(r"(?i)Metri\s*(\d+)").expect("regex distance valida"));
    static GOING_RE: OnceLock<Regex> = OnceLock::new();
    let going_re = GOING_RE.get_or_init(|| {
        Regex::new(r"(?i)\b(Duro|Buono|Morbido|M\.?\s*Pesante|L\.?\s*Pesante|Pesante|All Weather|Sabbia|Heavy|Soft|Good to Soft|Good|Firm|Standard)\b").unwrap()
    });

    let mut race_name = format!("Corsa {fallback_race_number}");
    let mut prize_eur = None;
    let mut distance_m = None;
    let mut track_type = None;
    let mut going = None;

    if let Some(h4) = corsa.select(h4_title_sel).next() {
        let direct = direct_text(&h4);
        if !direct.is_empty() {
            race_name = direct;
        }
        if let Some(small) = h4.select(small_sel).next() {
            let small_txt = element_text(&small);
            if let Some(c) = prize_re.captures(&small_txt) {
                prize_eur = parse_it_number(&c[1]);
            }
            if let Some(c) = dist_re.captures(&small_txt) {
                distance_m = c[1].parse::<u32>().ok();
                let after_dist = &small_txt[c.get(0).unwrap().end()..];
                for part in after_dist.split(" - ") {
                    let p = part.trim();
                    if p.is_empty() {
                        continue;
                    }
                    if going.is_none() {
                        if let Some(gm) = going_re.find(p) {
                            going = Some(gm.as_str().to_string());
                        }
                    }
                    if track_type.is_none()
                        && (p.starts_with("P.")
                            || p.to_ascii_lowercase().contains("pista")
                            || p.to_ascii_lowercase().contains("weather")
                            || p.to_ascii_lowercase().contains("sabbia")
                            || p.to_ascii_lowercase().contains("erba"))
                    {
                        track_type = Some(p.to_string());
                    }
                }
            }
        }
    }

    (race_name, prize_eur, distance_m, track_type, going)
}

fn parse_corsa_subtitle(
    corsa: &ElementRef<'_>,
    subtitle_sel: &Selector,
) -> (Option<String>, Option<String>) {
    static CAT_RE: OnceLock<Regex> = OnceLock::new();
    let cat_re =
        CAT_RE.get_or_init(|| Regex::new(r"\(([^()]+)\)\s*$").expect("regex category valida"));

    if let Some(sub) = corsa.select(subtitle_sel).next() {
        let sub_txt = element_text(&sub);
        if !sub_txt.is_empty() {
            let cat = cat_re
                .captures(&sub_txt)
                .map(|c| c[1].trim().to_string())
                .filter(|s| !s.is_empty());
            return (Some(sub_txt), cat);
        }
    }
    (None, None)
}

pub fn parse_runner_element(item: &ElementRef<'_>, base: &Url) -> Option<RunnerEntry> {
    let saddle_h4_sel = Selector::parse("h4.title.is-4").unwrap();
    let stall_sel = Selector::parse("small[title='steccato']").unwrap();
    let form_sel = Selector::parse("p[title='ultime 3 prestazioni']").unwrap();
    let horse_link_sel = Selector::parse("a[href*='/prestazioni/']").unwrap();
    let span_sel = Selector::parse("span").unwrap();
    let small_sel = Selector::parse("small").unwrap();
    let info_cav_sel = Selector::parse("span.tag-info-cavallo").unwrap();
    let dist_sel = Selector::parse("span.tag-distanza").unwrap();
    let peso_sel = Selector::parse("span.tag-peso").unwrap();
    let finimenti_sel = Selector::parse("span.tag-finimenti").unwrap();
    let rating_sel = Selector::parse("span.tag-rating").unwrap();
    let odds_sel = Selector::parse("span.tag-quota-fissa").unwrap();
    let driver_link_sel =
        Selector::parse("a[href*='/statistiche/driver/'], a[href*='/statistiche/fantino/']")
            .unwrap();
    let trainer_link_sel = Selector::parse("a[href*='/statistiche/allenatore/']").unwrap();
    let owner_link_sel = Selector::parse("a[href*='/statistiche/proprietario/']").unwrap();
    let span_title_sel = Selector::parse("span[title]").unwrap();
    let p_sel = Selector::parse("p, div").unwrap();

    static PEDIGREE_RE: OnceLock<Regex> = OnceLock::new();
    let pedigree_re = PEDIGREE_RE
        .get_or_init(|| Regex::new(r"([A-Za-z0-9'’\-\. ]+?)\s+e\s+([A-Za-z0-9'’\-\. ]+)").unwrap());

    let h_link = item.select(&horse_link_sel).next()?;
    let h_href = h_link.value().attr("href")?;
    let prestazioni_url = resolve_url_against(base, h_href).ok()?;
    let h_caps = horse_url_re().captures(&prestazioni_url)?;
    let horse_id = h_caps[2].to_string();

    let horse_name = h_link
        .select(&span_sel)
        .find(|s| !s.value().classes().any(|c| c == "tag"))
        .map(|s| element_text(&s))
        .filter(|s| !s.is_empty())
        .or_else(|| {
            h_link
                .value()
                .attr("title")
                .map(|t| t.trim_start_matches("Prestazioni del cavallo ").trim().to_string())
        })
        .unwrap_or_else(|| horse_id.clone());

    let horse_bio_code = h_link
        .select(&info_cav_sel)
        .next()
        .map(|s| element_text(&s))
        .filter(|s| !s.is_empty());
    let (sex, coat, age) = horse_bio_code
        .as_deref()
        .map(parse_bio_code)
        .unwrap_or((None, None, None));

    let mut draw_stall = None;
    let mut saddle_number = None;
    let mut is_scratched = false;
    if let Some(h4) = item.select(&saddle_h4_sel).next() {
        if let Some(st) = h4.select(&stall_sel).next() {
            let st_txt = element_text(&st);
            let clean = st_txt.trim_matches(|c: char| c == '(' || c == ')' || c.is_whitespace());
            draw_stall = clean.parse::<u32>().ok();
        }
        let num_txt = direct_text(&h4);
        let upper = num_txt.to_ascii_uppercase();
        if upper.contains("RT") || upper.contains("RIT") {
            is_scratched = true;
            let digits: String = num_txt.chars().filter(|c| c.is_ascii_digit()).collect();
            if !digits.is_empty() {
                saddle_number = digits.parse::<u32>().ok();
            }
        } else {
            saddle_number = num_txt.parse::<u32>().ok();
        }
    }

    let recent_form_code = item
        .select(&form_sel)
        .next()
        .map(|p| element_text(&p))
        .filter(|s| !s.is_empty());

    let entry_distance_m = item
        .select(&dist_sel)
        .next()
        .and_then(|s| parse_it_number(&element_text(&s)))
        .map(|v| v.round() as u32);

    let weight_kg = item
        .select(&peso_sel)
        .next()
        .and_then(|s| parse_it_number(&element_text(&s)));

    let equipment = item
        .select(&finimenti_sel)
        .next()
        .map(|s| element_text(&s))
        .filter(|s| !s.is_empty());

    let rating_els: Vec<_> = item.select(&rating_sel).collect();
    let mut rating_current = None;
    let mut rating_prev = None;
    let mut rpr_rating = None;

    if rating_els.len() == 1 {
        let el = rating_els[0];
        let title = el.value().attr("title").unwrap_or("").to_ascii_lowercase();
        let main_val = parse_it_number(&direct_text(&el));
        let prev_val = el.select(&small_sel).next().and_then(|sm| {
            let t = element_text(&sm);
            parse_it_number(t.trim_matches(|c: char| c == '(' || c == ')'))
        });
        if title.contains("racing post") || title.contains("rpr") {
            rpr_rating = main_val;
            rating_current = main_val;
        } else {
            rating_current = main_val;
            rating_prev = prev_val;
        }
    } else if rating_els.len() >= 2 {
        for el in rating_els {
            let title = el.value().attr("title").unwrap_or("").to_ascii_lowercase();
            let main_val = parse_it_number(&direct_text(&el));
            if title.contains("official rating") || title.contains("(or)") {
                rating_current = main_val;
            } else if title.contains("racing post") || title.contains("rpr") {
                rpr_rating = main_val;
            } else if rating_current.is_none() {
                rating_current = main_val;
                rating_prev = el.select(&small_sel).next().and_then(|sm| {
                    parse_it_number(element_text(&sm).trim_matches(|c: char| c == '(' || c == ')'))
                });
            }
        }
        if rating_current.is_none() {
            rating_current = rpr_rating;
        }
    }

    let mut odds_current = None;
    let mut odds_opening = None;
    if let Some(el) = item.select(&odds_sel).next() {
        odds_current = parse_it_number(&direct_text(&el)).filter(|&q| q >= 1.0);
        odds_opening = el
            .select(&small_sel)
            .next()
            .and_then(|sm| {
                parse_it_number(element_text(&sm).trim_matches(|c: char| c == '(' || c == ')'))
            })
            .filter(|&q| q >= 1.0);
    }

    let mut driver_jockey_name = None;
    let mut driver_jockey_role = None;
    let mut driver_jockey_slug = None;
    let mut driver_jockey_url = None;
    let mut is_apprentice = false;

    if let Some(a) = item.select(&driver_link_sel).next() {
        let name = element_text(&a);
        if !name.is_empty() {
            driver_jockey_name = Some(name);
        }
        if let Some(href) = a.value().attr("href") {
            if let Ok(full) = resolve_url_against(base, href) {
                if full.contains("/statistiche/driver/") {
                    driver_jockey_role = Some("driver".to_string());
                } else if full.contains("/statistiche/fantino/") {
                    driver_jockey_role = Some("fantino".to_string());
                }
                driver_jockey_slug = extract_last_path_segment(&full);
                driver_jockey_url = Some(full);
            }
        }
    } else {
        for sp in item.select(&span_title_sel) {
            let title = sp.value().attr("title").unwrap_or("").to_ascii_lowercase();
            if title.starts_with("fantino:") || title.starts_with("driver:") {
                let txt = element_text(&sp);
                let fallback = strip_role_prefix(sp.value().attr("title").unwrap_or(""));
                let name = if !txt.is_empty() { txt } else { fallback };
                if !name.is_empty() {
                    driver_jockey_name = Some(name);
                    driver_jockey_role = Some(if title.starts_with("driver:") {
                        "driver".to_string()
                    } else {
                        "fantino".to_string()
                    });
                    break;
                }
            }
        }
    }

    if element_text(item).contains("(*)") {
        is_apprentice = true;
    }

    let mut trainer_name = None;
    let mut trainer_slug = None;
    let mut trainer_url = None;
    if let Some(a) = item.select(&trainer_link_sel).next() {
        let name = element_text(&a);
        if !name.is_empty() {
            trainer_name = Some(name);
        }
        if let Some(href) = a.value().attr("href") {
            if let Ok(full) = resolve_url_against(base, href) {
                trainer_slug = extract_last_path_segment(&full);
                trainer_url = Some(full);
            }
        }
    } else {
        for sp in item.select(&span_title_sel) {
            let title = sp.value().attr("title").unwrap_or("").to_ascii_lowercase();
            if title.starts_with("allenatore:") {
                let txt = element_text(&sp);
                let fallback = strip_role_prefix(sp.value().attr("title").unwrap_or(""));
                let name = if !txt.is_empty() { txt } else { fallback };
                if !name.is_empty() {
                    trainer_name = Some(name);
                    break;
                }
            }
        }
    }

    let mut owner_name = None;
    if let Some(a) = item.select(&owner_link_sel).next() {
        let name = element_text(&a);
        if !name.is_empty() {
            owner_name = Some(name);
        }
    } else {
        for sp in item.select(&span_title_sel) {
            let title = sp.value().attr("title").unwrap_or("").to_ascii_lowercase();
            if title.starts_with("proprietario:") {
                let txt = element_text(&sp);
                let fallback = strip_role_prefix(sp.value().attr("title").unwrap_or(""));
                let name = if !txt.is_empty() { txt } else { fallback };
                if !name.is_empty() {
                    owner_name = Some(name);
                    break;
                }
            }
        }
    }

    let mut sire = None;
    let mut dam = None;
    for el in item.select(&p_sel) {
        let dt = direct_text(&el);
        if dt.contains(" e ") && dt.len() < 120 {
            if let Some(c) = pedigree_re.captures(&dt) {
                let s = normalize_ws(&c[1]);
                let d = normalize_ws(&c[2]);
                if !s.is_empty() && !d.is_empty() && !s.contains("Euro") {
                    sire = Some(s);
                    dam = Some(d);
                    break;
                }
            }
        }
    }

    Some(RunnerEntry {
        horse_id,
        horse_name,
        horse_bio_code,
        sex,
        coat,
        age,
        prestazioni_url: Some(prestazioni_url),
        saddle_number,
        draw_stall,
        is_scratched,
        recent_form_code,
        entry_distance_m,
        weight_kg,
        equipment,
        rating_current,
        rating_prev,
        rpr_rating,
        odds_current,
        odds_opening,
        driver_jockey_name,
        driver_jockey_role,
        driver_jockey_slug,
        driver_jockey_url,
        is_apprentice,
        trainer_name,
        trainer_slug,
        trainer_url,
        owner_name,
        sire,
        dam,
        actual_finish: None,
        actual_finish_pos: None,
        actual_time_or_margin: None,
        actual_tote_odds: None,
        actual_place_payout_eur: None,
    })
}

fn extract_commentary(doc: &Html) -> Option<String> {
    let sel = Selector::parse("div.message, div.box, div.list-group-item").unwrap();
    let mut parts = Vec::new();
    for el in doc.select(&sel) {
        let cls = el.value().attr("class").unwrap_or("");
        if cls.contains("list-group-item-condensed") || cls.contains("list-group-item-corsa") {
            continue;
        }
        let txt = element_text(&el);
        if (txt.contains("Commento Corsa") || txt.contains("Signposts"))
            && !txt.contains("PREMIO ")
            && txt.len() < 3000
        {
            parts.push(txt);
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_partenti_index_italia_e_esteri() {
        let html = r#"
        <html><body><main>
        <div class="message is-snai-1">
          <div class="message-header">Partenti di Oggi</div>
          <div class="message-body is-paddingless">
            <div class="list-group-item list-group-item-odd">
              <a href="https://ippica.snai.it/partenti/G/IT11/2026-12-27?signature=abc123" class="button is-snai-2">
                <span>Napoli</span>
                <div class="tags"><span class="tag tag-galtro">GL</span></div>
              </a>
              <a href="https://ippica.snai.it/partenti/G/IT11/2026-12-27/213?signature=r1" class="button">
                <span class="tag tag-numero-corsa">1</span>
                <span class="tag tag-orario">14:23</span>
              </a>
              <a href="https://ippica.snai.it/partenti/G/IT11/2026-12-27/211?signature=r6" class="button is-snai-6">
                <span class="tag tag-numero-corsa">6</span>
                <span class="tag tag-orario">17:15</span>
                <span class="tag tag-tris">TQQ</span>
              </a>
            </div>
            <div class="list-group-item list-group-item-even">
              <a href="/partenti/esteri/G/GBHEG/2026-12-27?signature=ukmeet" class="button is-snai-2">
                <span>Hereford</span>
                <span class="tag">GL</span>
              </a>
              <a href="/partenti/esteri/G/GBHEG/2026-12-27/1?signature=ukr1" class="button">
                <span class="tag tag-numero-corsa">1</span>
                <span class="tag tag-orario">12:47</span>
              </a>
            </div>
          </div>
        </div>
        </main></body></html>"#;

        let meetings = parse_partenti_index(html, "https://ippica.snai.it").unwrap();
        assert_eq!(meetings.len(), 2);
        assert!(!meetings[0].is_foreign);
        assert!(meetings[0].races[1].is_tqq);
        assert!(meetings[1].is_foreign);
    }

    #[test]
    fn test_parse_meeting_partenti_page() {
        let html = r#"
        <html><body>
          <div class="list-group-item list-group-item-corsa">
            <a href="https://ippica.snai.it/partenti/G/IT11/2026-12-27/213?signature=r1" class="button is-snai-1">Corsa 1 delle 14:23</a>
            <h4 class="title is-5">PREMIO URGENTE <small> - Euro 5.500 Trio - Metri 1500 - P.Grande </small></h4>
          </div>
          <div class="list-group-item list-group-item-condensed">
            <h4 class="title is-4">1 <small title="steccato">(6)</small></h4>
            <a href="/prestazioni/G/IT35779/IT11/2026-12-27/213?signature=g1"><span>AUTRE ETAPE</span><span class="tag tag-info-cavallo">ms7</span></a>
            <span class="tag tag-peso">56,5</span>
            <span class="tag tag-quota-fissa">9,00 <small>(4,50)</small></span>
          </div>
          <div class="list-group-item list-group-item-corsa">
            <a href="https://ippica.snai.it/partenti/G/IT11/2026-12-27/211?signature=r6" class="button is-snai-1">Corsa 6 delle 17:15</a>
            <h4 class="title is-5">PREMIO TQQ <small> - Euro 20.000 - Metri 1600 </small></h4>
          </div>
          <div class="list-group-item list-group-item-condensed">
            <h4 class="title is-4">2 <small title="steccato">(3)</small></h4>
            <a href="/prestazioni/G/IT35800/IT11/2026-12-27/211?signature=g2"><span>SECOND HORSE</span></a>
          </div>
        </body></html>"#;

        let meeting = MeetingSummary {
            section: "oggi".into(),
            meeting_date: "2026-12-27".into(),
            track_code: "IT11".into(),
            track_name: "Napoli".into(),
            discipline: Discipline::Galoppo,
            is_foreign: false,
            url: "https://ippica.snai.it/partenti/G/IT11/2026-12-27".into(),
            pdf_url: None,
            races: vec![RaceSummary {
                snai_race_id: "211".into(),
                race_number: 6,
                scheduled_time: "17:15".into(),
                is_tqq: true,
                url: "https://ippica.snai.it/partenti/G/IT11/2026-12-27/211".into(),
            }],
        };

        let races =
            parse_meeting_partenti_page(html, "https://ippica.snai.it", &meeting).unwrap();
        assert_eq!(races.len(), 2);
        assert_eq!(races[0].snai_race_id, "213");
        assert_eq!(races[0].runners[0].horse_name, "AUTRE ETAPE");
        assert_eq!(races[1].race_number, 6);
        assert!(races[1].is_tqq);
        assert_eq!(races[1].runners[0].horse_name, "SECOND HORSE");
    }

    #[test]
    fn test_parse_trotto_race_with_rt_and_odds() {
        let html = r#"
        <html><body><main>
          <div class="list-group-item list-group-item-corsa">
            <h4 class="title is-5">PREMIO DONUM <small> - Euro 8.250 Trio - Metri 1640 </small></h4>
            <p class="subtitle is-6"><em>per femmine Europei di 2 anni</em> (PROF COND)</p>
          </div>
          <div class="list-group-item list-group-item-condensed">
            <h4 class="title is-4">3</h4>
            <p title="ultime 3 prestazioni">2-RP-4</p>
            <a href="https://ippica.snai.it/prestazioni/T/IT47997/IT40/2026-12-27/228?signature=sig1">
              <span>LUCE FAD</span>
              <span class="tag tag-info-cavallo">fb2</span>
            </a>
            <span class="tag tag-distanza" title="distanza del cavallo partente">1640</span>
            <span class="tag tag-quota-fissa" title="quota fissa (quota fissa iniziale)">&nbsp;3,00&nbsp;<small>(2,30)</small></span>
            <a href="https://ippica.snai.it/statistiche/driver/de+filippis+giuseppe">De Filippis Giuseppe</a>
            <a href="https://ippica.snai.it/statistiche/allenatore/T/fiore+cosimo">Fiore Cosimo</a>
            <div>Oasis Bi e Ulena Del Rio</div>
          </div>
          <div class="list-group-item list-group-item-condensed">
            <h4 class="title is-4">RT</h4>
            <a href="https://ippica.snai.it/prestazioni/T/IT47303/IT40/2026-12-27/228?signature=sig2">
              <span>LEONIDA FAS</span>
            </a>
          </div>
        </main></body></html>"#;

        let meeting = MeetingSummary {
            section: "oggi".into(),
            meeting_date: "2026-12-27".into(),
            track_code: "IT40".into(),
            track_name: "Roma".into(),
            discipline: Discipline::Trotto,
            is_foreign: false,
            url: "https://ippica.snai.it/partenti/T/IT40/2026-12-27".into(),
            pdf_url: None,
            races: vec![],
        };
        let rs = RaceSummary {
            snai_race_id: "228".into(),
            race_number: 1,
            scheduled_time: "12:45".into(),
            is_tqq: false,
            url: "https://ippica.snai.it/partenti/T/IT40/2026-12-27/228".into(),
        };

        let detail = parse_race_page(html, "https://ippica.snai.it", &meeting, &rs).unwrap();
        assert_eq!(detail.runners.len(), 2);
        assert_eq!(detail.runners[0].odds_current, Some(3.0));
        assert!(detail.runners[1].is_scratched);
    }

    #[test]
    fn test_parse_galoppo_italian_and_uk_foreign() {
        let html = r#"
        <html><body><main>
          <div class="list-group-item list-group-item-corsa">
            <h4 class="title is-5">PREMIO URGENTE <small> - Euro 5.500 Trio - Metri 1500 - P.Grande </small></h4>
            <p class="subtitle is-6">per cavalli di 3 anni ed oltre ( RECLAMARE )</p>
          </div>
          <div class="list-group-item list-group-item-condensed">
            <h4 class="title is-4">1 <small title="steccato">(6)</small></h4>
            <a href="/prestazioni/G/IT35779/IT11/2026-12-27/213?signature=g1"><span>AUTRE ETAPE</span><span class="tag tag-info-cavallo">ms7</span></a>
            <span class="tag tag-peso">56,5</span>
            <span class="tag tag-rating" title="rating erba">&nbsp;71&nbsp;<small>(72)</small></span>
          </div>
          <div class="list-group-item list-group-item-condensed">
            <h4 class="title is-4">2 <small title="steccato">(3)</small></h4>
            <a href="/prestazioni/G/UK7896165/GBHEG/2026-12-27/1?signature=uk1"><span>RED THUNDER</span></a>
            <span class="tag tag-rating" title="Official Rating (OR)">&nbsp;112&nbsp;</span>
            <span class="tag tag-rating" title="Racing Post Rating (RPR)">&nbsp;118&nbsp;</span>
            <span title="fantino: Smith John">Smith John</span>
          </div>
        </main></body></html>"#;

        let meeting = MeetingSummary {
            section: "oggi".into(),
            meeting_date: "2026-12-27".into(),
            track_code: "IT11".into(),
            track_name: "Napoli".into(),
            discipline: Discipline::Galoppo,
            is_foreign: false,
            url: "https://ippica.snai.it/partenti/G/IT11/2026-12-27".into(),
            pdf_url: None,
            races: vec![],
        };
        let rs = RaceSummary {
            snai_race_id: "213".into(),
            race_number: 1,
            scheduled_time: "14:23".into(),
            is_tqq: false,
            url: "https://ippica.snai.it/partenti/G/IT11/2026-12-27/213".into(),
        };

        let detail = parse_race_page(html, "https://ippica.snai.it", &meeting, &rs).unwrap();
        assert_eq!(detail.runners[0].rating_current, Some(71.0));
        assert_eq!(detail.runners[1].rating_current, Some(112.0));
        assert_eq!(detail.runners[1].rpr_rating, Some(118.0));
        assert_eq!(detail.runners[1].driver_jockey_name.as_deref(), Some("Smith John"));
    }
}
