use crate::client::resolve_url_against;
use crate::models::{
    Discipline, MeetingSummary, ParsedRaceResult, ParsedRunnerResult, RaceSummary,
};
use crate::parser::utils::{
    direct_text, element_text, extract_last_path_segment, normalize_ws, parse_bio_code,
    parse_it_number, strip_role_prefix,
};
use anyhow::{Context, Result};
use regex::Regex;
use scraper::{ElementRef, Html, Node, Selector};
use std::collections::HashMap;
use std::sync::OnceLock;
use url::Url;

fn ris_meeting_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"/risultati/(esteri/)?([GT])/([^/?]+)/(\d{4}-\d{2}-\d{2})(?:/)?(?:\?|$)")
            .expect("regex meeting risultati valida")
    })
}

fn ris_race_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"/risultati/(esteri/)?([GT])/([^/?]+)/(\d{4}-\d{2}-\d{2})/([^/?]+)")
            .expect("regex corsa risultati valida")
    })
}

fn horse_url_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"/prestazioni/([GT])/([^/?]+)").expect("regex cavallo valida"))
}

pub fn parse_risultati_index(html: &str, base_url: &str) -> Result<Vec<MeetingSummary>> {
    let base = Url::parse(base_url).context("base_url non valida")?;
    let doc = Html::parse_document(html);

    let msg_sel = Selector::parse("div.message").unwrap();
    let header_sel = Selector::parse(".message-header").unwrap();
    let row_sel = Selector::parse(".message-body .list-group-item").unwrap();
    let meeting_link_sel = Selector::parse("a.button.is-snai-2[href*='/risultati/']").unwrap();
    let span_sel = Selector::parse("span").unwrap();
    let race_link_sel = Selector::parse("a.button[href*='/risultati/']").unwrap();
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
        } else if header_text.contains("ieri") {
            "ieri"
        } else if header_text.contains("risultati del") {
            "archivio"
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
            let Some(caps) = ris_meeting_re().captures(&meeting_url) else {
                continue;
            };

            let Some(discipline) = Discipline::from_code(&caps[2]) else {
                continue;
            };
            let track_code = caps[3].to_string();
            let meeting_date = caps[4].to_string();
            // Nell'archivio / ieri i codici esteri omettono /esteri/ ma non iniziano per IT
            let is_foreign = caps.get(1).is_some() || !track_code.starts_with("IT");

            let track_name = m_link
                .select(&span_sel)
                .find(|s| !s.value().classes().any(|c| c == "tag"))
                .map(|s| element_text(&s))
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| {
                    element_text(&m_link)
                        .trim_end_matches("GL")
                        .trim_end_matches("TR")
                        .trim()
                        .to_string()
                });

            let mut races = Vec::new();
            for r_link in row.select(&race_link_sel) {
                let Some(r_href) = r_link.value().attr("href") else {
                    continue;
                };
                let Ok(race_url) = resolve_url_against(&base, r_href) else {
                    continue;
                };
                let Some(r_caps) = ris_race_re().captures(&race_url) else {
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
                pdf_url: None,
                races,
            });
        }
    }

    Ok(meetings)
}

pub fn parse_meeting_risultati_page(
    html: &str,
    base_url: &str,
    meeting: &MeetingSummary,
) -> Result<Vec<ParsedRaceResult>> {
    let base = Url::parse(base_url).context("base_url non valida")?;
    let doc = Html::parse_document(html);

    let item_sel = Selector::parse(".list-group-item").unwrap();
    let race_link_sel = Selector::parse("a[href*='/risultati/']").unwrap();
    let h4_title_sel = Selector::parse("h4.title.is-5").unwrap();
    let small_sel = Selector::parse("small").unwrap();
    let p_sel = Selector::parse("p").unwrap();
    let subtitle_sel = Selector::parse("p.subtitle.is-6").unwrap();

    static CORSA_LINK_RE: OnceLock<Regex> = OnceLock::new();
    let corsa_link_re = CORSA_LINK_RE
        .get_or_init(|| Regex::new(r"(?i)Corsa\s+(\d+)(?:\s+delle\s+(\d{1,2}:\d{2}))?").unwrap());
    static LEADING_NUM_RE: OnceLock<Regex> = OnceLock::new();
    let leading_num_re = LEADING_NUM_RE.get_or_init(|| Regex::new(r"^\s*(\d+)\)\s*").unwrap());
    static PRIZE_RE: OnceLock<Regex> = OnceLock::new();
    let prize_re = PRIZE_RE.get_or_init(|| Regex::new(r"(?i)(?:Euro|[€£$])\s*([\d\.,]+)").unwrap());
    static DIST_RE: OnceLock<Regex> = OnceLock::new();
    let dist_re = DIST_RE.get_or_init(|| Regex::new(r"(?i)Metri\s*(\d+)").unwrap());
    static GOING_RE: OnceLock<Regex> = OnceLock::new();
    let going_re = GOING_RE.get_or_init(|| {
        Regex::new(r"(?i)\b(Duro|Buono|Morbido|M\.?\s*Pesante|L\.?\s*Pesante|Pesante|All Weather|Sabbia|Heavy|Soft|Good to Soft|Good|Firm|Standard)\b").unwrap()
    });

    let mut results: Vec<ParsedRaceResult> = Vec::new();
    let mut current: Option<(ParsedRaceResult, HashMap<u32, f64>)> = None;

    for item in doc.select(&item_sel) {
        let is_corsa = item.value().classes().any(|c| c == "list-group-item-corsa");
        let is_runner = item
            .value()
            .classes()
            .any(|c| c == "list-group-item-condensed");

        if is_corsa {
            if let Some((mut prev, place_map)) = current.take() {
                finalize_race_result(&mut prev, &place_map);
                results.push(prev);
            }

            let mut snai_race_id = String::new();
            let mut race_number = (results.len() + 1) as u32;
            let mut scheduled_time = String::new();
            let mut result_url = meeting.url.clone();

            if let Some(link) = item.select(&race_link_sel).next() {
                if let Some(href) = link.value().attr("href") {
                    if let Ok(full) = resolve_url_against(&base, href) {
                        if let Some(caps) = ris_race_re().captures(&full) {
                            snai_race_id = caps[5].to_string();
                        }
                        result_url = full;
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

            let mut race_name = format!("Corsa {race_number}");
            let mut prize_eur = None;
            let mut distance_m = None;
            let mut track_type = None;
            let mut going = None;

            if let Some(h4) = item.select(&h4_title_sel).next() {
                let direct = direct_text(&h4);
                if !direct.is_empty() {
                    if let Some(c) = leading_num_re.captures(&direct) {
                        if snai_race_id.is_empty() {
                            if let Ok(n) = c[1].parse::<u32>() {
                                race_number = n;
                            }
                        }
                        race_name = direct[c.get(0).unwrap().end()..].trim().to_string();
                    } else {
                        race_name = direct;
                    }
                }
                if let Some(small) = h4.select(&small_sel).next() {
                    let st = element_text(&small);
                    if let Some(c) = prize_re.captures(&st) {
                        prize_eur = parse_it_number(&c[1]);
                    }
                    if let Some(c) = dist_re.captures(&st) {
                        distance_m = c[1].parse::<u32>().ok();
                        let after = &st[c.get(0).unwrap().end()..];
                        for part in after.split(" - ") {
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
                                    || p.to_ascii_lowercase().contains("sabbia"))
                            {
                                track_type = Some(p.to_string());
                            }
                        }
                    }
                }
            }

            // Match con meeting.races per ereditare is_tqq, scheduled_time, snai_race_id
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
            }
            if snai_race_id.is_empty() {
                snai_race_id = race_number.to_string();
            }

            let mut conditions_text = None;
            let mut win_payout_eur = None;
            let mut place_payouts_text = None;
            let mut exacta_payout_eur = None;
            let mut trio_payout_eur = None;
            let mut place_map = HashMap::new();

            for p in item.select(&p_sel) {
                let p_has_payouts = p.children().any(|ch| {
                    if let Node::Element(el) = ch.value() {
                        el.classes().any(|c| c.starts_with("tag-quota-"))
                    } else {
                        false
                    }
                });

                if p_has_payouts {
                    let parsed = parse_payout_paragraph(&p);
                    if win_payout_eur.is_none() {
                        win_payout_eur = parsed.win;
                    }
                    if place_payouts_text.is_none() {
                        place_payouts_text = parsed.place_text;
                    }
                    if exacta_payout_eur.is_none() {
                        exacta_payout_eur = parsed.exacta;
                    }
                    if trio_payout_eur.is_none() {
                        trio_payout_eur = parsed.trio;
                    }
                    for (saddle, val) in parsed.place_map {
                        place_map.insert(saddle, val);
                    }
                } else if item
                    .select(&subtitle_sel)
                    .next()
                    .map(|s| s.id() == p.id())
                    .unwrap_or(false)
                {
                    let txt = element_text(&p);
                    if !txt.is_empty() {
                        conditions_text = Some(txt);
                    }
                }
            }

            current = Some((
                ParsedRaceResult {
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
                    race_category: None,
                    conditions_text,
                    prize_eur,
                    distance_m,
                    track_type,
                    going,
                    result_url,
                    has_result: false,
                    win_payout_eur,
                    place_payouts_text,
                    exacta_payout_eur,
                    trio_payout_eur,
                    runners: Vec::new(),
                },
                place_map,
            ));
        } else if is_runner {
            if let Some((ref mut race_res, _)) = current {
                if let Some(runner) = parse_result_runner(&item, &base) {
                    race_res.runners.push(runner);
                }
            }
        }
    }

    if let Some((mut prev, place_map)) = current.take() {
        finalize_race_result(&mut prev, &place_map);
        results.push(prev);
    }

    Ok(results)
}

struct ParsedPayouts {
    win: Option<f64>,
    place_text: Option<String>,
    place_map: HashMap<u32, f64>,
    exacta: Option<f64>,
    trio: Option<f64>,
}

fn parse_payout_paragraph(p: &ElementRef<'_>) -> ParsedPayouts {
    static PLACE_PAIR_RE: OnceLock<Regex> = OnceLock::new();
    let pair_re = PLACE_PAIR_RE.get_or_init(|| Regex::new(r"([\d\.,]+)\s*\((\d+)\)").unwrap());

    let mut active_tag: Option<&str> = None;
    let mut buffers: HashMap<&str, String> = HashMap::new();

    for child in p.children() {
        match child.value() {
            Node::Element(el) if el.name() == "span" => {
                if el.classes().any(|c| c == "tag-quota-vinc") {
                    active_tag = Some("vinc");
                } else if el.classes().any(|c| c == "tag-quota-piaz") {
                    active_tag = Some("piaz");
                } else if el.classes().any(|c| c == "tag-quota-acco") {
                    active_tag = Some("acco");
                } else if el.classes().any(|c| c == "tag-quota-accp") {
                    active_tag = Some("accp");
                } else if el.classes().any(|c| c == "tag-quota-trio") {
                    active_tag = Some("trio");
                } else if el.classes().any(|c| c.starts_with("tag-quota-")) {
                    active_tag = Some("other");
                }
            }
            Node::Text(t) => {
                if let Some(tag) = active_tag {
                    let entry = buffers.entry(tag).or_default();
                    entry.push_str(t.text.as_ref());
                    entry.push(' ');
                }
            }
            _ => {}
        }
    }

    let win = buffers.get("vinc").and_then(|s| parse_it_number(s));
    let exacta = buffers.get("acco").and_then(|s| parse_it_number(s));
    let trio = buffers.get("trio").and_then(|s| parse_it_number(s));

    let mut place_map = HashMap::new();
    let place_text = buffers
        .get("piaz")
        .map(|s| normalize_ws(s))
        .filter(|s| !s.is_empty());
    if let Some(ref pt) = place_text {
        for c in pair_re.captures_iter(pt) {
            if let (Some(val), Ok(saddle)) = (parse_it_number(&c[1]), c[2].parse::<u32>()) {
                place_map.insert(saddle, val);
            }
        }
    }

    ParsedPayouts {
        win,
        place_text,
        place_map,
        exacta,
        trio,
    }
}

fn parse_result_runner(item: &ElementRef<'_>, base: &Url) -> Option<ParsedRunnerResult> {
    let horse_link_sel = Selector::parse("a[href*='/prestazioni/']").unwrap();
    let span_sel = Selector::parse("span").unwrap();
    let info_cav_sel = Selector::parse("span.tag-info-cavallo").unwrap();
    let h4_sel = Selector::parse("h4.title.is-4").unwrap();
    let sottosella_sel = Selector::parse("small[title='sottosella']").unwrap();
    let steccato_sel = Selector::parse("small[title='steccato']").unwrap();
    let ritiro_sel = Selector::parse("span.tag-ritiro").unwrap();
    let tempo_sel = Selector::parse("span.tag-tempo").unwrap();
    let distacco_sel = Selector::parse("span.tag-distacco").unwrap();
    let quota_sel = Selector::parse("span.tag-quota").unwrap();
    let dist_sel = Selector::parse("span.tag-distanza").unwrap();
    let peso_sel = Selector::parse("span.tag-peso").unwrap();
    let finimenti_sel = Selector::parse("span.tag-finimenti").unwrap();
    let rating_sel = Selector::parse("span.tag-rating").unwrap();
    let driver_link_sel =
        Selector::parse("a[href*='/statistiche/driver/'], a[href*='/statistiche/fantino/']")
            .unwrap();
    let trainer_link_sel = Selector::parse("a[href*='/statistiche/allenatore/']").unwrap();
    let owner_link_sel = Selector::parse("a[href*='/statistiche/proprietario/']").unwrap();
    let span_title_sel = Selector::parse("span[title]").unwrap();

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

    let mut finish_raw = None;
    let mut finish_pos = None;
    let mut saddle_number = None;
    let mut draw_stall = None;
    let mut is_scratched = item.select(&ritiro_sel).next().is_some();

    if let Some(h4) = item.select(&h4_sel).next() {
        if let Some(so) = h4.select(&sottosella_sel).next() {
            saddle_number = element_text(&so).parse::<u32>().ok();
        }
        if let Some(st) = h4.select(&steccato_sel).next() {
            let txt = element_text(&st);
            draw_stall = txt
                .trim_matches(|c: char| c == '(' || c == ')' || c.is_whitespace())
                .parse::<u32>()
                .ok();
        }
        let dt = direct_text(&h4);
        if !dt.is_empty() {
            let upper = dt.to_ascii_uppercase();
            if matches!(upper.as_str(), "RT" | "RC" | "RIT") {
                is_scratched = true;
            } else if let Ok(pos) = upper.parse::<u32>() {
                if pos > 0 {
                    finish_pos = Some(pos);
                }
            }
            finish_raw = Some(upper);
        }
    }

    let actual_time_or_margin = item
        .select(&tempo_sel)
        .next()
        .or_else(|| item.select(&distacco_sel).next())
        .map(|e| element_text(&e))
        .filter(|s| !s.is_empty());

    let actual_tote_odds = item
        .select(&quota_sel)
        .next()
        .and_then(|e| parse_it_number(&element_text(&e)))
        .filter(|&q| q >= 1.0);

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
    let rating_current = item
        .select(&rating_sel)
        .next()
        .and_then(|s| parse_it_number(&direct_text(&s)));

    let mut driver_jockey_name = None;
    let mut driver_jockey_role = None;
    let mut driver_jockey_slug = None;
    let mut driver_jockey_url = None;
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
                let fb = strip_role_prefix(sp.value().attr("title").unwrap_or(""));
                let name = if !txt.is_empty() { txt } else { fb };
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
                let fb = strip_role_prefix(sp.value().attr("title").unwrap_or(""));
                let name = if !txt.is_empty() { txt } else { fb };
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
                let fb = strip_role_prefix(sp.value().attr("title").unwrap_or(""));
                let name = if !txt.is_empty() { txt } else { fb };
                if !name.is_empty() {
                    owner_name = Some(name);
                    break;
                }
            }
        }
    }

    Some(ParsedRunnerResult {
        horse_id,
        horse_name,
        horse_bio_code,
        sex,
        coat,
        age,
        prestazioni_url: Some(prestazioni_url),
        saddle_number,
        draw_stall,
        finish_raw,
        finish_pos,
        is_scratched,
        actual_time_or_margin,
        actual_tote_odds,
        actual_place_payout_eur: None,
        entry_distance_m,
        weight_kg,
        equipment,
        rating_current,
        driver_jockey_name,
        driver_jockey_role,
        driver_jockey_slug,
        driver_jockey_url,
        trainer_name,
        trainer_slug,
        trainer_url,
        owner_name,
    })
}

fn finalize_race_result(res: &mut ParsedRaceResult, place_map: &HashMap<u32, f64>) {
    // REGOLA CRITICA: una corsa ha risultato ufficiale solo se c'è un 1° classificato (RT da solo NON basta!)
    res.has_result = res.runners.iter().any(|r| r.finish_pos == Some(1));

    for r in &mut res.runners {
        if let Some(saddle) = r.saddle_number {
            if let Some(&pay) = place_map.get(&saddle) {
                r.actual_place_payout_eur = Some(pay);
            }
        }
        if res.has_result && !r.is_scratched && r.finish_raw.is_none() {
            r.finish_raw = Some("NP".to_string());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_risultati_index_italia_esteri_e_ieri() {
        let html = r#"
        <html><body>
          <div class="message is-snai-1">
            <div class="message-header">Risultati di Oggi</div>
            <div class="message-body">
              <div class="list-group-item">
                <a href="https://ippica.snai.it/risultati/T/IT46/2026-12-27?signature=s1" class="button is-snai-2"><span>Treviso</span><span class="tag">TR</span></a>
                <a href="https://ippica.snai.it/risultati/T/IT46/2026-12-27/276?signature=r1" class="button"><span class="tag-numero-corsa">1</span><span class="tag-orario">16:17</span></a>
              </div>
              <div class="list-group-item">
                <a href="https://ippica.snai.it/risultati/esteri/T/FRCGT/2026-12-27?signature=fr1" class="button is-snai-2"><span>Cagnes Sur Mer Tr</span><span class="tag">TR</span></a>
                <a href="https://ippica.snai.it/risultati/esteri/T/FRCGT/2026-12-27/1?signature=frr1" class="button"><span class="tag-numero-corsa">1</span><span class="tag-orario">13:50</span></a>
              </div>
            </div>
          </div>
          <div class="message is-snai-1">
            <div class="message-header">Risultati di Ieri</div>
            <div class="message-body">
              <div class="list-group-item">
                <a href="https://ippica.snai.it/risultati/G/UK32/2026-12-26" class="button is-snai-2"><span>Aintree</span><span class="tag">GL</span></a>
              </div>
            </div>
          </div>
        </body></html>"#;

        let ms = parse_risultati_index(html, "https://ippica.snai.it").unwrap();
        assert_eq!(ms.len(), 3);
        assert!(!ms[0].is_foreign);
        assert_eq!(ms[0].discipline, Discipline::Trotto);
        assert!(ms[1].is_foreign);
        assert_eq!(ms[1].track_code, "FRCGT");
        assert_eq!(ms[1].discipline, Discipline::Trotto);
        assert!(ms[2].is_foreign, "UK32 in Ieri deve essere estero anche senza /esteri/");
        assert_eq!(ms[2].section, "ieri");
    }

    #[test]
    fn test_parse_meeting_risultati_trotto_payouts_rp_np_and_upcoming_rt() {
        let html = r#"
        <html><body>
          <div class="list-group-item list-group-item-corsa">
            <a href="https://ippica.snai.it/risultati/T/IT46/2026-12-27/276?signature=a" class="button is-snai-1">Corsa 1 delle 16:17</a>
            <h4 class="title is-5">PREMIO TEST <small> - Euro 7.700 Trio - Metri 1609 </small></h4>
            <p class="subtitle is-6">
              <span class="tag tag-quota-vinc" title="Vincente">V.</span> 2,28
              <span class="tag tag-quota-piaz" title="Piazzato">P.</span> 1,64 (3) 1,84 (4)
              <span class="tag tag-quota-acco" title="Accoppiata">Acc.</span> 4,39
              <span class="tag tag-quota-trio" title="Trio/Tris">T.</span> 30,45
            </p>
          </div>
          <div class="list-group-item list-group-item-condensed">
            <h4 class="title is-4">1 <small title="sottosella">3</small></h4>
            <a href="/prestazioni/T/IT100/IT46/2026-12-27/276?signature=h1"><span>WINNER</span><span class="tag tag-info-cavallo">fb3</span></a>
            <span class="tag tag-tempo">14.4</span>
            <span class="tag tag-quota">2,28</span>
          </div>
          <div class="list-group-item list-group-item-condensed">
            <h4 class="title is-4">RP <small title="sottosella">2</small></h4>
            <a href="/prestazioni/T/IT101/IT46/2026-12-27/276?signature=h2"><span>GALLOPPER</span></a>
            <span class="tag tag-quota">5,10</span>
          </div>
          <div class="list-group-item list-group-item-condensed">
            <div class="column"></div>
            <a href="/prestazioni/T/IT102/IT46/2026-12-27/276?signature=h3"><span>UNPLACED</span></a>
          </div>

          <div class="list-group-item list-group-item-corsa">
            <a href="https://ippica.snai.it/risultati/T/IT46/2026-12-27/280?signature=b" class="button is-snai-1">Corsa 5 delle 18:05</a>
            <h4 class="title is-5">PREMIO FUTURO <small> - Euro 5.000 - Metri 2060 </small></h4>
          </div>
          <div class="list-group-item list-group-item-condensed">
            <h4 class="title is-4">RT <small title="sottosella">13</small></h4>
            <a href="/prestazioni/T/IT200/IT46/2026-12-27/280?signature=h4"><span>SCRATCHED</span></a>
          </div>
          <div class="list-group-item list-group-item-condensed">
            <a href="/prestazioni/T/IT201/IT46/2026-12-27/280?signature=h5"><span>RUNNER</span></a>
          </div>
        </body></html>"#;

        let meeting = MeetingSummary {
            section: "oggi".into(),
            meeting_date: "2026-12-27".into(),
            track_code: "IT46".into(),
            track_name: "Treviso".into(),
            discipline: Discipline::Trotto,
            is_foreign: false,
            url: "https://ippica.snai.it/risultati/T/IT46/2026-12-27".into(),
            pdf_url: None,
            races: vec![],
        };

        let races =
            parse_meeting_risultati_page(html, "https://ippica.snai.it", &meeting).unwrap();
        assert_eq!(races.len(), 2);

        let r1 = &races[0];
        assert!(r1.has_result);
        assert_eq!(r1.win_payout_eur, Some(2.28));
        assert_eq!(r1.exacta_payout_eur, Some(4.39));
        assert_eq!(r1.trio_payout_eur, Some(30.45));
        assert_eq!(r1.runners[0].finish_pos, Some(1));
        assert_eq!(r1.runners[0].saddle_number, Some(3));
        assert_eq!(r1.runners[0].actual_place_payout_eur, Some(1.64));
        assert_eq!(r1.runners[0].actual_time_or_margin.as_deref(), Some("14.4"));
        assert_eq!(r1.runners[1].finish_raw.as_deref(), Some("RP"));
        assert!(!r1.runners[1].is_scratched);
        assert_eq!(r1.runners[2].finish_raw.as_deref(), Some("NP"));

        let r5 = &races[1];
        assert!(!r5.has_result, "Corsa futura con solo RT non deve risultare conclusa");
        assert!(r5.runners[0].is_scratched);
        assert_eq!(r5.runners[0].finish_raw.as_deref(), Some("RT"));
        assert_eq!(r5.runners[1].finish_raw, None);
    }

    #[test]
    fn test_parse_foreign_galoppo_risultati() {
        let html = r#"
        <html><body>
          <div class="list-group-item list-group-item-corsa">
            <a href="https://ippica.snai.it/risultati/esteri/G/GBHEG/2026-12-27/1?signature=x" class="button is-snai-1">Corsa 1 delle 12:47</a>
            <h4 class="title is-5">NOVICE HURDLE <small> - Euro 10.000 - Metri 3200 </small></h4>
          </div>
          <div class="list-group-item list-group-item-condensed">
            <h4 class="title is-4">1 <small title="sottosella">12</small></h4>
            <a href="/prestazioni/G/UK7258532/GBHEG/2026-12-27/1?signature=u1"><span>FIRST UK</span></a>
            <span class="tag tag-peso">71,5</span>
            <span title="fantino: Smith A">Smith A</span>
          </div>
          <div class="list-group-item list-group-item-condensed">
            <h4 class="title is-4">FE <small title="sottosella">3</small></h4>
            <a href="/prestazioni/G/UK7258533/GBHEG/2026-12-27/1?signature=u2"><span>FELL HORSE</span></a>
          </div>
        </body></html>"#;

        let meeting = MeetingSummary {
            section: "oggi".into(),
            meeting_date: "2026-12-27".into(),
            track_code: "GBHEG".into(),
            track_name: "Hereford".into(),
            discipline: Discipline::Galoppo,
            is_foreign: true,
            url: "https://ippica.snai.it/risultati/esteri/G/GBHEG/2026-12-27".into(),
            pdf_url: None,
            races: vec![],
        };

        let races =
            parse_meeting_risultati_page(html, "https://ippica.snai.it", &meeting).unwrap();
        assert_eq!(races.len(), 1);
        assert!(races[0].has_result);
        assert_eq!(races[0].runners[0].horse_id, "UK7258532");
        assert_eq!(races[0].runners[0].saddle_number, Some(12));
        assert_eq!(races[0].runners[0].finish_pos, Some(1));
        assert_eq!(races[0].runners[0].driver_jockey_name.as_deref(), Some("Smith A"));
        assert_eq!(races[0].runners[1].finish_raw.as_deref(), Some("FE"));
    }
}
