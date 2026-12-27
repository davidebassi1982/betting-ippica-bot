//! Parser dell'indice `/risultati` e dell'archivio storico `/risultati/{YYYY-MM-DD}`.

use anyhow::{Context, Result};
use ippica_contracts::{normalize_ws, Discipline, MeetingSummary, RaceSummary};
use regex::Regex;
use scraper::{ElementRef, Html, Selector};
use std::sync::OnceLock;
use url::Url;

/// Estrae e normalizza tutto il testo di un nodo HTML.
fn elem_text(el: &ElementRef<'_>) -> String {
    normalize_ws(&el.text().collect::<Vec<_>>().join(" "))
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

/// Restituisce la regex per URL di riunioni `/risultati/...`.
fn ris_meeting_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"/risultati/(esteri/)?([GT])/([^/?]+)/(\d{4}-\d{2}-\d{2})(?:/)?(?:\?|$)")
            .expect("regex meeting risultati valida")
    })
}

/// Restituisce la regex per URL di singole corse `/risultati/.../{race_id}`.
fn ris_race_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"/risultati/(esteri/)?([GT])/([^/?]+)/(\d{4}-\d{2}-\d{2})/([^/?]+)")
            .expect("regex corsa risultati valida")
    })
}

/// Estrae tutte le riunioni (Italia + Estero) dall'indice `/risultati` o dall'archivio storico giornaliero.
/// Le giornate vuote pre-archivio ("Nessun risultato per questa giornata di corse") restituiscono un vettore vuoto.
pub fn parse_risultati_index(html: &str, base_url: &str) -> Result<Vec<MeetingSummary>> {
    if html
        .to_ascii_lowercase()
        .contains("nessun risultato per questa giornata")
    {
        return Ok(Vec::new());
    }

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
            .map(|h| elem_text(&h))
            .unwrap_or_default()
            .to_ascii_lowercase();

        let section = if header_text.contains("oggi") {
            "oggi"
        } else if header_text.contains("ieri") {
            "ieri"
        } else if header_text.contains("risultati") {
            "archivio"
        } else {
            continue;
        };

        for row in msg.select(&row_sel) {
            let Some(m_link) = row.select(&meeting_link_sel).next() else { continue };
            let Some(href) = m_link.value().attr("href") else { continue };
            let Some(meeting_url) = resolve_href(&base, href) else { continue };
            let Some(caps) = ris_meeting_re().captures(&meeting_url) else { continue };
            let Some(discipline) = Discipline::from_code(&caps[2]) else { continue };
            let track_code = caps[3].to_string();
            let meeting_date = caps[4].to_string();
            // Nell'archivio storico e in "Ieri" i codici esteri omettono /esteri/ ma non iniziano per IT
            let is_foreign = caps.get(1).is_some() || !track_code.starts_with("IT");

            let track_name = m_link
                .select(&span_sel)
                .find(|s| !s.value().classes().any(|c| c == "tag"))
                .map(|s| elem_text(&s))
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| {
                    elem_text(&m_link)
                        .trim_end_matches("GL")
                        .trim_end_matches("TR")
                        .trim()
                        .to_string()
                });

            let mut races = Vec::new();
            for r_link in row.select(&race_link_sel) {
                let Some(r_href) = r_link.value().attr("href") else { continue };
                let Some(race_url) = resolve_href(&base, r_href) else { continue };
                let Some(r_caps) = ris_race_re().captures(&race_url) else { continue };
                let snai_race_id = r_caps[5].to_string();
                let race_number = r_link
                    .select(&race_num_sel)
                    .next()
                    .and_then(|s| elem_text(&s).parse::<u32>().ok())
                    .unwrap_or((races.len() + 1) as u32);
                let scheduled_time = r_link
                    .select(&race_time_sel)
                    .next()
                    .map(|s| elem_text(&s))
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifica archivio storico con tracciati esteri privi del prefisso `/esteri/` e giornate vuote.
    #[test]
    fn test_archive_foreign_and_empty_day() {
        let empty = r#"<div class="message"><div class="message-body">Nessun risultato per questa giornata di corse</div></div>"#;
        assert!(parse_risultati_index(empty, "https://ippica.snai.it").unwrap().is_empty());

        let html = r#"<html><body>
          <div class="message is-snai-1"><div class="message-header">Risultati del 27/12/2021</div>
            <div class="message-body">
              <div class="list-group-item">
                <a href="https://ippica.snai.it/risultati/G/UK12/2021-12-27?signature=abc" class="button is-snai-2"><span>Chepstow</span><span class="tag">GL</span></a>
              </div>
              <div class="list-group-item">
                <a href="https://ippica.snai.it/risultati/T/IT46/2021-12-27?signature=def" class="button is-snai-2"><span>Treviso</span><span class="tag">TR</span></a>
              </div>
            </div>
          </div></body></html>"#;
        let ms = parse_risultati_index(html, "https://ippica.snai.it").unwrap();
        assert_eq!(ms.len(), 2);
        assert!(ms[0].is_foreign);
        assert_eq!(ms[0].section, "archivio");
        assert!(!ms[1].is_foreign);
    }
}
