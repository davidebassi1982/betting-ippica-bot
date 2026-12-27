//! Parser dell'indice `/partenti` (Oggi, Domani, Dichiarati) per riunioni Italia ed Estero.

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

/// Restituisce la regex per identificare URL di riunioni `/partenti/...`.
fn meeting_url_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"/partenti/(esteri/)?([GT])/([^/?]+)/(\d{4}-\d{2}-\d{2})(?:/)?(?:\?|$)")
            .expect("regex meeting valida")
    })
}

/// Restituisce la regex per identificare URL di singole corse `/partenti/.../{race_id}`.
fn race_url_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"/partenti/(esteri/)?([GT])/([^/?]+)/(\d{4}-\d{2}-\d{2})/([^/?]+)")
            .expect("regex corsa valida")
    })
}

/// Estrae tutte le riunioni di oggi, domani e dichiarati dall'HTML di `/partenti`.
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
            .map(|h| elem_text(&h))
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
            let Some(m_link) = row.select(&meeting_link_sel).next() else { continue };
            let Some(href) = m_link.value().attr("href") else { continue };
            let Some(meeting_url) = resolve_href(&base, href) else { continue };
            let Some(caps) = meeting_url_re().captures(&meeting_url) else { continue };
            let Some(discipline) = Discipline::from_code(&caps[2]) else { continue };
            let track_code = caps[3].to_string();
            let meeting_date = caps[4].to_string();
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

            let pdf_url = row
                .select(&pdf_sel)
                .next()
                .and_then(|a| a.value().attr("href"))
                .and_then(|h| resolve_href(&base, h));

            let mut races = Vec::new();
            for r_link in row.select(&race_link_sel) {
                let Some(r_href) = r_link.value().attr("href") else { continue };
                let Some(race_url) = resolve_href(&base, r_href) else { continue };
                let Some(r_caps) = race_url_re().captures(&race_url) else { continue };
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
                pdf_url,
                races,
            });
        }
    }
    Ok(meetings)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifica il riconoscimento corretto di riunioni italiane ed estere su `/partenti`.
    #[test]
    fn test_partenti_index_italia_and_foreign() {
        let html = r#"<html><body>
        <div class="message is-snai-1"><div class="message-header">Partenti di Oggi</div>
          <div class="message-body">
            <div class="list-group-item">
              <a href="https://ippica.snai.it/partenti/G/IT11/2026-12-27?signature=s1" class="button is-snai-2"><span>Napoli</span><span class="tag">GL</span></a>
              <a href="https://ippica.snai.it/partenti/G/IT11/2026-12-27/213?signature=r1" class="button"><span class="tag-numero-corsa">1</span><span class="tag-orario">14:23</span><span class="tag-tris">TQQ</span></a>
            </div>
            <div class="list-group-item">
              <a href="https://ippica.snai.it/partenti/esteri/T/FR1/2026-12-27?signature=s2" class="button is-snai-2"><span>Vincennes</span><span class="tag">TR</span></a>
            </div>
          </div>
        </div></body></html>"#;
        let ms = parse_partenti_index(html, "https://ippica.snai.it").unwrap();
        assert_eq!(ms.len(), 2);
        assert!(!ms[0].is_foreign);
        assert!(ms[0].races[0].is_tqq);
        assert!(ms[1].is_foreign);
        assert_eq!(ms[1].discipline, Discipline::Trotto);
    }
}
