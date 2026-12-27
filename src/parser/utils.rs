use regex::Regex;
use scraper::ElementRef;
use std::sync::OnceLock;

/// Sostituisce NBSP (`\u{a0}`) e comprime tutti gli spazi bianchi in un singolo spazio.
pub fn normalize_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = false;
    for ch in s.chars() {
        if ch.is_whitespace() || ch == '\u{a0}' {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Raccoglie solo il testo diretto dei nodi figli (escludendo tag annidati come `<small>` o `<span>`).
pub fn direct_text(el: &ElementRef<'_>) -> String {
    let mut buf = String::new();
    for child in el.children() {
        if let Some(txt) = child.value().as_text() {
            buf.push_str(txt.text.as_ref());
            buf.push(' ');
        }
    }
    normalize_ws(&buf)
}

/// Raccoglie tutto il testo di un elemento e lo normalizza.
pub fn element_text(el: &ElementRef<'_>) -> String {
    let raw: String = el.text().collect::<Vec<_>>().join(" ");
    normalize_ws(&raw)
}

/// Esegue il parsing di un numero in formato italiano o inglese (es. `8.250`, `56,5`, `€18.551,60`, `-€96,34`).
pub fn parse_it_number(raw: &str) -> Option<f64> {
    static NUM_RE: OnceLock<Regex> = OnceLock::new();
    let re = NUM_RE.get_or_init(|| Regex::new(r"[-−]?\s*[\d\.,]+").expect("regex valida"));

    let cleaned = raw.replace('\u{a0}', " ").replace(['€', '£', '$', '%'], "");
    let trimmed = cleaned.trim();
    if trimmed.is_empty() || trimmed == "-" || trimmed == "(-)" || trimmed == "—" {
        return None;
    }

    let neg = trimmed.starts_with('-') || trimmed.starts_with('−') || trimmed.contains("-€");
    let m = re.find(trimmed)?;
    let mut token = m
        .as_str()
        .replace(' ', "")
        .replace(['-', '−'], "");

    if token.is_empty() {
        return None;
    }

    let last_comma = token.rfind(',');
    let last_dot = token.rfind('.');

    match (last_dot, last_comma) {
        (Some(d), Some(c)) => {
            if c > d {
                // Formato italiano: 18.551,60
                token = token.replace('.', "").replace(',', ".");
            } else {
                // Formato anglosassone: 18,551.60
                token = token.replace(',', "");
            }
        }
        (None, Some(_)) => {
            // Solo virgola: es. 56,5 o 3,00
            token = token.replace(',', ".");
        }
        (Some(d), None) => {
            let digits_after = token.len().saturating_sub(d + 1);
            let dot_count = token.matches('.').count();
            // In italiano "8.250" o "1.234.567" sono separatori delle migliaia
            if dot_count > 1 || digits_after == 3 {
                token = token.replace('.', "");
            }
        }
        (None, None) => {}
    }

    let val: f64 = token.parse().ok()?;
    Some(if neg { -val.abs() } else { val })
}

pub fn parse_it_i64(raw: &str) -> Option<i64> {
    parse_it_number(raw).map(|v| v.round() as i64)
}

/// Estrae il tempo al km del Trotto in secondi (es. `14.4` -> `74.4`, `1.14.4` -> `74.4`, `2.01.3` -> `121.3`).
pub fn parse_trotto_km_time_sec(raw: &str) -> Option<f64> {
    let s = normalize_ws(raw).replace(',', ".");
    if s.is_empty() || s == "-" || s.to_ascii_uppercase().contains("R") {
        return None;
    }
    let parts: Vec<&str> = s.split('.').collect();
    match parts.len() {
        3 => {
            let mins: f64 = parts[0].parse().ok()?;
            let secs: f64 = parts[1].parse().ok()?;
            let dec: f64 = format!("0.{}", parts[2]).parse().ok()?;
            let total = mins * 60.0 + secs + dec;
            if (50.0..=180.0).contains(&total) {
                Some(total)
            } else {
                None
            }
        }
        2 => {
            let whole: f64 = parts[0].parse().ok()?;
            let dec: f64 = format!("0.{}", parts[1]).parse().ok()?;
            let val = whole + dec;
            let total = if val < 45.0 { 60.0 + val } else { val };
            if (50.0..=180.0).contains(&total) {
                Some(total)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Converte una data italiana breve come `"27 Dic 26"` o `"2 Gen 25"` in `"2026-12-27"`.
pub fn parse_it_short_date(raw: &str) -> Option<String> {
    let s = normalize_ws(raw);
    let mut parts = s.split_whitespace();
    let day_str = parts.next()?;
    let month_str = parts.next()?;
    let year_str = parts.next()?;

    let day: u32 = day_str.parse().ok()?;
    let month: u32 = match month_str.to_ascii_lowercase().as_str() {
        "gen" | "gennaio" => 1,
        "feb" | "febbraio" => 2,
        "mar" | "marzo" => 3,
        "apr" | "aprile" => 4,
        "mag" | "maggio" => 5,
        "giu" | "giugno" => 6,
        "lug" | "luglio" => 7,
        "ago" | "agosto" => 8,
        "set" | "settembre" => 9,
        "ott" | "ottobre" => 10,
        "nov" | "novembre" => 11,
        "dic" | "dicembre" => 12,
        _ => return None,
    };
    let year_num: i32 = year_str.parse().ok()?;
    let year = if year_num < 100 {
        2000 + year_num
    } else {
        year_num
    };
    if (1..=31).contains(&day) && (1..=12).contains(&month) {
        Some(format!("{year:04}-{month:02}-{day:02}"))
    } else {
        None
    }
}

/// Decodifica il codice sintetico cavallo SNAI (es. `"fb2"` -> `("f", "b", 2)`, `"ms7"` -> `("m", "s", 7)`, `"cgr4"` -> `("c", "gr", 4)`).
pub fn parse_bio_code(raw: &str) -> (Option<String>, Option<String>, Option<u32>) {
    static BIO_RE: OnceLock<Regex> = OnceLock::new();
    let re = BIO_RE.get_or_init(|| Regex::new(r"^([a-zA-Z])([a-zA-Z]+?)(\d+)$").expect("regex valida"));
    let s = normalize_ws(raw);
    if let Some(caps) = re.captures(&s) {
        let sex = caps.get(1).map(|m| m.as_str().to_ascii_lowercase());
        let coat = caps.get(2).map(|m| m.as_str().to_ascii_lowercase());
        let age = caps.get(3).and_then(|m| m.as_str().parse::<u32>().ok());
        (sex, coat, age)
    } else {
        (None, None, None)
    }
}

/// Estrae lo slug dall'ultimo segmento di un URL `/statistiche/...`.
pub fn extract_last_path_segment(url_str: &str) -> Option<String> {
    let without_query = url_str.split('?').next().unwrap_or(url_str);
    let seg = without_query.trim_end_matches('/').rsplit('/').next()?;
    if seg.is_empty() {
        None
    } else {
        Some(seg.to_string())
    }
}

/// Rimuove prefissi come `"fantino: "`, `"driver: "`, `"allenatore: "`, `"proprietario: "`.
pub fn strip_role_prefix(raw: &str) -> String {
    let norm = normalize_ws(raw);
    for prefix in [
        "fantino:",
        "driver:",
        "allenatore:",
        "proprietario:",
        "Fantino:",
        "Driver:",
        "Allenatore:",
        "Proprietario:",
    ] {
        if let Some(rest) = norm.strip_prefix(prefix) {
            return rest.trim().to_string();
        }
    }
    norm
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_it_numbers() {
        assert_eq!(parse_it_number("8.250"), Some(8250.0));
        assert_eq!(parse_it_number("€18.551,60"), Some(18551.60));
        assert_eq!(parse_it_number("-€96,34"), Some(-96.34));
        assert_eq!(parse_it_number("\u{a0}56,5\u{a0}"), Some(56.5));
        assert_eq!(parse_it_number("3,00"), Some(3.0));
        assert_eq!(parse_it_number("-"), None);
        assert_eq!(parse_it_number("(-)"), None);
    }

    #[test]
    fn test_parse_trotto_km_time() {
        assert_eq!(parse_trotto_km_time_sec("14.4"), Some(74.4));
        assert_eq!(parse_trotto_km_time_sec("1.14.4"), Some(74.4));
        assert_eq!(parse_trotto_km_time_sec("2.01.3"), Some(121.3));
        assert_eq!(parse_trotto_km_time_sec("RP"), None);
    }

    #[test]
    fn test_parse_it_short_date() {
        assert_eq!(
            parse_it_short_date("27 Dic 26"),
            Some("2026-12-27".to_string())
        );
        assert_eq!(
            parse_it_short_date("2 Gen 25"),
            Some("2025-01-02".to_string())
        );
        assert_eq!(parse_it_short_date("invalid"), None);
    }

    #[test]
    fn test_parse_bio_code() {
        assert_eq!(
            parse_bio_code("fb2"),
            (Some("f".into()), Some("b".into()), Some(2))
        );
        assert_eq!(
            parse_bio_code("cgr4"),
            (Some("c".into()), Some("gr".into()), Some(4))
        );
    }
}
