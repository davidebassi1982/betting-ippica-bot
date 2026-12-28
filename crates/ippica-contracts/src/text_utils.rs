//! Funzioni pure per normalizzazione testi, numeri italiani, date brevi e URL.

use anyhow::{bail, Result};
use chrono::NaiveDate;
use regex::Regex;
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

/// Esegue il parsing di un numero in formato italiano o anglosassone (es. `€18.551,60`, `56,5`).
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
    let mut token = m.as_str().replace(' ', "").replace(['-', '−'], "");
    if token.is_empty() {
        return None;
    }

    let last_comma = token.rfind(',');
    let last_dot = token.rfind('.');
    match (last_dot, last_comma) {
        (Some(d), Some(c)) => {
            if c > d {
                token = token.replace('.', "").replace(',', ".");
            } else {
                token = token.replace(',', "");
            }
        }
        (None, Some(_)) => {
            token = token.replace(',', ".");
        }
        (Some(d), None) => {
            let digits_after = token.len().saturating_sub(d + 1);
            let dot_count = token.matches('.').count();
            if dot_count > 1 || digits_after == 3 {
                token = token.replace('.', "");
            }
        }
        (None, None) => {}
    }

    let val: f64 = token.parse().ok()?;
    Some(if neg { -val.abs() } else { val })
}

/// Esegue il parsing di un numero intero in formato italiano.
pub fn parse_it_i64(raw: &str) -> Option<i64> {
    parse_it_number(raw).map(|v| v.round() as i64)
}

/// Converte il tempo al km del Trotto in secondi (es. `14.4` -> `74.4`, `1.14.4` -> `74.4`).
pub fn parse_trotto_km_time_sec(raw: &str) -> Option<f64> {
    let s = normalize_ws(raw).replace(',', ".");
    if s.is_empty() || s == "-" || s.to_ascii_uppercase().contains('R') {
        return None;
    }
    let parts: Vec<&str> = s.split('.').collect();
    match parts.len() {
        3 => {
            let mins: f64 = parts[0].parse().ok()?;
            let secs: f64 = parts[1].parse().ok()?;
            let dec: f64 = format!("0.{}", parts[2]).parse().ok()?;
            let total = mins * 60.0 + secs + dec;
            (50.0..=180.0).contains(&total).then_some(total)
        }
        2 => {
            let whole: f64 = parts[0].parse().ok()?;
            let dec: f64 = format!("0.{}", parts[1]).parse().ok()?;
            let val = whole + dec;
            let total = if val < 45.0 { 60.0 + val } else { val };
            (50.0..=180.0).contains(&total).then_some(total)
        }
        _ => None,
    }
}

/// Converte una data breve italiana (es. `"27 Dic 26"`) nel formato ISO `"2026-12-27"`.
pub fn parse_it_short_date(raw: &str) -> Option<String> {
    let s = normalize_ws(raw);
    let mut parts = s.split_whitespace();
    let day: u32 = parts.next()?.parse().ok()?;
    let month: u32 = match parts.next()?.to_ascii_lowercase().as_str() {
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
    let year_num: i32 = parts.next()?.parse().ok()?;
    let year = if year_num < 100 { 2000 + year_num } else { year_num };
    NaiveDate::from_ymd_opt(year, month, day).map(|d| d.format("%Y-%m-%d").to_string())
}

/// Decodifica il codice anagrafico sintetico cavallo SNAI (es. `"fb2"` -> `("f", "b", 2)`).
pub fn parse_bio_code(raw: &str) -> (Option<String>, Option<String>, Option<u32>) {
    static BIO_RE: OnceLock<Regex> = OnceLock::new();
    let re = BIO_RE.get_or_init(|| Regex::new(r"^([a-zA-Z])([a-zA-Z]+?)(\d+)$").expect("regex"));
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

/// Estrae lo slug finale da un URL `/statistiche/...` ignorando la query string.
pub fn extract_last_path_segment(url_str: &str) -> Option<String> {
    let without_query = url_str.split('?').next().unwrap_or(url_str);
    let seg = without_query.trim_end_matches('/').rsplit('/').next()?;
    (!seg.is_empty()).then(|| seg.to_string())
}

/// Rimuove eventuali prefissi di ruolo (`fantino:`, `driver:`, `allenatore:`, `proprietario:`).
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

/// Valida e risolve una data ISO `YYYY-MM-DD`, restituendo un errore leggibile se invalida.
pub fn parse_iso_date(raw: &str) -> Result<NaiveDate> {
    match NaiveDate::parse_from_str(raw.trim(), "%Y-%m-%d") {
        Ok(d) => Ok(d),
        Err(e) => bail!("Data ISO non valida '{raw}': {e}"),
    }
}

/// Converte i distacchi del Galoppo SNAI (es. `"1/2"`, `"3 1/4"`, `"T."`, `"INC."`, `"LONT."`) in lunghezze.
/// Restituisce `None` per tempi gara con due punti (es. `"1.33.9"`) o stringhe non valide.
pub fn parse_galoppo_margin_lengths(raw: &str) -> Option<f64> {
    let up = normalize_ws(raw).to_ascii_uppercase().replace(',', ".");
    if up.is_empty() || up == "-" {
        return None;
    }
    match up.as_str() {
        "N." | "N" | "NS" | "NASO" | "M.N." => return Some(0.05),
        "M." | "M" | "MUSO" | "SHD" => return Some(0.08),
        "C.T." | "CT" => return Some(0.15),
        "T." | "T" | "TESTA" | "HD" => return Some(0.25),
        "C.INC." | "CINC" | "C.I." => return Some(0.30),
        "INC." | "INC" | "INCOLL." | "NK" => return Some(0.40),
        "LONT." | "LONT" | "DIST." | "DIST" | "D." => return Some(20.0),
        _ => {}
    }
    if up.matches('.').count() >= 2 {
        return None;
    }
    if up.contains('/') {
        let parts: Vec<&str> = up.split_whitespace().collect();
        let val = match parts.as_slice() {
            [frac] => {
                let (num, den) = frac.split_once('/')?;
                num.trim().parse::<f64>().ok()? / den.trim().parse::<f64>().ok()?.max(1.0)
            }
            [whole, frac] => {
                let w = whole.parse::<f64>().ok()?;
                let (num, den) = frac.split_once('/')?;
                w + num.trim().parse::<f64>().ok()? / den.trim().parse::<f64>().ok()?.max(1.0)
            }
            _ => return None,
        };
        return (val.is_finite() && (0.0..=30.0).contains(&val)).then_some(val);
    }
    if let Ok(v) = up.parse::<f64>() {
        return (v.is_finite() && (0.0..=30.0).contains(&v)).then_some(v);
    }
    None
}

/// Codifica la condizione del terreno (`going` e `track_type`) in un indice continuo `[-0.5, +1.0]`.
pub fn encode_going_score(going: Option<&str>, track_type: Option<&str>) -> f64 {
    let combined = format!("{} {}", going.unwrap_or(""), track_type.unwrap_or("")).to_ascii_lowercase();
    if combined.trim().is_empty() {
        return 0.0;
    }
    if combined.contains("l. pesante") || combined.contains("l.pesante") || combined.contains("good to soft") {
        0.5
    } else if combined.contains("pesante") || combined.contains("heavy") {
        1.0
    } else if combined.contains("morbido") || combined.contains("soft") {
        0.5
    } else if combined.contains("good to firm") || combined.contains("duro") || combined.contains("firm") {
        -0.5
    } else {
        0.0
    }
}

/// Sottrae `years` anni solari da una data gestendo in sicurezza il 29 febbraio.
pub fn subtract_years(date: NaiveDate, years: u32) -> NaiveDate {
    use chrono::Datelike;
    let target_year = date.year() - years as i32;
    NaiveDate::from_ymd_opt(target_year, date.month(), date.day())
        .or_else(|| NaiveDate::from_ymd_opt(target_year, date.month(), 28))
        .unwrap_or(date)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifica il parsing dei numeri italiani e anglosassoni.
    #[test]
    fn test_parse_it_numbers() {
        assert_eq!(parse_it_number("8.250"), Some(8250.0));
        assert_eq!(parse_it_number("€18.551,60"), Some(18551.60));
        assert_eq!(parse_it_number("-€96,34"), Some(-96.34));
        assert_eq!(parse_it_number("\u{a0}56,5\u{a0}"), Some(56.5));
        assert_eq!(parse_it_number("-"), None);
    }

    /// Verifica il parsing dei tempi al km del Trotto.
    #[test]
    fn test_parse_trotto_km_time() {
        assert_eq!(parse_trotto_km_time_sec("14.4"), Some(74.4));
        assert_eq!(parse_trotto_km_time_sec("1.14.4"), Some(74.4));
        assert_eq!(parse_trotto_km_time_sec("2.01.3"), Some(121.3));
        assert_eq!(parse_trotto_km_time_sec("RP"), None);
    }

    /// Verifica date brevi italiane e sottrazione sicura di 5 anni.
    #[test]
    fn test_dates_and_bio() {
        assert_eq!(parse_it_short_date("27 Dic 26").as_deref(), Some("2026-12-27"));
        assert_eq!(
            subtract_years(NaiveDate::from_ymd_opt(2024, 2, 29).unwrap(), 5),
            NaiveDate::from_ymd_opt(2019, 2, 28).unwrap()
        );
        assert_eq!(
            parse_bio_code("cgr4"),
            (Some("c".into()), Some("gr".into()), Some(4))
        );
    }

    /// Verifica la conversione in lunghezze dei distacchi Galoppo e la codifica della condizione terreno.
    #[test]
    fn test_galoppo_margins_and_going() {
        assert_eq!(parse_galoppo_margin_lengths("1/2"), Some(0.5));
        assert_eq!(parse_galoppo_margin_lengths("3 1/4"), Some(3.25));
        assert_eq!(parse_galoppo_margin_lengths("T."), Some(0.25));
        assert_eq!(parse_galoppo_margin_lengths("C.INC."), Some(0.30));
        assert_eq!(parse_galoppo_margin_lengths("LONT."), Some(20.0));
        assert_eq!(parse_galoppo_margin_lengths("1.33.9"), None);
        assert_eq!(encode_going_score(Some("Pesante"), None), 1.0);
        assert_eq!(encode_going_score(Some("M. Pesante"), None), 1.0);
        assert_eq!(encode_going_score(Some("L. Pesante"), None), 0.5);
        assert_eq!(encode_going_score(Some("Morbido"), None), 0.5);
        assert_eq!(encode_going_score(Some("Buono"), None), 0.0);
        assert_eq!(encode_going_score(Some("Duro"), None), -0.5);
        assert_eq!(encode_going_score(None, None), 0.0);
    }
}
