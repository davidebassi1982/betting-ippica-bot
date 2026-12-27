//! Tipi di dominio comuni per riunioni, corse, cavalli, prestazioni e statistiche.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;

/// Disciplina ippica supportata da SNAI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Discipline {
    Trotto,
    Galoppo,
}

impl Discipline {
    /// Restituisce il codice singolo carattere usato negli URL SNAI (`T` o `G`).
    pub fn as_code(self) -> &'static str {
        match self {
            Discipline::Trotto => "T",
            Discipline::Galoppo => "G",
        }
    }

    /// Converte un codice testuale o etichetta nella corrispondente disciplina.
    pub fn from_code(s: &str) -> Option<Self> {
        match s.trim().to_ascii_uppercase().as_str() {
            "T" | "TR" | "TROTTO" => Some(Discipline::Trotto),
            "G" | "GL" | "GALOPPO" => Some(Discipline::Galoppo),
            _ => None,
        }
    }

    /// Restituisce il nome esteso in italiano della disciplina.
    pub fn label(self) -> &'static str {
        match self {
            Discipline::Trotto => "Trotto",
            Discipline::Galoppo => "Galoppo",
        }
    }

    /// Restituisce l'etichetta breve (`TR` o `GL`).
    pub fn short_label(self) -> &'static str {
        match self {
            Discipline::Trotto => "TR",
            Discipline::Galoppo => "GL",
        }
    }
}

impl fmt::Display for Discipline {
    /// Formatta la disciplina con il suo nome esteso.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Ambito geografico delle riunioni.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ScopeKind {
    #[default]
    All,
    Italia,
    Estero,
}

/// Filtro per query di lettura dal database.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DbFilter {
    pub scope: ScopeKind,
    pub discipline: Option<Discipline>,
    pub track_query: Option<String>,
}

/// Riepilogo sintetico di una singola corsa negli indici SNAI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RaceSummary {
    pub snai_race_id: String,
    pub race_number: u32,
    pub scheduled_time: String,
    pub is_tqq: bool,
    pub url: String,
}

/// Riepilogo di una riunione ippica (giornata + ippodromo + disciplina).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeetingSummary {
    pub section: String,
    pub meeting_date: String,
    pub track_code: String,
    pub track_name: String,
    pub discipline: Discipline,
    pub is_foreign: bool,
    pub url: String,
    pub pdf_url: Option<String>,
    pub races: Vec<RaceSummary>,
}

/// Dettaglio completo di una corsa con partenti ed eventuali esiti ufficiali.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RaceDetail {
    pub meeting_date: String,
    pub track_code: String,
    pub track_name: String,
    pub discipline: Discipline,
    pub is_foreign: bool,
    pub snai_race_id: String,
    pub race_number: u32,
    pub scheduled_time: String,
    pub is_tqq: bool,
    pub race_name: String,
    pub race_category: Option<String>,
    pub conditions_text: Option<String>,
    pub prize_eur: Option<f64>,
    pub distance_m: Option<u32>,
    pub track_type: Option<String>,
    pub specialty: Option<String>,
    pub going: Option<String>,
    pub commentary: Option<String>,
    pub source_url: String,
    pub has_result: bool,
    pub win_payout_eur: Option<f64>,
    pub place_payouts_text: Option<String>,
    pub exacta_payout_eur: Option<f64>,
    pub trio_payout_eur: Option<f64>,
    pub result_url: Option<String>,
    pub result_updated_at: Option<String>,
    pub runners: Vec<RunnerEntry>,
}

/// Dati di un cavallo partente in una specifica corsa.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunnerEntry {
    pub horse_id: String,
    pub horse_name: String,
    pub horse_bio_code: Option<String>,
    pub sex: Option<String>,
    pub coat: Option<String>,
    pub age: Option<u32>,
    pub prestazioni_url: Option<String>,
    pub saddle_number: Option<u32>,
    pub draw_stall: Option<u32>,
    pub is_scratched: bool,
    pub recent_form_code: Option<String>,
    pub entry_distance_m: Option<u32>,
    pub weight_kg: Option<f64>,
    pub equipment: Option<String>,
    pub rating_current: Option<f64>,
    pub rating_prev: Option<f64>,
    pub rpr_rating: Option<f64>,
    pub odds_current: Option<f64>,
    pub odds_opening: Option<f64>,
    pub driver_jockey_name: Option<String>,
    pub driver_jockey_role: Option<String>,
    pub driver_jockey_slug: Option<String>,
    pub driver_jockey_url: Option<String>,
    pub is_apprentice: bool,
    pub trainer_name: Option<String>,
    pub trainer_slug: Option<String>,
    pub trainer_url: Option<String>,
    pub owner_name: Option<String>,
    pub sire: Option<String>,
    pub dam: Option<String>,
    pub actual_finish: Option<String>,
    pub actual_finish_pos: Option<u32>,
    pub actual_time_or_margin: Option<String>,
    pub actual_tote_odds: Option<f64>,
    pub actual_place_payout_eur: Option<f64>,
}

/// Esito ufficiale del singolo partente estratto da `/risultati`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParsedRunnerResult {
    pub horse_id: String,
    pub horse_name: String,
    pub horse_bio_code: Option<String>,
    pub sex: Option<String>,
    pub coat: Option<String>,
    pub age: Option<u32>,
    pub prestazioni_url: Option<String>,
    pub saddle_number: Option<u32>,
    pub draw_stall: Option<u32>,
    pub finish_raw: Option<String>,
    pub finish_pos: Option<u32>,
    pub is_scratched: bool,
    pub actual_time_or_margin: Option<String>,
    pub actual_tote_odds: Option<f64>,
    pub actual_place_payout_eur: Option<f64>,
    pub entry_distance_m: Option<u32>,
    pub weight_kg: Option<f64>,
    pub equipment: Option<String>,
    pub rating_current: Option<f64>,
    pub driver_jockey_name: Option<String>,
    pub driver_jockey_role: Option<String>,
    pub driver_jockey_slug: Option<String>,
    pub driver_jockey_url: Option<String>,
    pub trainer_name: Option<String>,
    pub trainer_slug: Option<String>,
    pub trainer_url: Option<String>,
    pub owner_name: Option<String>,
}

/// Esito ufficiale di una corsa estratto da `/risultati` o archivio storico.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParsedRaceResult {
    pub meeting_date: String,
    pub track_code: String,
    pub track_name: String,
    pub discipline: Discipline,
    pub is_foreign: bool,
    pub snai_race_id: String,
    pub race_number: u32,
    pub scheduled_time: String,
    pub is_tqq: bool,
    pub race_name: String,
    pub race_category: Option<String>,
    pub conditions_text: Option<String>,
    pub prize_eur: Option<f64>,
    pub distance_m: Option<u32>,
    pub track_type: Option<String>,
    pub going: Option<String>,
    pub result_url: String,
    pub has_result: bool,
    pub win_payout_eur: Option<f64>,
    pub place_payouts_text: Option<String>,
    pub exacta_payout_eur: Option<f64>,
    pub trio_payout_eur: Option<f64>,
    pub runners: Vec<ParsedRunnerResult>,
}

/// Profilo anagrafico e riepilogo carriera di un cavallo.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HorseDetails {
    pub horse_id: String,
    pub discipline: Discipline,
    pub name: Option<String>,
    pub country: Option<String>,
    pub sex: Option<String>,
    pub coat: Option<String>,
    pub age: Option<u32>,
    pub sire: Option<String>,
    pub dam: Option<String>,
    pub breeder: Option<String>,
    pub rating_current: Option<f64>,
    pub rec_1600_sec: Option<f64>,
    pub rec_2000_sec: Option<f64>,
    pub career_runs: i64,
    pub career_wins: i64,
    pub career_seconds: i64,
    pub career_thirds: i64,
    pub career_earnings_eur: f64,
}

/// Riga di suddivisione statistica cavallo (periodo, distanza, terreno, partenza).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StatBreakdownRow {
    pub dimension: String,
    pub bucket: String,
    pub runs: i64,
    pub wins: i64,
    pub seconds: i64,
    pub thirds: i64,
    pub earnings_eur: Option<f64>,
    pub rec_1600_sec: Option<f64>,
    pub rec_2000_sec: Option<f64>,
}

/// Singola prestazione storica disputata da un cavallo.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PastPerformanceRow {
    pub prestazione_key: String,
    pub perf_date: Option<String>,
    pub perf_date_raw: Option<String>,
    pub finish_raw: Option<String>,
    pub finish_pos: Option<i64>,
    pub starters: Option<i64>,
    pub track_name: Option<String>,
    pub prize_eur: Option<f64>,
    pub race_category: Option<String>,
    pub distance_m: Option<i64>,
    pub track_type: Option<String>,
    pub specialty: Option<String>,
    pub going: Option<String>,
    pub km_time_sec: Option<f64>,
    pub margin_text: Option<String>,
    pub saddle_number: Option<i64>,
    pub draw_stall: Option<i64>,
    pub shoes: Option<String>,
    pub equipment: Option<String>,
    pub weight_kg: Option<f64>,
    pub tote_odds: Option<f64>,
    pub driver_jockey_name: Option<String>,
}

/// Pacchetto completo estratto dalla pagina `/prestazioni/` di un cavallo.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HorsePrestazioniBundle {
    pub horse: HorseDetails,
    pub breakdowns: Vec<StatBreakdownRow>,
    pub performances: Vec<PastPerformanceRow>,
    pub race_going: Option<String>,
    pub race_category: Option<String>,
    pub race_track_type: Option<String>,
    pub race_specialty: Option<String>,
}

/// Riga statistica per driver, fantino o allenatore.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonStatRow {
    pub dimension: String,
    pub bucket: String,
    pub runs: i64,
    pub wins: i64,
    pub placed: i64,
    pub earnings_eur: f64,
    pub win_rate_pct: Option<f64>,
    pub gp_1eur: Option<f64>,
}

/// Raccolta completa di statistiche estratte da `/statistiche/...`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonStatsBundle {
    pub role: String,
    pub discipline: Discipline,
    pub slug: String,
    pub display_name: Option<String>,
    pub rows: Vec<PersonStatRow>,
}

/// Chiave univoca per deduplicare le richieste di statistiche persona.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonKey {
    pub role: String,
    pub discipline: Discipline,
    pub slug: String,
    pub url: String,
}

impl PersonKey {
    /// Restituisce l'identificativo testuale usato per la cache giornaliera.
    pub fn cache_id(&self) -> String {
        format!("{}:{}:{}", self.role, self.discipline.as_code(), self.slug)
    }
}

/// Contesto completo caricato da SQLite per calcolare i pronostici di una corsa.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RaceContext {
    pub race_db_id: i64,
    pub race: RaceDetail,
    pub horses: HashMap<String, HorseDetails>,
    pub horse_breakdowns: HashMap<String, Vec<StatBreakdownRow>>,
    pub horse_performances: HashMap<String, Vec<PastPerformanceRow>>,
    pub person_stats: HashMap<String, Vec<PersonStatRow>>,
}

/// Statistiche complessive sullo stato del database SQLite.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DbStatsSummary {
    pub meetings: i64,
    pub meetings_italia: i64,
    pub meetings_estero: i64,
    pub races: i64,
    pub races_completed: i64,
    pub horses: i64,
    pub race_entries: i64,
    pub horse_stat_breakdowns: i64,
    pub horse_performances: i64,
    pub person_stats: i64,
    pub race_predictions: i64,
    pub evaluated_races: usize,
    pub top1_win_hits: usize,
    pub top3_win_hits: usize,
    pub mean_brier_score: Option<f64>,
    pub dates: Vec<String>,
}

/// Restituisce il nome del paese (stile `snai.it`) a partire da `track_code` e `is_foreign`.
pub fn country_from_track_code(track_code: &str, is_foreign: bool) -> &'static str {
    if !is_foreign {
        return "ITALIA";
    }
    let code = track_code.trim().to_ascii_uppercase();
    let pfx: String = code.chars().take(2).collect();
    match pfx.as_str() {
        "IT" => "ITALIA",
        "FR" | "YA" => "FRANCIA",
        "UK" | "GB" | "WA" => "REGNO UNITO",
        "IE" => "IRLANDA",
        "US" => "STATI UNITI",
        "SE" => "SVEZIA",
        "DE" => "GERMANIA",
        "AU" => "AUSTRALIA",
        "NZ" => "NUOVA ZELANDA",
        "ZA" | "SA" => "SUDAFRICA",
        "ES" => "SPAGNA",
        "KR" => "COREA DEL SUD",
        "MY" => "MALESIA",
        "NO" => "NORVEGIA",
        "FI" => "FINLANDIA",
        "DK" => "DANIMARCA",
        "BE" => "BELGIO",
        "NL" => "PAESI BASSI",
        "CH" => "SVIZZERA",
        "AT" => "AUSTRIA",
        "CA" => "CANADA",
        "AR" => "ARGENTINA",
        "CL" => "CILE",
        "UY" => "URUGUAY",
        "BR" => "BRASILE",
        "JP" => "GIAPPONE",
        "HK" => "HONG KONG",
        "AE" => "EMIRATI ARABI",
        "PL" => "POLONIA",
        _ => "ALTRO",
    }
}

/// Restituisce l'elenco ordinato dei paesi principali per i menu a tendina della GUI.
pub fn known_countries() -> &'static [&'static str] {
    &[
        "ITALIA",
        "ARGENTINA",
        "AUSTRALIA",
        "AUSTRIA",
        "BELGIO",
        "BRASILE",
        "CANADA",
        "CILE",
        "COREA DEL SUD",
        "DANIMARCA",
        "EMIRATI ARABI",
        "FINLANDIA",
        "FRANCIA",
        "GERMANIA",
        "GIAPPONE",
        "HONG KONG",
        "IRLANDA",
        "MALESIA",
        "NORVEGIA",
        "NUOVA ZELANDA",
        "PAESI BASSI",
        "POLONIA",
        "REGNO UNITO",
        "SPAGNA",
        "STATI UNITI",
        "SUDAFRICA",
        "SVEZIA",
        "SVIZZERA",
        "URUGUAY",
        "ALTRO",
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifica la mappatura dei prefissi `track_code` verso i nomi paese stile `snai.it`.
    #[test]
    fn test_country_from_track_code() {
        assert_eq!(country_from_track_code("IT11", false), "ITALIA");
        assert_eq!(country_from_track_code("FRVNT", true), "FRANCIA");
        assert_eq!(country_from_track_code("YA", true), "FRANCIA");
        assert_eq!(country_from_track_code("GBHEG", true), "REGNO UNITO");
        assert_eq!(country_from_track_code("WA", true), "REGNO UNITO");
        assert_eq!(country_from_track_code("IELEG", true), "IRLANDA");
        assert_eq!(country_from_track_code("USHBG", true), "STATI UNITI");
        assert_eq!(country_from_track_code("SEORT", true), "SVEZIA");
        assert_eq!(country_from_track_code("ZATUG", true), "SUDAFRICA");
        assert_eq!(country_from_track_code("SA01", true), "SUDAFRICA");
        assert_eq!(country_from_track_code("AUGRG", true), "AUSTRALIA");
        assert_eq!(country_from_track_code("ESDOG", true), "SPAGNA");
        assert_eq!(country_from_track_code("KRBUG", true), "COREA DEL SUD");
        assert_eq!(country_from_track_code("XX99", true), "ALTRO");
    }
}
