//! Orchestrazione end-to-end basata unicamente sul trait `BackendDllApi` (nessun coupling diretto).

use anyhow::Result;
use chrono::{Local, Utc};
use ippica_contracts::{
    ArchiveOverview, AutobetOutcome, AutobetRequest, BackendDllApi, DbFilter, Discipline,
    EvaluationSummary, HistoricalRaceRecord, HttpBatchRequest, ModelParams, NewRealBet,
    ParseIndexRequest, ParseMeetingRequest, ParsePrestazioniRequest, ParseStatisticheRequest,
    PersonKey, RacePrediction, RealBetPerformanceSummary, RealBetRecord, RealBetStatus,
    ScopeKind, SyncProgress, WfoConfig, WfoResult, WfoRunRecord, WfoUiSettings,
};
use serde_json::json;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};

const BASE_URL: &str = "https://ippica.snai.it";

/// Carica i parametri del modello attivi per oggi salvati in SQLite (o default).
pub fn load_active_params(api: &dyn BackendDllApi) -> ModelParams {
    api.storage_call("load_model_params", json!({ "name": "active_today" }))
        .ok()
        .and_then(|v| serde_json::from_value::<Option<ModelParams>>(v).ok().flatten())
        .unwrap_or_default()
}

/// Salva i parametri del modello attivi per oggi in SQLite.
pub fn save_active_params(api: &dyn BackendDllApi, params: &ModelParams) -> Result<()> {
    let now = Utc::now().to_rfc3339();
    api.storage_call("save_model_params", json!({ "name": "active_today", "params": params, "now_iso": now }))?;
    Ok(())
}

/// Calcola pronostici e valutazione giornaliera per una data salvata in SQLite.
pub fn load_date_predictions(
    api: &dyn BackendDllApi,
    date: &str,
    filter: &DbFilter,
    params: &ModelParams,
) -> Result<(Vec<String>, Vec<RacePrediction>, EvaluationSummary)> {
    let dates_val = api.storage_call("available_dates", json!({}))?;
    let dates: Vec<String> = serde_json::from_value(dates_val)?;
    let contexts = api.storage_load_contexts(date, filter)?;
    let preds = api.quant_predict_races(&contexts, params)?;
    let eval = api.quant_evaluate_day(&preds)?;
    Ok((dates, preds, eval))
}

/// Carica tutte le corse presenti e future (`meeting_date >= from_date` e `has_result = 0`) con i pronostici calcolati.
pub fn load_upcoming_predictions(
    api: &dyn BackendDllApi,
    from_date: &str,
    filter: &DbFilter,
    params: &ModelParams,
) -> Result<Vec<RacePrediction>> {
    let raw = api.storage_call("load_upcoming_race_contexts", json!({ "from_date": from_date, "filter": filter }))?;
    let contexts: Vec<ippica_contracts::RaceContext> = serde_json::from_value(raw)?;
    api.quant_predict_races(&contexts, params)
}

/// Sincronizza rapidamente quote, ritiri e risultati reali di oggi (e partenti futuri domani/dichiarati).
pub fn sync_results_fast(
    api: &dyn BackendDllApi,
    concurrency: usize,
    delay_ms: u64,
    progress: &dyn Fn(SyncProgress),
) -> Result<(String, String)> {
    let today = Local::now().format("%Y-%m-%d").to_string();
    let now = Utc::now().to_rfc3339();
    progress(SyncProgress { stage: "risultati".into(), done: 0, total: 1, message: "Download indici /partenti e /risultati...".into() });

    let idx_items = api.http_fetch_batch(&HttpBatchRequest {
        urls: vec![format!("{BASE_URL}/partenti"), format!("{BASE_URL}/risultati")],
        concurrency: 2,
        delay_ms,
    })?;
    let mut updated_meetings = 0usize;
    let mut updated_races = 0usize;
    let mut completed_races = 0usize;

    // 1) Aggiornamento rapido partenti/quote di oggi, domani e dichiarati (corse presenti e future)
    if let Some(html) = idx_items.first().and_then(|i| i.html.as_deref()) {
        let meetings: Vec<_> = api
            .parse_partenti_index(&ParseIndexRequest { html: html.into(), base_url: BASE_URL.into() })?
            .into_iter()
            .filter(|m| matches!(m.section.as_str(), "oggi" | "domani" | "dichiarati"))
            .collect();
        let urls: Vec<String> = meetings.iter().map(|m| m.url.clone()).collect();
        let pages = api.http_fetch_batch(&HttpBatchRequest { urls, concurrency, delay_ms })?;
        for (m, page) in meetings.iter().zip(pages.iter()) {
            let Some(phtml) = page.html.as_deref() else { continue };
            let mid = api.storage_call("upsert_meeting", json!({ "meeting": m, "now_iso": now }))?.as_i64().unwrap_or(0);
            if let Ok(races) = api.parse_meeting_partenti(&ParseMeetingRequest { html: phtml.into(), base_url: BASE_URL.into(), meeting: m.clone() }) {
                for race in races {
                    let _ = api.storage_call("upsert_race_and_entries", json!({ "meeting_id": mid, "race": race, "now_iso": now }));
                }
            }
        }
    }

    // 2) Aggiornamento rapido risultati ufficiali di oggi
    if let Some(html) = idx_items.get(1).and_then(|i| i.html.as_deref()) {
        let meetings: Vec<_> = api
            .parse_risultati_index(&ParseIndexRequest { html: html.into(), base_url: BASE_URL.into() })?
            .into_iter()
            .filter(|m| m.section == "oggi")
            .collect();
        progress(SyncProgress { stage: "risultati".into(), done: 0, total: meetings.len(), message: format!("Download {} riunioni risultati...", meetings.len()) });
        let urls: Vec<String> = meetings.iter().map(|m| m.url.clone()).collect();
        let pages = api.http_fetch_batch(&HttpBatchRequest { urls, concurrency, delay_ms })?;
        for (idx, (m, page)) in meetings.iter().zip(pages.iter()).enumerate() {
            let Some(phtml) = page.html.as_deref() else { continue };
            let mid = api.storage_call("upsert_meeting", json!({ "meeting": m, "now_iso": now }))?.as_i64().unwrap_or(0);
            if let Ok(results) = api.parse_meeting_risultati(&ParseMeetingRequest { html: phtml.into(), base_url: BASE_URL.into(), meeting: m.clone() }) {
                updated_meetings += 1;
                for res in results {
                    updated_races += 1;
                    if res.has_result { completed_races += 1; }
                    let _ = api.storage_call("upsert_race_result", json!({ "meeting_id": mid, "result": res, "now_iso": now }));
                }
            }
            progress(SyncProgress { stage: "risultati".into(), done: idx + 1, total: meetings.len(), message: format!("Risultati: {} ({}/{})", m.track_name, idx + 1, meetings.len()) });
        }
    }
    let _ = api.storage_call("sync_race_metadata", json!({ "date": today }));
    let msg = format!("Sync live: {updated_meetings} riunioni, {updated_races} corse ({completed_races} concluse)");
    Ok((today, msg))
}

/// Esegue la sincronizzazione completa di una giornata (partenti + prestazioni + statistiche + risultati).
pub fn sync_live_day(
    api: &dyn BackendDllApi,
    giorno: &str,
    quick: bool,
    refresh: bool,
    concurrency: usize,
    delay_ms: u64,
    progress: &dyn Fn(SyncProgress),
) -> Result<(String, String)> {
    let today = Local::now().format("%Y-%m-%d").to_string();
    let now = Utc::now().to_rfc3339();
    progress(SyncProgress { stage: "partenti".into(), done: 0, total: 1, message: "Download indice /partenti...".into() });
    let idx_items = api.http_fetch_batch(&HttpBatchRequest { urls: vec![format!("{BASE_URL}/partenti")], concurrency: 1, delay_ms })?;
    let idx_html = idx_items.first().and_then(|i| i.html.as_deref()).unwrap_or("");
    let all_sections = giorno.eq_ignore_ascii_case("tutti");
    let meetings: Vec<_> = api
        .parse_partenti_index(&ParseIndexRequest { html: idx_html.into(), base_url: BASE_URL.into() })?
        .into_iter()
        .filter(|m| {
            if all_sections {
                matches!(m.section.as_str(), "oggi" | "domani" | "dichiarati")
            } else {
                m.section.eq_ignore_ascii_case(giorno)
            }
        })
        .collect();
    let mut synced_dates: Vec<String> = meetings.iter().map(|m| m.meeting_date.clone()).collect();
    synced_dates.sort();
    synced_dates.dedup();
    if synced_dates.is_empty() {
        synced_dates.push(today.clone());
    }
    let target_date = synced_dates.first().cloned().unwrap_or_else(|| today.clone());

    let m_urls: Vec<String> = meetings.iter().map(|m| m.url.clone()).collect();
    let m_pages = api.http_fetch_batch(&HttpBatchRequest { urls: m_urls, concurrency, delay_ms })?;
    let mut horses: BTreeMap<String, (Discipline, String)> = BTreeMap::new();
    let mut persons: BTreeMap<String, PersonKey> = BTreeMap::new();
    for (m, page) in meetings.iter().zip(m_pages.iter()) {
        let Some(html) = page.html.as_deref() else { continue };
        let mid = api.storage_call("upsert_meeting", json!({ "meeting": m, "now_iso": now }))?.as_i64().unwrap_or(0);
        if let Ok(races) = api.parse_meeting_partenti(&ParseMeetingRequest { html: html.into(), base_url: BASE_URL.into(), meeting: m.clone() }) {
            for r in races {
                for run in &r.runners {
                    if let Some(ref u) = run.prestazioni_url { horses.entry(run.horse_id.clone()).or_insert((r.discipline, u.clone())); }
                    if let (Some(role), Some(slug), Some(url)) = (&run.driver_jockey_role, &run.driver_jockey_slug, &run.driver_jockey_url) {
                        let pk = PersonKey { role: role.clone(), discipline: r.discipline, slug: slug.clone(), url: url.clone() };
                        persons.entry(pk.cache_id()).or_insert(pk);
                    }
                    if let (Some(slug), Some(url)) = (&run.trainer_slug, &run.trainer_url) {
                        let pk = PersonKey { role: "allenatore".into(), discipline: r.discipline, slug: slug.clone(), url: url.clone() };
                        persons.entry(pk.cache_id()).or_insert(pk);
                    }
                }
                let _ = api.storage_call("upsert_race_and_entries", json!({ "meeting_id": mid, "race": r, "now_iso": now }));
            }
        }
    }

    if !quick {
        let h_todo: Vec<_> = horses.into_iter().filter(|(id, _)| {
            refresh || !api.storage_call("is_horse_fresh", json!({ "horse_id": id, "today": today })).ok().and_then(|v| v.as_bool()).unwrap_or(false)
        }).collect();
        for chunk in h_todo.chunks(40).enumerate() {
            let (ci, slice) = chunk;
            progress(SyncProgress { stage: "prestazioni".into(), done: ci * 40, total: h_todo.len(), message: format!("Download prestazioni cavalli {}/{}", ci * 40, h_todo.len()) });
            let pages = api.http_fetch_batch(&HttpBatchRequest { urls: slice.iter().map(|(_, (_, u))| u.clone()).collect(), concurrency, delay_ms })?;
            for ((hid, (disc, _)), pg) in slice.iter().zip(pages.iter()) {
                if let Some(html) = pg.html.as_deref() {
                    if let Ok(bundle) = api.parse_prestazioni(&ParsePrestazioniRequest { html: html.into(), horse_id: hid.clone(), discipline: *disc }) {
                        let _ = api.storage_call("upsert_horse_prestazioni", json!({ "bundle": bundle, "today": today, "now_iso": now }));
                    }
                }
            }
        }
        let p_todo: Vec<_> = persons.into_values().filter(|pk| {
            refresh || !api.storage_call("is_person_fresh", json!({ "role": pk.role, "discipline": pk.discipline, "slug": pk.slug, "today": today })).ok().and_then(|v| v.as_bool()).unwrap_or(false)
        }).collect();
        for (ci, slice) in p_todo.chunks(40).enumerate() {
            progress(SyncProgress { stage: "statistiche".into(), done: ci * 40, total: p_todo.len(), message: format!("Download statistiche persone {}/{}", ci * 40, p_todo.len()) });
            let pages = api.http_fetch_batch(&HttpBatchRequest { urls: slice.iter().map(|p| p.url.clone()).collect(), concurrency, delay_ms })?;
            for (pk, pg) in slice.iter().zip(pages.iter()) {
                if let Some(html) = pg.html.as_deref() {
                    if let Ok(bundle) = api.parse_statistiche(&ParseStatisticheRequest { html: html.into(), role: pk.role.clone(), discipline: pk.discipline, slug: pk.slug.clone() }) {
                        let _ = api.storage_call("upsert_person_stats", json!({ "bundle": bundle, "today": today }));
                    }
                }
            }
        }
    }
    for d in &synced_dates {
        let _ = api.storage_call("sync_race_metadata", json!({ "date": d }));
    }
    if all_sections || giorno.eq_ignore_ascii_case("oggi") {
        let _ = sync_results_fast(api, concurrency, delay_ms, progress);
    }
    let params = load_active_params(api);
    let mut total_races = 0usize;
    for d in &synced_dates {
        let contexts = api.storage_load_contexts(d, &DbFilter::default())?;
        let preds = api.quant_predict_races(&contexts, &params)?;
        total_races += preds.len();
        for rp in &preds {
            let _ = api.storage_call("save_race_predictions", json!({ "prediction": rp, "computed_at": now }));
        }
    }
    let display_date = if synced_dates.iter().any(|d| d == &today) { today } else { target_date };
    Ok((display_date, format!("Sync completo terminato ({} corse su {} giornate)", total_races, synced_dates.len())))
}

/// Sincronizza l'archivio storico `/risultati/{YYYY-MM-DD}` a ritroso da `to_date` verso `from_date`, con stop immediato.
#[allow(clippy::too_many_arguments)]
pub fn sync_archive_range(
    api: &dyn BackendDllApi,
    from_date: &str,
    to_date: &str,
    force_from_zero: bool,
    concurrency: usize,
    stop_flag: &AtomicBool,
    on_overview: &dyn Fn(ArchiveOverview),
    progress: &dyn Fn(SyncProgress),
) -> Result<(ArchiveOverview, String)> {
    let today = Local::now().format("%Y-%m-%d").to_string();
    let v = api.storage_call("get_unsynced_archive_dates", json!({
        "today": today, "from_date": from_date,
        "to_date": to_date, "force_from_zero": force_from_zero
    }))?;
    let dates: Vec<String> = serde_json::from_value(v)?;
    let total = dates.len();
    let mut processed = 0usize;
    let mut total_races_saved = 0i64;
    let mut total_quotes = 0i64;
    let mut chunks_done = 0usize;

    for chunk in dates.chunks(2) {
        if stop_flag.load(Ordering::SeqCst) {
            let ov = api.storage_archive_overview(from_date, to_date)?;
            return Ok((ov, format!("Sync archivio interrotto dall'utente dopo {processed}/{total} giorni.")));
        }
        let idx_urls: Vec<String> = chunk.iter().map(|d| format!("{BASE_URL}/risultati/{d}")).collect();
        let idx_pages = api.http_fetch_batch(&HttpBatchRequest { urls: idx_urls, concurrency: concurrency.min(4), delay_ms: 40 })?;
        let mut meeting_jobs = Vec::new();
        let mut day_stats: HashMap<String, (String, i64, i64, i64, i64)> = HashMap::new();

        for (day, pg) in chunk.iter().zip(idx_pages.iter()) {
            let Some(html) = pg.html.as_deref() else {
                day_stats.insert(day.clone(), ("error".into(), 0, 0, 0, 0));
                continue;
            };
            match api.parse_risultati_index(&ParseIndexRequest { html: html.into(), base_url: BASE_URL.into() }) {
                Ok(ms) if ms.is_empty() => {
                    day_stats.insert(day.clone(), ("empty".into(), 0, 0, 0, 0));
                }
                Ok(ms) => {
                    day_stats.insert(day.clone(), ("ok".into(), ms.len() as i64, 0, 0, 0));
                    for m in ms { meeting_jobs.push((day.clone(), m)); }
                }
                Err(_) => {
                    day_stats.insert(day.clone(), ("error".into(), 0, 0, 0, 0));
                }
            }
        }

        if stop_flag.load(Ordering::SeqCst) {
            let ov = api.storage_archive_overview(from_date, to_date)?;
            return Ok((ov, format!("Sync archivio interrotto dall'utente dopo {processed}/{total} giorni.")));
        }

        if !meeting_jobs.is_empty() {
            let urls: Vec<String> = meeting_jobs.iter().map(|(_, m)| m.url.clone()).collect();
            let pages = api.http_fetch_batch(&HttpBatchRequest { urls, concurrency, delay_ms: 30 })?;
            let now = Utc::now().to_rfc3339();
            for ((day, m), pg) in meeting_jobs.into_iter().zip(pages.into_iter()) {
                let Some(html) = pg.html.as_deref() else {
                    if let Some(st) = day_stats.get_mut(&day) { st.0 = "error".into(); }
                    continue;
                };
                let mid = api.storage_call("upsert_meeting", json!({ "meeting": m, "now_iso": now }))?.as_i64().unwrap_or(0);
                if let Ok(results) = api.parse_meeting_risultati(&ParseMeetingRequest { html: html.into(), base_url: BASE_URL.into(), meeting: m }) {
                    for res in results {
                        let q_cnt = res.runners.iter().filter(|r| r.actual_tote_odds.is_some()).count() as i64;
                        let comp = if res.has_result { 1 } else { 0 };
                        let _ = api.storage_call("upsert_race_result", json!({ "meeting_id": mid, "result": res, "now_iso": now }));
                        if let Some(st) = day_stats.get_mut(&day) {
                            st.2 += 1; st.3 += comp; st.4 += q_cnt;
                        }
                        total_races_saved += 1;
                        total_quotes += q_cnt;
                    }
                }
            }
        }

        let now = Utc::now().to_rfc3339();
        for day in chunk {
            if let Some((status, mc, rc, cc, qc)) = day_stats.get(day) {
                let _ = api.storage_call("mark_archive_day", json!({
                    "day_date": day, "status": status, "meetings_count": mc,
                    "races_count": rc, "completed_count": cc, "quotes_count": qc, "synced_at": now
                }));
            }
            processed += 1;
        }
        chunks_done += 1;
        let last_day = chunk.last().map(String::as_str).unwrap_or("-");
        progress(SyncProgress {
            stage: "archivio".into(), done: processed, total,
            message: format!("Archivio {processed}/{total} (a ritroso fino a {last_day}) | +{total_races_saved} corse, +{total_quotes} quote"),
        });
        if chunks_done % 2 == 0 {
            if let Ok(ov) = api.storage_archive_overview(from_date, to_date) {
                on_overview(ov);
            }
        }
    }
    let ov = api.storage_archive_overview(from_date, to_date)?;
    Ok((ov, format!("Archivio aggiornato ({to_date} → {from_date}): {processed}/{total} giorni, +{total_races_saved} corse, +{total_quotes} quote.")))
}

/// Carica lo storico concluso, esegue il motore WFO con progresso/pausa/stop, salva il run e opzionalmente applica i pesi a oggi.
pub fn run_wfo_and_persist(
    api: &dyn BackendDllApi,
    config: &WfoConfig,
    apply_to_today: bool,
    pause_flag: &AtomicBool,
    stop_flag: &AtomicBool,
    progress: &dyn Fn(SyncProgress),
) -> Result<(WfoResult, Vec<WfoRunRecord>)> {
    progress(SyncProgress {
        stage: "wfo".into(),
        done: 0,
        total: 100,
        message: "Caricamento corse storiche da SQLite...".into(),
    });
    let raw = api.storage_call("load_historical_races", json!({
        "scope": config.scope, "discipline": config.discipline, "country": config.country,
        "from_date": serde_json::Value::Null, "to_date": serde_json::Value::Null
    }))?;
    let races: Vec<HistoricalRaceRecord> = serde_json::from_value(raw)?;
    let mut result = api.quant_run_wfo_controlled(&races, config, pause_flag, stop_flag, progress)?;
    let id = api.storage_call("save_wfo_run", json!({ "result": result }))?.as_i64();
    result.run_id = id;
    if apply_to_today {
        save_active_params(api, &result.recommended_today_params)?;
    }
    let hist_val = api.storage_call("list_wfo_runs", json!({}))?;
    let history: Vec<WfoRunRecord> = serde_json::from_value(hist_val)?;
    Ok((result, history))
}

/// Carica la storia dei run WFO, l'ultimo risultato salvato, i pesi attivi e gli iperparametri GUI.
pub fn load_wfo_state(api: &dyn BackendDllApi) -> (Vec<WfoRunRecord>, Option<WfoResult>, ModelParams, Option<WfoUiSettings>) {
    let history = api.storage_call("list_wfo_runs", json!({}))
        .ok().and_then(|v| serde_json::from_value(v).ok()).unwrap_or_default();
    let latest = api.storage_call("load_latest_wfo_result", json!({}))
        .ok().and_then(|v| serde_json::from_value(v).ok()).flatten();
    let active = load_active_params(api);
    let saved_settings = api.storage_call("load_wfo_settings", json!({}))
        .ok().and_then(|v| serde_json::from_value(v).ok()).flatten();
    (history, latest, active, saved_settings)
}

/// Salva in modo persistente gli iperparametri WFO inseriti dall'utente nella GUI.
pub fn save_wfo_settings(api: &dyn BackendDllApi, settings: &WfoUiSettings) -> Result<()> {
    let now = Utc::now().to_rfc3339();
    api.storage_call("save_wfo_settings", json!({ "settings": settings, "now_iso": now }))?;
    Ok(())
}

/// Apre il browser su `https://www.snai.it/ippica` e precompila la schedina lasciando login e invio all'utente.
pub fn launch_snai_autobet(
    api: &dyn BackendDllApi,
    req: &AutobetRequest,
    progress: &dyn Fn(SyncProgress),
) -> Result<AutobetOutcome> {
    progress(SyncProgress {
        stage: "autobet".into(),
        done: 0,
        total: req.selections.len().max(1),
        message: format!(
            "Apertura browser su snai.it/ippica e inserimento di {} puntate (stake €{:.0})...",
            req.selections.len(),
            req.stake_eur.round().max(1.0)
        ),
    });
    api.autobet_launch_snai(req)
}

/// Carica l'intero registro delle puntate reali e calcola metriche ed equity curve.
pub fn load_real_bets_summary(api: &dyn BackendDllApi) -> Result<RealBetPerformanceSummary> {
    let raw = api.storage_call("list_real_bets", json!({}))?;
    let records: Vec<RealBetRecord> = serde_json::from_value(raw)?;
    Ok(RealBetPerformanceSummary::from_records(records))
}

/// Liquida eventuali puntate reali `pending` incrociandole con `ippica.db` e restituisce il riepilogo aggiornato.
pub fn settle_and_load_real_bets(api: &dyn BackendDllApi) -> Result<(RealBetPerformanceSummary, usize)> {
    let now = Utc::now().to_rfc3339();
    let res = api.storage_call("settle_real_bets", json!({ "now_iso": now }))?;
    let settled = res.get("settled").and_then(serde_json::Value::as_u64).unwrap_or(0) as usize;
    Ok((load_real_bets_summary(api)?, settled))
}

/// Salva un batch di puntate reali in `ippica_real_bets.db`, tenta subito la liquidazione e ricarica il riepilogo.
pub fn save_real_bets_and_settle(
    api: &dyn BackendDllApi,
    bets: &[NewRealBet],
) -> Result<(RealBetPerformanceSummary, usize, usize)> {
    let now = Utc::now().to_rfc3339();
    let ins = api.storage_call("save_real_bets", json!({ "bets": bets, "now_iso": now }))?;
    let inserted = ins.get("inserted").and_then(serde_json::Value::as_u64).unwrap_or(0) as usize;
    let (summary, settled) = settle_and_load_real_bets(api)?;
    Ok((summary, inserted, settled))
}

/// Aggiorna stato e vincita di una puntata reale e restituisce il riepilogo aggiornato.
pub fn update_real_bet_and_reload(
    api: &dyn BackendDllApi,
    id: i64,
    status: RealBetStatus,
    payout_eur: Option<f64>,
) -> Result<RealBetPerformanceSummary> {
    let now = Utc::now().to_rfc3339();
    api.storage_call(
        "update_real_bet_status",
        json!({ "id": id, "status": status, "payout_eur": payout_eur, "now_iso": now }),
    )?;
    load_real_bets_summary(api)
}

/// Elimina una puntata reale dal DB indipendente e restituisce il riepilogo aggiornato.
pub fn delete_real_bet_and_reload(api: &dyn BackendDllApi, id: i64) -> Result<RealBetPerformanceSummary> {
    api.storage_call("delete_real_bet", json!({ "id": id }))?;
    load_real_bets_summary(api)
}

/// Utility helper per convertire `ScopeKind` nei comandi CLI.
#[allow(dead_code)]
pub fn default_filter() -> DbFilter {
    DbFilter { scope: ScopeKind::All, discipline: None, track_query: None }
}
