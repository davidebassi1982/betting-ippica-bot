use crate::cli::{DisciplinaArg, FilterArgs, GiornoArg, ScopeArg, ScrapeArgs};
use crate::client::{SnaiClient, BASE_URL};
use crate::db::Database;
use crate::models::{
    Discipline, HorsePrestazioniBundle, MeetingSummary, PersonKey, PersonStatsBundle, RaceDetail,
    RacePrediction,
};
use crate::parser::{partenti, prestazioni, risultati, statistiche};
use crate::probability;
use anyhow::{bail, Context, Result};
use chrono::Utc;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::task::JoinSet;
use tracing::{info, warn};

#[derive(Debug, Clone)]
pub struct SyncProgress {
    pub stage: String,
    pub done: usize,
    pub total: usize,
    pub message: String,
    pub refresh_predictions: bool,
}

pub type ProgressCb = Arc<dyn Fn(SyncProgress) + Send + Sync>;

fn emit(cb: &Option<ProgressCb>, stage: &str, done: usize, total: usize, msg: impl Into<String>, refresh: bool) {
    if let Some(f) = cb {
        f(SyncProgress {
            stage: stage.to_string(),
            done,
            total,
            message: msg.into(),
            refresh_predictions: refresh,
        });
    }
}

fn is_cancelled(cancel: &Option<Arc<AtomicBool>>) -> bool {
    cancel
        .as_ref()
        .map(|c| c.load(Ordering::Relaxed))
        .unwrap_or(false)
}

fn meeting_matches_filter(m: &MeetingSummary, filter: &FilterArgs) -> bool {
    let scope = filter.effective_scope();
    let scope_ok = match scope {
        ScopeArg::Italia => !m.is_foreign,
        ScopeArg::Esteri => m.is_foreign,
        ScopeArg::Tutte => true,
    };
    if !scope_ok {
        return false;
    }
    let disc_ok = match filter.disciplina {
        DisciplinaArg::Trotto => m.discipline == Discipline::Trotto,
        DisciplinaArg::Galoppo => m.discipline == Discipline::Galoppo,
        DisciplinaArg::Tutte => true,
    };
    if !disc_ok {
        return false;
    }
    if let Some(ref tf) = filter.ippodromo {
        let low = tf.trim().to_ascii_lowercase();
        if !low.is_empty()
            && !m.track_name.to_ascii_lowercase().contains(&low)
            && !m.track_code.to_ascii_lowercase().contains(&low)
        {
            return false;
        }
    }
    true
}

/// Stage 1 veloce (~5-8s per tutto il mondo): scarica riunioni /partenti (Italia + Estero),
/// aggiorna quote/ritiri e scarica /risultati reali del giorno.
pub async fn sync_results_and_odds_fast(
    db: &mut Database,
    giorno: GiornoArg,
    concurrency: usize,
    delay_ms: u64,
    filter: &FilterArgs,
    market_weight: f64,
    progress: Option<ProgressCb>,
    cancel: Option<Arc<AtomicBool>>,
) -> Result<(String, Vec<(i64, RaceDetail)>)> {
    let client = SnaiClient::new(concurrency, delay_ms)?;
    let now_iso = Utc::now().to_rfc3339();
    let target_section = giorno.as_str();

    emit(
        &progress,
        "partenti",
        0,
        1,
        "Scarico indice /partenti (Italia + Estero)...",
        false,
    );
    let index_url = format!("{BASE_URL}/partenti");
    let index_html = client
        .fetch_html(&index_url)
        .await
        .context("Impossibile scaricare la pagina /partenti da ippica.snai.it")?;

    let all_meetings = partenti::parse_partenti_index(&index_html, BASE_URL)?;
    let selected_meetings: Vec<MeetingSummary> = all_meetings
        .into_iter()
        .filter(|m| m.section == target_section)
        .filter(|m| meeting_matches_filter(m, filter))
        .collect();

    if selected_meetings.is_empty() {
        bail!(
            "Nessuna riunione trovata su /partenti per giorno='{target_section}' con i filtri specificati."
        );
    }

    let target_date = selected_meetings[0].meeting_date.clone();
    let m_total = selected_meetings.len();
    info!(
        date = %target_date,
        meetings = m_total,
        italia = selected_meetings.iter().filter(|m| !m.is_foreign).count(),
        estero = selected_meetings.iter().filter(|m| m.is_foreign).count(),
        "Riunioni selezionate per lo scraping"
    );

    // Salva riunioni e scarica pagine di riunione (/partenti/{G|T}/{track}/{date})
    let mut meeting_jobs: Vec<(i64, MeetingSummary)> = Vec::new();
    for m in &selected_meetings {
        let mid = db.upsert_meeting(m, &now_iso)?;
        meeting_jobs.push((mid, m.clone()));
    }

    emit(
        &progress,
        "partenti",
        0,
        m_total,
        format!("Scarico programmi di {m_total} riunioni..."),
        false,
    );

    let mut m_set = JoinSet::new();
    for (mid, m) in meeting_jobs {
        let cli = client.clone();
        m_set.spawn(async move {
            let res = cli
                .fetch_html(&m.url)
                .await
                .and_then(|html| partenti::parse_meeting_partenti_page(&html, BASE_URL, &m));
            (mid, m, res)
        });
    }

    let mut fetched_races: Vec<(i64, RaceDetail)> = Vec::new();
    let mut fallback_race_jobs = Vec::new();
    let mut m_done = 0usize;

    while let Some(joined) = m_set.join_next().await {
        m_done += 1;
        match joined {
            Ok((mid, _m, Ok(races))) if !races.is_empty() => {
                for detail in races {
                    if let Ok(rid) = db.upsert_race_and_entries(mid, &detail, &now_iso) {
                        fetched_races.push((rid, detail));
                    }
                }
            }
            Ok((mid, m, Ok(_))) => {
                for rs in m.races.clone() {
                    fallback_race_jobs.push((mid, m.clone(), rs));
                }
            }
            Ok((mid, m, Err(e))) => {
                warn!(track = %m.track_name, url = %m.url, error = %e, "Fallback per singola corsa");
                for rs in m.races.clone() {
                    fallback_race_jobs.push((mid, m.clone(), rs));
                }
            }
            Err(e) => warn!(error = %e, "Task riunione partenti fallito"),
        }
        emit(
            &progress,
            "partenti",
            m_done,
            m_total,
            format!("Programmi scaricati: {m_done}/{m_total}"),
            false,
        );
    }

    // Eventuale fallback sulle singole pagine corsa
    if !fallback_race_jobs.is_empty() && !is_cancelled(&cancel) {
        let mut r_set = JoinSet::new();
        for (mid, m, rs) in fallback_race_jobs {
            let cli = client.clone();
            r_set.spawn(async move {
                let res = cli
                    .fetch_html(&rs.url)
                    .await
                    .and_then(|html| partenti::parse_race_page(&html, BASE_URL, &m, &rs));
                (mid, m, rs, res)
            });
        }
        while let Some(joined) = r_set.join_next().await {
            if let Ok((mid, _m, _rs, Ok(detail))) = joined {
                if let Ok(rid) = db.upsert_race_and_entries(mid, &detail, &now_iso) {
                    fetched_races.push((rid, detail));
                }
            }
        }
    }

    info!(
        races_ok = fetched_races.len(),
        runners = fetched_races.iter().map(|(_, r)| r.runners.len()).sum::<usize>(),
        "Corse e partenti aggiornati in SQLite"
    );

    // Scarica risultati ufficiali da /risultati per la giornata odierna
    if giorno == GiornoArg::Oggi && !is_cancelled(&cancel) {
        emit(
            &progress,
            "risultati",
            0,
            1,
            "Scarico risultati reali da /risultati...",
            false,
        );
        let ris_url = format!("{BASE_URL}/risultati");
        match client.fetch_html(&ris_url).await {
            Ok(ris_html) => {
                if let Ok(ris_all) = risultati::parse_risultati_index(&ris_html, BASE_URL) {
                    let ris_meetings: Vec<MeetingSummary> = ris_all
                        .into_iter()
                        .filter(|m| m.section == "oggi" || m.meeting_date == target_date)
                        .filter(|m| meeting_matches_filter(m, filter))
                        .collect();

                    let rt_total = ris_meetings.len();
                    let mut ris_set = JoinSet::new();
                    for m in ris_meetings {
                        let cli = client.clone();
                        let mid = db.upsert_meeting(&m, &now_iso).unwrap_or(0);
                        ris_set.spawn(async move {
                            let res = cli.fetch_html(&m.url).await.and_then(|html| {
                                risultati::parse_meeting_risultati_page(&html, BASE_URL, &m)
                            });
                            (mid, m, res)
                        });
                    }

                    let mut rt_done = 0usize;
                    let mut completed_count = 0usize;
                    let mut total_res_races = 0usize;
                    while let Some(joined) = ris_set.join_next().await {
                        rt_done += 1;
                        match joined {
                            Ok((mid, _m, Ok(parsed_list))) if mid > 0 => {
                                for r_res in parsed_list {
                                    total_res_races += 1;
                                    if r_res.has_result {
                                        completed_count += 1;
                                    }
                                    if let Err(e) = db.upsert_race_result(mid, &r_res, &now_iso) {
                                        warn!(
                                            track = %r_res.track_name,
                                            race = r_res.race_number,
                                            error = %e,
                                            "Errore salvataggio risultato"
                                        );
                                    }
                                }
                            }
                            Ok((_mid, m, Err(e))) => {
                                warn!(track = %m.track_name, error = %e, "Errore download risultati riunione");
                            }
                            _ => {}
                        }
                        emit(
                            &progress,
                            "risultati",
                            rt_done,
                            rt_total.max(1),
                            format!(
                                "Risultati riunioni: {rt_done}/{rt_total} ({completed_count} corse concluse)"
                            ),
                            false,
                        );
                    }
                    info!(
                        meetings = rt_total,
                        races = total_res_races,
                        completed = completed_count,
                        "Risultati reali aggiornati in SQLite"
                    );
                }
            }
            Err(e) => warn!(error = %e, "Impossibile scaricare /risultati"),
        }
    }

    // Calcola e salva subito le probabilità (stage 1)
    let _ = compute_and_store_predictions(db, &target_date, filter, market_weight)?;
    emit(
        &progress,
        "risultati",
        1,
        1,
        "Quote e risultati aggiornati!",
        true,
    );

    Ok((target_date, fetched_races))
}

/// Sincronizzazione completa a 2 fasi:
/// Fase 1: sync_results_and_odds_fast (tutto Italia + Estero + risultati reali in ~5-8s)
/// Fase 2: download in streaming di /prestazioni/ e /statistiche/ (con cache giornaliera SQLite)
pub async fn sync_day(
    db: &mut Database,
    scrape: &ScrapeArgs,
    filter: &FilterArgs,
    market_weight: f64,
    progress: Option<ProgressCb>,
    cancel: Option<Arc<AtomicBool>>,
) -> Result<String> {
    let (target_date, fetched_races) = sync_results_and_odds_fast(
        db,
        scrape.giorno,
        scrape.concurrency,
        scrape.delay_ms,
        filter,
        market_weight,
        progress.clone(),
        cancel.clone(),
    )
    .await?;

    if scrape.quick || is_cancelled(&cancel) {
        if scrape.quick {
            info!("Modalità --quick attiva: salto download /prestazioni/ e /statistiche/");
        }
        return Ok(target_date);
    }

    let client = SnaiClient::new(scrape.concurrency, scrape.delay_ms)?;
    let now_iso = Utc::now().to_rfc3339();
    let today_utc = Utc::now().format("%Y-%m-%d").to_string();

    // Ordina prima le corse ancora da disputare (priorità live) poi le concluse
    let mut ordered_races = fetched_races;
    ordered_races.sort_by_key(|(_, r)| (r.has_result as u8, r.scheduled_time.clone()));

    let mut horse_jobs: Vec<(String, Discipline, String, Vec<(i64, String)>)> = Vec::new();
    let mut horse_index: HashMap<String, usize> = HashMap::new();
    let mut person_jobs: HashMap<String, PersonKey> = HashMap::new();

    for (rid, race) in &ordered_races {
        let target_key = format!(
            "{}_{}_{}",
            race.track_code, race.meeting_date, race.snai_race_id
        );
        for r in &race.runners {
            if r.is_scratched {
                continue;
            }
            if let Some(ref url) = r.prestazioni_url {
                if let Some(&pos) = horse_index.get(&r.horse_id) {
                    horse_jobs[pos].3.push((*rid, target_key.clone()));
                } else {
                    let pos = horse_jobs.len();
                    horse_index.insert(r.horse_id.clone(), pos);
                    horse_jobs.push((
                        r.horse_id.clone(),
                        race.discipline,
                        url.clone(),
                        vec![(*rid, target_key.clone())],
                    ));
                }
            }
            if let (Some(role), Some(slug), Some(url)) = (
                r.driver_jockey_role.as_ref(),
                r.driver_jockey_slug.as_ref(),
                r.driver_jockey_url.as_ref(),
            ) {
                let pk = PersonKey {
                    role: role.to_string(),
                    discipline: race.discipline,
                    slug: slug.to_string(),
                    url: url.to_string(),
                    display_name: r
                        .driver_jockey_name
                        .clone()
                        .unwrap_or_else(|| slug.to_string()),
                };
                person_jobs.entry(pk.cache_id()).or_insert(pk);
            }
            if let (Some(slug), Some(url)) = (r.trainer_slug.as_ref(), r.trainer_url.as_ref()) {
                let pk = PersonKey {
                    role: "allenatore".to_string(),
                    discipline: race.discipline,
                    slug: slug.to_string(),
                    url: url.to_string(),
                    display_name: r.trainer_name.clone().unwrap_or_else(|| slug.to_string()),
                };
                person_jobs.entry(pk.cache_id()).or_insert(pk);
            }
        }
    }

    // Filtra cavalli non aggiornati oggi
    let mut horses_to_fetch = Vec::new();
    for job in horse_jobs {
        let fresh = if scrape.refresh {
            false
        } else {
            db.is_horse_fresh(&job.0, &today_utc)?
        };
        if !fresh {
            horses_to_fetch.push(job);
        }
    }

    let h_total = horses_to_fetch.len();
    info!(
        total = h_total,
        "Scaricamento streaming /prestazioni/ cavalli..."
    );

    let mut updated_horses = 0usize;
    let mut failed_horses = 0usize;
    let mut going_updated_races: HashSet<i64> = HashSet::new();

    for (chunk_idx, chunk) in horses_to_fetch.chunks(60).enumerate() {
        if is_cancelled(&cancel) {
            info!("Sincronizzazione interrotta dall'utente");
            break;
        }
        let mut h_set = JoinSet::new();
        for (horse_id, disc, url, refs) in chunk {
            let cli = client.clone();
            let hid = horse_id.clone();
            let d = *disc;
            let u = url.clone();
            let rf = refs.clone();
            h_set.spawn(async move {
                let res: Result<HorsePrestazioniBundle> = cli
                    .fetch_html(&u)
                    .await
                    .and_then(|html| prestazioni::parse_prestazioni_page(&html, &hid, d));
                (hid, rf, res)
            });
        }

        while let Some(joined) = h_set.join_next().await {
            match joined {
                Ok((horse_id, refs, Ok(bundle))) => {
                    for (rid, tkey) in &refs {
                        if let Some(p) =
                            bundle.performances.iter().find(|p| &p.prestazione_key == tkey)
                        {
                            if (p.going.is_some()
                                || p.race_category.is_some()
                                || p.track_type.is_some()
                                || p.specialty.is_some())
                                && going_updated_races.insert(*rid)
                            {
                                let _ = db.update_race_going_metadata(
                                    *rid,
                                    p.going.as_deref(),
                                    p.race_category.as_deref(),
                                    p.track_type.as_deref(),
                                    p.specialty.as_deref(),
                                );
                            }
                            if let Some(ref fin) = p.finish_raw {
                                let _ = db.record_actual_finish(*rid, &horse_id, fin);
                            }
                        }
                    }
                    if let Err(e) = db.upsert_horse_prestazioni(&bundle, &today_utc, &now_iso) {
                        warn!(horse_id = %horse_id, error = %e, "Errore salvataggio cavallo");
                        failed_horses += 1;
                    } else {
                        updated_horses += 1;
                    }
                }
                Ok((_horse_id, _refs, Err(_))) => {
                    failed_horses += 1;
                }
                Err(_) => {
                    failed_horses += 1;
                }
            }
        }

        // Aggiorna le predizioni periodicamente per la GUI
        let refresh = (chunk_idx + 1) % 3 == 0 || updated_horses + failed_horses >= h_total;
        if refresh {
            let _ = compute_and_store_predictions(db, &target_date, filter, market_weight);
        }
        emit(
            &progress,
            "prestazioni",
            updated_horses + failed_horses,
            h_total.max(1),
            format!(
                "Prestazioni storiche cavalli: {}/{h_total} (ok: {updated_horses}, err: {failed_horses})",
                updated_horses + failed_horses
            ),
            refresh,
        );
    }
    info!(updated_horses, failed_horses, "Prestazioni cavalli completate");

    // Filtra persone non aggiornate oggi
    let mut persons_to_fetch = Vec::new();
    for (_key, pk) in person_jobs {
        let fresh = if scrape.refresh {
            false
        } else {
            db.is_person_fresh(&pk.role, pk.discipline, &pk.slug, &today_utc)?
        };
        if !fresh {
            persons_to_fetch.push(pk);
        }
    }

    let p_total = persons_to_fetch.len();
    info!(
        total = p_total,
        "Scaricamento pagine /statistiche/ (driver, fantini, allenatori)..."
    );
    let mut updated_persons = 0usize;
    let mut failed_persons = 0usize;

    for chunk in persons_to_fetch.chunks(60) {
        if is_cancelled(&cancel) {
            break;
        }
        let mut p_set = JoinSet::new();
        for pk in chunk {
            let cli = client.clone();
            let pk_clone = pk.clone();
            p_set.spawn(async move {
                let res: Result<PersonStatsBundle> = cli.fetch_html(&pk_clone.url).await.and_then(|html| {
                    statistiche::parse_statistiche_page(
                        &html,
                        &pk_clone.role,
                        pk_clone.discipline,
                        &pk_clone.slug,
                    )
                });
                (pk_clone, res)
            });
        }
        while let Some(joined) = p_set.join_next().await {
            match joined {
                Ok((_pk, Ok(bundle))) => {
                    if db.upsert_person_stats(&bundle, &today_utc).is_ok() {
                        updated_persons += 1;
                    } else {
                        failed_persons += 1;
                    }
                }
                _ => failed_persons += 1,
            }
        }
        emit(
            &progress,
            "statistiche",
            updated_persons + failed_persons,
            p_total.max(1),
            format!(
                "Statistiche driver/fantini/allenatori: {}/{p_total}",
                updated_persons + failed_persons
            ),
            false,
        );
    }
    info!(
        updated_persons,
        failed_persons,
        "Statistiche driver/fantini/allenatori completate"
    );

    let _ = compute_and_store_predictions(db, &target_date, filter, market_weight)?;
    emit(
        &progress,
        "completato",
        1,
        1,
        format!("Sincronizzazione completata ({updated_horses} cavalli, {updated_persons} operatori)"),
        true,
    );

    Ok(target_date)
}

pub fn compute_and_store_predictions(
    db: &mut Database,
    date: &str,
    filter: &FilterArgs,
    market_weight: f64,
) -> Result<Vec<RacePrediction>> {
    db.sync_race_metadata_from_performances(date)?;
    let contexts = db.load_race_contexts(date, filter)?;
    let computed_at = Utc::now().to_rfc3339();
    let mut predictions = Vec::with_capacity(contexts.len());

    for ctx in &contexts {
        let rp = probability::compute_race_predictions(ctx, market_weight);
        db.save_race_predictions(&rp, &computed_at)?;
        predictions.push(rp);
    }

    Ok(predictions)
}
