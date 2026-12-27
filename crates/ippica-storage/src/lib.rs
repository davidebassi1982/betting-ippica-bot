//! Esportazioni C-ABI e dispatcher hub-and-spoke della DLL `ippica_storage.dll`.

mod archive_repo;
mod read_live;
mod real_bets_repo;
mod schema;
mod write_races;
mod write_stats;

use anyhow::{anyhow, bail, Result};
use ippica_contracts::{
    free_ffi_buffer, pack_ffi_result, unpack_ffi_input, DbFilter, Discipline, FfiBuffer,
    HorsePrestazioniBundle, MeetingSummary, ModelParams, NewRealBet, ParsedRaceResult,
    PersonStatsBundle, RaceDetail, RacePrediction, RealBetStatus, ScopeKind, WfoResult,
    WfoUiSettings,
};
use rusqlite::Connection;
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

/// Richiesta generica instradata al dispatcher `ippica_storage_call`.
#[derive(Debug, Deserialize)]
struct StorageRequest {
    op: String,
    payload: Value,
}

/// Restituisce l'istanza singleton protetta da mutex della connessione SQLite attiva.
fn db_slot() -> &'static Mutex<Option<Connection>> {
    static SLOT: OnceLock<Mutex<Option<Connection>>> = OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(None))
}

/// Restituisce l'istanza singleton protetta da mutex della connessione SQLite indipendente per le puntate reali.
fn real_bets_slot() -> &'static Mutex<Option<Connection>> {
    static SLOT: OnceLock<Mutex<Option<Connection>>> = OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(None))
}

/// Esegue una chiusura sulla connessione SQLite corrente, segnalando errore se non aperta.
fn with_conn<T>(f: impl FnOnce(&mut Connection) -> Result<T>) -> Result<T> {
    let mut guard = db_slot()
        .lock()
        .map_err(|_| anyhow!("Mutex SQLite corrotto"))?;
    let conn = guard
        .as_mut()
        .ok_or_else(|| anyhow!("Database SQLite non aperto"))?;
    f(conn)
}

/// Esegue una chiusura sulla connessione SQLite indipendente `ippica_real_bets.db`.
fn with_real_bets_conn<T>(f: impl FnOnce(&mut Connection) -> Result<T>) -> Result<T> {
    let mut guard = real_bets_slot()
        .lock()
        .map_err(|_| anyhow!("Mutex SQLite puntate reali corrotto"))?;
    let conn = guard
        .as_mut()
        .ok_or_else(|| anyhow!("Database puntate reali non aperto"))?;
    f(conn)
}

/// Estrae una stringa obbligatoria da un oggetto JSON.
fn req_str<'a>(v: &'a Value, key: &str) -> Result<&'a str> {
    v.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("Campo '{key}' mancante nella chiamata storage"))
}

/// Instrada ogni operazione JSON verso il modulo competente senza cross-reference laterali.
fn dispatch(op: &str, p: Value) -> Result<Value> {
    match op {
        "open" => {
            let path = Path::new(req_str(&p, "path")?);
            let conn = schema::open_database(path)?;
            let rb_path = path.with_file_name("ippica_real_bets.db");
            let rb_conn = real_bets_repo::open_real_bets_db(&rb_path)?;
            let mut guard = db_slot()
                .lock()
                .map_err(|_| anyhow!("Mutex SQLite corrotto"))?;
            *guard = Some(conn);
            drop(guard);
            let mut rb_guard = real_bets_slot()
                .lock()
                .map_err(|_| anyhow!("Mutex SQLite puntate reali corrotto"))?;
            *rb_guard = Some(rb_conn);
            Ok(json!({"opened": true, "real_bets_db": rb_path.to_string_lossy()}))
        }
        "reset_database" => with_conn(|c| {
            schema::reset_database(c)?;
            Ok(json!({"reset": true}))
        }),
        "reset_wfo" => with_conn(|c| {
            schema::reset_wfo_state(c)?;
            Ok(json!({"reset": true}))
        }),
        "save_model_params" => with_conn(|c| {
            let name = req_str(&p, "name")?;
            let params: ModelParams = serde_json::from_value(p["params"].clone())?;
            let now = req_str(&p, "now_iso")?;
            schema::save_model_params(c, name, &params, now)?;
            Ok(json!({"saved": true}))
        }),
        "load_model_params" => with_conn(|c| {
            let name = req_str(&p, "name")?;
            Ok(serde_json::to_value(schema::load_model_params(c, name)?)?)
        }),
        "save_wfo_settings" => with_conn(|c| {
            let settings: WfoUiSettings = serde_json::from_value(p["settings"].clone())?;
            let now = req_str(&p, "now_iso")?;
            schema::save_wfo_settings(c, &settings, now)?;
            Ok(json!({"saved": true}))
        }),
        "load_wfo_settings" => with_conn(|c| {
            Ok(serde_json::to_value(schema::load_wfo_settings(c)?)?)
        }),
        "save_real_bets" => with_real_bets_conn(|rb| {
            let bets: Vec<NewRealBet> = serde_json::from_value(p["bets"].clone())?;
            let now = req_str(&p, "now_iso")?;
            Ok(json!({"inserted": real_bets_repo::insert_real_bets(rb, &bets, now)?}))
        }),
        "list_real_bets" => with_real_bets_conn(|rb| {
            Ok(serde_json::to_value(real_bets_repo::list_real_bets(rb)?)?)
        }),
        "update_real_bet_status" => with_real_bets_conn(|rb| {
            let id = p["id"].as_i64().ok_or_else(|| anyhow!("id puntata mancante"))?;
            let status: RealBetStatus = serde_json::from_value(p["status"].clone())?;
            let payout = p.get("payout_eur").and_then(Value::as_f64);
            let now = req_str(&p, "now_iso")?;
            real_bets_repo::update_real_bet_status(rb, id, status, payout, now)?;
            Ok(json!({"ok": true}))
        }),
        "delete_real_bet" => with_real_bets_conn(|rb| {
            let id = p["id"].as_i64().ok_or_else(|| anyhow!("id puntata mancante"))?;
            real_bets_repo::delete_real_bet(rb, id)?;
            Ok(json!({"ok": true}))
        }),
        "settle_real_bets" => {
            let now = req_str(&p, "now_iso")?;
            let main_guard = db_slot().lock().map_err(|_| anyhow!("Mutex SQLite corrotto"))?;
            let main_conn = main_guard.as_ref().ok_or_else(|| anyhow!("Database SQLite non aperto"))?;
            let mut rb_guard = real_bets_slot().lock().map_err(|_| anyhow!("Mutex SQLite puntate reali corrotto"))?;
            let rb_conn = rb_guard.as_mut().ok_or_else(|| anyhow!("Database puntate reali non aperto"))?;
            let settled = real_bets_repo::settle_pending_from_main_db(main_conn, rb_conn, now)?;
            Ok(json!({"settled": settled}))
        }
        "upsert_meeting" => with_conn(|c| {
            let m: MeetingSummary = serde_json::from_value(p["meeting"].clone())?;
            let now = req_str(&p, "now_iso")?;
            Ok(json!(write_races::upsert_meeting(c, &m, now)?))
        }),
        "upsert_race_and_entries" => with_conn(|c| {
            let mid = p["meeting_id"].as_i64().ok_or_else(|| anyhow!("meeting_id"))?;
            let race: RaceDetail = serde_json::from_value(p["race"].clone())?;
            let now = req_str(&p, "now_iso")?;
            Ok(json!(write_races::upsert_race_and_entries(c, mid, &race, now)?))
        }),
        "upsert_race_result" => with_conn(|c| {
            let mid = p["meeting_id"].as_i64().ok_or_else(|| anyhow!("meeting_id"))?;
            let res: ParsedRaceResult = serde_json::from_value(p["result"].clone())?;
            let now = req_str(&p, "now_iso")?;
            Ok(json!(write_races::upsert_race_result(c, mid, &res, now)?))
        }),
        "sync_race_metadata" => with_conn(|c| {
            let date = req_str(&p, "date")?;
            write_races::sync_race_metadata_from_performances(c, date)?;
            Ok(json!({"ok": true}))
        }),
        "save_race_predictions" => with_conn(|c| {
            let rp: RacePrediction = serde_json::from_value(p["prediction"].clone())?;
            let now = req_str(&p, "computed_at")?;
            write_races::save_race_predictions(c, &rp, now)?;
            Ok(json!({"ok": true}))
        }),
        "upsert_horse_prestazioni" => with_conn(|c| {
            let bundle: HorsePrestazioniBundle = serde_json::from_value(p["bundle"].clone())?;
            let today = req_str(&p, "today")?;
            let now = req_str(&p, "now_iso")?;
            write_stats::upsert_horse_prestazioni(c, &bundle, today, now)?;
            Ok(json!({"ok": true}))
        }),
        "upsert_person_stats" => with_conn(|c| {
            let bundle: PersonStatsBundle = serde_json::from_value(p["bundle"].clone())?;
            let today = req_str(&p, "today")?;
            write_stats::upsert_person_stats(c, &bundle, today)?;
            Ok(json!({"ok": true}))
        }),
        "is_horse_fresh" => with_conn(|c| {
            let id = req_str(&p, "horse_id")?;
            let today = req_str(&p, "today")?;
            Ok(json!(write_stats::is_horse_fresh(c, id, today)?))
        }),
        "is_person_fresh" => with_conn(|c| {
            let role = req_str(&p, "role")?;
            let disc: Discipline = serde_json::from_value(p["discipline"].clone())?;
            let slug = req_str(&p, "slug")?;
            let today = req_str(&p, "today")?;
            Ok(json!(write_stats::is_person_fresh(c, role, disc, slug, today)?))
        }),
        "available_dates" => with_conn(|c| Ok(serde_json::to_value(read_live::available_dates(c)?)?)),
        "latest_race_date" => with_conn(|c| Ok(serde_json::to_value(read_live::latest_race_date(c)?)?)),
        "count_meetings_for_date" => with_conn(|c| {
            let date = req_str(&p, "date")?;
            Ok(json!(read_live::count_meetings_for_date(c, date)?))
        }),
        "load_race_contexts" => with_conn(|c| {
            let date = req_str(&p, "date")?;
            let filter: DbFilter = serde_json::from_value(p["filter"].clone())?;
            Ok(serde_json::to_value(read_live::load_race_contexts(c, date, &filter)?)?)
        }),
        "load_upcoming_race_contexts" => with_conn(|c| {
            let from_date = req_str(&p, "from_date")?;
            let filter: DbFilter = serde_json::from_value(p["filter"].clone())?;
            Ok(serde_json::to_value(read_live::load_upcoming_race_contexts(c, from_date, &filter)?)?)
        }),
        "load_horse_recent_performances" => with_conn(|c| {
            let id = req_str(&p, "horse_id")?;
            let before = req_str(&p, "before_date")?;
            let limit = p["limit"].as_u64().unwrap_or(12) as usize;
            Ok(serde_json::to_value(read_live::load_horse_recent_performances(c, id, before, limit)?)?)
        }),
        "stats_summary" => with_conn(|c| Ok(serde_json::to_value(read_live::stats_summary(c)?)?)),
        "get_unsynced_archive_dates" => with_conn(|c| {
            let today = req_str(&p, "today")?;
            let from = req_str(&p, "from_date")?;
            let to = req_str(&p, "to_date")?;
            let force = p["force_from_zero"].as_bool().unwrap_or(false);
            Ok(serde_json::to_value(archive_repo::get_unsynced_archive_dates(c, today, from, to, force)?)?)
        }),
        "mark_archive_day" => with_conn(|c| {
            archive_repo::mark_archive_day(
                c,
                req_str(&p, "day_date")?,
                req_str(&p, "status")?,
                p["meetings_count"].as_i64().unwrap_or(0),
                p["races_count"].as_i64().unwrap_or(0),
                p["completed_count"].as_i64().unwrap_or(0),
                p["quotes_count"].as_i64().unwrap_or(0),
                req_str(&p, "synced_at")?,
            )?;
            Ok(json!({"ok": true}))
        }),
        "get_archive_overview" => with_conn(|c| {
            let from = req_str(&p, "from_date")?;
            let to = req_str(&p, "to_date")?;
            Ok(serde_json::to_value(archive_repo::get_archive_overview(c, from, to)?)?)
        }),
        "load_historical_races" => with_conn(|c| {
            let scope: ScopeKind = serde_json::from_value(p["scope"].clone()).unwrap_or_default();
            let disc: Option<Discipline> = p.get("discipline").and_then(|v| serde_json::from_value(v.clone()).ok()).flatten();
            let country = p.get("country").and_then(Value::as_str);
            let from = p.get("from_date").and_then(Value::as_str);
            let to = p.get("to_date").and_then(Value::as_str);
            Ok(serde_json::to_value(archive_repo::load_historical_races(c, scope, disc, country, from, to)?)?)
        }),
        "save_wfo_run" => with_conn(|c| {
            let result: WfoResult = serde_json::from_value(p["result"].clone())?;
            Ok(json!(archive_repo::save_wfo_run(c, &result)?))
        }),
        "list_wfo_runs" => with_conn(|c| Ok(serde_json::to_value(archive_repo::list_wfo_runs(c)?)?)),
        "load_latest_wfo_result" => with_conn(|c| Ok(serde_json::to_value(archive_repo::load_latest_wfo_result(c)?)?)),
        other => bail!("Operazione storage sconosciuta: {other}"),
    }
}

/// Entrypoint C-ABI unico per eseguire operazioni SQLite in formato JSON.
///
/// # Safety
/// `ptr` deve puntare a `len` byte JSON validi codificati come `StorageRequest`.
#[no_mangle]
pub unsafe extern "C" fn ippica_storage_call(ptr: *const u8, len: usize) -> FfiBuffer {
    let res = (|| {
        let req: StorageRequest = unsafe { unpack_ffi_input(ptr, len)? };
        dispatch(&req.op, req.payload)
    })();
    pack_ffi_result(res)
}

/// Libera un `FfiBuffer` allocato da `ippica_storage.dll`.
///
/// # Safety
/// Deve essere invocata una sola volta per ogni buffer restituito da questa DLL.
#[no_mangle]
pub unsafe extern "C" fn ippica_storage_free(buf: FfiBuffer) {
    unsafe { free_ffi_buffer(buf) };
}
