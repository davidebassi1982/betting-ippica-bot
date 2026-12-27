//! Caricamento dinamico delle 5 DLL backend e della DLL GUI tramite `libloading`.

use anyhow::{anyhow, Context, Result};
use ippica_contracts::{
    read_ffi_buffer, ArchiveOverview, AutobetOutcome, AutobetRequest, BackendDllApi, DbFilter,
    DbStatsSummary, EvaluationSummary, FfiBuffer, GuiHostBridge, GuiRunFn, HistoricalRaceRecord,
    HorsePrestazioniBundle, HttpBatchRequest, HttpFetchItem, MeetingSummary, ModelParams,
    ParseIndexRequest, ParseMeetingRequest, ParsePrestazioniRequest, ParseStatisticheRequest,
    ParsedRaceResult, PersonStatsBundle, RaceContext, RaceDetail, RacePrediction, SyncProgress,
    WfoConfig, WfoControlFfi, WfoResult,
};
use libloading::Library;
use serde::Serialize;
use serde_json::{json, Value};
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

type FfiCallFn = unsafe extern "C" fn(*const u8, usize) -> FfiBuffer;
type FfiWfoCtrlFn = unsafe extern "C" fn(*const u8, usize, *const WfoControlFfi) -> FfiBuffer;
type FfiFreeFn = unsafe extern "C" fn(FfiBuffer);

/// Trampolino C-ABI per convertire i callback di progresso di `ippica_quant.dll` in `SyncProgress`.
unsafe extern "C" fn wfo_progress_trampoline(
    done: usize,
    total: usize,
    msg_ptr: *const u8,
    msg_len: usize,
    user_data: *mut c_void,
) {
    if user_data.is_null() {
        return;
    }
    let message = if msg_ptr.is_null() || msg_len == 0 {
        String::new()
    } else {
        let slice = unsafe { std::slice::from_raw_parts(msg_ptr, msg_len) };
        String::from_utf8_lossy(slice).into_owned()
    };
    let cb = unsafe { &*(user_data as *const &dyn Fn(SyncProgress)) };
    cb(SyncProgress { stage: "wfo".into(), done, total, message });
}

/// Insieme delle DLL backend caricate dinamicamente e mantenute vive per l'intera esecuzione.
pub struct LoadedBackends {
    _http_lib: Library,
    _parser_lib: Library,
    _storage_lib: Library,
    _quant_lib: Library,
    _autobet_lib: Library,
    http_fetch_batch_fn: FfiCallFn,
    http_free_fn: FfiFreeFn,
    parse_partenti_index_fn: FfiCallFn,
    parse_meeting_partenti_fn: FfiCallFn,
    parse_risultati_index_fn: FfiCallFn,
    parse_meeting_risultati_fn: FfiCallFn,
    parse_prestazioni_fn: FfiCallFn,
    parse_statistiche_fn: FfiCallFn,
    parser_free_fn: FfiFreeFn,
    storage_call_fn: FfiCallFn,
    storage_free_fn: FfiFreeFn,
    quant_predict_fn: FfiCallFn,
    quant_eval_fn: FfiCallFn,
    quant_wfo_fn: FfiCallFn,
    quant_wfo_ctrl_fn: FfiWfoCtrlFn,
    quant_free_fn: FfiFreeFn,
    autobet_launch_fn: FfiCallFn,
    autobet_free_fn: FfiFreeFn,
}

/// Restituisce la directory in cui cercare le DLL (stessa cartella dell'eseguibile).
pub fn dll_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Carica una singola libreria dinamica verificando il percorso accanto all'eseguibile.
fn load_lib(name: &str) -> Result<Library> {
    let candidate = dll_dir().join(name);
    let lib = unsafe { Library::new(&candidate) }
        .or_else(|_| unsafe { Library::new(name) })
        .with_context(|| format!("Impossibile caricare DLL '{name}' (cercata in {})", candidate.display()))?;
    Ok(lib)
}

/// Risolve un simbolo C-ABI copiandone il puntatore a funzione.
fn load_sym<T: Copy>(lib: &Library, sym: &[u8]) -> Result<T> {
    let s = unsafe { lib.get::<T>(sym) }
        .with_context(|| format!("Simbolo mancante: {}", String::from_utf8_lossy(sym)))?;
    Ok(*s)
}

/// Serializza un payload JSON, invoca la funzione C-ABI e decodifica la busta `FfiEnvelope`.
fn call_json<Req: Serialize, Res: serde::de::DeserializeOwned>(
    call_fn: FfiCallFn,
    free_fn: FfiFreeFn,
    req: &Req,
) -> Result<Res> {
    let bytes = serde_json::to_vec(req)?;
    let buf = unsafe { call_fn(bytes.as_ptr(), bytes.len()) };
    read_ffi_buffer(buf, free_fn)
}

impl LoadedBackends {
    /// Carica tutte e 5 le DLL backend (`http`, `parser`, `storage`, `quant`, `autobet`) e apre SQLite.
    pub fn load_and_open(db_path: &Path) -> Result<Self> {
        let http_lib = load_lib("ippica_http.dll")?;
        let parser_lib = load_lib("ippica_parser.dll")?;
        let storage_lib = load_lib("ippica_storage.dll")?;
        let quant_lib = load_lib("ippica_quant.dll")?;
        let autobet_lib = load_lib("ippica_autobet.dll")?;

        let api = Self {
            http_fetch_batch_fn: load_sym(&http_lib, b"ippica_http_fetch_batch\0")?,
            http_free_fn: load_sym(&http_lib, b"ippica_http_free\0")?,
            parse_partenti_index_fn: load_sym(&parser_lib, b"ippica_parser_partenti_index\0")?,
            parse_meeting_partenti_fn: load_sym(&parser_lib, b"ippica_parser_meeting_partenti\0")?,
            parse_risultati_index_fn: load_sym(&parser_lib, b"ippica_parser_risultati_index\0")?,
            parse_meeting_risultati_fn: load_sym(&parser_lib, b"ippica_parser_meeting_risultati\0")?,
            parse_prestazioni_fn: load_sym(&parser_lib, b"ippica_parser_prestazioni\0")?,
            parse_statistiche_fn: load_sym(&parser_lib, b"ippica_parser_statistiche\0")?,
            parser_free_fn: load_sym(&parser_lib, b"ippica_parser_free\0")?,
            storage_call_fn: load_sym(&storage_lib, b"ippica_storage_call\0")?,
            storage_free_fn: load_sym(&storage_lib, b"ippica_storage_free\0")?,
            quant_predict_fn: load_sym(&quant_lib, b"ippica_quant_predict_races\0")?,
            quant_eval_fn: load_sym(&quant_lib, b"ippica_quant_evaluate_day\0")?,
            quant_wfo_fn: load_sym(&quant_lib, b"ippica_quant_run_wfo\0")?,
            quant_wfo_ctrl_fn: load_sym(&quant_lib, b"ippica_quant_run_wfo_controlled\0")?,
            quant_free_fn: load_sym(&quant_lib, b"ippica_quant_free\0")?,
            autobet_launch_fn: load_sym(&autobet_lib, b"ippica_autobet_launch_snai\0")?,
            autobet_free_fn: load_sym(&autobet_lib, b"ippica_autobet_free\0")?,
            _http_lib: http_lib,
            _parser_lib: parser_lib,
            _storage_lib: storage_lib,
            _quant_lib: quant_lib,
            _autobet_lib: autobet_lib,
        };
        api.storage_call("open", json!({ "path": db_path.to_string_lossy() }))?;
        Ok(api)
    }
}

impl BackendDllApi for LoadedBackends {
    /// Delega il download batch HTTP a `ippica_http.dll`.
    fn http_fetch_batch(&self, req: &HttpBatchRequest) -> Result<Vec<HttpFetchItem>> {
        call_json(self.http_fetch_batch_fn, self.http_free_fn, req)
    }
    /// Delega il parsing indice `/partenti` a `ippica_parser.dll`.
    fn parse_partenti_index(&self, req: &ParseIndexRequest) -> Result<Vec<MeetingSummary>> {
        call_json(self.parse_partenti_index_fn, self.parser_free_fn, req)
    }
    /// Delega il parsing pagina riunione `/partenti/...` a `ippica_parser.dll`.
    fn parse_meeting_partenti(&self, req: &ParseMeetingRequest) -> Result<Vec<RaceDetail>> {
        call_json(self.parse_meeting_partenti_fn, self.parser_free_fn, req)
    }
    /// Delega il parsing indice `/risultati` o archivio storico a `ippica_parser.dll`.
    fn parse_risultati_index(&self, req: &ParseIndexRequest) -> Result<Vec<MeetingSummary>> {
        call_json(self.parse_risultati_index_fn, self.parser_free_fn, req)
    }
    /// Delega il parsing pagina riunione `/risultati/...` a `ippica_parser.dll`.
    fn parse_meeting_risultati(&self, req: &ParseMeetingRequest) -> Result<Vec<ParsedRaceResult>> {
        call_json(self.parse_meeting_risultati_fn, self.parser_free_fn, req)
    }
    /// Delega il parsing `/prestazioni/` a `ippica_parser.dll`.
    fn parse_prestazioni(&self, req: &ParsePrestazioniRequest) -> Result<HorsePrestazioniBundle> {
        call_json(self.parse_prestazioni_fn, self.parser_free_fn, req)
    }
    /// Delega il parsing `/statistiche/` a `ippica_parser.dll`.
    fn parse_statistiche(&self, req: &ParseStatisticheRequest) -> Result<PersonStatsBundle> {
        call_json(self.parse_statistiche_fn, self.parser_free_fn, req)
    }
    /// Delega il calcolo probabilità a `ippica_quant.dll`.
    fn quant_predict_races(&self, contexts: &[RaceContext], params: &ModelParams) -> Result<Vec<RacePrediction>> {
        call_json(self.quant_predict_fn, self.quant_free_fn, &json!({ "contexts": contexts, "params": params }))
    }
    /// Delega la valutazione post-corsa a `ippica_quant.dll`.
    fn quant_evaluate_day(&self, races: &[RacePrediction]) -> Result<EvaluationSummary> {
        call_json(self.quant_eval_fn, self.quant_free_fn, &races)
    }
    /// Delega il motore Walk-Forward Optimization a `ippica_quant.dll`.
    fn quant_run_wfo(&self, races: &[HistoricalRaceRecord], config: &WfoConfig) -> Result<WfoResult> {
        call_json(self.quant_wfo_fn, self.quant_free_fn, &json!({ "races": races, "config": config }))
    }
    /// Delega il motore WFO a `ippica_quant.dll` con pausa, stop immediato e barra di avanzamento live.
    fn quant_run_wfo_controlled(
        &self,
        races: &[HistoricalRaceRecord],
        config: &WfoConfig,
        pause_flag: &AtomicBool,
        stop_flag: &AtomicBool,
        progress: &dyn Fn(SyncProgress),
    ) -> Result<WfoResult> {
        let req = json!({ "races": races, "config": config });
        let bytes = serde_json::to_vec(&req)?;
        let cb_ref: &dyn Fn(SyncProgress) = progress;
        let ctrl = WfoControlFfi {
            pause_flag: pause_flag as *const AtomicBool,
            stop_flag: stop_flag as *const AtomicBool,
            on_progress: Some(wfo_progress_trampoline),
            user_data: (&cb_ref as *const &dyn Fn(SyncProgress)) as *mut c_void,
        };
        let buf = unsafe { (self.quant_wfo_ctrl_fn)(bytes.as_ptr(), bytes.len(), &ctrl) };
        read_ffi_buffer(buf, self.quant_free_fn)
    }
    /// Instrada una chiamata JSON generica a `ippica_storage.dll`.
    fn storage_call(&self, op: &str, payload: Value) -> Result<Value> {
        call_json(self.storage_call_fn, self.storage_free_fn, &json!({ "op": op, "payload": payload }))
    }
    /// Carica i contesti completi di una giornata da `ippica_storage.dll`.
    fn storage_load_contexts(&self, date: &str, filter: &DbFilter) -> Result<Vec<RaceContext>> {
        let v = self.storage_call("load_race_contexts", json!({ "date": date, "filter": filter }))?;
        Ok(serde_json::from_value(v)?)
    }
    /// Legge le statistiche globali del database da `ippica_storage.dll`.
    fn storage_stats_summary(&self) -> Result<DbStatsSummary> {
        let v = self.storage_call("stats_summary", json!({}))?;
        Ok(serde_json::from_value(v)?)
    }
    /// Legge la panoramica dell'archivio storico nell'intervallo `[from_date ..= to_date]`.
    fn storage_archive_overview(&self, from_date: &str, to_date: &str) -> Result<ArchiveOverview> {
        let v = self.storage_call("get_archive_overview", json!({ "from_date": from_date, "to_date": to_date }))?;
        Ok(serde_json::from_value(v)?)
    }
    /// Delega l'apertura del browser e la precompilazione schedina SNAI a `ippica_autobet.dll`.
    fn autobet_launch_snai(&self, req: &AutobetRequest) -> Result<AutobetOutcome> {
        call_json(self.autobet_launch_fn, self.autobet_free_fn, req)
    }
}

/// Carica `ippica_gui.dll` e lancia il loop grafico nativo passando il `GuiHostBridge`.
pub fn launch_gui_dll(bridge: GuiHostBridge) -> Result<()> {
    let gui_lib = load_lib("ippica_gui.dll")?;
    let run_fn: GuiRunFn = load_sym(&gui_lib, b"ippica_gui_run\0")?;
    let raw = Box::into_raw(Box::new(bridge)) as *mut c_void;
    let code = unsafe { run_fn(raw) };
    if code == 0 {
        Ok(())
    } else {
        Err(anyhow!("ippica_gui.dll terminata con codice {code}"))
    }
}
