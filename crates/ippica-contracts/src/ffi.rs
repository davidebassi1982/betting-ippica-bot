//! Protocollo C-ABI JSON, strutture di richiesta/risposta delle DLL e bridge verso la GUI.

use crate::archive_wfo::{
    ArchiveOverview, AutobetOutcome, AutobetRequest, HistoricalRaceRecord, SyncProgress, WfoConfig,
    WfoResult, WfoRunRecord, WfoUiSettings,
};
use crate::domain::{
    DbFilter, DbStatsSummary, Discipline, HorsePrestazioniBundle, MeetingSummary, ParsedRaceResult,
    PastPerformanceRow, PersonStatsBundle, RaceContext, RaceDetail,
};
use crate::prediction::{EvaluationSummary, ModelParams, RacePrediction};
use crate::real_bets::{NewRealBet, RealBetPerformanceSummary, RealBetStatus};
use anyhow::{anyhow, Result};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::ffi::c_void;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{Receiver, Sender};
use std::sync::Arc;

/// Buffer di byte allocato da una DLL e restituito al chiamante tramite C-ABI.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FfiBuffer {
    pub ptr: *mut u8,
    pub len: usize,
    pub cap: usize,
}

impl FfiBuffer {
    /// Restituisce un buffer vuoto e nullo.
    pub fn empty() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            len: 0,
            cap: 0,
        }
    }
}

/// Busta JSON standard restituita da ogni funzione C-ABI esportata dalle DLL.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FfiEnvelope<T> {
    pub ok: bool,
    pub data: Option<T>,
    pub error: Option<String>,
}

/// Serializza un `Result<T>` in un `FfiBuffer` JSON allocato sul heap della DLL corrente.
pub fn pack_ffi_result<T: Serialize>(res: Result<T>) -> FfiBuffer {
    let env = match res {
        Ok(data) => FfiEnvelope {
            ok: true,
            data: Some(data),
            error: None,
        },
        Err(e) => FfiEnvelope {
            ok: false,
            data: None,
            error: Some(format!("{e:#}")),
        },
    };
    let mut bytes = serde_json::to_vec(&env)
        .unwrap_or_else(|_| b"{\"ok\":false,\"data\":null,\"error\":\"Serializzazione JSON fallita\"}".to_vec());
    let ptr = bytes.as_mut_ptr();
    let len = bytes.len();
    let cap = bytes.capacity();
    std::mem::forget(bytes);
    FfiBuffer { ptr, len, cap }
}

/// Decodifica una slice di byte UTF-8 JSON ricevuta tramite C-ABI nel tipo atteso.
///
/// # Safety
/// Il chiamante deve garantire che `ptr` sia valido per `len` byte.
pub unsafe fn unpack_ffi_input<T: DeserializeOwned>(ptr: *const u8, len: usize) -> Result<T> {
    if ptr.is_null() && len > 0 {
        return Err(anyhow!("Puntatore di input FFI nullo"));
    }
    let slice = if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ptr, len) }
    };
    serde_json::from_slice(slice).map_err(|e| anyhow!("JSON input FFI non valido: {e}"))
}

/// Estrae e decodifica la risposta `FfiEnvelope<T>` liberando immediatamente il buffer tramite `free_fn`.
pub fn read_ffi_buffer<T: DeserializeOwned>(
    buf: FfiBuffer,
    free_fn: unsafe extern "C" fn(FfiBuffer),
) -> Result<T> {
    if buf.ptr.is_null() {
        return Err(anyhow!("Risposta FFI nulla dalla DLL"));
    }
    let bytes = unsafe { std::slice::from_raw_parts(buf.ptr, buf.len) };
    let parsed: Result<FfiEnvelope<T>> =
        serde_json::from_slice(bytes).map_err(|e| anyhow!("JSON output FFI non valido: {e}"));
    unsafe { free_fn(buf) };
    let env = parsed?;
    if env.ok {
        env.data.ok_or_else(|| anyhow!("Risposta FFI ok ma data assente"))
    } else {
        Err(anyhow!(env
            .error
            .unwrap_or_else(|| "Errore sconosciuto dalla DLL".into())))
    }
}

/// Libera un `FfiBuffer` precedentemente allocato da `pack_ffi_result` nella stessa DLL.
///
/// # Safety
/// Deve essere chiamato esattamente una volta sullo stesso `FfiBuffer` restituito dalla stessa DLL.
pub unsafe fn free_ffi_buffer(buf: FfiBuffer) {
    if !buf.ptr.is_null() && buf.cap > 0 {
        let _ = unsafe { Vec::from_raw_parts(buf.ptr, buf.len, buf.cap) };
    }
}

/// Richiesta di download HTML in batch inviata a `ippica_http.dll`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HttpBatchRequest {
    pub urls: Vec<String>,
    pub concurrency: usize,
    pub delay_ms: u64,
}

/// Esito di una singola URL scaricata da `ippica_http.dll`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HttpFetchItem {
    pub url: String,
    pub html: Option<String>,
    pub error: Option<String>,
}

/// Risposta del parsing indice HTML (partenti o risultati).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParseIndexRequest {
    pub html: String,
    pub base_url: String,
}

/// Richiesta di parsing pagina riunione.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParseMeetingRequest {
    pub html: String,
    pub base_url: String,
    pub meeting: MeetingSummary,
}

/// Richiesta di parsing pagina `/prestazioni/` di un cavallo.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParsePrestazioniRequest {
    pub html: String,
    pub horse_id: String,
    pub discipline: Discipline,
}

/// Richiesta di parsing pagina `/statistiche/` di una persona.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParseStatisticheRequest {
    pub html: String,
    pub role: String,
    pub discipline: Discipline,
    pub slug: String,
}

/// Comandi inviati dalla DLL GUI al thread orchestratore dell'host.
#[derive(Debug, Clone)]
pub enum GuiCommand {
    LoadDate {
        date: String,
        params: ModelParams,
    },
    SyncFast {
        giorno: String,
        params: ModelParams,
    },
    SyncFull {
        giorno: String,
        params: ModelParams,
    },
    SyncArchive {
        from_date: String,
        to_date: String,
        force_from_zero: bool,
        concurrency: usize,
    },
    ResetDatabase {
        from_date: String,
        to_date: String,
    },
    RefreshArchiveOverview {
        from_date: String,
        to_date: String,
    },
    RunWfo {
        config: WfoConfig,
    },
    SaveWfoSettings {
        settings: WfoUiSettings,
    },
    LaunchSnaiAutobet {
        request: AutobetRequest,
    },
    SaveRealBets {
        bets: Vec<NewRealBet>,
    },
    UpdateRealBetStatus {
        id: i64,
        status: RealBetStatus,
        payout_eur: Option<f64>,
    },
    DeleteRealBet {
        id: i64,
    },
    SettleRealBets,
    LoadRealBets,
    ResetWfo,
    ApplyParamsToToday {
        params: ModelParams,
        date: String,
    },
    LoadHorseHistory {
        horse_id: String,
        before_date: String,
    },
    Shutdown,
}

/// Eventi inviati dall'host alla DLL GUI.
#[derive(Debug, Clone)]
pub enum GuiEvent {
    DataLoaded {
        date: String,
        dates: Vec<String>,
        races: Vec<RacePrediction>,
        upcoming: Vec<RacePrediction>,
        evaluation: EvaluationSummary,
        active_params: ModelParams,
    },
    Progress(SyncProgress),
    SyncFinished {
        date: String,
        dates: Vec<String>,
        races: Vec<RacePrediction>,
        upcoming: Vec<RacePrediction>,
        evaluation: EvaluationSummary,
        message: String,
        timestamp: String,
    },
    ArchiveOverview(ArchiveOverview),
    ArchiveFinished {
        overview: ArchiveOverview,
        message: String,
    },
    WfoFinished {
        result: WfoResult,
        history: Vec<WfoRunRecord>,
    },
    WfoHistoryLoaded {
        history: Vec<WfoRunRecord>,
        latest: Option<WfoResult>,
        active_params: ModelParams,
        saved_settings: Option<WfoUiSettings>,
    },
    AutobetFinished {
        outcome: AutobetOutcome,
    },
    RealBetsLoaded {
        summary: RealBetPerformanceSummary,
        message: Option<String>,
    },
    WfoReset {
        active_params: ModelParams,
        message: String,
    },
    DatabaseReset {
        overview: ArchiveOverview,
        message: String,
    },
    HorseHistory {
        horse_id: String,
        rows: Vec<PastPerformanceRow>,
    },
    Error(String),
}

/// Opzioni di avvio della finestra nativa passate a `ippica_gui.dll`.
#[derive(Debug, Clone)]
pub struct GuiLaunchConfig {
    pub auto_refresh_mins: u64,
    pub no_initial_sync: bool,
    pub exit_after_frames: Option<u32>,
    pub today_date: String,
    pub initial_tab: Option<String>,
}

/// Callback C-ABI per notificare l'avanzamento del motore WFO dall'interno di `ippica_quant.dll`.
pub type WfoProgressCallback =
    unsafe extern "C" fn(done: usize, total: usize, msg_ptr: *const u8, msg_len: usize, user_data: *mut c_void);

/// Controllo C-ABI opzionale passato a `ippica_quant_run_wfo_controlled` per pausa, stop e progresso.
#[repr(C)]
pub struct WfoControlFfi {
    pub pause_flag: *const AtomicBool,
    pub stop_flag: *const AtomicBool,
    pub on_progress: Option<WfoProgressCallback>,
    pub user_data: *mut c_void,
}

/// Bridge opaco passato da `betting-ippica-bot.exe` a `ippica_gui_run`.
pub struct GuiHostBridge {
    pub cmd_tx: Sender<GuiCommand>,
    pub evt_rx: Receiver<GuiEvent>,
    pub config: GuiLaunchConfig,
    pub pause_flag: Arc<AtomicBool>,
    pub stop_flag: Arc<AtomicBool>,
}

/// Firma della funzione esportata da `ippica_gui.dll`.
pub type GuiRunFn = unsafe extern "C" fn(*mut c_void) -> i32;

/// Interfaccia astratta verso tutte le DLL backend caricate dinamicamente dall'host.
pub trait BackendDllApi: Send + Sync {
    /// Scarica in parallelo un batch di URL HTML tramite `ippica_http.dll`.
    fn http_fetch_batch(&self, req: &HttpBatchRequest) -> Result<Vec<HttpFetchItem>>;
    /// Esegue il parsing dell'indice `/partenti` tramite `ippica_parser.dll`.
    fn parse_partenti_index(&self, req: &ParseIndexRequest) -> Result<Vec<MeetingSummary>>;
    /// Esegue il parsing di una riunione `/partenti/...` tramite `ippica_parser.dll`.
    fn parse_meeting_partenti(&self, req: &ParseMeetingRequest) -> Result<Vec<RaceDetail>>;
    /// Esegue il parsing dell'indice `/risultati` o archivio `/risultati/{data}`.
    fn parse_risultati_index(&self, req: &ParseIndexRequest) -> Result<Vec<MeetingSummary>>;
    /// Esegue il parsing dei risultati di una riunione tramite `ippica_parser.dll`.
    fn parse_meeting_risultati(&self, req: &ParseMeetingRequest) -> Result<Vec<ParsedRaceResult>>;
    /// Esegue il parsing della pagina `/prestazioni/` di un cavallo.
    fn parse_prestazioni(&self, req: &ParsePrestazioniRequest) -> Result<HorsePrestazioniBundle>;
    /// Esegue il parsing della pagina `/statistiche/` di una persona.
    fn parse_statistiche(&self, req: &ParseStatisticheRequest) -> Result<PersonStatsBundle>;
    /// Calcola i pronostici di un insieme di corse con i parametri forniti.
    fn quant_predict_races(
        &self,
        contexts: &[RaceContext],
        params: &ModelParams,
    ) -> Result<Vec<RacePrediction>>;
    /// Valuta l'accuratezza post-corsa dei pronostici calcolati.
    fn quant_evaluate_day(&self, races: &[RacePrediction]) -> Result<EvaluationSummary>;
    /// Esegue il motore Walk-Forward Optimization sull'archivio storico fornito.
    fn quant_run_wfo(
        &self,
        races: &[HistoricalRaceRecord],
        config: &WfoConfig,
    ) -> Result<WfoResult>;
    /// Esegue il WFO con supporto a pausa, stop immediato e callback di avanzamento in tempo reale.
    fn quant_run_wfo_controlled(
        &self,
        races: &[HistoricalRaceRecord],
        config: &WfoConfig,
        pause_flag: &AtomicBool,
        stop_flag: &AtomicBool,
        progress: &dyn Fn(SyncProgress),
    ) -> Result<WfoResult>;
    /// Inoltra una richiesta JSON generica a `ippica_storage.dll`.
    fn storage_call(&self, op: &str, payload: serde_json::Value) -> Result<serde_json::Value>;
    /// Carica i contesti delle corse per una data specifica.
    fn storage_load_contexts(&self, date: &str, filter: &DbFilter) -> Result<Vec<RaceContext>>;
    /// Legge il riepilogo complessivo del database.
    fn storage_stats_summary(&self) -> Result<DbStatsSummary>;
    /// Legge la panoramica dell'archivio storico nell'intervallo di date richiesto.
    fn storage_archive_overview(&self, from_date: &str, to_date: &str) -> Result<ArchiveOverview>;
    /// Apre il browser su `https://www.snai.it/ippica`, inserisce le selezioni nella schedina e lascia il gioco all'utente.
    fn autobet_launch_snai(&self, req: &AutobetRequest) -> Result<AutobetOutcome>;
}
