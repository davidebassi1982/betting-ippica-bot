//! Esportazioni C-ABI e orchestrazione hub-and-spoke della DLL `ippica_quant.dll`.

mod evaluation;
mod metrics;
mod pit_history;
mod predictor;
mod wfo;

use ippica_contracts::{
    free_ffi_buffer, pack_ffi_result, unpack_ffi_input, FfiBuffer, HistoricalRaceRecord,
    ModelParams, RaceContext, RacePrediction, WfoConfig, WfoResult,
};
use serde::Deserialize;

/// Payload JSON per il calcolo dei pronostici giornalieri.
#[derive(Debug, Deserialize)]
struct PredictRequest {
    contexts: Vec<RaceContext>,
    params: ModelParams,
}

/// Payload JSON per la simulazione Walk-Forward Optimization.
#[derive(Debug, Deserialize)]
struct WfoRequest {
    races: Vec<HistoricalRaceRecord>,
    config: WfoConfig,
}

/// Calcola le probabilità di vittoria e piazzamento per un elenco di corse.
///
/// # Safety
/// `ptr` deve puntare a `len` byte JSON validi codificati come `PredictRequest`.
#[no_mangle]
pub unsafe extern "C" fn ippica_quant_predict_races(ptr: *const u8, len: usize) -> FfiBuffer {
    let res = (|| {
        let req: PredictRequest = unsafe { unpack_ffi_input(ptr, len)? };
        let preds: Vec<RacePrediction> = req
            .contexts
            .iter()
            .map(|ctx| predictor::compute_race_predictions(ctx, &req.params))
            .collect();
        Ok(preds)
    })();
    pack_ffi_result(res)
}

/// Valuta accuratezza, Brier score e ROI sui pronostici confrontati con gli esiti reali.
///
/// # Safety
/// `ptr` deve puntare a `len` byte JSON validi codificati come `Vec<RacePrediction>`.
#[no_mangle]
pub unsafe extern "C" fn ippica_quant_evaluate_day(ptr: *const u8, len: usize) -> FfiBuffer {
    let res = (|| {
        let races: Vec<RacePrediction> = unsafe { unpack_ffi_input(ptr, len)? };
        Ok(evaluation::evaluate_predictions(&races))
    })();
    pack_ffi_result(res)
}

/// Esegue il motore Walk-Forward Optimization coordinando feature PIT, fold e metriche di profittabilità.
///
/// # Safety
/// `ptr` deve puntare a `len` byte JSON validi codificati come `WfoRequest`.
#[no_mangle]
pub unsafe extern "C" fn ippica_quant_run_wfo(ptr: *const u8, len: usize) -> FfiBuffer {
    let res = (|| {
        let req: WfoRequest = unsafe { unpack_ffi_input(ptr, len)? };
        let pit_features = pit_history::build_pit_feature_matrix(&req.races);
        let outcome = wfo::run_walk_forward(&req.races, &pit_features, &req.config)?;
        let (equity_curve, prof_metrics) = metrics::compute_equity_and_metrics(
            &outcome.daily_ledger,
            &outcome.bet_outcomes,
            req.config.stake_eur,
            outcome.oos_brier_sum,
            outcome.oos_log_loss_sum,
            outcome.oos_races,
        );
        Ok(WfoResult {
            run_id: None,
            created_at: chrono::Utc::now().to_rfc3339(),
            config: req.config,
            data_start_date: outcome.data_start_date,
            data_end_date: outcome.data_end_date,
            folds: outcome.folds,
            equity_curve,
            metrics: prof_metrics,
            recommended_today_params: outcome.recommended_today_params,
            today_backtest_start: outcome.today_backtest_start,
            today_backtest_end: outcome.today_backtest_end,
            today_prediction_start: outcome.today_prediction_start,
            today_prediction_end: outcome.today_prediction_end,
        })
    })();
    pack_ffi_result(res)
}

/// Libera un `FfiBuffer` allocato da `ippica_quant.dll`.
///
/// # Safety
/// Deve essere invocata una sola volta per ogni buffer restituito da questa DLL.
#[no_mangle]
pub unsafe extern "C" fn ippica_quant_free(buf: FfiBuffer) {
    unsafe { free_ffi_buffer(buf) };
}
