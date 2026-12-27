//! Esportazioni C-ABI e orchestrazione hub-and-spoke della DLL `ippica_quant.dll`.

mod evaluation;
mod gpu_nn;
mod metrics;
mod pit_history;
mod predictor;
mod wfo;

use ippica_contracts::{
    free_ffi_buffer, pack_ffi_result, unpack_ffi_input, FfiBuffer, HistoricalRaceRecord,
    ModelParams, RaceContext, RacePrediction, WfoConfig, WfoControlFfi, WfoResult,
};
use serde::Deserialize;
use std::sync::atomic::Ordering;
use std::time::Duration;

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

/// Esegue il motore Walk-Forward Optimization senza callback di controllo.
///
/// # Safety
/// `ptr` deve puntare a `len` byte JSON validi codificati come `WfoRequest`.
#[no_mangle]
pub unsafe extern "C" fn ippica_quant_run_wfo(ptr: *const u8, len: usize) -> FfiBuffer {
    unsafe { ippica_quant_run_wfo_controlled(ptr, len, std::ptr::null()) }
}

/// Esegue il motore Walk-Forward Optimization con supporto a pausa, stop immediato e progresso live.
///
/// # Safety
/// `ptr` deve puntare a `len` byte JSON validi codificati come `WfoRequest`.
/// Se `ctrl` non è nullo, i puntatori interni devono rimanere validi per l'intera chiamata.
#[no_mangle]
pub unsafe extern "C" fn ippica_quant_run_wfo_controlled(
    ptr: *const u8,
    len: usize,
    ctrl: *const WfoControlFfi,
) -> FfiBuffer {
    let res = (|| {
        let req: WfoRequest = unsafe { unpack_ffi_input(ptr, len)? };
        let pit_features = pit_history::build_pit_feature_matrix(&req.races);
        let ctrl_ref = (!ctrl.is_null()).then(|| unsafe { &*ctrl });
        let last_done = std::cell::Cell::new(0usize);
        let last_total = std::cell::Cell::new(100usize);

        let emit_progress = |done: usize, total: usize, msg: &str| {
            last_done.set(done);
            last_total.set(total.max(1));
            if let Some(c) = ctrl_ref {
                if let Some(cb) = c.on_progress {
                    unsafe { cb(done, total, msg.as_ptr(), msg.len(), c.user_data) };
                }
            }
        };

        let wait_if_paused_or_stopped = |label: &str| -> bool {
            let Some(c) = ctrl_ref else { return true };
            let mut notified_pause = false;
            loop {
                let stopped = !c.stop_flag.is_null()
                    && unsafe { (*c.stop_flag).load(Ordering::SeqCst) };
                if stopped {
                    return false;
                }
                let paused = !c.pause_flag.is_null()
                    && unsafe { (*c.pause_flag).load(Ordering::SeqCst) };
                if !paused {
                    return true;
                }
                if !notified_pause {
                    notified_pause = true;
                    let msg = format!("WFO in PAUSA — {label} (premi Riprendi)");
                    emit_progress(last_done.get(), last_total.get(), &msg);
                }
                std::thread::sleep(Duration::from_millis(80));
            }
        };

        let hooks = wfo::WfoControlHooks {
            wait_if_paused_or_stopped: &wait_if_paused_or_stopped,
            on_progress: &emit_progress,
        };
        let outcome = wfo::run_walk_forward(
            &req.races,
            &pit_features,
            &req.config,
            &gpu_nn::train_neural_network_controlled,
            &hooks,
        )?;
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
            compute_device: outcome.compute_device,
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
