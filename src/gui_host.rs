//! Thread worker asincrono che collega i comandi `GuiCommand` della DLL GUI agli handler dell'host.

use ippica_contracts::{GuiCommand, GuiEvent, GuiHostBridge, GuiLaunchConfig};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::Arc;
use std::thread;

/// Avvia il thread orchestratore in background e costruisce il `GuiHostBridge` da passare a `ippica_gui.dll`.
pub fn spawn_gui_bridge<F>(config: GuiLaunchConfig, handler: F) -> GuiHostBridge
where
    F: Fn(GuiCommand, &Arc<AtomicBool>, &Sender<GuiEvent>) + Send + 'static,
{
    let (cmd_tx, cmd_rx) = mpsc::channel::<GuiCommand>();
    let (evt_tx, evt_rx) = mpsc::channel::<GuiEvent>();
    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_for_loop = Arc::clone(&stop_flag);

    thread::spawn(move || {
        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                GuiCommand::Shutdown => break,
                other => {
                    if matches!(other, GuiCommand::SyncArchive { .. }) {
                        stop_for_loop.store(false, Ordering::SeqCst);
                    }
                    handler(other, &stop_for_loop, &evt_tx);
                }
            }
        }
    });

    GuiHostBridge { cmd_tx, evt_rx, config, stop_flag }
}
