# SNAI Ippica Bot (Architettura a `.dll`, Archivio 5 Anni & Walk-Forward Optimization)

Applicazione desktop e CLI in Rust per raccogliere, archiviare e analizzare tutte le corse **Italia + Estero** di `https://ippica.snai.it/` con persistenza storica **fino a 5 anni indietro**, motore di **Walk-Forward Optimization (WFO)** e **grafici interattivi** di guadagni e indicatori tecnici di profittabilità.

## Architettura Modulare a `.dll` (Zero Cross-References)

Il workspace segue una rigorosa architettura **hub-and-spoke**: nessuna DLL dipende da un'altra DLL e nessun modulo figlio importa moduli fratelli (`use crate::` / `use super::`). Ogni file sorgente è mantenuto compatto (~150–320 righe) con commenti doc (`///`) in italiano su ogni funzione.

- **`crates/ippica-contracts`** (`rlib`): tipi di dominio passivi, helper matematici/testuali puri e protocollo C-ABI JSON (`FfiBuffer`, `BackendDllApi`, `GuiHostBridge`).
- **`ippica_http.dll`** (`crates/ippica-http`): client HTTP concorrente (`reqwest` + `tokio`) con cookie store, semaforo, delay e retry con backoff.
- **`ippica_parser.dll`** (`crates/ippica-parser`): parser HTML di `/partenti`, `/risultati`, `/risultati/{YYYY-MM-DD}`, `/prestazioni/` e `/statistiche/`.
- **`ippica_storage.dll`** (`crates/ippica-storage`): database SQLite (11 tabelle, migrazioni retrocompatibili, reset totale, archivio incrementale 5 anni, run WFO, configurazioni modello).
- **`ippica_quant.dll`** (`crates/ippica-quant`): modello probabilistico parametrizzato, valutazione post-corsa, feature Point-In-Time (anti-leakage), Walk-Forward Optimization e indicatori tecnici di profittabilità.
- **`ippica_gui.dll`** (`crates/ippica-gui`): interfaccia grafica nativa `eframe/egui` con 4 schede e grafici interattivi (`egui::Painter`).
- **`betting-ippica-bot.exe`** (`src/`): host sottile che carica dinamicamente le 5 `.dll` via `libloading` e orchestra CLI e GUI.

## Compilazione (Windows MSVC)

```powershell
cmd /c 'call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul && cargo build --release'
```

In `target\release\` vengono prodotti `betting-ippica-bot.exe` insieme a tutte e 5 le librerie:
`ippica_http.dll`, `ippica_parser.dll`, `ippica_storage.dll`, `ippica_quant.dll`, `ippica_gui.dll`.

## Avvio GUI e Comandi CLI

- **GUI (predefinito):** `.\target\release\betting-ippica-bot.exe`
  - **Corse & Pronostici**: tutte le corse Italia + Estero, quote, probabilità Win/Place e edge %.
  - **Risultati vs Pronostici**: confronto live tra favoriti e vincitori ufficiali + Value Picks.
  - **Archivio 5 Anni**: barra di avanzamento, sync incrementale, riscarica da zero, pausa e **Reset Database da Zero** con doppia conferma.
  - **Walk-Forward & Grafici**: iperparametri modificabili (`Finestra Backtest`, `Finestra Previsione`, `Stake €`), **Equity Curve €** interattiva con High-Water Mark, grafico commutabile **Underwater Drawdown € / P&L per Fold €**, 10 KPI tecnici (Profitto, ROI, Profit Factor, Sharpe, Sortino, Max Drawdown, Calmar, Win Rate, Expectancy, Brier/Log-Loss) e applicazione diretta dei pesi ottimali alla giornata odierna.
- **Sync rapido live oggi:** `.\target\release\betting-ippica-bot.exe results`
- **Sync completo oggi:** `.\target\release\betting-ippica-bot.exe run --giorno oggi`
- **Sync archivio storico (default 5 anni):** `.\target\release\betting-ippica-bot.exe archive --years 5`
  - Intervallo breve: `archive --days 8` oppure `archive --from 2021-12-27 --to 2021-12-27`
  - Reset e riscarica da zero: `archive --years 5 --reset`
- **Walk-Forward Optimization:** `.\target\release\betting-ippica-bot.exe wfo --backtest-days 90 --prediction-days 30 --stake 10 --apply`
- **Statistiche DB / Report offline / Reset:** `stats`, `report --date YYYY-MM-DD`, `reset`.
