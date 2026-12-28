# `betting-ippica-bot` — Complete Rebuild Specification

> **Purpose:** This standalone engineering specification defines every architectural contract, data schema, scraping rule, mathematical formula, GPU compute shader, walk-forward optimization invariant, CDP autobetting flow, GUI layout, CLI command, and verification criterion required to rebuild `betting-ippica-bot` from scratch in Rust with zero ambiguity.

---

## 1. Purpose & High-Level Requirements

`betting-ippica-bot` is a **Windows-first Rust 2021 modular desktop & CLI application** targeting **`https://ippica.snai.it/`** (both Trotto and Galoppo, Italian and international meetings). It provides:

1. **Live & Historical Scraping:** Concurrent HTTP ingestion and HTML parsing of daily cards (`/partenti`), official results & payouts (`/risultati`, `/risultati/{YYYY-MM-DD}`), horse form/records (`/prestazioni/...`), and driver/jockey/trainer stats (`/statistiche/...`).
2. **Dual-Database SQLite Persistence:**
   - `ippica.db`: 11-table archive for meetings, races, entries, stats, predictions, sync status, WFO runs, and persisted model/UI settings.
   - `ippica_real_bets.db`: Physically separate database for real bets placed by the user, **never modified or wiped** by archive or WFO resets.
3. **Point-In-Time (PIT) 12D Feature Engineering & Live Predictor:** Strictly causal day-by-day feature computation with zero same-day or future leakage, Harville place probabilities, and residual market blending.
4. **GPU Neural Walk-Forward Optimization (WFO):** Race-level 1-Head Residual Self-Attention neural network (`(N × 12) -> N`, `325` parameters) trained via `wgpu`/WGSL compute shaders (with an identical CPU fallback). **Strictly track-only training**: one independent model per `(Country, Discipline, track_code)` per fold; zero global/country models, zero warm-start from parents, zero fallback for untrained tracks. Country/Discipline, Fold, and Unified totals are strictly the **exact algebraic sum** of individual tracks.
5. **Chrome/Edge CDP Bet-Slip Prefilling:** Zero-dependency RFC 6455 WebSocket + CDP client launching a dedicated browser profile on `https://www.snai.it/ippica`, attaching to the OOPIF Angular iframe, selecting horses as `Vincente`, and prefilling the stake in `Biglietto`. **Never authenticates and never clicks submit.**
6. **Native Desktop GUI (`eframe`/`egui`):** Dark-themed 5-tab interface with draggable resizable section splitters, vector `egui::Painter` charts, bidirectional Stats ↔ Fold filtering, inline real-bet logging, and pause/resume/stop controls for sync and WFO.

---

## 2. Workspace Layout & Dynamic DLL Architecture

### 2.1 Crate Graph (Hub-and-Spoke)

The workspace (`version = "0.2.0"`, `edition = "2021"`, `resolver = "2"`) consists of **1 host binary**, **1 passive shared contract library**, and **6 dynamic libraries (`cdylib`)**:

```text
betting-ippica-bot/
├── Cargo.toml
├── src/                        # Host executable: betting-ippica-bot.exe
│   ├── main.rs                 # Entry point, CLI dispatch, GUI thread spawn
│   ├── cli.rs                  # clap subcommands & flags
│   ├── cli_display.rs          # comfy-table terminal output, CSV/JSON export
│   ├── dll_loader.rs           # libloading dynamic loader + BackendDllApi impl
│   ├── gui_host.rs             # GuiHostBridge channel wiring to ippica_gui.dll
│   └── orchestrator.rs         # End-to-end sync, archive, WFO, real-bets & autobet flows
└── crates/
    ├── ippica-contracts/       # Passive rlib: types, pure math/text helpers, C-ABI protocol
    │   └── src/{lib,domain,prediction,archive_wfo,real_bets,math_utils,text_utils,ffi}.rs
    ├── ippica-http/            # cdylib -> ippica_http.dll
    │   └── src/{lib,client}.rs
    ├── ippica-parser/          # cdylib + rlib -> ippica_parser.dll
    │   └── src/{lib,partenti_index,partenti_detail,risultati_index,risultati_detail,prestazioni,statistiche}.rs
    ├── ippica-storage/         # cdylib + rlib -> ippica_storage.dll
    │   └── src/{lib,schema,write_races,write_stats,read_live,archive_repo,real_bets_repo}.rs
    ├── ippica-quant/           # cdylib + rlib -> ippica_quant.dll
    │   └── src/{lib,pit_history,predictor,evaluation,gpu_nn,wfo,metrics}.rs
    ├── ippica-autobet/         # cdylib + rlib -> ippica_autobet.dll
    │   └── src/{lib,snai_flow,ws_cdp}.rs
    └── ippica-gui/             # cdylib -> ippica_gui.dll
        └── src/{lib,charts,tab_races,tab_real_bets,tab_results,tab_archive,tab_wfo,wfo_details}.rs
```

### 2.2 Key Dependencies & Versions

| Crate | Dependencies |
|---|---|
| `betting-ippica-bot` | `ippica-contracts`, `libloading = "0.8"`, `clap = "4"` (`derive`), `anyhow = "1"`, `chrono = "0.4"` (`serde`), `serde = "1"` (`derive`), `serde_json = "1"`, `csv = "1.3"`, `comfy-table = "7"`, `tracing = "0.1"`, `tracing-subscriber = "0.3"` (`env-filter`, `fmt`) |
| `ippica-contracts` | `serde = "1"` (`derive`), `serde_json = "1"`, `regex = "1"`, `chrono = "0.4"` (`serde`), `anyhow = "1"` |
| `ippica-http` | `ippica-contracts`, `tokio = "1"` (`rt-multi-thread`, `sync`, `time`), `reqwest = "0.12"` (`default-features = false`, `native-tls`, `cookies`, `gzip`, `brotli`, `deflate`), `url = "2"`, `anyhow = "1"` |
| `ippica-parser` | `ippica-contracts`, `scraper = "0.22"`, `regex = "1"`, `url = "2"`, `anyhow = "1"` |
| `ippica-storage` | `ippica-contracts`, `rusqlite = "0.32"` (`bundled`), `serde = "1"`, `serde_json = "1"`, `chrono = "0.4"` (`serde`), `anyhow = "1"` |
| `ippica-quant` | `ippica-contracts`, `chrono = "0.4"` (`serde`), `serde = "1"`, `serde_json = "1"`, `anyhow = "1"`, `wgpu = "24"`, `bytemuck = "1"` (`derive`), `futures-lite = "2"` |
| `ippica-autobet` | `ippica-contracts`, `anyhow = "1"`, `serde = "1"`, `serde_json = "1"` (**zero HTTP/WS external crates**) |
| `ippica-gui` | `ippica-contracts`, `eframe = "0.31"`, `egui_extras = "0.31"` (`datepicker`), `chrono = "0.4"` (`serde`) |

*(Subcrates that host unit tests declare `crate-type = ["cdylib", "rlib"]` so `cargo test --workspace` runs seamlessly.)*

### 2.3 Mandatory Structural Rules

- **Zero cross-references between sibling modules** in every DLL crate and the host binary (`lib.rs` / `main.rs` act as the sole hub-and-spoke dispatcher; sibling modules may only import `ippica_contracts` and external crates).
- **Documentation coverage:** Every `fn` must carry a doc-comment (`/// ...`) so static auditing reports `undoc = 0`.
- **Modularity target:** Aim for cohesive modules around ~300 lines (split logically when responsibilities diverge).
- **No direct crate coupling from host to DLL crates:** `betting-ippica-bot.exe` links only `ippica-contracts` and loads all 6 DLLs at runtime from the executable's directory via `libloading`.

### 2.4 C-ABI JSON FFI Protocol (`ippica-contracts/src/ffi.rs`)

Every DLL allocates and frees its own buffers to avoid cross-allocator corruption:

```rust
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FfiBuffer {
    pub ptr: *mut u8,
    pub len: usize,
    pub cap: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FfiEnvelope<T> {
    pub ok: bool,
    pub data: Option<T>,
    pub error: Option<String>,
}
```

- Helpers: `pack_ffi_result<T: Serialize>(Result<T>) -> FfiBuffer`, `unpack_ffi_input<T: DeserializeOwned>(*const u8, usize) -> Result<T>`, `read_ffi_buffer<T: DeserializeOwned>(FfiBuffer, free_fn) -> Result<T>`, `free_ffi_buffer(FfiBuffer)`.
- Controlled WFO callback struct:
  ```rust
  pub type WfoProgressCallback =
      unsafe extern "C" fn(done: usize, total: usize, msg_ptr: *const u8, msg_len: usize, user_data: *mut c_void);

  #[repr(C)]
  pub struct WfoControlFfi {
      pub pause_flag: *const AtomicBool,
      pub stop_flag: *const AtomicBool,
      pub on_progress: Option<WfoProgressCallback>,
      pub user_data: *mut c_void,
  }
  ```
- GUI host bridge (passed as raw `*mut c_void` from `Box::into_raw`):
  ```rust
  pub struct GuiHostBridge {
      pub cmd_tx: Sender<GuiCommand>,
      pub evt_rx: Receiver<GuiEvent>,
      pub config: GuiLaunchConfig,
      pub pause_flag: Arc<AtomicBool>,
      pub stop_flag: Arc<AtomicBool>,
  }
  ```
- All orchestration logic runs against `pub trait BackendDllApi: Send + Sync` implemented by `LoadedBackends`.

### 2.5 Exported C Symbols per DLL

| DLL | Exported Symbols |
|---|---|
| `ippica_http.dll` | `ippica_http_fetch_batch`, `ippica_http_free` |
| `ippica_parser.dll` | `ippica_parser_partenti_index`, `ippica_parser_meeting_partenti`, `ippica_parser_risultati_index`, `ippica_parser_meeting_risultati`, `ippica_parser_prestazioni`, `ippica_parser_statistiche`, `ippica_parser_free` |
| `ippica_storage.dll` | `ippica_storage_call`, `ippica_storage_free` |
| `ippica_quant.dll` | `ippica_quant_predict_races`, `ippica_quant_evaluate_day`, `ippica_quant_run_wfo`, `ippica_quant_run_wfo_controlled`, `ippica_quant_free` |
| `ippica_autobet.dll` | `ippica_autobet_launch_snai`, `ippica_autobet_free` |
| `ippica_gui.dll` | `ippica_gui_run(bridge_ptr: *mut c_void) -> i32` (`0` = ok, `1` = null bridge, `2` = eframe error) |

---

## 3. Data Acquisition & HTML Parsing (`ippica_http`, `ippica_parser`)

### 3.1 HTTP Client (`crates/ippica-http/src/client.rs`)

- Base URL: `https://ippica.snai.it`.
- Singleton 4-worker multi-thread Tokio runtime (`OnceLock<Result<Runtime, String>>`).
- Singleton `reqwest::Client` (`OnceLock`) with `cookie_store(true)`, gzip/brotli/deflate, `timeout = 25s`, `connect_timeout = 12s`, max `6` redirects, desktop Chrome `User-Agent`, and `Accept-Language: it-IT,it;q=0.9,en-US;q=0.8,en;q=0.7`.
- `execute_batch(req: &HttpBatchRequest) -> Result<Vec<HttpFetchItem>>`:
  - Uses `Arc<Semaphore::new(req.concurrency.max(1))>`.
  - Applies `delay_ms` before the initial request of each task.
  - Retries up to 3 times on network error, HTTP `429`, or `5xx` with backoffs `[400, 1200, 3000]` ms.
  - Non-recoverable `4xx` errors return immediately with `html: None, error: Some(...)`.
  - Preserves input URL order in the returned `Vec<HttpFetchItem>`.

### 3.2 SNAI Endpoints & Parsing Rules (`crates/ippica-parser`)

Endpoints consumed:
- `GET /partenti` — sections `oggi`, `domani`, `dichiarati` (both Italian and foreign meetings).
- `GET /risultati` — today's results index.
- `GET /risultati/{YYYY-MM-DD}` — historical results archive index for any date.
- Meeting detail pages for `/partenti/...` and `/risultati/...`.
- Horse `/prestazioni/...` pages (career totals, stat breakdowns, past performances).
- Person `/statistiche/...` pages (`driver`, `fantino`, `allenatore`).

Domain normalization rules:
- **Disciplines:** `Discipline::Trotto` (`"T"` / `"TR"`) and `Discipline::Galoppo` (`"G"` / `"GL"`).
- **Country mapping (`country_from_track_code`):** When `!is_foreign`, always `"ITALIA"`. Otherwise match uppercase 2-char prefix of `track_code`:
  - `IT` → `ITALIA`, `FR|YA` → `FRANCIA`, `UK|GB|WA` → `REGNO UNITO`, `IE` → `IRLANDA`, `US` → `STATI UNITI`, `SE` → `SVEZIA`, `DE` → `GERMANIA`, `AU` → `AUSTRALIA`, `NZ` → `NUOVA ZELANDA`, `ZA|SA` → `SUDAFRICA`, `ES` → `SPAGNA`, `KR` → `COREA DEL SUD`, `MY` → `MALESIA`, `NO` → `NORVEGIA`, `FI` → `FINLANDIA`, `DK` → `DANIMARCA`, `BE` → `BELGIO`, `NL` → `PAESI BASSI`, `CH` → `SVIZZERA`, `AT` → `AUSTRIA`, `CA` → `CANADA`, `AR` → `ARGENTINA`, `CL` → `CILE`, `UY` → `URUGUAY`, `BR` → `BRASILE`, `JP` → `GIAPPONE`, `HK` → `HONG KONG`, `AE` → `EMIRATI ARABI`, `PL` → `POLONIA`, `_` → `ALTRO`.
- **Scratched runners:** Detect `RT` / `RIT` markers (`is_scratched = true`); exclude from active counts, odds de-vig, and probability normalization.
- **Italian formatting (`text_utils.rs`):** Handle comma decimals, dot thousands separators, `€` values, NFD normalization, missing euro fields, Italian date strings, Trotto km-time (`"1.13.4"` / `"13.4"` → seconds per km via `parse_trotto_km_time_sec`), and Galoppo margins (`"1 1/2"`, `"c.m."`, `"inc."`, `"testa"`, `"collo"`, `"lontano"` → lengths via `parse_galoppo_margin_lengths`).
- **Official results (`risultati_detail.rs`):** Extract `win_payout_eur`, `place_payouts_text`, `exacta_payout_eur`, `trio_payout_eur`, per-runner `actual_finish`, `actual_finish_pos`, `actual_time_or_margin`, `actual_tote_odds`, and `actual_place_payout_eur`.
- **Foreign meetings without `/prestazioni/` links:** Parse gracefully with `prestazioni_url: None` so no runner is dropped.

### 3.3 Sync Workflows (`src/orchestrator.rs`)

1. **`sync_results_fast`:** Fetches `/partenti` + `/risultati` in parallel (`concurrency: 2`). Updates all `oggi`, `domani`, and `dichiarati` meetings/races/odds, then updates today's official results and calls `sync_race_metadata`.
2. **`sync_live_day`:** Downloads cards for `giorno` (`oggi`, `domani`, `dichiarati`, or `tutti`), optionally downloads horse `/prestazioni/` and person `/statistiche/` (skipping fresh records unless `refresh = true`, skipped completely if `quick = true`), then updates results.
3. **`sync_archive`:** Queries `get_unsynced_archive_dates(today, from_date, to_date, force_from_zero)` and **walks backwards from `to_date` down to `from_date`**. Supports immediate cancellation via `stop_flag: AtomicBool`. Records each day in `archive_sync_days` with status (`ok`, `empty`, `error`) and counts (`meetings`, `races`, `completed`, `quotes`).

---

## 4. Dual-Database SQLite Persistence (`ippica_storage`)

### 4.1 Dispatcher Operations (`ippica_storage_call`)

`ippica_storage.dll` holds two singleton `Mutex<Option<Connection>>` slots: main `ippica.db` and independent `ippica_real_bets.db` (created in the same directory via `path.with_file_name("ippica_real_bets.db")`). All requests are JSON `{ "op": "...", "payload": { ... } }`:

- **Lifecycle & config:** `open`, `reset_database`, `reset_wfo`, `save_model_params`, `load_model_params`, `save_wfo_settings`, `load_wfo_settings`.
- **Real bets (`ippica_real_bets.db`):** `save_real_bets`, `list_real_bets`, `update_real_bet_status`, `delete_real_bet`, `settle_real_bets` (cross-queries main DB read-only).
- **Writes (`ippica.db`):** `upsert_meeting`, `upsert_race_and_entries`, `upsert_race_result`, `sync_race_metadata`, `save_race_predictions`, `upsert_horse_prestazioni`, `upsert_person_stats`, `mark_archive_day`, `save_wfo_run`.
- **Reads (`ippica.db`):** `is_horse_fresh`, `is_person_fresh`, `available_dates`, `latest_race_date`, `count_meetings_for_date`, `load_race_contexts`, `load_upcoming_race_contexts`, `load_horse_recent_performances`, `stats_summary`, `get_unsynced_archive_dates`, `get_archive_overview`, `load_historical_races`, `list_wfo_runs`, `load_latest_wfo_result`.

### 4.2 Main Database Schema (`ippica.db`)

Pragmas: `journal_mode = WAL; foreign_keys = ON; synchronous = NORMAL;`, `busy_timeout = 10s`.

```sql
CREATE TABLE IF NOT EXISTS meetings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_date TEXT NOT NULL, track_code TEXT NOT NULL, track_name TEXT NOT NULL,
    discipline TEXT NOT NULL, is_foreign INTEGER NOT NULL DEFAULT 0, section TEXT NOT NULL,
    url TEXT NOT NULL, pdf_url TEXT, updated_at TEXT NOT NULL,
    UNIQUE(meeting_date, track_code, discipline)
);

CREATE TABLE IF NOT EXISTS races (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    meeting_date TEXT NOT NULL, track_code TEXT NOT NULL, track_name TEXT NOT NULL,
    discipline TEXT NOT NULL, is_foreign INTEGER NOT NULL DEFAULT 0,
    snai_race_id TEXT NOT NULL, race_number INTEGER NOT NULL, scheduled_time TEXT NOT NULL,
    is_tqq INTEGER NOT NULL DEFAULT 0, race_name TEXT NOT NULL, race_category TEXT,
    conditions_text TEXT, prize_eur REAL, distance_m INTEGER, track_type TEXT,
    specialty TEXT, going TEXT, commentary TEXT, source_url TEXT NOT NULL,
    has_result INTEGER NOT NULL DEFAULT 0, win_payout_eur REAL, place_payouts_text TEXT,
    exacta_payout_eur REAL, trio_payout_eur REAL, result_url TEXT,
    result_updated_at TEXT, updated_at TEXT NOT NULL,
    UNIQUE(meeting_date, track_code, discipline, snai_race_id)
);

CREATE TABLE IF NOT EXISTS horses (
    horse_id TEXT PRIMARY KEY, discipline TEXT NOT NULL, name TEXT, country TEXT,
    sex TEXT, coat TEXT, age INTEGER, sire TEXT, dam TEXT, breeder TEXT,
    rating_current REAL, rec_1600_sec REAL, rec_2000_sec REAL,
    career_runs INTEGER NOT NULL DEFAULT 0, career_wins INTEGER NOT NULL DEFAULT 0,
    career_seconds INTEGER NOT NULL DEFAULT 0, career_thirds INTEGER NOT NULL DEFAULT 0,
    career_earnings_eur REAL NOT NULL DEFAULT 0.0, stats_updated_on TEXT, updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS race_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    race_id INTEGER NOT NULL REFERENCES races(id) ON DELETE CASCADE,
    horse_id TEXT NOT NULL, horse_name TEXT NOT NULL, horse_bio_code TEXT,
    sex TEXT, coat TEXT, age INTEGER, prestazioni_url TEXT, saddle_number INTEGER,
    draw_stall INTEGER, is_scratched INTEGER NOT NULL DEFAULT 0, recent_form_code TEXT,
    entry_distance_m INTEGER, weight_kg REAL, equipment TEXT, rating_current REAL,
    rating_prev REAL, rpr_rating REAL, odds_current REAL, odds_opening REAL,
    driver_jockey_name TEXT, driver_jockey_role TEXT, driver_jockey_slug TEXT,
    driver_jockey_url TEXT, is_apprentice INTEGER NOT NULL DEFAULT 0, trainer_name TEXT,
    trainer_slug TEXT, trainer_url TEXT, owner_name TEXT, sire TEXT, dam TEXT,
    actual_finish TEXT, actual_finish_pos INTEGER, actual_time_or_margin TEXT,
    actual_tote_odds REAL, actual_place_payout_eur REAL, updated_at TEXT NOT NULL,
    UNIQUE(race_id, horse_id)
);

CREATE TABLE IF NOT EXISTS horse_stat_breakdowns (
    horse_id TEXT NOT NULL, dimension TEXT NOT NULL, bucket TEXT NOT NULL,
    runs INTEGER NOT NULL DEFAULT 0, wins INTEGER NOT NULL DEFAULT 0,
    seconds INTEGER NOT NULL DEFAULT 0, thirds INTEGER NOT NULL DEFAULT 0,
    earnings_eur REAL, rec_1600_sec REAL, rec_2000_sec REAL,
    PRIMARY KEY (horse_id, dimension, bucket)
);

CREATE TABLE IF NOT EXISTS horse_performances (
    horse_id TEXT NOT NULL, prestazione_key TEXT NOT NULL, perf_date TEXT,
    perf_date_raw TEXT, finish_raw TEXT, finish_pos INTEGER, starters INTEGER,
    track_name TEXT, prize_eur REAL, race_category TEXT, distance_m INTEGER,
    track_type TEXT, specialty TEXT, going TEXT, km_time_sec REAL, margin_text TEXT,
    saddle_number INTEGER, draw_stall INTEGER, shoes TEXT, equipment TEXT,
    weight_kg REAL, tote_odds REAL, driver_jockey_name TEXT,
    PRIMARY KEY (horse_id, prestazione_key)
);

CREATE TABLE IF NOT EXISTS person_stats (
    role TEXT NOT NULL, discipline TEXT NOT NULL, slug TEXT NOT NULL,
    dimension TEXT NOT NULL, bucket TEXT NOT NULL, display_name TEXT,
    runs INTEGER NOT NULL DEFAULT 0, wins INTEGER NOT NULL DEFAULT 0,
    placed INTEGER NOT NULL DEFAULT 0, earnings_eur REAL NOT NULL DEFAULT 0.0,
    win_rate_pct REAL, gp_1eur REAL, updated_on TEXT NOT NULL,
    PRIMARY KEY (role, discipline, slug, dimension, bucket)
);

CREATE TABLE IF NOT EXISTS race_predictions (
    race_id INTEGER NOT NULL REFERENCES races(id) ON DELETE CASCADE,
    horse_id TEXT NOT NULL, computed_at TEXT NOT NULL, market_weight REAL NOT NULL,
    prob_win_stat REAL NOT NULL, prob_win_market REAL, prob_win_final REAL NOT NULL,
    prob_place_final REAL NOT NULL, place_slots INTEGER NOT NULL,
    fair_odds_stat REAL, fair_odds_final REAL, value_edge_pct REAL,
    rank_in_race INTEGER, model_score REAL NOT NULL, form_z REAL NOT NULL,
    speed_class_z REAL NOT NULL, aptitude_z REAL NOT NULL, connections_z REAL NOT NULL,
    est_km_sec REAL, eff_rating REAL, history_runs_used INTEGER NOT NULL DEFAULT 0,
    layoff_days INTEGER, PRIMARY KEY (race_id, horse_id)
);

CREATE TABLE IF NOT EXISTS archive_sync_days (
    day_date TEXT PRIMARY KEY, status TEXT NOT NULL,
    meetings_count INTEGER NOT NULL DEFAULT 0, races_count INTEGER NOT NULL DEFAULT 0,
    completed_count INTEGER NOT NULL DEFAULT 0, quotes_count INTEGER NOT NULL DEFAULT 0,
    synced_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS wfo_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
    backtest_window_days INTEGER NOT NULL, prediction_window_days INTEGER NOT NULL,
    net_profit_eur REAL NOT NULL, roi_pct REAL NOT NULL, sharpe REAL,
    max_drawdown_eur REAL NOT NULL, folds_count INTEGER NOT NULL,
    result_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_configs (
    name TEXT PRIMARY KEY, params_json TEXT NOT NULL, updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_races_date ON races(meeting_date);
CREATE INDEX IF NOT EXISTS idx_races_completed ON races(has_result, meeting_date);
CREATE INDEX IF NOT EXISTS idx_entries_race ON race_entries(race_id);
CREATE INDEX IF NOT EXISTS idx_perf_horse_date ON horse_performances(horse_id, perf_date);
CREATE INDEX IF NOT EXISTS idx_person_lookup ON person_stats(role, discipline, slug);
```

- **Idempotent migrations:** `ensure_column` inspects `PRAGMA table_info(...)` and runs `ALTER TABLE ... ADD COLUMN` for result columns on `races` (`has_result`, `win_payout_eur`, `place_payouts_text`, `exacta_payout_eur`, `trio_payout_eur`, `result_url`, `result_updated_at`) and `race_entries` (`actual_finish_pos`, `actual_time_or_margin`, `actual_tote_odds`, `actual_place_payout_eur`).
- **`reset_database`:** `DELETE FROM` all 11 tables in a transaction + `VACUUM;`. **Never touches `ippica_real_bets.db`.**
- **`reset_wfo_state`:** Deletes `wfo_runs` and `model_configs` rows `'active_today'`, `'wfo_ui_settings'`, preserving all race/archive data and `ippica_real_bets.db`.
- **Persisted UI settings (`model_configs.name = 'wfo_ui_settings'`):** Stores `WfoUiSettings` (`backtest_window_days`, `prediction_window_days`, `stake_eur`, `nn_epochs`, `start_date`, `model_kind`, `scope`, `country`, `discipline`, `only_value_bets`, `show_ev_line`, `max_market_weight`, `max_bets_per_race`).

### 4.3 Independent Real Bets Database (`ippica_real_bets.db`)

Pragmas: `journal_mode = WAL; synchronous = NORMAL;`, `busy_timeout = 10s`.

```sql
CREATE TABLE IF NOT EXISTS real_bets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    race_db_id INTEGER,
    race_date TEXT NOT NULL,
    track_code TEXT NOT NULL,
    track_name TEXT NOT NULL,
    country TEXT NOT NULL,
    discipline TEXT NOT NULL,
    race_number INTEGER NOT NULL,
    horse_id TEXT NOT NULL,
    horse_name TEXT NOT NULL,
    saddle_number INTEGER,
    model_prob_win REAL NOT NULL DEFAULT 0.0,
    model_edge_pct REAL,
    odds_played REAL NOT NULL,
    stake_eur REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending', -- pending | won | lost | void
    payout_eur REAL,
    net_profit_eur REAL NOT NULL DEFAULT 0.0,
    expected_profit_eur REAL NOT NULL DEFAULT 0.0,
    notes TEXT NOT NULL DEFAULT '',
    settled_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_real_bets_date ON real_bets(race_date);
CREATE INDEX IF NOT EXISTS idx_real_bets_status ON real_bets(status);
```

- `expected_profit_eur = stake_eur * (model_prob_win * odds_played - 1.0)` when `model_prob_win > 0 && odds_played > 1.0`, else `0.0`.
- `RealBetStatus::{Pending, Won, Lost, Void}` supports manual status/payout overrides and deletion.
- `settle_pending_from_main_db(main_conn, rb_conn, now_iso)` automatically settles pending bets against official results in `ippica.db`.

---

## 5. Point-In-Time (PIT) 12D Features & Live Predictor

### 5.1 Strict Chronological Causality (`crates/ippica-quant/src/pit_history.rs`)

Input `races: &[HistoricalRaceRecord]` is grouped day-by-day. For each day `d`:
1. **Pass 1 (Extract features):** Read *only* cumulative state accumulated from days strictly `< d`. No race on day `d` may observe any outcome, post-race rating, driver, equipment, or scratch from day `>= d`.
2. **Pass 2 (Update state):** After all races on day `d` have emitted their 12D vectors, update `horses: HashMap<String, RunningStats>`, `drivers: HashMap<String, PersonStats>`, and `trainers: HashMap<String, PersonStats>` with day `d`'s outcomes.

Constants: `HIST_LEN = 8`, `DECAY = 0.78`, `NN_INPUT_DIM = 12`.

### 5.2 Complete 12D Feature Table (`NN_FEATURE_NAMES`)

All z-scores use `z_scores(v)`: population std-dev (returns `0.0` if `std < 1e-6`), clamped to `[-2.8, 2.8]`. Bayesian smoothing: `smoothed_rate(s, n, prior_mean, prior_w) = (s + prior_w * prior_mean) / (n + prior_w)`.

| Idx | Name | Normalization | Trotto Formula | Galoppo Formula |
|---|---|---|---|---|
| `0` | `Vel` | Race `z_scores` | `1000.0 / km_time_sec` (exp-decayed over last 8 runs; unknown filled with race active mean) | `-(1.0 + cum_lengths.clamp(0.0, 25.0)).ln()` (cumulative lengths behind winner; NP = `-(1.0 + (cum_lengths + 5.0).clamp(12.0, 25.0)).ln()`) |
| `1` | `PesoC` | Raw clamped | `(-(entry_dist - min_dist) / 20.0).clamp(-2.8, 0.0)` | `(-(weight_kg - race_mean_wt) / 4.0).clamp(-2.8, 2.8)` |
| `2` | `PesoΔ` | Raw clamped | `0.0` | `(-(weight_kg - hist_avg_weight_kg) / 4.0).clamp(-2.8, 2.8)` |
| `3` | `Terr` | Raw score | `encode_going_score(going, None)` | `encode_going_score(going, None)` *(note: race-invariant constant; `w_skip[3]` is masked during Adam update)* |
| `4` | `Form` | Race `z_scores` | `0.65 * recent_form + 0.35 * (2.5 * hist_wr)` (`q = (1 - (pos-1)/(m-1)).max(0).powf(1.2)`, `NP = 0.05`; `recent_form` falls back to `parse_short_form` only if `odds_pre_race.is_some()`, else `0.35`; `hist_wr` prior `(0.11, 8.0)`) | Same |
| `5` | `Clas` | Race `z_scores` | `prize_delta + hist_wr * 2.0` (`prize_delta = (prev_avg_ln_prize - today_ln_prize).clamp(-2, 2) * 0.35`) | `prize_delta + (pit_rating - mean_rt) * 0.05` (`pit_rating` uses `last_rating`, falling back to `rating_current` **only** when `odds_pre_race.is_some()`) |
| `6` | `Conn` | Race `z_scores` | `0.65 * driver_rate + 0.35 * trainer_rate` (`PersonStats::quality_rate = 0.6*sr(wins,runs,0.11,14) + 0.4*sr(placed,runs,0.32,14)`, default `0.19`) | Same |
| `7` | `Apt` | Race `z_scores` | `sr(track_wins, track_runs, 0.11, 5.0) + gate_bias` (`saddle 1..=5 => +0.07, 6..=8 => 0.0, _ => -0.07`; **requires `>= 90%` saddle coverage**, else `0.0`) | `sr(track_wins, track_runs, 0.11, 5.0) - 0.012 * (draw_stall - mean_stall)` (**requires `>= 90%` stall coverage**, else `0.0`) |
| `8` | `Rip` | Raw score | `encode_layoff_score(days)`: `<=5 => -0.4`, `<=28 => +0.6`, `<=60 => +0.1`, `<=120 => -0.5`, `>120 => -1.0`, `None => 0.0` | Same |
| `9` | `Mom` | Race `z_scores` | `last_score - mean(prev_scores)` if `recent_scores.len() >= 2`, else `0.0` | Same |
| `10` | `JSw` | Race `z_scores` | `cur_driver_rate - prev_driver_rate` if driver changed from `last_driver_key`, else `0.0` | Same |
| `11` | `Prof` | Race `z_scores` | `-1.5 * sr(rp_count, runs, 0.22, 6.0) - 0.08 * |age - 5.0| + sex_bonus` (`m:+0.08, f:-0.08`) | `eq_bonus - 0.08 * |age - 4.0| + sex_bonus` (`+0.35` first-time headgear `P`/`C`/`L`, `+0.10` non-empty; `m:+0.06, c:+0.02, f:-0.08`) |

### 5.3 Market Quality Guards, De-vig & Harville (`math_utils.rs`, `wfo.rs`)

- **`de_vig_odds(odds, min_coverage = 0.90)`:** Returns `None` if valid odds (`> 1.0`) cover less than 90% of active runners. Missing entries (within the allowed <= 10%) use `max_odd * 1.25`. Normalizes `1 / q` to sum to `1.0`.
- **`usable_race_market(race, active_idx, use_tote_if_missing)`:**
  - Rejects races with `< 2` active runners or `< 90%` odds coverage.
  - Computes `sum_inv = Σ(1 / q)` and `aggio_pct = (sum_inv - 1.0) * 100.0`.
  - If using archive fallback (`odds_pre_race` missing for all active runners): rejects if `sum_inv < 1.08`, and rejects if any runner is scratched with `win_payout_eur.is_none()` and `sum_inv < 1.17` (prevents unadjusted scratch arbitrage).
  - If pre-race odds are present: rejects if `sum_inv < 1.02`.
- **Residual market blending (`apply_market_residual`):**
  ```text
  comb_i = ln(p_mkt_i) + alpha * (r_i - mean(r))
  p_final = softmax(comb, temperature = 1.0)
  ```
  where `alpha = (1.0 - w_mkt) * temp`. Equal residuals or `alpha = 0` return exact `p_mkt`.
- **Exact Harville place probabilities:** `place_slots_for_field(n)`: `n <= 3 => 1`, `n <= 7 => 2`, `n >= 8 => 3`. Computes exact top-`k` probabilities summing to `k`.

### 5.4 Live Predictor (`crates/ippica-quant/src/predictor.rs`)

- Resolves model parameters via `params.effective_for_race(country, discipline, track_code)` (exclusive track lookup when `track_models` is non-empty).
- Filters `horse_performances` strictly to `prestazione_key != target_key` and `perf_date < race.meeting_date`.
- Runs `nn.forward_logits(&race_x)` when a compatible `NeuralWeights` is attached to the resolved track; otherwise runs the 4-factor linear model (`w_form * form_z + w_speed * speed_z + w_apt * apt_z + w_conn * conn_z`).
- Computes `prob_win_stat`, `prob_win_market`, `prob_win_final`, `prob_place_final`, `fair_odds_stat`, `fair_odds_final`, and `value_edge_pct = (prob_win_final * odds - 1.0) * 100.0`.

---

## 6. GPU Neural Network (`crates/ippica-quant/src/gpu_nn.rs`)

### 6.1 Architecture: Race-Level 1-Head Residual Self-Attention

Permutation-equivariant set transformer over an entire race field (`N` runners, `1 <= N <= 40`, max `40,000` races per GPU batch):

- **Input:** `X ∈ ℝ^(N × 12)` (`NN_INPUT_DIM = 12`).
- **Latent dim:** `d_model = 8` (`NN_HIDDEN_DIM = 8`), `ATTN_SCALE = 1 / sqrt(8) = 0.35355339`.
- **Total parameters:** `NN_PARAM_COUNT = 8*12 + 8 + 3*(8*8) + 2*8 + 1 + 12 = 325`.

Exact flat `theta: [f32; 325]` layout:

| Slice | Offset | Size | Symbol | Description |
|---|---|---|---|---|
| `0..96` | `0` | `96` | `W_enc` | Shared runner encoder `(8 × 12)` |
| `96..104` | `96` | `8` | `b_enc` | Encoder bias (no L2 decay) |
| `104..168` | `104` | `64` | `W_Q` | Query projection `(8 × 8)` |
| `168..232` | `168` | `64` | `W_K` | Key projection `(8 × 8)` |
| `232..296` | `232` | `64` | `W_V` | Value projection `(8 × 8)` |
| `296..304` | `296` | `8` | `w_out_h` | Residual head on runner embedding `h_i` |
| `304..312` | `304` | `8` | `w_out_c` | Residual head on attention context `ctx_i` |
| `312..313` | `312` | `1` | `b_out` | Output bias (**frozen** in `reduce_adam`) |
| `313..325` | `313` | `12` | `w_skip` | Direct linear skip from 12D features (`w_skip[3]` for `Terr` **frozen**) |

### 6.2 Forward Pass & Residual Anchor

For each runner `i ∈ {0..N-1}`:
1. `h_i = SiLU(clamp(W_enc * x_i + b_enc, -16, 16))`
2. `q_i = W_Q * h_i`, `k_i = W_K * h_i`, `v_i = W_V * h_i`
3. `α_ij = softmax_j((q_i · k_j) / sqrt(8))`, `ctx_i = Σ_j α_ij * v_j`
4. `r_i = b_out + w_out_h · h_i + w_out_c · ctx_i + w_skip · x_i`
5. `logit_i = r_i + base_logit_i`, where `base_logit_i = clamp(ln(p_mkt_i) - mean(ln(p_mkt)), -6.0, 6.0)`.
6. Cross-entropy loss with per-race `t-2` aggio weight: `dL/d_logit_i = (softmax(logit)_i - y_i) * weight`.

### 6.3 WGSL Compute Shaders & Optimizer

- Two `@compute @workgroup_size(64)` entry points sharing 8 bindings (`TrainParams` uniform, `feats`, `races: RaceMeta{offset, count, winner_rel, weight}`, `theta`, `per_race_grads`, `adam_m`, `adam_v`, `base_logits`):
  - `grad_race`: 1 thread per race; computes exact analytical forward + backward pass into `per_race_grads[r * 325 ..]`.
  - `reduce_adam`: 1 thread per parameter `p ∈ [0, 325)`; skips `p == B_OUT_OFF` and `p == SKIP_OFF + 3`. Averages gradient over `num_races`, adds adaptive L2 decay to non-bias weights, clamps gradient to `[-5.0, 5.0]`, runs Adam (`β₁ = 0.9`, `β₂ = 0.999`, `ε = 1e-8`).
- **Adaptive L2 decay:**
  ```rust
  fn adaptive_l2_decay(num_races: usize) -> f32 {
      (0.005 * (1500.0 / num_races.max(30) as f32).sqrt()).clamp(0.005, 0.05)
  }
  ```
- **Normalized race weights:** Clamped to `[0.25, 2.50]` and rescaled so `Σ weight == num_races`.
- **Deterministic initialization (`NeuralWeights::init_deterministic`):** Sine-based deterministic weights (no RNG), positive physical skip priors `[0.04, 0.02, 0.01, 0.0, 0.04, 0.03, 0.03, 0.02, 0.02, 0.02, 0.02, 0.02]`.
- **Fingerprinting & inspection:**
  - `neural_weights_fingerprint(&NeuralWeights) -> u64`: 64-bit FNV-1a over `val.to_bits().to_le_bytes()`.
  - `NeuralWeights::skip_weights(&self) -> &[f32]`: returns slice `&self.weights[313..325]` (12 direct feature weights).
- **CPU Fallback:** Identical math in `train_cpu_fallback` when no GPU adapter is available.
- **Singleton Runtime:** `OnceLock<Mutex<Option<GpuRuntime>>>` caches adapter, device, queue, and compiled WGSL pipelines across all tracks and folds.

---

## 7. Track-Only Walk-Forward Optimization Engine (`wfo.rs`, `metrics.rs`)

### 7.1 Forward Rolling Windows (`compute_wfo_windows`)

- Computes `effective_end = max(today_date, max_race_date_in_db)` so future scheduled dates present in the DB are also covered.
- Starting at `eff_start = start_date.map(|d| max(d, d_min)).unwrap_or(d_min)`, advances forward by `step = prediction_window_days`:
  - `train_start = eff_start + k * p`
  - `test_start  = train_start + b` (stop if `test_start > effective_end`)
  - `train_end   = test_start - 1 day`
  - `test_end    = test_start + (p - 1) days`
  - `contains_today = (effective_end <= test_end)` (stop after emitting this window).

### 7.2 Anti-Leakage & Track-Only Architecture (Mandatory Invariants)

1. **`t-2` Aggio Weighting (Strictly Disjoint):**
   - Computed exclusively from `[train_start - backtest_window_days ..= train_start - 1]`.
   - Minimum `5` valid races per bucket for track/segment aggio; fallback priority: track → `(country, disc)` → global.
   - Race weight: `((global_aggio / eff_aggio.max(0.05)).clamp(0.25, 2.50)) as f32` (neutral `1.0` when `t-2` is empty).
2. **Disjoint Train Split (`split_train_fit_cal`):**
   - If `distinct_days >= 4 && train_idx.len() >= 12`, splits chronologically at day index `floor(distinct_days * 3 / 4)`:
     - `fit_idx`: first ~75% days (weight fitting).
     - `cal_idx`: last ~25% days (temperature, market weight, and threshold calibration).
   - Otherwise `has_disjoint_cal = false` (`cal_idx` empty; **never** falls back to in-sample threshold fitting).
3. **Single-Level Track-Only Training (ZERO Hierarchy):**
   - **NO** global or discipline-level models (`neural_weights = None`, `neural_weights_trotto = None`).
   - **NO** `(Country, Discipline)` models (`segment_models` is always empty).
   - **NO** warm-start from any parent model (`init_weights = None` for every track).
   - Scans `fit_idx` once in `O(N)`, bucketing by `track_segment_key(country, discipline, track_code)` = `"COUNTRY|D|TRACK_CODE"`.
   - Eligibility:
     - `WfoModelKind::NeuralGpu`: `>= 5` valid `fit_idx` races with usable market odds and a winner.
     - `WfoModelKind::LinearGrid`: `>= 3` `fit_idx` races.
   - Model label: `"SA12 Ippodromo"` (GPU) or `"Lin. Ippodromo"` (CPU linear).
4. **Exclusive Track Routing (`ModelParams::resolve_track_model`):**
   - When `track_models` is non-empty:
     - `resolve_track_model(country, disc, track_code)` clears global `neural_weights`/`neural_weights_trotto` and returns **only** the matching entry in `track_models`.
     - If absent, `effective_for_race` returns light params (`neural_weights: None, neural_weights_trotto: None`) with label `"Non addestrato"`, and `recommended_runners_for_race` / WFO OOS scoring produce **0 bets** (no Brier/LogLoss scored on untrained tracks, zero fallback).
   - Legacy fallback path is active **only** when `track_models.is_empty()` (fresh DB before first WFO).

### 7.3 Per-Track Calibration & Shape-Aware Multi-Bet Fitting

- If `has_disjoint_cal && cal_by_trk[trk].len() >= 4`:
  1. **Temperature & Market Weight:** Grid `temp ∈ {0.60, 0.85, 1.0, 1.25, 1.50, 2.0}`, `wm ∈ {0.0, 0.15, 0.30, 0.45, 0.60, 0.70, 0.80, 0.90} ∩ [0, max_market_weight]` (plus `max_market_weight` itself). Minimizes `(ll/w_sum) + 0.5*(brier/w_sum) + 0.004*((temp - ref_temp)^2 + (wm - ref_wm)^2)`, preferring candidates generating `>= 5` probe bets.
  2. **Shape-Aware Threshold Grid (`min_bets = 3`):** Over `max_agg ∈ {18, 22, 28, 55}`, `min_o ∈ {1.8, 2.3, 2.8}`, `max_o ∈ {6.5, 10.0, 15.0}` (`max_o > min_o + 1.0`), `min_prob ∈ {0.08, 0.14, 0.20, 0.26}`, `min_edge ∈ {3, 6, 10, 15, 20, 25}` with up to `max_bets_per_race` (default `3`, range `1..=10`) sorted by edge descending. Maximizes:
     ```text
     scale = max(stake_eur, 1.0) * sqrt(num_bets)
     obj   = (profit / scale) + 0.65 * signed_r2 - 0.35 * (ulcer_eur / scale) - 0.20 * (|profit - expected_profit| / scale)
     ```
     where `compute_equity_shape_metrics(bet_pls, stake_eur)` returns `(signed_r2 ∈ [-1, 1], ulcer_index_eur, max_dd_eur)`.
- Otherwise (no disjoint cal or `< 4` cal races): inherits thresholds/temp/market weight from the **same track** in `prev_params` (or default `(temp=1.0, wm=0.0, min_edge=6.0, min_prob=0.14, min_odds=2.0, max_odds=10.0, max_agg=28.0)`), keeping the newly trained neural weights and clamping `wm <= max_market_weight`.

### 7.4 Exact Algebraic Sum Invariant

For every fold and for the overall WFO result:
- Every `Country/Discipline` row (`segment_key = "COUNTRY|D"`) is computed **strictly by summing** its child track rows (`train_races`, `test_races`, `bets`, `wins`, `stake_total_eur`, `profit_eur`, `expected_profit_eur`, `brier_sum`, `ll_sum`, `prob_races`). Its `model_label` is `format!("Somma {trained_cnt}/{trk_cnt} ipp.")`. Its `equity_shape_score` and `max_drawdown_eur` are computed from the chronological `bet_pls` of bets placed at that country's tracks.
- Every `Fold` total (`bets`, `wins`, `profit_eur`, `expected_profit_eur`, `oos_brier`, `oos_log_loss`) equals the exact sum of its tracks.
- Overall totals (`daily_ledger`, `bet_outcomes`, `oos_brier_sum`, `oos_log_loss_sum`, `oos_races`) equal the exact sum of all tracks and all folds.

### 7.5 Compact Persistence & Controls

- **Historical folds (`strip_fold_track_weights`):** Sets `trk.neural_weights = None` on historical folds to keep SQLite JSON compact (~2–3 MB), while retaining `skip_weights` (12 floats), `linear_weights` (4 floats), `weight_hash`, `has_neural`, `model_label`, `fit_races`, `cal_shape_score`, and all calibrated thresholds.
- **`recommended_today_params`:** Retains full `neural_weights` for all trained tracks in the latest fold.
- **Pause / Resume / Stop:** `ippica_quant_run_wfo_controlled` checks `pause_flag` (80ms sleep loop emitting paused status) and `stop_flag` (exits cleanly) between tracks and epochs.
- **KPIs (`metrics.rs`):** Net Profit €, Expected Profit (EV) €, Delta (R−A) €, ROI Real/Expected %, Equity Shape (`R²`), Profit Factor (`gross_win / gross_loss`), Annualized Sharpe (`mean_daily / sd_daily * sqrt(365)`), Annualized Sortino (downside days `>= 2`), Max Drawdown € & %, Calmar (`net_profit / max_dd`), Win Rate %, Avg Winning Odds, Expectancy/Bet €, Max Win/Loss Streaks, OOS Brier Score, OOS LogLoss.

---

## 8. Chrome/Edge CDP Autobetting (`ippica_autobet`)

- **Browser Discovery (`snai_flow.rs`):** Checks standard Windows install paths for `chrome.exe` and `msedge.exe` (including `%LOCALAPPDATA%`).
- **Dedicated Profile & Reuse:** `%LOCALAPPDATA%\betting-ippica-bot\snai_browser_profile`. Stores CDP port in `cdp_port.txt` (prefers `9229`, otherwise binds an ephemeral localhost port) to reuse an already-open session. Writes diagnostic trace to `autobet_last.log`.
- **Zero-Dependency CDP Client (`ws_cdp.rs`):** Raw `std::net::TcpStream` HTTP/1.1 keep-alive GET client (`/json/version`) + RFC 6455 WebSocket client (handshake, masked client frames, fragmented/pong handling, session-scoped JSON-RPC calls).
- **OOPIF Iframe Attachment (`lib.rs`):** Enables `Target.setDiscoverTargets` and `Target.setAutoAttach { autoAttach: true, flatten: true }`. Finds/opens the `snai.it/ippica` page, inspects `Page.getFrameTree` for the betting iframe (`ippica` host), and matches the exact iframe execution context (**never** runs DOM JS in a `service_worker` or `worker`).
- **JS Injection Flow (`build_snai_injection_js`):**
  1. Dismisses cookie banner (`build_cookie_dismiss_js`).
  2. Waits up to 15s for `app-sidebar aside`.
  3. Expands country accordions and waits for `app-ippodromo-accordion-item`.
  4. Matches each selection by NFD-normalized track name (+ discipline hint), race number, horse name/saddle number, clicks the `Vincente` odd, and fills `stake_eur` (rounded `>= 1`) into `Biglietto`.
  5. Returns structured JSON `{ inserted_count, total_count, items[], message }`.
- **Strict Safety Boundary:** Never enters credentials, never clicks `Accedi`, and never clicks `Scommetti`. The GUI automatically excludes horses that already have an active (non-`Void`) bet in `ippica_real_bets.db`.

---

## 9. Native Desktop GUI (`ippica_gui`)

Global conventions:
- Dark theme (`eframe::Visuals::dark()` customized RGB surfaces). Initial window `1420 × 900`, min `960 × 620`.
- Date range separator is always **`" / "`** (never `".."`).
- All date inputs paired with `egui_extras::DatePickerButton`.
- All historical lists are scrollable with no artificial truncation.
- Top toolbar: date selector + picker, `Aggiorna Live`, `Sync Completo`, auto-refresh interval, live progress bar with `STOP`, status text.
- **All 5 tabs feature draggable horizontal splitters** (`v_splitter`) whose heights persist in egui temp data.

| Tab | Sections | Key Features |
|---|---|---|
| **1. Corse & Pronostici** (`tab_races.rs`) | 3 vertical | Mode toggle (`Presenti & Future` / `Tutte (date)`), **Country dropdown** (`snai.it` style, no Italy/Foreign binary toggle), discipline filter, `Solo corse con puntate modello`, search box, `Stake €`, `▶ Apri SNAI & Inserisci Puntate` (excludes active real bets), `Segna consigliate`, `Salva Puntate Reali`. Middle: selectable vertical race list with real-bet sum & quick-mark button. Bottom: full-width runners table with **`Modello: {model_used}` badge** (`SA12 Ippodromo` green, `Non addestrato` gray), `★ [PUNTA]`, horse history link modal, per-runner `▶ SNAI`, inline `Puntata Reale €` draft & quick-save. |
| **2. Puntate Reali** (`tab_real_bets.rs`) | 2 vertical | Independent real-bet KPIs, auto-settle button against `ippica.db`, manual bet entry form. Bottom: full list with status edit (`Pending`/`Won`/`Lost`/`Void`), payout override, and delete. |
| **3. Risultati vs Pronostici** (`tab_results.rs`) | 3 vertical | Daily group KPIs (Total, Trotto, Galoppo, Top-1%, Top-3%, Brier, ROI), comparison table of predicted favorite vs official winner. |
| **4. Archivio Storico** (`tab_archive.rs`) | 3 vertical | Custom `from` / `to` date pickers, `force_from_zero` toggle, backwards sync (`to` → `from`) + `STOP`, two-step armed full DB reset (preserves `ippica_real_bets.db`). Bottom: full scrollable table of synced days. |
| **5. Walk-Forward & Grafici** (`tab_wfo.rs`, `wfo_details.rs`, `charts.rs`) | 3 vertical | **Sec 1:** `1° giorno WFO`, `Backtest (gg)`, `Previsione (gg)`, `Stake €`, `Max Bet/Corsa`, model dropdown (`Rete Neurale GPU (SA12 per Ippodromo)` / `Griglia Lineare (CPU per Ippodromo)`), `Epoche NN`, `Max Mercato`, Country/Disc filters, `Solo Value`, Run / Apply to Today / Reset WFO / Pause-Resume / STOP, live progress bar, auto-saved `WfoUiSettings`, KPI cards (Real Profit, EV Profit, Delta, ROI R/A, Shape R², Profit Factor, Sharpe/Sortino, Max DD, Win Rate, Brier/LogLoss). **Sec 2:** Dynamic-height vector `egui::Painter` charts — Equity Curve (toggleable `EV` & `Puntate Reali` overlays) + secondary toggle (`Underwater Drawdown €` / `P&L per Fold €`), coordinated to active filter. **Sec 3 (horizontal draggable split):** Left = expandable stats tree (`Country/Disc` `"Somma X/Y ipp."` → `+` individual tracks). Right = **vertically stacked** Fold list (explicit `Layout::top_down` + `ui.vertical` inside `ScrollArea::both`). **Bidirectional filtering:** clicking a Country/Track filters right folds & charts; clicking a Fold (`#1`, `#2`, ...) filters left stats tree to `fold.segment_stats`. Per-fold `↻ BT` / `↻ Test` sync buttons, hover tooltip with weights/hash, expandable `+` panel showing batch weight card (12 color-coded `skip_weights` + hash + thresholds for single trained track; `"Non addestrato"` notice; or algebraic-sum note for Country/Unified), batch equity chart, track table, and full suggested bets table. |

---

## 10. CLI Reference, Build & Verification Checklist

### 10.1 CLI Subcommands (`src/cli.rs`)

Global flag: `--db <PATH>` (default `ippica.db`). Default subcommand (when omitted): `gui`.

| Command | Flags |
|---|---|
| `gui` | `--auto-refresh-mins <3>`, `--no-initial-sync`, hidden `--exit-after-frames <N>`, hidden `--tab <races\|real_bets\|results\|archive\|wfo>` |
| `run` | `--giorno <oggi>`, `--concurrency <10>`, `--delay-ms <40>`, `--quick`, `--refresh`, `--scope <italia\|esteri\|tutte>`, `--disciplina <tutte\|trotto\|galoppo>`, `--export-csv <PATH>`, `--export-json <PATH>` |
| `results` | `--concurrency <10>`, `--delay-ms <40>`, `--scope`, `--disciplina` |
| `archive` | `--years <5>`, `--days <N>`, `--from <YYYY-MM-DD>`, `--to <YYYY-MM-DD>`, `--reset`, `--concurrency <8>` |
| `wfo` | `--backtest-days <90>`, `--prediction-days <30>`, `--stake <10.0>`, `--scope`, `--disciplina`, `--apply`, `--only-value-bets <true>`, `--start-date <YYYY-MM-DD>`, `--linear`, `--nn-epochs <120>`, `--max-market-weight <0.70>`, `--max-bets-per-race <3>` |
| `report` | `--date <YYYY-MM-DD>`, `--scope`, `--disciplina`, `--ippodromo <NAME>`, `--export-csv`, `--export-json` |
| `stats` | *(prints DB table totals and evaluation stats)* |
| `reset` | *(wipes `ippica.db` + `VACUUM`; preserves `ippica_real_bets.db`)* |

### 10.2 Windows MSVC Build Commands

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cargo test --workspace
cargo build --release
```

Expected artifacts in `target\release\`: `betting-ippica-bot.exe` alongside `ippica_http.dll`, `ippica_parser.dll`, `ippica_storage.dll`, `ippica_quant.dll`, `ippica_autobet.dll`, and `ippica_gui.dll`.

### 10.3 Required Unit Test Matrix (52 Tests)

- **`ippica-autobet` (6):** `test_ws_accept_rfc6455_vector`, `test_ws_client_frame_masking`, `test_snai_injection_js_safety`, `test_cdp_captures_same_site_iframe_execution_context`, `test_cdp_captures_attached_iframe_session`, `test_http_get_keepalive_content_length`.
- **`ippica-contracts` (15):** `test_country_from_track_code`, `test_harville_and_devig`, `test_blend_residual_market_probs`, `test_apply_market_residual`, `test_equity_shape_metrics`, `test_windows_forward_from_first_day`, `test_neural_forward_monotonic`, `test_neural_attention_permutation_equivariant`, `test_segment_model_routing_and_multi_bets`, `test_track_model_routing_hierarchy` (asserts `"Non addestrato"` & 0 bets when missing from non-empty `track_models`), `test_real_bets_summary_metrics`, `test_parse_trotto_km_time`, `test_galoppo_margins_and_going`, `test_dates_and_bio`, `test_parse_it_numbers`.
- **`ippica-parser` (7):** `test_parse_statistiche`, `test_prestazioni_nfd_and_missing_euro`, `test_archive_foreign_and_empty_day`, `test_partenti_index_italia_and_foreign`, `test_risultati_payouts_and_rt_rule`, `test_parse_foreign_galoppo_runner_without_prestazioni_link`, `test_parse_meeting_partenti_runner_and_rt`.
- **`ippica-quant` (21):**
  - Metrics & predictor: `test_equity_and_metrics`, `test_predictor_normalizes_and_guards_odds`.
  - PIT causality: `test_pit_no_same_day_leakage`, `test_pit_galoppo_cumulative_margins_and_weight_delta`, `test_pit_ignores_post_race_rating_and_missing_gate`.
  - GPU NN: `test_attention_gradients_match_finite_diff`, `test_attention_gpu_matches_cpu`, `test_nn_training_reduces_loss`.
  - WFO: `test_wfo_reaches_today_window`, `test_wfo_pause_and_stop`, `test_wfo_strict_no_future_leakage`, `test_wfo_advances_to_future_dates_in_db`, `test_wfo_rejects_unadjusted_scratch_arbitrage_and_partial_odds`, `test_wfo_no_insample_threshold_fallback_on_nn_fit`, `test_wfo_respects_max_market_weight_cap`, `test_wfo_t2_aggio_weights_strictly_disjoint_and_favors_low_aggio`, `test_wfo_populates_fold_bet_details`, `test_wfo_separate_discipline_models_and_one_bet_per_race`, `test_wfo_separate_country_discipline_models_and_stats`, `test_wfo_allows_multiple_bets_per_race_and_shape_score`, `test_wfo_separate_track_models_distinct_weights_per_track_and_fold`.
- **`ippica-storage` (3):** `test_archive_dates_and_reset`, `test_wfo_settings_roundtrip`, `test_real_bets_independent_db_and_settlement`.

### 10.4 End-to-End Acceptance Verification

1. **Static Audit:** `0` undocumented functions (`undoc = 0`) and `0` lateral cross-references between sibling modules across all 6 DLL crates and the host binary (sibling type imports inside passive `ippica-contracts` are allowed).
2. **Build & Test:** `cargo test --workspace` → **52/52 passed, 0 warnings**; `cargo build --release` → exit `0`.
3. **GUI Smoke Tests:**
   ```powershell
   target\release\betting-ippica-bot.exe gui --tab wfo --exit-after-frames 5
   target\release\betting-ippica-bot.exe gui --tab races --exit-after-frames 5
   ```
   Both must exit with code `0`.
4. **Live GPU WFO Benchmark & SQLite Algebraic-Sum Check:**
   ```powershell
   target\release\betting-ippica-bot.exe wfo --start-date 2026-10-01 --backtest-days 30 --prediction-days 15 --nn-epochs 60 --max-bets-per-race 3 --apply
   ```
   Verify on the latest row of `wfo_runs.result_json`:
   - `segment_models == {}`, `neural_weights == None`, `neural_weights_trotto == None` in every fold and in `recommended_today_params`.
   - Every fold's `track_models` has `neural_weights == None` (stripped), `len(skip_weights) == 12`, and unique `weight_hash` values across tracks; `recommended_today_params.track_models` retains full `neural_weights`.
   - Exact algebraic equality: `sum(tracks) == country == fold == overall` for `bets`, `wins`, `profit_eur`, and `expected_profit_eur` (tolerance `< 1e-6`).
   - Every `segment_stats` / `segment_summaries` row carries `model_label` starting with `"Somma "`.
