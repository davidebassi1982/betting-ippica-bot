# `betting-ippica-bot` — Complete Rebuild Specification (v0.2 Upgraded)

> **Purpose:** This standalone engineering specification defines every architectural contract, data schema, scraping rule, 16D Point-In-Time feature formula, GPU compute shader, adaptive track-only Walk-Forward Optimization algorithm, CDP autobetting flow, GUI layout, CLI command, and verification criterion required to rebuild `betting-ippica-bot` from scratch in Rust with zero ambiguity.

---

## 1. Purpose & High-Level Requirements

`betting-ippica-bot` is a **Windows-first Rust 2021 modular desktop & CLI application** targeting **`https://ippica.snai.it/`** (Trotto and Galoppo, Italian and international meetings). It provides:

1. **Live & Historical Scraping:** Concurrent HTTP ingestion and HTML parsing of daily cards (`/partenti`), official results & payouts (`/risultati`, `/risultati/{YYYY-MM-DD}`), horse form/records (`/prestazioni/...`), and driver/jockey/trainer stats (`/statistiche/...`).
2. **Dual-Database SQLite Persistence:**
   - `ippica.db`: 11-table archive for meetings, races, entries, stats, predictions, sync status, WFO runs (including reliability calibration bins), and persisted model/UI settings.
   - `ippica_real_bets.db`: Physically separate database for real bets placed by the user, **never modified or wiped** by archive or WFO resets.
3. **Point-In-Time (PIT) 16D Feature Engineering & Live Predictor:** Strictly causal day-by-day features including pre-race market movement (`MktMv`), distance/going delta (`DistΔ`), driver-trainer pair synergy (`Combo`), and per-track gate/stall bias (`TrkBias`). Includes exact Harville place probabilities and Benter-style residual market blending.
4. **Adaptive GPU Neural Network & Track-Only Walk-Forward Optimization (WFO):**
   - **Adaptive complexity per track:** `Lin16` (15 active residual linear skip weights, `0..345` frozen at `0.0`) when `fit_races < 40`, and full **Race-Level 1-Head Residual Self-Attention** (`SA16`, `(N × 16) -> N`, `361` parameters) when `fit_races >= 40`.
   - **GPU Early Stopping:** Evaluates disjoint validation cross-entropy every 5 epochs (`patience = 4` checks), restoring the lowest-loss checkpoint.
   - **Strictly Track-Only Training:** One independent model per `(Country, Discipline, track_code)` per fold; zero global/country models, zero parent warm-start, zero fallback for untrained/abstaining tracks. Country/Discipline, Fold, and Unified metrics are strictly the **exact algebraic sum** of individual tracks.
   - **Risk & Quality Controls:** Track **Skill & Abstention Gate** (`"Astensione (Skill)"`), optional **Causal OOS Track Blacklist** (`"Blacklist OOS"` from strictly prior folds `< k`), **odds-scaled minimum edge** (`min_edge + slope * ln(odds)`), **`Win` / `Place` market support**, and **`Flat` / `Fractional Kelly` staking**.
5. **Chrome/Edge CDP Bet-Slip Prefilling:** Zero-dependency RFC 6455 WebSocket + CDP client launching a dedicated browser profile on `https://www.snai.it/ippica`, attaching to the OOPIF Angular iframe, selecting horses as `Vincente`, and prefilling the stake in `Biglietto`. **Never authenticates and never clicks submit.**
6. **Native Desktop GUI (`eframe`/`egui`):** Dark-themed 5-tab interface with draggable resizable splitters, dynamic-height vector charts (Equity Curve with EV & Real Bets overlays, Underwater Drawdown, Fold P&L, and **Calibration Reliability & EV-vs-Real ROI**), bidirectional Stats ↔ Fold filtering, inline real-bet logging, and pause/resume/stop controls.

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

### 2.2 Dependencies & Versions

| Crate | Dependencies |
|---|---|
| `betting-ippica-bot` | `ippica-contracts`, `libloading = "0.8"`, `clap = "4"` (`derive`), `anyhow = "1"`, `chrono = "0.4"` (`serde`), `serde = "1"` (`derive`), `serde_json = "1"`, `csv = "1.3"`, `comfy-table = "7"`, `tracing = "0.1"`, `tracing-subscriber = "0.3"` (`env-filter`, `fmt`) |
| `ippica-contracts` | `serde = "1"` (`derive`), `serde_json = "1"`, `regex = "1"`, `chrono = "0.4"` (`serde`), `anyhow = "1"` |
| `ippica-http` | `ippica-contracts`, `tokio = "1"` (`rt-multi-thread`, `sync`, `time`), `reqwest = "0.12"` (`default-features = false`, `native-tls`, `cookies`, `gzip`, `brotli`, `deflate`), `url = "2"`, `anyhow = "1"` |
| `ippica-parser` | `ippica-contracts`, `scraper = "0.22"`, `regex = "1"`, `url = "2"`, `anyhow = "1"` |
| `ippica-storage` | `ippica-contracts`, `rusqlite = "0.32"` (`bundled`), `serde = "1"`, `serde_json = "1"`, `chrono = "0.4"` (`serde`), `anyhow = "1"` |
| `ippica-quant` | `ippica-contracts`, `chrono = "0.4"` (`serde`), `serde = "1"`, `serde_json = "1"`, `anyhow = "1"`, `wgpu = "24"`, `bytemuck = "1"` (`derive`), `futures-lite = "2"` |
| `ippica-autobet` | `ippica-contracts`, `anyhow = "1"`, `serde = "1"`, `serde_json = "1"` (**zero external HTTP/WS crates**) |
| `ippica-gui` | `ippica-contracts`, `eframe = "0.31"`, `egui_extras = "0.31"` (`datepicker`), `chrono = "0.4"` (`serde`) |

*(Subcrates hosting unit tests declare `crate-type = ["cdylib", "rlib"]` so `cargo test --workspace` runs directly.)*

### 2.3 Structural & Quality Rules

- **Zero cross-references between sibling modules** across all 6 DLL crates and the host binary (`lib.rs`/`main.rs` act as sole hub-and-spoke dispatchers). Sibling type imports inside passive `ippica-contracts` are allowed.
- **Full doc-comments:** Every `fn` carries `/// ...` (`undoc = 0`).
- **Cohesive modules:** Aim around ~300 lines per module where practical.
- **Dynamic loading only:** `betting-ippica-bot.exe` links only `ippica-contracts` and loads all 6 DLLs at runtime from the executable directory via `libloading`.

### 2.4 C-ABI JSON FFI Protocol (`ippica-contracts/src/ffi.rs`)

Each DLL allocates and frees its own heap memory via:

```rust
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FfiBuffer { pub ptr: *mut u8, pub len: usize, pub cap: usize }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FfiEnvelope<T> { pub ok: bool, pub data: Option<T>, pub error: Option<String> }
```

- Helpers: `pack_ffi_result`, `unpack_ffi_input`, `read_ffi_buffer`, `free_ffi_buffer`.
- Controlled WFO callback: `WfoControlFfi { pause_flag: *const AtomicBool, stop_flag: *const AtomicBool, on_progress: Option<WfoProgressCallback>, user_data: *mut c_void }`.
- GUI bridge: `GuiHostBridge { cmd_tx, evt_rx, config: GuiLaunchConfig, pause_flag: Arc<AtomicBool>, stop_flag: Arc<AtomicBool> }`.
- All orchestration logic runs against `pub trait BackendDllApi: Send + Sync`.

### 2.5 Exported C Symbols per DLL

| DLL | Exported Symbols |
|---|---|
| `ippica_http.dll` | `ippica_http_fetch_batch`, `ippica_http_free` |
| `ippica_parser.dll` | `ippica_parser_partenti_index`, `ippica_parser_meeting_partenti`, `ippica_parser_risultati_index`, `ippica_parser_meeting_risultati`, `ippica_parser_prestazioni`, `ippica_parser_statistiche`, `ippica_parser_free` |
| `ippica_storage.dll` | `ippica_storage_call`, `ippica_storage_free` |
| `ippica_quant.dll` | `ippica_quant_predict_races`, `ippica_quant_evaluate_day`, `ippica_quant_run_wfo`, `ippica_quant_run_wfo_controlled`, `ippica_quant_free` |
| `ippica_autobet.dll` | `ippica_autobet_launch_snai`, `ippica_autobet_free` |
| `ippica_gui.dll` | `ippica_gui_run(bridge_ptr: *mut c_void) -> i32` |

---

## 3. Data Acquisition & HTML Parsing (`ippica_http`, `ippica_parser`)

### 3.1 HTTP Client (`crates/ippica-http/src/client.rs`)

- Base URL: `https://ippica.snai.it`.
- Singleton 4-worker Tokio runtime and singleton `reqwest::Client` (`cookie_store(true)`, gzip/brotli/deflate, `timeout = 25s`, `connect_timeout = 12s`, max `6` redirects, desktop Chrome `User-Agent`, `Accept-Language: it-IT,it;q=0.9,en-US;q=0.8,en;q=0.7`).
- `execute_batch`: `Arc<Semaphore::new(concurrency.max(1))>`, initial `delay_ms`, 3 retries with `[400, 1200, 3000]` ms backoff on network error / HTTP `429` / `5xx`, preserves URL order.

### 3.2 SNAI Endpoints & Parsing Rules (`crates/ippica-parser`)

- Endpoints: `/partenti` (`oggi`, `domani`, `dichiarati`), `/risultati`, `/risultati/{YYYY-MM-DD}`, meeting detail pages, horse `/prestazioni/...`, person `/statistiche/...`.
- **Disciplines:** `Discipline::Trotto` (`"T"` / `"TR"`) and `Discipline::Galoppo` (`"G"` / `"GL"`).
- **Country mapping (`country_from_track_code`):** If `!is_foreign` → `"ITALIA"`; else uppercase 2-char prefix: `IT`→ITALIA, `FR|YA`→FRANCIA, `UK|GB|WA`→REGNO UNITO, `IE`→IRLANDA, `US`→STATI UNITI, `SE`→SVEZIA, `DE`→GERMANIA, `AU`→AUSTRALIA, `NZ`→NUOVA ZELANDA, `ZA|SA`→SUDAFRICA, `ES`→SPAGNA, `KR`→COREA DEL SUD, `MY`→MALESIA, `NO`→NORVEGIA, `FI`→FINLANDIA, `DK`→DANIMARCA, `BE`→BELGIO, `NL`→PAESI BASSI, `CH`→SVIZZERA, `AT`→AUSTRIA, `CA`→CANADA, `AR`→ARGENTINA, `CL`→CILE, `UY`→URUGUAY, `BR`→BRASILE, `JP`→GIAPPONE, `HK`→HONG KONG, `AE`→EMIRATI ARABI, `PL`→POLONIA, `_`→ALTRO.
- **Parsing details:** Handles Italian comma decimals, dot thousands, missing euro values, NFD normalization, scratched (`RT`/`RIT`) flags, Trotto km-time (`parse_trotto_km_time_sec`), Galoppo margins (`parse_galoppo_margin_lengths`), official payouts (`win_payout_eur`, `place_payouts_text`, `exacta_payout_eur`, `trio_payout_eur`), runner `actual_tote_odds` and `actual_place_payout_eur`, and foreign runners without `/prestazioni/` links.

### 3.3 Sync Workflows (`src/orchestrator.rs`)

- **`sync_results_fast`:** Updates `oggi`, `domani`, `dichiarati` cards/odds + today's results + `sync_race_metadata`.
- **`sync_live_day`:** Full card + horse `/prestazioni/` + person `/statistiche/` (skipping fresh entries unless `refresh = true`, skipped if `quick = true`) + results.
- **`sync_archive`:** Queries unsynced dates and **walks backwards from `to_date` down to `from_date`**. Interruptible via `stop_flag: AtomicBool`; logs status per day in `archive_sync_days`.

---

## 4. Dual-Database SQLite Persistence (`ippica_storage`)

### 4.1 Dispatcher Operations (`ippica_storage_call`)

Holds two singleton `Mutex<Option<Connection>>` slots (`ippica.db` and `ippica_real_bets.db` in the same folder):
- **Lifecycle/config:** `open`, `reset_database`, `reset_wfo`, `save_model_params`, `load_model_params`, `save_wfo_settings`, `load_wfo_settings`.
- **Real bets:** `save_real_bets`, `list_real_bets`, `update_real_bet_status`, `delete_real_bet`, `settle_real_bets`.
- **Writes:** `upsert_meeting`, `upsert_race_and_entries`, `upsert_race_result`, `sync_race_metadata`, `save_race_predictions`, `upsert_horse_prestazioni`, `upsert_person_stats`, `mark_archive_day`, `save_wfo_run`.
- **Reads:** `is_horse_fresh`, `is_person_fresh`, `available_dates`, `latest_race_date`, `count_meetings_for_date`, `load_race_contexts`, `load_upcoming_race_contexts`, `load_horse_recent_performances`, `stats_summary`, `get_unsynced_archive_dates`, `get_archive_overview`, `load_historical_races`, `list_wfo_runs`, `load_latest_wfo_result`.

### 4.2 Main Database (`ippica.db`)

Pragmas: `WAL`, `foreign_keys = ON`, `synchronous = NORMAL`, `busy_timeout = 10s`.

Tables (11 total): `meetings`, `races`, `horses`, `race_entries`, `horse_stat_breakdowns`, `horse_performances`, `person_stats`, `race_predictions`, `archive_sync_days`, `wfo_runs`, `model_configs`, plus idempotent `ensure_column` migrations and indexes (`idx_races_date`, `idx_races_completed`, `idx_entries_race`, `idx_perf_horse_date`, `idx_person_lookup`).

Key `load_historical_races` columns added for upgraded PIT & Place features:
- From `races`: `id, meeting_date, track_code, track_name, discipline, is_foreign, race_number, prize_eur, distance_m, track_type, going, win_payout_eur`.
- From `race_entries`: `horse_id, horse_name, saddle_number, draw_stall, is_scratched, entry_distance_m, weight_kg, rating_current, odds_current, odds_opening, actual_tote_odds, actual_place_payout_eur, actual_finish_pos, actual_time_or_margin, driver_jockey_slug/name, trainer_slug/name, recent_form_code, age, sex, equipment`.

**Reset isolation:** `reset_database` wipes all 11 tables in `ippica.db` + `VACUUM`. `reset_wfo_state` wipes `wfo_runs` + `'active_today'` / `'wfo_ui_settings'` in `model_configs`. **Neither ever touches `ippica_real_bets.db`.**

**Persisted `WfoUiSettings` fields:** `backtest_window_days`, `prediction_window_days`, `stake_eur`, `nn_epochs`, `start_date`, `model_kind`, `scope`, `country`, `discipline`, `only_value_bets`, `show_ev_line`, `max_market_weight` (`0.85` default, clamped `0.0..=0.98`), `max_bets_per_race` (`3` default), `bet_market` (`Win` | `Place`), `staking_mode` (`Flat` | `FractionalKelly`), `kelly_fraction` (`0.15` default), `edge_odds_slope` (`4.0` default), `enable_skill_gate` (`true` default), `enable_causal_blacklist` (`false` default).

### 4.3 Real Bets Database (`ippica_real_bets.db`)

Table `real_bets`: `id`, `created_at`, `race_db_id`, `race_date`, `track_code`, `track_name`, `country`, `discipline`, `race_number`, `horse_id`, `horse_name`, `saddle_number`, `model_prob_win`, `model_edge_pct`, `odds_played`, `stake_eur`, `status` (`pending|won|lost|void`), `payout_eur`, `net_profit_eur`, `expected_profit_eur`, `notes`, `settled_at`. Indexed on `race_date` and `status`. Automatically settled against official `ippica.db` results via `settle_pending_from_main_db`.

---

## 5. Point-In-Time (PIT) 16D Features & Live Predictor

### 5.1 Strict Chronological Causality (`pit_history.rs`)

For every day `d` in chronological order:
1. **Pass 1 (Read-only feature extraction):** Compute 16D feature vectors using exclusively cumulative state from days strictly `< d`.
2. **Pass 2 (End-of-day state update):** Update `horses`, `drivers`, `trainers`, `combos` (`(driver, trainer)` pairs), `track_gates` (`(track_code, disc, bucket)`), and `track_totals` (`(track_code, disc)`) with day `d`'s outcomes.

Constants: `HIST_LEN = 8`, `DECAY = 0.78`, `NN_INPUT_DIM = 16`. `z_scores` clamps to `[-2.8, 2.8]`; `smoothed_rate(s, n, p0, w) = (s + w * p0) / (n + w)`.

### 5.2 Complete 16D Feature Vector (`NN_FEATURE_NAMES`)

| Idx | Name | Norm | Formula (Trotto / Galoppo) |
|---|---|---|---|
| `0` | `Vel` | `z_scores` | Trotto: exp-decayed `1000 / km_time_sec`. Galoppo: `-(1 + cum_lengths.clamp(0, 25)).ln()` (NP penalized `+5` lengths clamped `[12, 25]`). |
| `1` | `PesoC` | Raw | Trotto: `(-(entry_dist - min_dist) / 20).clamp(-2.8, 0)`. Galoppo: `(-(wt - race_mean_wt) / 4).clamp(-2.8, 2.8)`. |
| `2` | `PesoΔ` | Raw | Trotto: `0.0`. Galoppo: `(-(wt - hist_avg_wt) / 4).clamp(-2.8, 2.8)`. |
| `3` | `Terr` | Raw | `encode_going_score(race.going, race.track_type)` *(race-invariant constant; `w_skip[3]` is frozen during training)*. |
| `4` | `Form` | `z_scores` | `0.65 * recent_form + 0.35 * (2.5 * hist_wr)` (`parse_short_form` fallback only if `odds_pre_race.is_some()`). |
| `5` | `Clas` | `z_scores` | `prize_delta +` (Trotto: `2 * hist_wr`; Galoppo: `0.05 * (pit_rating - mean_rt)` with pre-race guard). |
| `6` | `Conn` | `z_scores` | `0.65 * driver_rate + 0.35 * trainer_rate` (`0.6*win_sr + 0.4*place_sr`, default `0.19`). |
| `7` | `Apt` | `z_scores` | Track win rate smoothed `(0.11, 5.0)` + static gate/stall bias (**requires `>= 90%` coverage**, else `0.0`). |
| `8` | `Rip` | Raw | `encode_layoff_score(days)`: `<=5:-0.4, <=28:+0.6, <=60:+0.1, <=120:-0.5, >120:-1.0, None:0.0`. |
| `9` | `Mom` | `z_scores` | `last_score - mean(prev_scores)` when `>= 2` prior runs, else `0.0`. |
| `10` | `JSw` | `z_scores` | `cur_driver_rate - prev_driver_rate` on driver switch, else `0.0`. |
| `11` | `Prof` | `z_scores` | Trotto: `-1.5 * rp_rate - 0.08 * |age - 5| + sex_b`. Galoppo: `eq_bonus (+0.35 first headgear P/C/L, +0.10 non-empty) - 0.08 * |age - 4| + sex_b`. |
| `12` | `MktMv` | Raw | `ln(odds_opening / odds_pre_race).clamp(-2.0, 2.0)` if both `> 1.0`, else `0.0` (pre-race steam/drift). |
| `13` | `DistΔ` | `z_scores` | `-(|cur_dist - avg_dist| / 400).clamp(0, 2.5) - 0.30 * |cur_going - avg_going|`. |
| `14` | `Combo` | `z_scores` | Historical `(driver_key, trainer_key)` pair `PersonStats::quality_rate`, default `0.19`. |
| `15` | `TrkBias` | `z_scores` | Learned per-track gate/stall bucket win rate (`1..=4`, `5..=8`, `9+`) minus track base win rate (`sr(..., 10.0)`), active only when `track_totals >= 10` AND race gate coverage `>= 90%`. |

### 5.3 Market Quality Guards, De-vig & Harville

- `de_vig_odds(odds, 0.90)`: rejects races with `< 90%` valid odds (`> 1.0`).
- `usable_race_market`: requires `>= 2` active runners, `>= 90%` coverage, `sum_inv >= 1.08` (archive fallback), `>= 1.17` (archive fallback with scratched runner and no `win_payout_eur`), or `>= 1.02` (pre-race odds).
- `apply_market_residual(res_logits, p_mkt, alpha)`: `softmax(ln(p_mkt) + alpha * (r - mean(r)), 1.0)` with `alpha = (1 - w_mkt) * temp`.
- `harville_place_probabilities(win_probs, k)`: exact top-`k` probabilities (`k = 1` for `n <= 3`, `k = 2` for `n <= 7`, `k = 3` for `n >= 8`).

### 5.4 Live Predictor (`predictor.rs`)

Matches the 16D layout (`MktMv` from `odds_opening/odds_current`, `DistΔ` from `prev_perfs`, `Combo` and `TrkBias` neutral `0.0` on single-race context without full historical tables). Routes exclusively via `params.effective_for_race`.

---

## 6. Adaptive GPU Neural Network (`crates/ippica-quant/src/gpu_nn.rs`)

### 6.1 Architecture: `SA16` (361 params) & Adaptive `Lin16` (15 DOF)

Permutation-equivariant **Race-Level 1-Head Residual Self-Attention** (`(N × 16) -> N`, `d_model = 8`, `NN_PARAM_COUNT = 361`, `MAX_RUNNERS_PER_RACE = 40`, `MAX_GPU_RACES = 40_000`):

| Slice | Size | Symbol | Notes |
|---|---|---|---|
| `0..128` | `128` | `W_enc` | `(8 × 16)` SiLU encoder (frozen in `Lin16`) |
| `128..136` | `8` | `b_enc` | Encoder bias (no L2; frozen in `Lin16`) |
| `136..200` | `64` | `W_Q` | `(8 × 8)` query projection (frozen in `Lin16`) |
| `200..264` | `64` | `W_K` | `(8 × 8)` key projection (frozen in `Lin16`) |
| `264..328` | `64` | `W_V` | `(8 × 8)` value projection (frozen in `Lin16`) |
| `328..336` | `8` | `w_out_h` | Head on `h_i` (frozen in `Lin16`) |
| `336..344` | `8` | `w_out_c` | Head on `ctx_i` (frozen in `Lin16`) |
| `344..345` | `1` | `b_out` | Always frozen (race-invariant) |
| `345..361` | `16` | `w_skip` | Direct linear skip weights (`w_skip[3]` for `Terr` always frozen) |

- **Initializers:**
  - `NeuralWeights::init_deterministic()`: sine-based initialization + skip priors `[0.04, 0.02, 0.01, 0.0, 0.04, 0.03, 0.03, 0.02, 0.02, 0.02, 0.02, 0.02, 0.04, 0.02, 0.02, 0.02]`.
  - `NeuralWeights::init_linear_only()`: sets `0..345` to `0.0` and `w_skip` to `0.02` (`w_skip[3] = 0.0`).
- **Residual anchor:** `total_logit_i = r_i + clamp(ln(p_mkt_i) - mean(ln(p_mkt)), -6.0, 6.0)`.
- **Adaptive L2 decay:**
  ```rust
  fn adaptive_l2_decay(num_races: usize) -> f32 {
      (0.015 * (1500.0 / num_races.max(20) as f32).sqrt()).clamp(0.015, 0.15)
  }
  ```

### 6.2 WGSL Compute Pipeline, `mode_flags` & Early Stopping

- **Uniform `GpuTrainParams` (32 bytes, 16-byte aligned):** `{ num_races: u32, step: u32, lr: f32, l2: f32, mode_flags: u32, _p0: u32, _p1: u32, _p2: u32 }`.
- Two `@compute @workgroup_size(64)` entry points: `grad_race` (exact analytical forward/backward per race) and `reduce_adam` (Adam `β₁=0.9, β₂=0.999, ε=1e-8`, grad clip `[-5, 5]`; skips `B_OUT_OFF`, `SKIP_OFF + 3`, and when `mode_flags == 1` skips all `p < SKIP_OFF`).
- **`train_neural_network_ex(..., val_data: Option<ValDataset>, init_weights, linear_only, epochs, lr, on_epoch)`:**
  - Every 5 epochs (and final epoch), reads `theta` back from GPU and evaluates mean residual cross-entropy on the disjoint validation slice (`eval_val_ce`).
  - Tracks `(best_val_loss, best_theta)` and stops early after **`patience = 4`** consecutive checks without improvement (`>= 1e-4`), returning `best_theta`.
- **CPU fallback (`train_cpu_fallback`):** Identical math, `linear_only` masking, and Early Stopping.
- **Fingerprinting:** 64-bit FNV-1a (`neural_weights_fingerprint`) + `NeuralWeights::skip_weights(&self)` (16 floats).

---

## 7. Track-Only Walk-Forward Optimization Engine (`wfo.rs`, `metrics.rs`)

### 7.1 Rolling Forward Windows & Disjoint Causality

- Advances forward from `start_date` by `prediction_window_days` until covering `max(today_date, max_race_date_in_db)` (handles future scheduled dates in DB).
- **`t-2` aggio weighting:** Exclusively from `[train_start - backtest_days ..= train_start - 1]`; weight `(global_aggio / eff_aggio.max(0.05)).clamp(0.25, 2.50)` normalized to `Σ weight == num_races`.
- **Disjoint chronological train split:** First ~75% days → `fit_idx`, last ~25% days → `cal_idx` (requires `>= 4` distinct days and `>= 12` races; never falls back to in-sample threshold fitting).

### 7.2 Single-Level Track-Only Training (Zero Hierarchy)

- `neural_weights = None`, `neural_weights_trotto = None`, `segment_models = {}` in **every** fold and in `recommended_today_params`.
- Trains **only** per `track_segment_key(country, disc, track_code)` with **`init_weights = None`** (zero warm-start).
- Eligibility: `NeuralGpu` requires `>= 5` valid `fit_idx` races (`linear_only = fit_cnt < 40` → `"Lin16 Ippodromo"` or `"SA16 Ippodromo"`); `LinearGrid` requires `>= 3` (`"Lin. Ippodromo"`).
- `cal_by_trk` (`>= 4` disjoint races) is passed to `train_nn` as `val_data` for GPU Early Stopping.

### 7.3 Market-First Calibration, Skill Gate & Causal Blacklist

1. **Temperature & Market Weight (`calibrate_temp_and_market_cached`):**
   - `temp ∈ {0.25, 0.45, 0.70, 0.90, 1.15, 1.50}`, `wm ∈ {0.0, 0.20, 0.40, 0.60, 0.75, 0.85, 0.92, 0.96, 0.98} ∩ [0, max_market_weight]` (up to `0.98`).
   - Minimizes `(ll/w_sum) + 0.5*(brier/w_sum) + 0.002*((temp - ref)^2 + (wm - ref)^2)`. **Does NOT force bets when the market beats the model.**
   - Returns `(params, cal_ll, market_ll)`.
2. **Odds-Scaled Threshold Grid (`optimize_thresholds_cached`):**
   - Requires `edge >= min_edge + edge_odds_slope * ln(odds)` (`edge_odds_slope` default `4.0`).
   - Evaluates `max_bets_per_race` (default `3`, `1..=10`) with shape-aware objective `norm_prof + 0.65*signed_r2 - 0.35*norm_ulcer - 0.20*ev_gap` (`min_bets = 3`).
3. **Track Skill & Abstention Gate (`enable_skill_gate`, default `true`):**
   - Track passes **only if** `has_disjoint_cal && cal_count >= 4 && cal_ll < market_ll && cal_bets >= 3 && cal_profit > 0.0 && cal_shape_r2 > 0.0`.
   - Failing tracks stay stored in `track_models` with `skill_passed = false`, `cal_ll_gain = market_ll - cal_ll`, and `model_label = "Astensione (Skill)"` (retaining their 16 `skip_weights` and hash for inspection, **0 bets emitted**).
4. **Causal OOS Track Blacklist (`enable_causal_blacklist`, default `false`):**
   - After each fold finishes, accumulates `(bets, stake_total_eur, profit_eur)` per track strictly from prior folds `< pos`.
   - On subsequent folds, tracks with `prior_bets >= 10 && prior_roi_pct < -15.0` are overridden to `skill_passed = false`, `model_label = "Blacklist OOS"`.
5. **Exclusive Routing (`ModelParams::resolve_track_model`):**
   - Returns `None` if a track is missing or `!skill_passed` (zero fallback to country/discipline). `effective_for_race` preserves the exact abstention/blacklist label for UI badges.

### 7.4 Markets, Staking, Calibration Bins & Exact Algebraic Sums

- **Markets (`BetMarketKind`):**
  - `Win`: uses `prob_win_final` and pre-race/tote win odds.
  - `Place`: uses `harville_place_probabilities(&pf, slots)`, pre-race estimated place odds `(1 / (p_mkt_place * 1.18)).clamp(1.05, 15.0)` (zero leakage during selection), and settles winners (`pos <= slots`) with `actual_place_payout_eur` if present else estimated place odds.
- **Staking (`StakingMode`):**
  - `Flat`: constant `cfg.stake_eur`.
  - `FractionalKelly`: `bankroll = (1000.0 + cum_real_profit).max(100.0)`, `f_k = ((p*q - 1) / max(q - 1, 0.05)).clamp(0, 0.25)`, `stake = round_to_0.50(bankroll * kelly_fraction * f_k).clamp(1.0, stake_eur * 3.0)`.
- **Calibration Bins (`Vec<CalibrationBin>`, 10 bins `0..10%` .. `90..100%`):** Accumulates all scored active runners (`count`, `avg_pred_prob`, `actual_win_rate`) and all placed bets (`bet_count`, `avg_ev_roi_pct`, `actual_roi_pct`) across OOS folds.
- **Exact Algebraic Sum Invariant:** `Country/Discipline` (`"Somma X/Y ipp."`), `Fold`, and `Overall` match the exact sum of child tracks across `bets`, `wins`, `stake_total_eur`, `profit_eur`, and `expected_profit_eur`.
- **Compact Storage:** `strip_fold_track_weights` drops full `neural_weights` on historical folds while keeping 16 `skip_weights`, 4 `linear_weights`, `weight_hash`, `skill_passed`, `cal_ll_gain`, and thresholds. `recommended_today_params` retains full `neural_weights`.

---

## 8. Chrome/Edge CDP Autobetting (`ippica_autobet`)

- Discovers local Chrome or Edge; stores dedicated profile at `%LOCALAPPDATA%\betting-ippica-bot\snai_browser_profile`, CDP port in `cdp_port.txt` (prefers `9229`), and trace log in `autobet_last.log`.
- Zero-dependency `TcpStream` HTTP/1.1 + RFC 6455 WebSocket client (`ws_cdp.rs`).
- Uses `Target.setDiscoverTargets`, `Target.setAutoAttach { autoAttach: true, flatten: true }`, and `Page.getFrameTree` to match the OOPIF `ippica` Angular iframe execution context (never executes in service workers).
- Dismisses cookie banner, expands country accordions, matches track/race/horse, selects `Vincente`, fills rounded stake in `Biglietto`. **Never authenticates, never clicks submit, and excludes active bets already saved in `ippica_real_bets.db`.**

---

## 9. Native Desktop GUI (`ippica_gui`)

Conventions: dark RGB theme (`1420×900`, min `960×620`), `" / "` date separator (never `".."`), `DatePickerButton`, scrollable full lists, draggable horizontal splitters (`v_splitter`) in **all 5 tabs**.

| Tab | Sections | Features |
|---|---|---|
| **1. Corse & Pronostici** | 3 vertical | `Presenti & Future` / `Tutte (date)`, Country dropdown, Discipline filter, Value toggle, search, `Stake €`, `▶ Apri SNAI & Inserisci Puntate`, `Segna consigliate`, `Salva Puntate Reali`. Middle: selectable race list. Bottom: runners table with **`Modello` badge** (`SA16`/`Lin16` green, `Astensione`/`Blacklist` amber, `Non addestrato` gray), inline real-bet stake & quick-save, horse history modal. |
| **2. Puntate Reali** | 2 vertical | Real KPIs, auto-settle vs `ippica.db`, manual bet form, status/payout edit & delete. |
| **3. Risultati vs Pronostici** | 3 vertical | Group KPIs (Total, Trotto, Galoppo, Top-1/3%, Brier, ROI), predicted vs winner comparison table. |
| **4. Archivio Storico** | 3 vertical | Custom `from` / `to` pickers, `force_from_zero`, backwards sync + `STOP`, two-step DB reset (preserves `ippica_real_bets.db`), full day log table. |
| **5. Walk-Forward & Grafici** | 3 vertical | **Sec 1:** Controls including `Backtest`, `Previsione`, `Stake €`, `Max Bet/Corsa`, `Modello` (`SA16/Lin16 per Ippodromo`), `Epoche NN`, `Max Mercato` (`0.0..=0.98`), `Mercato` (`Vincente`/`Piazzato`), `Staking` (`Fisso`/`Kelly`), `Kelly`, `Slope Q`, `Gate Skill`, `Blacklist OOS`, Run/Apply/Reset/Pause/STOP, progress bar, KPI cards. **Sec 2:** Dynamic-height vector charts — Equity Curve (toggleable `EV` & `Puntate Reali` overlays) + secondary selector: `Underwater Drawdown €` | `P&L per Fold €` | **`Calibrazione (Prob & EV)`** (Reliability curve + EV vs Real ROI bars). **Sec 3 (horizontal split):** Left expandable `Country/Disc → Track` stats tree ↔ Right **vertically stacked** Fold list with bidirectional filtering, `↻ BT`/`↻ Test`, hover tooltip (16 weights, `ΔLL`, gate status), expandable `+` batch card showing 2×8 color-coded `skip_weights`, batch equity chart, track table, and suggested bets table. |

---

## 10. CLI Reference, Build & Verification Checklist

### 10.1 CLI Subcommands (`src/cli.rs`)

Global flag: `--db <PATH>` (default `ippica.db`). Default subcommand: `gui`.

| Command | Flags |
|---|---|
| `gui` | `--auto-refresh-mins <3>`, `--no-initial-sync`, hidden `--exit-after-frames <N>`, hidden `--tab <races\|real_bets\|results\|archive\|wfo>` |
| `run` | `--giorno <oggi>`, `--concurrency <10>`, `--delay-ms <40>`, `--quick`, `--refresh`, `--scope`, `--disciplina`, `--export-csv`, `--export-json` |
| `results` | `--concurrency <10>`, `--delay-ms <40>`, `--scope`, `--disciplina` |
| `archive` | `--years <5>`, `--days <N>`, `--from`, `--to`, `--reset`, `--concurrency <8>` |
| `wfo` | `--backtest-days <90>`, `--prediction-days <30>`, `--stake <10.0>`, `--scope`, `--disciplina`, `--apply`, `--only-value-bets <true>`, `--start-date`, `--linear`, `--nn-epochs <120>`, `--max-market-weight <0.85>`, `--max-bets-per-race <3>`, `--market <win\|place>`, `--staking <flat\|kelly>`, `--kelly-fraction <0.15>`, `--edge-odds-slope <4.0>`, `--no-skill-gate`, `--causal-blacklist` |
| `report` | `--date`, `--scope`, `--disciplina`, `--ippodromo`, `--export-csv`, `--export-json` |
| `stats` / `reset` | Prints DB totals / wipes `ippica.db` (preserves `ippica_real_bets.db`) |

### 10.2 Windows MSVC Build

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cargo test --workspace
cargo build --release
```

### 10.3 Complete Unit Test Matrix (56 Tests)

- **`ippica-autobet` (6):** `test_ws_accept_rfc6455_vector`, `test_ws_client_frame_masking`, `test_snai_injection_js_safety`, `test_cdp_captures_same_site_iframe_execution_context`, `test_cdp_captures_attached_iframe_session`, `test_http_get_keepalive_content_length`.
- **`ippica-contracts` (15):** `test_country_from_track_code`, `test_harville_and_devig`, `test_blend_residual_market_probs`, `test_apply_market_residual`, `test_equity_shape_metrics`, `test_windows_forward_from_first_day`, `test_neural_forward_monotonic`, `test_neural_attention_permutation_equivariant`, `test_segment_model_routing_and_multi_bets`, `test_track_model_routing_hierarchy`, `test_real_bets_summary_metrics`, `test_parse_trotto_km_time`, `test_galoppo_margins_and_going`, `test_dates_and_bio`, `test_parse_it_numbers`.
- **`ippica-parser` (7):** `test_parse_statistiche`, `test_prestazioni_nfd_and_missing_euro`, `test_archive_foreign_and_empty_day`, `test_partenti_index_italia_and_foreign`, `test_risultati_payouts_and_rt_rule`, `test_parse_foreign_galoppo_runner_without_prestazioni_link`, `test_parse_meeting_partenti_runner_and_rt`.
- **`ippica-quant` (25):**
  - Metrics & predictor: `test_equity_and_metrics`, `test_predictor_normalizes_and_guards_odds`.
  - PIT 16D causality: `test_pit_no_same_day_leakage`, `test_pit_galoppo_cumulative_margins_and_weight_delta`, `test_pit_ignores_post_race_rating_and_missing_gate`.
  - GPU NN: `test_attention_gradients_match_finite_diff`, `test_attention_gpu_matches_cpu`, `test_nn_training_reduces_loss`, `test_early_stopping_and_linear_only_mode`.
  - WFO: `test_wfo_reaches_today_window`, `test_wfo_pause_and_stop`, `test_wfo_strict_no_future_leakage`, `test_wfo_advances_to_future_dates_in_db`, `test_wfo_rejects_unadjusted_scratch_arbitrage_and_partial_odds`, `test_wfo_no_insample_threshold_fallback_on_nn_fit`, `test_wfo_respects_max_market_weight_cap`, `test_wfo_t2_aggio_weights_strictly_disjoint_and_favors_low_aggio`, `test_wfo_populates_fold_bet_details`, `test_wfo_separate_discipline_models_and_one_bet_per_race`, `test_wfo_separate_country_discipline_models_and_stats`, `test_wfo_allows_multiple_bets_per_race_and_shape_score`, `test_wfo_separate_track_models_distinct_weights_per_track_and_fold`, `test_wfo_skill_gate_abstains_on_negative_cal`, `test_wfo_causal_blacklist_blocks_only_future_folds`, `test_wfo_fractional_kelly_and_place_market_and_calibration_bins`.
- **`ippica-storage` (3):** `test_archive_dates_and_reset`, `test_wfo_settings_roundtrip`, `test_real_bets_independent_db_and_settlement`.

### 10.4 Acceptance Verification Checklist

1. **Static Audit:** `badXref = 0`, `undoc = 0` across all DLLs and host binary.
2. **Build & Test:** `cargo test --workspace` → **56/56 passed, 0 warnings**; `cargo build --release` → exit `0`.
3. **GUI Smoke Tests:** `gui --tab wfo --exit-after-frames 5` and `gui --tab races --exit-after-frames 5` → exit `0`.
4. **Live GPU WFO Benchmark & SQLite Check:** Verify `segment_models == {}`, `neural_weights == None`, `len(skip_weights) == 16`, `calibration_bins.len() == 10`, adaptive labels (`SA16 Ippodromo` / `Lin16 Ippodromo` / `Astensione (Skill)` / `Blacklist OOS`), and exact equality `sum(tracks) == country == fold == total` for `bets`, `wins`, `stake_total_eur`, `profit_eur`, and `expected_profit_eur`.
