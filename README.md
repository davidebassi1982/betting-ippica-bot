# betting-ippica-bot

Software in **Rust** con **interfaccia grafica desktop (`eframe`/`egui`)** e modalità CLI per analizzare **tutte le corse della giornata (Italia + Estero, Trotto e Galoppo)** su **https://ippica.snai.it/**, archiviarle in un database **SQLite** locale (`ippica.db`), calcolare le **probabilità di vittoria e piazzamento** per ogni cavallo e **tenere aggiornati i risultati reali del giorno rispetto ai pronostici**.

## Requisiti

- Rust / Cargo (`cargo build --release`)
- Su Windows con toolchain MSVC (`x86_64-pc-windows-msvc`), se `link.exe` non è nel `PATH`, eseguire `cargo build --release` da *Developer PowerShell for VS* oppure dopo aver invocato `vcvars64.bat`
- Connessione HTTPS verso `https://ippica.snai.it/` per lo scraping live (`gui`, `run`, `results`, `sync`)

## Utilizzo

### Interfaccia Grafica Desktop (predefinita)

Avviando l'eseguibile **senza argomenti** (o con `gui`) si apre la dashboard desktop:

```powershell
.\target\release\betting-ippica-bot.exe
# oppure esplicitamente:
.\target\release\betting-ippica-bot.exe gui --auto-refresh-mins 3
```

Funzionalità principali della GUI:
- **Tutte le riunioni Italia + Estero** di default (con filtri rapidi per ambito, disciplina, stato e ricerca per ippodromo/cavallo).
- **Auto-aggiornamento live dei risultati e delle quote** configurabile (default ogni 3 minuti) tramite pulsante `Aggiorna Risultati & Quote` (~5–8 secondi per tutto il mondo).
- **Sincronizzazione profonda in streaming** (`Sincronizza Tutto (IT + EST)`) con priorità alle corse ancora da disputare e cache giornaliera in SQLite.
- **3 schede dedicate**:
  1. **Corse & Pronostici**: albero riunioni/corse, banner esito reale e quote pagate (`V.`, `P.`, `Acc.`, `T.`), tabella con barre di probabilità, dettaglio storico cliccando su ogni cavallo.
  2. **Risultati vs Pronostici**: scorecard per segmento (`Totale`, `Italia`, `Estero`, `Trotto`, `Galoppo`) con Top-1%, Top-3%, Top-1 Piazzato%, Brier Score e ROI €1 flat + tabella completa di tutte le corse concluse.
  3. **Top Favoriti & Value Picks**: migliori favoriti e segnali *value edge* con esito reale aggiornato live.
- **Slider Peso Mercato** (`0%..100%`) e pulsanti di **export CSV / JSON** diretti.

### Comandi CLI

```powershell
# Analisi completa Italia + Estero di oggi con stampa probabilità e confronto risultati
.\target\release\betting-ippica-bot.exe run

# Aggiornamento rapido (~5-8s) di quote, ritiri e risultati reali vs pronostici
.\target\release\betting-ippica-bot.exe results

# Filtri opzionali (ambito, disciplina, ippodromo, solo statistiche, export)
.\target\release\betting-ippica-bot.exe run --scope italia --export-csv corse.csv --export-json corse.json
.\target\release\betting-ippica-bot.exe run --ippodromo Hereford
.\target\release\betting-ippica-bot.exe report --pure-stats

# Stato del database SQLite e validazione post-corsa
.\target\release\betting-ippica-bot.exe stats
```

## Database SQLite (`ippica.db`)

Lo schema SQLite (modalità WAL, con migrazione automatica retrocompatibile) comprende 8 tabelle:

1. `meetings`: riunioni giornaliere italiane ed estere.
2. `races`: singole corse, metadati e **risultati/quote ufficiali** (`has_result`, `win_payout_eur`, `place_payouts_text`, `exacta_payout_eur`, `trio_payout_eur`, `result_url`, `result_updated_at`).
3. `horses`: anagrafica, genealogia, record `1600m`/`2000m`, rating e totali carriera.
4. `race_entries`: iscrizione del cavallo, quote pre-corsa ed **esito reale** (`actual_finish`, `actual_finish_pos`, `actual_time_or_margin`, `actual_tote_odds`, `actual_place_payout_eur`).
5. `horse_stat_breakdowns`: tabelle riassuntive per categoria/periodo/terreno/distanza.
6. `horse_performances`: storico corse disputate (filtrato rigorosamente per data `< meeting_date`: **zero data leakage**).
7. `person_stats`: statistiche ultimi 12 mesi di driver, fantini e allenatori.
8. `race_predictions`: probabilità, quote fair, edge, rank e z-score dei 4 fattori.

## Modello Probabilistico

- **Zero data leakage**: le prestazioni con data `>=` alla data della corsa e le quote al totalizzatore post-corsa (`actual_tote_odds`) sono sempre escluse dal calcolo delle probabilità.
- **4 fattori standardizzati (z-score)** con smorzamento *Empirical Bayes*: Forma recente (`0.30`), Velocità/Classe (`0.28`), Attitudine (`0.20`), Connessioni (`0.22`).
- **Softmax Plackett-Luce** ($\tau = 1.15$) + **fusione log-lineare** con le quote SNAI de-viggate (`--market-weight`, default `0.30`).
- **Formula esatta di Harville** per la probabilità di piazzamento (`top 1 / 2 / 3`).
- **Value Edge**: $(P_i^{\text{stat}} \cdot Q_i^{\text{SNAI}} - 1) \times 100$.

> **Nota**: questo software ha finalità puramente analitiche, statistiche e di studio.
