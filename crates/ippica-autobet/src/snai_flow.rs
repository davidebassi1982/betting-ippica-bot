//! Rilevamento browser locale, avvio di `https://www.snai.it/ippica` e generazione JS di precompilazione schedina.

use anyhow::{bail, Context, Result};
use ippica_contracts::AutobetRequest;
use serde::Serialize;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Individua l'eseguibile di Chrome o Microsoft Edge installato localmente su Windows.
pub fn find_browser_exe() -> Result<PathBuf> {
    let mut candidates = vec![
        PathBuf::from(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        PathBuf::from(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        PathBuf::from(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        PathBuf::from(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ];
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        candidates.insert(2, PathBuf::from(&local).join(r"Google\Chrome\Application\chrome.exe"));
        candidates.push(PathBuf::from(&local).join(r"Microsoft\Edge\Application\msedge.exe"));
    }
    for path in candidates {
        if path.exists() {
            return Ok(path);
        }
    }
    bail!("Nessun browser compatibile (Chrome o Microsoft Edge) trovato sul sistema.")
}

/// Seleziona la porta preferita `9229` per consentire il riuso della sessione browser, oppure una porta libera.
pub fn pick_free_port() -> Result<u16> {
    if let Ok(listener) = TcpListener::bind("127.0.0.1:9229") {
        return Ok(listener.local_addr()?.port());
    }
    let listener = TcpListener::bind("127.0.0.1:0")
        .context("Impossibile allocare una porta locale libera per CDP")?;
    Ok(listener.local_addr()?.port())
}

/// Legge o salva in `cdp_port.txt` la porta CDP della sessione browser dedicata a SNAI.
pub fn load_or_save_port(profile: &Path, save: Option<u16>) -> Option<u16> {
    let file = profile.join("cdp_port.txt");
    if let Some(p) = save {
        let _ = std::fs::write(&file, p.to_string());
        return Some(p);
    }
    std::fs::read_to_string(&file).ok()?.trim().parse::<u16>().ok()
}

/// Restituisce (e crea se necessario) il profilo browser dedicato alla sessione SNAI dell'utente.
pub fn profile_dir() -> PathBuf {
    let base = std::env::var("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir());
    let dir = base.join("betting-ippica-bot").join("snai_browser_profile");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

/// Salva in modo best-effort la traccia diagnostica dell'ultimo avvio autobet accanto al profilo browser.
pub fn write_debug_log(profile: &Path, lines: &[String]) {
    let dir = profile.parent().unwrap_or(profile);
    let log_path = dir.join("autobet_last.log");
    let _ = std::fs::write(log_path, lines.join("\n"));
}

/// Avvia Chrome/Edge su `https://www.snai.it/ippica` abilitando CDP locale e lasciando il browser aperto per login e conferma manuale.
pub fn spawn_snai_browser(browser: &Path, port: u16, profile: &Path) -> Result<()> {
    Command::new(browser)
        .arg(format!("--remote-debugging-port={port}"))
        .arg("--remote-allow-origins=*")
        .arg(format!("--user-data-dir={}", profile.display()))
        .arg("--no-first-run")
        .arg("--no-default-browser-check")
        .arg("--start-maximized")
        .arg("https://www.snai.it/ippica")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .with_context(|| format!("Impossibile avviare il browser {}", browser.display()))?;
    Ok(())
}

/// Restituisce uno snippet JS sicuro che chiude unicamente l'eventuale banner cookie su `www.snai.it`.
pub fn build_cookie_dismiss_js() -> &'static str {
    r#"(function(){
        const btns = Array.from(document.querySelectorAll('button, a[role="button"]'));
        const re = /^(accetta(\s+tutti|\s+e\s+continua)?|accept(\s+all)?|consenti(\s+tutti)?|ho\s+capito)$/i;
        for (const b of btns) {
            const t = (b.innerText || b.textContent || '').trim();
            if (re.test(t) && b.offsetParent !== null) {
                const dlg = b.closest('[id*="cookie" i], [class*="cookie" i], [id*="consent" i], [class*="consent" i], [id*="onetrust" i]');
                if (dlg) { b.click(); return 'dismissed'; }
            }
        }
        return 'none';
    })()"#
}

/// Elemento serializzato nel payload JS di inserimento schedina nell'iframe SNAI.
#[derive(Debug, Serialize)]
struct JsSelectionPayload<'a> {
    track_name: &'a str,
    discipline_code: &'a str,
    race_number: u32,
    saddle_number: Option<u32>,
    horse_name: &'a str,
    bet_market: &'a str,
    place_slots: u32,
}

/// Genera lo script asincrono JS che seleziona i cavalli `Vincente` o `Piazzato` nell'iframe Angular e imposta lo stake nel `Biglietto`.
/// Non interagisce mai con login (`Accedi`) né con il pulsante di invio (`Scommetti`).
pub fn build_snai_injection_js(req: &AutobetRequest) -> String {
    let items: Vec<JsSelectionPayload<'_>> = req
        .selections
        .iter()
        .map(|s| JsSelectionPayload {
            track_name: &s.track_name,
            discipline_code: s.discipline.as_code(),
            race_number: s.race_number,
            saddle_number: s.saddle_number,
            horse_name: &s.horse_name,
            bet_market: s.bet_market.as_str(),
            place_slots: s.place_slots,
        })
        .collect();
    let payload_json = serde_json::to_string(&items).unwrap_or_else(|_| "[]".into());
    let target_stake = req.stake_eur.round().max(1.0) as i32;

    format!(
        r#"(async () => {{
  const selections = {payload_json};
  const targetStake = {target_stake};
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const norm = (s) => (s || '')
    .toString()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, ' ')
    .trim();

  async function waitFor(fn, timeoutMs) {{
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {{
      const v = fn();
      if (v) return v;
      await sleep(250);
    }}
    return null;
  }}

  async function expandCountries() {{
    const triggers = Array.from(
      document.querySelectorAll('app-sidebar aside app-accordion-item > div[role="button"], app-sidebar aside app-accordion-item div[role="button"][aria-expanded]')
    );
    for (const tr of triggers) {{
      if (tr.closest('app-ippodromo-accordion-item')) continue;
      if (tr.getAttribute('aria-expanded') === 'false') {{
        tr.click();
        await sleep(160);
      }}
    }}
  }}

  const sidebar = await waitFor(() => document.querySelector('app-sidebar aside'), 15000);
  if (!sidebar) {{
    return JSON.stringify({{
      inserted_count: 0,
      total_count: selections.length,
      items: selections.map((s) => ({{
        track_name: s.track_name, race_number: s.race_number, horse_name: s.horse_name,
        inserted: false, detail: 'Sidebar ippica non caricata (verifica eventuali banner nel browser).'
      }})),
      message: 'Impossibile trovare la sidebar ippica su snai.it/ippica.'
    }});
  }}

  await expandCountries();
  await waitFor(() => document.querySelector('app-ippodromo-accordion-item'), 6000);
  await sleep(300);

  const results = [];
  let inserted = 0;

  for (const sel of selections) {{
    const tWant = norm(sel.track_name).replace(/\s+(tr|gl|aus)$/i, '').trim();
    const hWant = norm(sel.horse_name);
    const discHint = sel.discipline_code === 'T' ? 'trotto' : 'galoppo';

    let tracks = Array.from(document.querySelectorAll('app-ippodromo-accordion-item'));
    let matchTrack = null;
    let bestScore = -1;
    for (const item of tracks) {{
      const trig = item.querySelector('div[role="button"][aria-expanded]');
      if (!trig) continue;
      const label = norm(trig.innerText || '');
      let sc = -1;
      if (label === tWant || label.startsWith(tWant + ' ')) sc = 100;
      else if (tWant.length >= 3 && label.includes(tWant)) sc = 70;
      else if (label.length >= 4 && tWant.includes(label.split(' ')[0])) sc = 40;
      if (sc > 0 && label.includes(discHint)) sc += 15;
      if (sc > bestScore) {{ bestScore = sc; matchTrack = item; }}
    }}

    if (!matchTrack) {{
      const sample = tracks.slice(0, 8).map((it) => {{
        const tr = it.querySelector('div[role="button"][aria-expanded]');
        return tr ? (tr.innerText || '').replace(/\s+/g, ' ').trim() : '';
      }}).filter(Boolean).join(', ');
      results.push({{ track_name: sel.track_name, race_number: sel.race_number, horse_name: sel.horse_name, inserted: false, detail: `Ippodromo non trovato nella sidebar SNAI (visibili: ${{sample || 'nessuno'}})` }});
      continue;
    }}

    const trackTrig = matchTrack.querySelector('div[role="button"][aria-expanded]');
    if (trackTrig && trackTrig.getAttribute('aria-expanded') === 'false') {{
      trackTrig.click();
      await sleep(380);
    }}

    const raceBtns = Array.from(matchTrack.querySelectorAll('app-corsa-item-list app-corsa-item > button'));
    const raceBtn = raceBtns.find((b) => {{
      const numEl = b.querySelector('span.font-bold');
      const raw = numEl ? (numEl.innerText || '') : (b.innerText || '');
      const n = parseInt(raw.trim(), 10);
      return n === sel.race_number;
    }});
    if (!raceBtn) {{
      results.push({{ track_name: sel.track_name, race_number: sel.race_number, horse_name: sel.horse_name, inserted: false, detail: 'Corsa non trovata o non più aperta' }});
      continue;
    }}
    raceBtn.click();
    await sleep(450);

    const listReady = await waitFor(() => {{
      const hdr = norm((document.querySelector('app-corsa-header-title') || {{}}).innerText || '');
      const items = document.querySelectorAll('app-race-horse-list app-race-horse-list-item');
      return items.length > 0 && (!hdr || hdr.includes(String(sel.race_number))) ? items : null;
    }}, 4500);
    if (!listReady) {{
      results.push({{ track_name: sel.track_name, race_number: sel.race_number, horse_name: sel.horse_name, inserted: false, detail: 'Elenco partenti non disponibile per la corsa' }});
      continue;
    }}

    const vpBtn = Array.from(document.querySelectorAll('app-corsa-tipo-scommessa-button button, app-corsa-tipi-scommesse button'))
      .find((b) => norm(b.innerText || '').includes('vincente'));
    if (vpBtn) {{ vpBtn.click(); await sleep(200); }}

    const runners = Array.from(document.querySelectorAll('app-race-horse-list app-race-horse-list-item'));
    let runnerEl = null;
    if (sel.saddle_number !== null && sel.saddle_number !== undefined) {{
      runnerEl = runners.find((r) => {{
        const iron = r.querySelector('app-race-horse-list-item-iron span');
        return iron && parseInt((iron.innerText || '').trim(), 10) === sel.saddle_number;
      }});
    }}
    if (!runnerEl && hWant) {{
      runnerEl = runners.find((r) => {{
        const bd = r.querySelector('app-race-horse-list-item-base-data');
        return bd && norm(bd.innerText || '').includes(hWant);
      }});
    }}
    if (!runnerEl) {{
      results.push({{ track_name: sel.track_name, race_number: sel.race_number, horse_name: sel.horse_name, inserted: false, detail: 'Cavallo non trovato tra i partenti' }});
      continue;
    }}
    if (norm(runnerEl.innerText || '').includes('ritirato')) {{
      results.push({{ track_name: sel.track_name, race_number: sel.race_number, horse_name: sel.horse_name, inserted: false, detail: 'Cavallo ritirato su SNAI' }});
      continue;
    }}

    const oddsBtns = Array.from(runnerEl.querySelectorAll('app-bet-odds-button > button[type="button"]'));
    let targetBtn = null;
    let marketLabel = 'Vincente';
    if (sel.bet_market === 'place') {{
      if ((sel.place_slots || 0) >= 3 && oddsBtns[2] && !oddsBtns[2].disabled) {{
        targetBtn = oddsBtns[2];
        marketLabel = 'Piazzato nei 3';
      }} else if (oddsBtns[1] && !oddsBtns[1].disabled) {{
        targetBtn = oddsBtns[1];
        marketLabel = 'Piazzato nei 2';
      }} else {{
        targetBtn = oddsBtns[2] || oddsBtns[1] || null;
        marketLabel = (sel.place_slots || 0) >= 3 ? 'Piazzato nei 3' : 'Piazzato nei 2';
      }}
    }} else {{
      targetBtn = oddsBtns[0] || null;
      marketLabel = 'Vincente';
    }}
    if (!targetBtn || targetBtn.disabled) {{
      results.push({{ track_name: sel.track_name, race_number: sel.race_number, horse_name: sel.horse_name, inserted: false, detail: `Quota ${{marketLabel}} non cliccabile / sospesa` }});
      continue;
    }}
    const alreadySel = targetBtn.getAttribute('aria-pressed') === 'true'
      || /selected|active|bg-primary/.test(targetBtn.className || '');
    if (!alreadySel) {{
      targetBtn.click();
    }}
    inserted += 1;
    results.push({{ track_name: sel.track_name, race_number: sel.race_number, horse_name: sel.horse_name, inserted: true, detail: alreadySel ? `Già presente in schedina (${{marketLabel}})` : `Inserito in schedina (${{marketLabel}})` }});
    await sleep(320);
  }}

  let stakeNote = '';
  if (inserted > 0) {{
    const parseStake = (inp) => {{
      const raw = ((inp && inp.value) || '0').toString().trim().replace(',', '.').replace(/[^0-9.]/g, '');
      const n = parseFloat(raw);
      return Number.isFinite(n) ? Math.round(n) : 0;
    }};

    async function setAmountControl(ctrl, desired) {{
      const input = ctrl ? ctrl.querySelector('input') : null;
      if (!input) return null;
      const btns = Array.from(ctrl.querySelectorAll('button'));
      const btnMinus10 = btns.find((b) => (b.innerText || '').trim() === '-10') || btns[0];
      const btnMinus1 = btns.find((b) => b.querySelector('app-icon[name="minus"]')) || btns[1];
      const btnPlus1 = btns.find((b) => b.querySelector('app-icon[name="add"]')) || btns[2];
      const btnPlus10 = btns.find((b) => (b.innerText || '').trim() === '+10') || btns[3];

      let prev = parseStake(input);
      let stuck = 0;
      for (let step = 0; step < 80; step++) {{
        const cur = parseStake(input);
        const diff = desired - cur;
        if (diff === 0) return cur;
        if (diff >= 6 && btnPlus10) btnPlus10.click();
        else if (diff <= -6 && btnMinus10) btnMinus10.click();
        else if (diff > 0 && btnPlus1) btnPlus1.click();
        else if (diff < 0 && btnMinus1) btnMinus1.click();
        else break;
        await sleep(90);
        const after = parseStake(input);
        if (after === prev) {{
          stuck += 1;
          if (stuck >= 3) break;
        }} else {{
          stuck = 0;
        }}
        prev = after;
      }}
      return parseStake(input);
    }}

    const cartVisible = () => {{
      const modal = document.querySelector('app-global-cart-modal > app-cart-modal');
      if (modal && modal.offsetParent !== null) return true;
      const docked = document.querySelector('app-bet-cart app-amount-control');
      return !!(docked && docked.offsetParent !== null);
    }};

    if (!cartVisible()) {{
      const ticketBtn = Array.from(document.querySelectorAll('button'))
        .find((b) => norm(b.innerText || '').startsWith('biglietto'));
      if (ticketBtn) {{ ticketBtn.click(); await sleep(500); }}
    }}

    await waitFor(() => document.querySelector('app-bet-cart app-amount-control, app-cart-biglietti-subgroup-bar, app-amount-control'), 3500);

    const sysBtn = document.querySelector('app-cart-biglietti-subgroup-bar app-cart-biglietti-subgroup-button[value="SISTEMA"] button');
    if (inserted >= 2 && sysBtn) {{
      sysBtn.click();
      await sleep(450);
      const controls = Array.from(document.querySelectorAll('app-cart-modal app-amount-control, app-bet-cart app-amount-control, app-amount-control'));
      if (controls.length > 0) {{
        let singolaCtrl = controls.find((c) => {{
          const row = c.closest('div.flex, li, section, tr') || c.parentElement?.parentElement;
          return row && norm(row.innerText || '').includes('singola');
        }}) || controls[0];
        const finalSingola = await setAmountControl(singolaCtrl, targetStake);
        for (const other of controls) {{
          if (other !== singolaCtrl) {{
            await setAmountControl(other, 0);
          }}
        }}
        stakeNote = ` | Importo Singola: €${{finalSingola ?? '?'}} (target €${{targetStake}})`;
      }} else {{
        stakeNote = ' | Controllo importo Sistema non trovato';
      }}
    }} else {{
      const stakeCtrl = await waitFor(() => document.querySelector('app-bet-cart app-amount-control, app-cart-modal app-amount-control, app-amount-control'), 2500);
      if (stakeCtrl) {{
        const finalVal = await setAmountControl(stakeCtrl, targetStake);
        stakeNote = ` | Importo schedina: €${{finalVal ?? '?'}} (target €${{targetStake}})`;
      }} else {{
        stakeNote = ' | Controllo importo schedina non trovato';
      }}
    }}
  }}

  return JSON.stringify({{
    inserted_count: inserted,
    total_count: selections.length,
    items: results,
    message: `Inserite ${{inserted}}/${{selections.length}} selezioni su snai.it/ippica${{stakeNote}}. Accedi e conferma manualmente nel browser.`
  }});
}})()"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use ippica_contracts::{AutobetSelection, BetMarketKind, Discipline};

    /// Verifica che lo script JS contenga i selettori SNAI verificati e non clicchi mai login o invio scommessa.
    #[test]
    fn test_snai_injection_js_safety() {
        let req = AutobetRequest {
            selections: vec![AutobetSelection {
                track_name: "Roma".into(),
                discipline: Discipline::Galoppo,
                race_number: 3,
                saddle_number: Some(5),
                horse_name: "Varenne Test".into(),
                expected_odds: Some(4.5),
                bet_market: BetMarketKind::Win,
                place_slots: 1,
            }],
            stake_eur: 10.0,
        };
        let js = build_snai_injection_js(&req);
        assert!(js.contains("app-ippodromo-accordion-item"));
        assert!(js.contains("app-race-horse-list-item"));
        assert!(js.contains("app-bet-odds-button"));
        assert!(js.contains("app-amount-control"));
        assert!(js.contains("SISTEMA"));
        assert!(js.contains("singola"));
        assert!(js.contains("setAmountControl"));
        assert!(js.contains("Varenne Test"));
        assert!(js.contains("const targetStake = 10;"));
        assert!(!js.to_ascii_lowercase().contains("scommetti"));
        assert!(!js.to_ascii_lowercase().contains("accedi.click"));
    }

    /// Verifica la serializzazione e selezione corretta delle quote Piazzato nei 2 / nei 3 senza toccare `Scommetti`.
    #[test]
    fn test_snai_injection_js_place_market() {
        let req = AutobetRequest {
            selections: vec![AutobetSelection {
                track_name: "Milano".into(),
                discipline: Discipline::Trotto,
                race_number: 5,
                saddle_number: Some(4),
                horse_name: "Place Runner".into(),
                expected_odds: Some(1.8),
                bet_market: BetMarketKind::Place,
                place_slots: 3,
            }],
            stake_eur: 10.0,
        };
        let js = build_snai_injection_js(&req);
        assert!(js.contains("\"bet_market\":\"place\""));
        assert!(js.contains("\"place_slots\":3"));
        assert!(js.contains("Piazzato nei 3"));
        assert!(js.contains("Piazzato nei 2"));
        assert!(!js.to_ascii_lowercase().contains("scommetti"));
    }
}
