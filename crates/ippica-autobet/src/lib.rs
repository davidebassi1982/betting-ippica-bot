//! Esportazioni C-ABI e orchestrazione hub-and-spoke della DLL `ippica_autobet.dll`.

mod snai_flow;
mod ws_cdp;

use anyhow::{anyhow, bail, Result};
use ippica_contracts::{
    free_ffi_buffer, pack_ffi_result, unpack_ffi_input, AutobetItemResult, AutobetOutcome,
    AutobetRequest, FfiBuffer,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::time::{Duration, Instant};

/// Risultato JSON restituito dallo script asincrono iniettato nell'iframe Angular di SNAI.
#[derive(Debug, Deserialize)]
struct JsOutcome {
    inserted_count: usize,
    total_count: usize,
    items: Vec<AutobetItemResult>,
    message: String,
}

/// Estrae il percorso relativo WebSocket da un URL `ws://127.0.0.1:PORT/path`.
fn extract_ws_path(ws_url: &str) -> Result<String> {
    let rest = ws_url
        .strip_prefix("ws://")
        .ok_or_else(|| anyhow!("URL WebSocket CDP inatteso: {ws_url}"))?;
    let Some((_, path)) = rest.split_once('/') else {
        bail!("Percorso WebSocket CDP mancante in: {ws_url}");
    };
    Ok(format!("/{path}"))
}

/// Attende che l'endpoint `/json/version` del browser risponda e restituisce il path WebSocket del browser.
fn wait_for_cdp_ws_path(port: u16, timeout: Duration) -> Result<String> {
    let deadline = Instant::now() + timeout;
    let mut last_err = String::new();
    while Instant::now() < deadline {
        match ws_cdp::http_get_localhost(port, "/json/version") {
            Ok(body) => {
                if let Ok(v) = serde_json::from_str::<Value>(&body) {
                    if let Some(ws) = v.get("webSocketDebuggerUrl").and_then(Value::as_str) {
                        return extract_ws_path(ws);
                    }
                }
            }
            Err(e) => {
                last_err = e.to_string();
            }
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    bail!("Browser avviato ma DevTools CDP non risponde sulla porta {port}: {last_err}")
}

/// Verifica se un browser CDP è già in ascolto sulla porta indicata e restituisce il path WebSocket.
fn probe_existing_cdp(port: u16) -> Option<String> {
    let body = ws_cdp::http_get_localhost(port, "/json/version").ok()?;
    let v: Value = serde_json::from_str(&body).ok()?;
    let ws = v.get("webSocketDebuggerUrl").and_then(Value::as_str)?;
    extract_ws_path(ws).ok()
}

/// Apre (o riusa) Chrome/Edge su `https://www.snai.it/ippica`, aggancia l'iframe OOPIF e precompila la schedina.
fn execute_snai_autobet(req: &AutobetRequest) -> Result<AutobetOutcome> {
    if req.selections.is_empty() {
        bail!("Nessuna selezione da inserire nella schedina SNAI.");
    }
    let browser = snai_flow::find_browser_exe()?;
    let browser_name = browser
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("browser")
        .to_string();
    let profile = snai_flow::profile_dir();

    let saved_port = snai_flow::load_or_save_port(&profile, None).unwrap_or(9229);
    let (port, ws_path) = if let Some(ws) = probe_existing_cdp(saved_port) {
        (saved_port, ws)
    } else if saved_port != 9229 {
        if let Some(ws) = probe_existing_cdp(9229) {
            snai_flow::load_or_save_port(&profile, Some(9229));
            (9229, ws)
        } else {
            let p = snai_flow::pick_free_port()?;
            snai_flow::load_or_save_port(&profile, Some(p));
            snai_flow::spawn_snai_browser(&browser, p, &profile)?;
            (p, wait_for_cdp_ws_path(p, Duration::from_secs(20))?)
        }
    } else {
        let p = snai_flow::pick_free_port()?;
        snai_flow::load_or_save_port(&profile, Some(p));
        snai_flow::spawn_snai_browser(&browser, p, &profile)?;
        (p, wait_for_cdp_ws_path(p, Duration::from_secs(20))?)
    };

    let mut cdp = ws_cdp::CdpClient::connect(port, &ws_path)?;
    let _ = cdp.call("Target.setDiscoverTargets", json!({ "discover": true }), None);

    // 1) Individua la scheda pagina di snai.it/ippica (o ne apre una nuova se il browser riusato l'aveva chiusa)
    let mut page_id: Option<String> = None;
    let find_deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < find_deadline && page_id.is_none() {
        let targets = cdp.call("Target.getTargets", json!({ "filter": [{ "type": "page" }] }), None)?;
        if let Some(arr) = targets.get("targetInfos").and_then(Value::as_array) {
            for t in arr {
                let url = t.get("url").and_then(Value::as_str).unwrap_or("");
                let tid = t.get("targetId").and_then(Value::as_str).unwrap_or("");
                if url.contains("snai.it/ippica") && !tid.is_empty() {
                    page_id = Some(tid.to_string());
                    break;
                }
            }
        }
        if page_id.is_none() {
            std::thread::sleep(Duration::from_millis(250));
        }
    }
    let page_target_id = match page_id {
        Some(id) => id,
        None => {
            let created = cdp.call("Target.createTarget", json!({ "url": "https://www.snai.it/ippica" }), None)?;
            created
                .get("targetId")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("Impossibile aprire la scheda snai.it/ippica nel browser CDP"))?
                .to_string()
        }
    };

    // 2) Attach alla pagina e auto-attach OOPIF per intercettare l'iframe cross-origin `ippica-static.snai.it`
    let page_att = cdp.call(
        "Target.attachToTarget",
        json!({ "targetId": page_target_id, "flatten": true }),
        None,
    )?;
    let page_sid = page_att
        .get("sessionId")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("sessionId CDP assente sulla pagina principale"))?
        .to_string();
    let _ = cdp.call("Page.bringToFront", json!({}), Some(&page_sid));
    let _ = cdp.call(
        "Target.setAutoAttach",
        json!({ "autoAttach": true, "waitForDebuggerOnStart": false, "flatten": true }),
        Some(&page_sid),
    );

    let mut iframe_sid: Option<String> = None;
    let mut cookie_dismissed = false;
    let deadline = Instant::now() + Duration::from_secs(25);
    while Instant::now() < deadline {
        if !cookie_dismissed {
            if let Ok(r) = cdp.call(
                "Runtime.evaluate",
                json!({ "expression": snai_flow::build_cookie_dismiss_js(), "returnByValue": true }),
                Some(&page_sid),
            ) {
                if r.get("result").and_then(|x| x.get("value")).and_then(Value::as_str) == Some("dismissed") {
                    cookie_dismissed = true;
                }
            }
        }
        let _ = cdp.poll_events(Duration::from_millis(350));
        if let Some(sid) = cdp.find_attached_session("ippica-static.snai.it") {
            iframe_sid = Some(sid);
            break;
        }
        if let Ok(targets) = cdp.call("Target.getTargets", json!({ "filter": [{ "type": "iframe" }] }), None) {
            if let Some(arr) = targets.get("targetInfos").and_then(Value::as_array) {
                if let Some(tid) = arr
                    .iter()
                    .find(|t| t.get("url").and_then(Value::as_str).unwrap_or("").contains("ippica-static.snai.it"))
                    .and_then(|t| t.get("targetId").and_then(Value::as_str))
                {
                    if let Ok(att) = cdp.call("Target.attachToTarget", json!({ "targetId": tid, "flatten": true }), None) {
                        if let Some(sid) = att.get("sessionId").and_then(Value::as_str) {
                            iframe_sid = Some(sid.to_string());
                            break;
                        }
                    }
                }
            }
        }
    }

    let Some(session_id) = iframe_sid else {
        let items = req
            .selections
            .iter()
            .map(|s| AutobetItemResult {
                track_name: s.track_name.clone(),
                race_number: s.race_number,
                horse_name: s.horse_name.clone(),
                inserted: false,
                detail: "Iframe ippica-static.snai.it non rilevato in tempo (controlla banner o login nel browser).".into(),
            })
            .collect();
        return Ok(AutobetOutcome {
            browser_used: browser_name,
            inserted_count: 0,
            total_count: req.selections.len(),
            items,
            message: "Browser aperto su snai.it/ippica, ma l'iframe ippica non è stato agganciato in tempo. Completa manualmente nel browser.".into(),
        });
    };

    let js = snai_flow::build_snai_injection_js(req);
    let eval_res = cdp.call(
        "Runtime.evaluate",
        json!({ "expression": js, "awaitPromise": true, "returnByValue": true }),
        Some(&session_id),
    )?;
    let raw_json = eval_res
        .get("result")
        .and_then(|r| r.get("value"))
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("Output JS non valido dall'iframe SNAI: {eval_res}"))?;
    let parsed: JsOutcome = serde_json::from_str(raw_json)?;

    Ok(AutobetOutcome {
        browser_used: browser_name,
        inserted_count: parsed.inserted_count,
        total_count: parsed.total_count,
        items: parsed.items,
        message: parsed.message,
    })
}

/// Entrypoint C-ABI che apre il browser su `snai.it/ippica` e precompila la schedina senza inviarla.
///
/// # Safety
/// `ptr` deve puntare a `len` byte JSON validi codificati come `AutobetRequest`.
#[no_mangle]
pub unsafe extern "C" fn ippica_autobet_launch_snai(ptr: *const u8, len: usize) -> FfiBuffer {
    let res = (|| {
        let req: AutobetRequest = unsafe { unpack_ffi_input(ptr, len)? };
        execute_snai_autobet(&req)
    })();
    pack_ffi_result(res)
}

/// Libera un `FfiBuffer` allocato da `ippica_autobet.dll`.
///
/// # Safety
/// Deve essere invocata una sola volta per ogni buffer restituito da questa DLL.
#[no_mangle]
pub unsafe extern "C" fn ippica_autobet_free(buf: FfiBuffer) {
    unsafe { free_ffi_buffer(buf) };
}
