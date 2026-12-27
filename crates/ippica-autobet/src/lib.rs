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

/// Cerca ricorsivamente nel `frameTree` di `Page.getFrameTree` il `frameId` del frame il cui URL contiene `url_substr`.
fn find_frame_id_in_tree(node: &Value, url_substr: &str) -> Option<String> {
    if let Some(frame) = node.get("frame") {
        let url = frame.get("url").and_then(Value::as_str).unwrap_or("");
        let origin = frame.get("securityOrigin").and_then(Value::as_str).unwrap_or("");
        if url.contains(url_substr) || origin.contains(url_substr) {
            if let Some(id) = frame.get("id").and_then(Value::as_str) {
                return Some(id.to_string());
            }
        }
    }
    if let Some(children) = node.get("childFrames").and_then(Value::as_array) {
        for child in children {
            if let Some(id) = find_frame_id_in_tree(child, url_substr) {
                return Some(id);
            }
        }
    }
    None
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
    let profile = snai_flow::profile_dir();
    let mut trace: Vec<String> = Vec::new();
    let res = execute_snai_autobet_inner(req, &profile, &mut trace);
    if let Err(ref e) = res {
        trace.push(format!("ERROR: {e:#}"));
    }
    snai_flow::write_debug_log(&profile, &trace);
    res
}

/// Implementazione interna con traccia diagnostica passo-passo scritta in `autobet_last.log`.
fn execute_snai_autobet_inner(
    req: &AutobetRequest,
    profile: &std::path::Path,
    trace: &mut Vec<String>,
) -> Result<AutobetOutcome> {
    let browser = snai_flow::find_browser_exe()?;
    let browser_name = browser
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("browser")
        .to_string();
    trace.push(format!("Browser: {} ({})", browser_name, browser.display()));
    trace.push(format!("Profile: {}", profile.display()));

    let saved_port = snai_flow::load_or_save_port(profile, None).unwrap_or(9229);
    let (port, ws_path, reused) = if let Some(ws) = probe_existing_cdp(saved_port) {
        (saved_port, ws, true)
    } else if saved_port != 9229 {
        if let Some(ws) = probe_existing_cdp(9229) {
            snai_flow::load_or_save_port(profile, Some(9229));
            (9229, ws, true)
        } else {
            let p = snai_flow::pick_free_port()?;
            snai_flow::load_or_save_port(profile, Some(p));
            snai_flow::spawn_snai_browser(&browser, p, profile)?;
            (p, wait_for_cdp_ws_path(p, Duration::from_secs(20))?, false)
        }
    } else {
        let p = snai_flow::pick_free_port()?;
        snai_flow::load_or_save_port(profile, Some(p));
        snai_flow::spawn_snai_browser(&browser, p, profile)?;
        (p, wait_for_cdp_ws_path(p, Duration::from_secs(20))?, false)
    };
    trace.push(format!("CDP port={port} reused={reused} ws_path={ws_path}"));

    let mut cdp = ws_cdp::CdpClient::connect(port, &ws_path)?;
    let _ = cdp.call("Target.setDiscoverTargets", json!({ "discover": true }), None);
    let _ = cdp.call(
        "Target.setAutoAttach",
        json!({ "autoAttach": true, "waitForDebuggerOnStart": false, "flatten": true }),
        None,
    );

    // 1) Individua la scheda pagina di snai.it/ippica (o ne apre una nuova se il browser riusato l'aveva chiusa)
    let mut page_id: Option<String> = None;
    let find_deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < find_deadline && page_id.is_none() {
        let targets = cdp.call("Target.getTargets", json!({}), None)?;
        if let Some(arr) = targets.get("targetInfos").and_then(Value::as_array) {
            for t in arr {
                let ttype = t.get("type").and_then(Value::as_str).unwrap_or("");
                let url = t.get("url").and_then(Value::as_str).unwrap_or("");
                let tid = t.get("targetId").and_then(Value::as_str).unwrap_or("");
                if ttype == "page" && url.contains("snai.it/ippica") && !tid.is_empty() {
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
            trace.push("Scheda snai.it/ippica assente, creazione con Target.createTarget".into());
            let created = cdp.call("Target.createTarget", json!({ "url": "https://www.snai.it/ippica" }), None)?;
            created
                .get("targetId")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("Impossibile aprire la scheda snai.it/ippica nel browser CDP"))?
                .to_string()
        }
    };
    trace.push(format!("Page targetId={page_target_id}"));

    // 2) Riusa o crea sessione pagina e attiva auto-attach OOPIF per intercettare `ippica-static.snai.it`
    let page_sid = if let Some(sid) = cdp.find_session_by_target_id(&page_target_id) {
        sid
    } else {
        let page_att = cdp.call(
            "Target.attachToTarget",
            json!({ "targetId": page_target_id, "flatten": true }),
            None,
        )?;
        page_att
            .get("sessionId")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("sessionId CDP assente sulla pagina principale"))?
            .to_string()
    };
    trace.push(format!("Page sessionId={page_sid}"));
    let _ = cdp.call("Page.bringToFront", json!({}), Some(&page_sid));
    let _ = cdp.call("Page.enable", json!({}), Some(&page_sid));
    let _ = cdp.call("Runtime.enable", json!({}), Some(&page_sid));
    let _ = cdp.call(
        "Target.setAutoAttach",
        json!({ "autoAttach": true, "waitForDebuggerOnStart": false, "flatten": true }),
        Some(&page_sid),
    );

    let mut target_session: Option<String> = None;
    let mut target_ctx_id: Option<i64> = None;
    let mut cookie_dismissed = false;
    let mut last_seen_urls: Vec<String> = Vec::new();
    let mut frame_seen_count = 0usize;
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
                    trace.push("Cookie banner chiuso.".into());
                }
            }
        }
        let _ = cdp.poll_events(Duration::from_millis(350));

        // 1) Percorso principale Chrome same-site: iframe figlio nello stesso renderer via Runtime.executionContextCreated
        if let Some((sid, cid)) = cdp.find_execution_context("ippica-static.snai.it", None) {
            let eff_sid = if sid.is_empty() { page_sid.clone() } else { sid };
            target_session = Some(eff_sid.clone());
            target_ctx_id = Some(cid);
            trace.push(format!("Iframe same-site agganciato via executionContextCreated (sessionId={eff_sid}, contextId={cid})."));
            break;
        }

        // 2) Percorso frameTree: cerca frame figlio e riusa il contextId o crea un isolated world
        if let Ok(ft) = cdp.call("Page.getFrameTree", json!({}), Some(&page_sid)) {
            if let Some(tree) = ft.get("frameTree") {
                if let Some(fid) = find_frame_id_in_tree(tree, "ippica-static.snai.it") {
                    frame_seen_count += 1;
                    if let Some((sid, cid)) = cdp.find_execution_context("ippica-static.snai.it", Some(&fid)) {
                        let eff_sid = if sid.is_empty() { page_sid.clone() } else { sid };
                        target_session = Some(eff_sid.clone());
                        target_ctx_id = Some(cid);
                        trace.push(format!("Iframe agganciato via frameTree+contextId (frameId={fid}, sessionId={eff_sid}, contextId={cid})."));
                        break;
                    }
                    if frame_seen_count >= 3 {
                        if let Ok(iw) = cdp.call(
                            "Page.createIsolatedWorld",
                            json!({ "frameId": fid, "worldName": "ippica_bot", "grantUniveralAccess": true }),
                            Some(&page_sid),
                        ) {
                            if let Some(cid) = iw.get("executionContextId").and_then(Value::as_i64) {
                                target_session = Some(page_sid.clone());
                                target_ctx_id = Some(cid);
                                trace.push(format!("Iframe agganciato via Page.createIsolatedWorld (frameId={fid}, contextId={cid})."));
                                break;
                            }
                        }
                    }
                }
            }
        }

        // 3) Fallback OOPIF iframe target separato (escludendo rigorosamente service_worker/worker)
        if let Some(sid) = cdp.find_attached_session("ippica-static.snai.it") {
            target_session = Some(sid.clone());
            trace.push(format!("Iframe OOPIF agganciato via evento auto-attach/targetInfoChanged (sessionId={sid})."));
            break;
        }
        if let Ok(targets) = cdp.call("Target.getTargets", json!({}), None) {
            if let Some(arr) = targets.get("targetInfos").and_then(Value::as_array) {
                last_seen_urls = arr
                    .iter()
                    .filter_map(|t| {
                        let ty = t.get("type").and_then(Value::as_str).unwrap_or("?");
                        let u = t.get("url").and_then(Value::as_str).unwrap_or("");
                        (!u.is_empty()).then(|| format!("{ty}:{u}"))
                    })
                    .take(8)
                    .collect();
                if let Some(tid) = arr
                    .iter()
                    .find(|t| {
                        let ty = t.get("type").and_then(Value::as_str).unwrap_or("");
                        let u = t.get("url").and_then(Value::as_str).unwrap_or("");
                        (ty == "iframe" || ty == "page") && u.contains("ippica-static.snai.it")
                    })
                    .and_then(|t| t.get("targetId").and_then(Value::as_str))
                {
                    if let Some(sid) = cdp.find_session_by_target_id(tid) {
                        target_session = Some(sid.clone());
                        trace.push(format!("Iframe OOPIF già collegato via targetId={tid} (sessionId={sid})."));
                        break;
                    }
                    if let Ok(att) = cdp.call("Target.attachToTarget", json!({ "targetId": tid, "flatten": true }), None) {
                        if let Some(sid) = att.get("sessionId").and_then(Value::as_str) {
                            target_session = Some(sid.to_string());
                            trace.push(format!("Iframe OOPIF agganciato via attachToTarget targetId={tid} (sessionId={sid})."));
                            break;
                        }
                    }
                }
            }
        }
    }

    let Some(session_id) = target_session else {
        let seen_summary = if last_seen_urls.is_empty() {
            "nessun target rilevato".to_string()
        } else {
            last_seen_urls.join(" | ")
        };
        trace.push(format!("TIMEOUT iframe. Target visti: {seen_summary}"));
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
            message: format!(
                "Browser aperto su snai.it/ippica, ma l'iframe ippica non è stato agganciato in tempo. Target visti: {seen_summary}"
            ),
        });
    };

    trace.push(format!("Esecuzione script JS su sessionId={session_id} contextId={target_ctx_id:?}"));
    let js = snai_flow::build_snai_injection_js(req);
    let mut eval_params = json!({ "expression": js, "awaitPromise": true, "returnByValue": true });
    if let Some(cid) = target_ctx_id {
        eval_params["contextId"] = json!(cid);
    }
    let eval_res = cdp.call("Runtime.evaluate", eval_params, Some(&session_id))?;
    let raw_json = eval_res
        .get("result")
        .and_then(|r| r.get("value"))
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("Output JS non valido dall'iframe SNAI: {eval_res}"))?;
    trace.push(format!("JS output: {raw_json}"));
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
