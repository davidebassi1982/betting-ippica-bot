//! Client HTTP/1.1 localhost e WebSocket RFC 6455 minimale in Rust puro per Chrome DevTools Protocol (CDP).

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

/// Esegue una richiesta HTTP/1.1 GET su `127.0.0.1:{port}{path}` rispettando `Content-Length` e `chunked`
/// (Chrome DevTools mantiene il socket keep-alive anche con `Connection: close`).
pub fn http_get_localhost(port: u16, path: &str) -> Result<String> {
    let stream = TcpStream::connect(("127.0.0.1", port))
        .with_context(|| format!("Connessione HTTP CDP fallita sulla porta {port}"))?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;
    let mut reader = BufReader::new(stream);
    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    );
    reader.get_mut().write_all(req.as_bytes())?;
    reader.get_mut().flush()?;

    let mut status_line = String::new();
    if reader.read_line(&mut status_line)? == 0 {
        bail!("Risposta HTTP CDP vuota da {path}");
    }
    if !status_line.starts_with("HTTP/1.1 200") && !status_line.starts_with("HTTP/1.0 200") {
        bail!("Endpoint CDP {path} ha risposto: {}", status_line.trim());
    }

    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            bail!("Intestazioni HTTP CDP incomplete da {path}");
        }
        if line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vl = v.trim();
            if kl == "content-length" {
                content_length = vl.parse::<usize>().ok();
            } else if kl == "transfer-encoding" && vl.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            }
        }
    }

    let body_bytes = if let Some(len) = content_length {
        let mut buf = vec![0u8; len];
        if len > 0 {
            reader.read_exact(&mut buf)?;
        }
        buf
    } else if is_chunked {
        let mut out = Vec::new();
        loop {
            let mut size_line = String::new();
            if reader.read_line(&mut size_line)? == 0 {
                break;
            }
            let hex = size_line.trim().split(';').next().unwrap_or("").trim();
            let chunk_len = usize::from_str_radix(hex, 16)
                .with_context(|| format!("Dimensione chunk HTTP non valida: {hex}"))?;
            if chunk_len == 0 {
                let mut trailing = String::new();
                let _ = reader.read_line(&mut trailing);
                break;
            }
            let mut chunk = vec![0u8; chunk_len];
            reader.read_exact(&mut chunk)?;
            out.extend_from_slice(&chunk);
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
        out
    } else {
        let mut buf = Vec::new();
        let _ = reader.read_to_end(&mut buf);
        buf
    };
    Ok(String::from_utf8_lossy(&body_bytes).into_owned())
}

/// Calcola il digest SHA-1 (RFC 3174) di una slice di byte senza dipendenze esterne.
fn sha1_digest(data: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x67452301;
    let mut h1: u32 = 0xEFCDAB89;
    let mut h2: u32 = 0x98BADCFE;
    let mut h3: u32 = 0x10325476;
    let mut h4: u32 = 0xC3D2E1F0;

    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64) * 8;
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[i * 4], chunk[i * 4 + 1], chunk[i * 4 + 2], chunk[i * 4 + 3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h0, h1, h2, h3, h4);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A827999),
                20..=39 => (b ^ c ^ d, 0x6ED9EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1BBCDC),
                _ => (b ^ c ^ d, 0xCA62C1D6),
            };
            let temp = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    let mut out = [0u8; 20];
    for (idx, val) in [h0, h1, h2, h3, h4].iter().enumerate() {
        out[idx * 4..idx * 4 + 4].copy_from_slice(&val.to_be_bytes());
    }
    out
}

/// Codifica una slice di byte in Base64 standard RFC 4648.
fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Calcola il valore atteso dell'header `Sec-WebSocket-Accept` secondo RFC 6455.
fn compute_ws_accept(client_key: &str) -> String {
    let mut combined = String::with_capacity(client_key.len() + 36);
    combined.push_str(client_key.trim());
    combined.push_str("258EAFA5-E914-47DA-95CA-C5AB0DC85B11");
    base64_encode(&sha1_digest(combined.as_bytes()))
}

/// Codifica un frame WebSocket mascherato lato client (RFC 6455).
fn encode_client_frame(opcode: u8, payload: &[u8], mask: [u8; 4]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(payload.len() + 14);
    buf.push(0x80 | (opcode & 0x0F));
    let len = payload.len();
    if len <= 125 {
        buf.push(0x80 | (len as u8));
    } else if len <= 65535 {
        buf.push(0x80 | 126);
        buf.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        buf.push(0x80 | 127);
        buf.extend_from_slice(&(len as u64).to_be_bytes());
    }
    buf.extend_from_slice(&mask);
    for (i, &b) in payload.iter().enumerate() {
        buf.push(b ^ mask[i % 4]);
    }
    buf
}

/// Legge un singolo frame WebSocket dal server restituendo `(fin, opcode, payload)`.
fn read_server_frame(reader: &mut BufReader<TcpStream>) -> Result<(bool, u8, Vec<u8>)> {
    let mut hdr = [0u8; 2];
    reader.read_exact(&mut hdr).context("Lettura header frame WebSocket CDP fallita")?;
    let fin = (hdr[0] & 0x80) != 0;
    let opcode = hdr[0] & 0x0F;
    let masked = (hdr[1] & 0x80) != 0;
    let len_code = hdr[1] & 0x7F;
    let len = match len_code {
        126 => {
            let mut b = [0u8; 2];
            reader.read_exact(&mut b)?;
            u16::from_be_bytes(b) as usize
        }
        127 => {
            let mut b = [0u8; 8];
            reader.read_exact(&mut b)?;
            u64::from_be_bytes(b) as usize
        }
        v => v as usize,
    };
    let mask = if masked {
        let mut m = [0u8; 4];
        reader.read_exact(&mut m)?;
        Some(m)
    } else {
        None
    };
    let mut payload = vec![0u8; len];
    if len > 0 {
        reader.read_exact(&mut payload)?;
    }
    if let Some(m) = mask {
        for (i, b) in payload.iter_mut().enumerate() {
            *b ^= m[i % 4];
        }
    }
    Ok((fin, opcode, payload))
}

/// Metadati di un execution context JavaScript segnalato da `Runtime.executionContextCreated`.
#[derive(Debug, Clone)]
pub struct ExecutionContextInfo {
    pub session_id: String,
    pub context_id: i64,
    pub frame_id: String,
    pub origin: String,
    pub is_default: bool,
}

/// Client sincrono Chrome DevTools Protocol su socket TCP locale con tracciamento sessioni iframe e contesti JS.
pub struct CdpClient {
    reader: BufReader<TcpStream>,
    next_id: u64,
    /// Elementi `(session_id, target_id, target_type, url)`.
    attached_sessions: Vec<(String, String, String, String)>,
    /// Contesti JS osservati tramite eventi `Runtime.executionContextCreated` (frame same-site inclusi).
    execution_contexts: Vec<ExecutionContextInfo>,
}

impl CdpClient {
    /// Apre la connessione WebSocket verso `ws://127.0.0.1:{port}{ws_path}` completando l'handshake RFC 6455.
    pub fn connect(port: u16, ws_path: &str) -> Result<Self> {
        let stream = TcpStream::connect(("127.0.0.1", port))
            .with_context(|| format!("Connessione WebSocket CDP fallita sulla porta {port}"))?;
        stream.set_read_timeout(Some(Duration::from_secs(45)))?;
        stream.set_write_timeout(Some(Duration::from_secs(10)))?;
        let mut reader = BufReader::new(stream);
        let client_key = "dGhlIHNhbXBsZSBub25jZQ==";
        let expected_accept = compute_ws_accept(client_key);
        let path = if ws_path.starts_with('/') { ws_path.to_string() } else { format!("/{ws_path}") };
        let handshake = format!(
            "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {client_key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        reader.get_mut().write_all(handshake.as_bytes())?;
        reader.get_mut().flush()?;

        let mut lines = Vec::new();
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line)?;
            if n == 0 {
                bail!("Connessione chiusa durante handshake WebSocket CDP");
            }
            if line == "\r\n" || line == "\n" {
                break;
            }
            lines.push(line);
        }
        let status = lines.first().map(String::as_str).unwrap_or("");
        if !status.contains("101") {
            bail!("Handshake WebSocket CDP rifiutato: {}", status.trim());
        }
        let accept_ok = lines.iter().any(|l| {
            let low = l.to_ascii_lowercase();
            low.starts_with("sec-websocket-accept:") && l.split_once(':').map(|(_, v)| v.trim() == expected_accept).unwrap_or(false)
        });
        if !accept_ok {
            bail!("Header Sec-WebSocket-Accept non valido nella risposta CDP");
        }
        Ok(Self {
            reader,
            next_id: 1,
            attached_sessions: Vec::new(),
            execution_contexts: Vec::new(),
        })
    }

    /// Registra eventi CDP di ciclo di vita target/iframe e di creazione/rimozione degli execution context JS.
    fn record_event(&mut self, val: &Value) {
        let method = val.get("method").and_then(Value::as_str).unwrap_or("");
        let top_sid = val.get("sessionId").and_then(Value::as_str).unwrap_or("");
        let Some(params) = val.get("params") else { return };
        let info = params.get("targetInfo");
        if method == "Target.attachedToTarget" {
            let Some(sid) = params.get("sessionId").and_then(Value::as_str) else { return };
            let tid = info.and_then(|i| i.get("targetId")).and_then(Value::as_str).unwrap_or("");
            let ttype = info.and_then(|i| i.get("type")).and_then(Value::as_str).unwrap_or("");
            let url = info.and_then(|i| i.get("url")).and_then(Value::as_str).unwrap_or("");
            if let Some(existing) = self.attached_sessions.iter_mut().find(|x| x.0 == sid) {
                existing.1 = tid.to_string();
                existing.2 = ttype.to_string();
                existing.3 = url.to_string();
            } else {
                self.attached_sessions.push((sid.to_string(), tid.to_string(), ttype.to_string(), url.to_string()));
            }
        } else if method == "Target.targetInfoChanged" {
            let Some(tid) = info.and_then(|i| i.get("targetId")).and_then(Value::as_str) else { return };
            let url = info.and_then(|i| i.get("url")).and_then(Value::as_str).unwrap_or("");
            if let Some(existing) = self.attached_sessions.iter_mut().find(|x| x.1 == tid) {
                existing.3 = url.to_string();
            }
        } else if method == "Runtime.executionContextCreated" {
            let Some(ctx) = params.get("context") else { return };
            let Some(context_id) = ctx.get("id").and_then(Value::as_i64) else { return };
            let origin = ctx.get("origin").and_then(Value::as_str).unwrap_or("").to_string();
            let aux = ctx.get("auxData");
            let frame_id = aux.and_then(|a| a.get("frameId")).and_then(Value::as_str).unwrap_or("").to_string();
            let is_default = aux.and_then(|a| a.get("isDefault")).and_then(Value::as_bool).unwrap_or(false);
            if let Some(existing) = self
                .execution_contexts
                .iter_mut()
                .find(|c| c.session_id == top_sid && c.context_id == context_id)
            {
                existing.frame_id = frame_id;
                existing.origin = origin;
                existing.is_default = is_default;
            } else {
                self.execution_contexts.push(ExecutionContextInfo {
                    session_id: top_sid.to_string(),
                    context_id,
                    frame_id,
                    origin,
                    is_default,
                });
            }
        } else if method == "Runtime.executionContextDestroyed" {
            if let Some(cid) = params.get("executionContextId").and_then(Value::as_i64) {
                self.execution_contexts
                    .retain(|c| !(c.session_id == top_sid && c.context_id == cid));
            }
        } else if method == "Runtime.executionContextsCleared" {
            self.execution_contexts.retain(|c| c.session_id != top_sid);
        }
    }

    /// Restituisce `(session_id, context_id)` dell'execution context JS corrispondente a `origin_substr` o `frame_id`.
    /// Dà priorità ai contesti principali (`is_default == true`).
    pub fn find_execution_context(&self, origin_substr: &str, frame_id: Option<&str>) -> Option<(String, i64)> {
        let matches = |c: &&ExecutionContextInfo| -> bool {
            c.origin.contains(origin_substr)
                || frame_id.map(|fid| !fid.is_empty() && c.frame_id == fid).unwrap_or(false)
        };
        self.execution_contexts
            .iter()
            .filter(|c| c.is_default)
            .find(matches)
            .or_else(|| self.execution_contexts.iter().find(matches))
            .map(|c| (c.session_id.clone(), c.context_id))
    }

    /// Restituisce il `sessionId` del primo target `iframe`/`page` il cui URL contiene `url_substr`
    /// (escludendo rigorosamente `service_worker` e `worker` che non hanno `document`).
    pub fn find_attached_session(&self, url_substr: &str) -> Option<String> {
        self.attached_sessions
            .iter()
            .find(|(_, _, ttype, url)| {
                (ttype == "iframe" || ttype == "page") && url.contains(url_substr)
            })
            .map(|(sid, _, _, _)| sid.clone())
    }

    /// Restituisce il `sessionId` già collegato per uno specifico `targetId`, se presente.
    pub fn find_session_by_target_id(&self, target_id: &str) -> Option<String> {
        self.attached_sessions
            .iter()
            .find(|(_, tid, _, _)| tid == target_id)
            .map(|(sid, _, _, _)| sid.clone())
    }

    /// Raccoglie gli eventi CDP asincroni in arrivo per un intervallo limitato senza bloccare.
    pub fn poll_events(&mut self, wait: Duration) -> Result<()> {
        let deadline = Instant::now() + wait;
        let _ = self.reader.get_ref().set_read_timeout(Some(Duration::from_millis(120)));
        let mut text_buf = Vec::new();
        while Instant::now() < deadline {
            match read_server_frame(&mut self.reader) {
                Ok((fin, opcode, payload)) => match opcode {
                    0x09 => { let _ = self.send_frame(0x0A, &payload); }
                    0x0A => {}
                    0x08 => break,
                    0x01 | 0x00 => {
                        if opcode == 0x01 { text_buf.clear(); }
                        text_buf.extend_from_slice(&payload);
                        if !fin { continue; }
                        if let Ok(val) = serde_json::from_slice::<Value>(&text_buf) {
                            self.record_event(&val);
                        }
                    }
                    _ => {}
                },
                Err(e) => {
                    if let Some(io_err) = e.downcast_ref::<std::io::Error>() {
                        if matches!(io_err.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) {
                            break;
                        }
                    }
                    break;
                }
            }
        }
        let _ = self.reader.get_ref().set_read_timeout(Some(Duration::from_secs(45)));
        Ok(())
    }

    /// Invia un frame WebSocket mascherato lato client.
    fn send_frame(&mut self, opcode: u8, payload: &[u8]) -> Result<()> {
        let mask = [0x37, 0xFA, 0x21, 0x3D];
        let frame = encode_client_frame(opcode, payload, mask);
        self.reader.get_mut().write_all(&frame)?;
        self.reader.get_mut().flush()?;
        Ok(())
    }

    /// Invia un comando JSON CDP e attende la risposta con lo stesso `id`, ignorando gli eventi asincroni.
    pub fn call(&mut self, method: &str, params: Value, session_id: Option<&str>) -> Result<Value> {
        let id = self.next_id;
        self.next_id += 1;
        let mut msg = json!({ "id": id, "method": method, "params": params });
        if let Some(sid) = session_id {
            msg["sessionId"] = Value::String(sid.to_string());
        }
        let encoded = serde_json::to_vec(&msg)?;
        self.send_frame(0x01, &encoded)?;

        let mut text_buf = Vec::new();
        loop {
            let (fin, opcode, payload) = read_server_frame(&mut self.reader)?;
            match opcode {
                0x09 => {
                    self.send_frame(0x0A, &payload)?;
                }
                0x0A => {}
                0x08 => bail!("Connessione WebSocket CDP chiusa dal browser"),
                0x01 | 0x00 => {
                    if opcode == 0x01 {
                        text_buf.clear();
                    }
                    text_buf.extend_from_slice(&payload);
                    if !fin {
                        continue;
                    }
                    let val: Value = serde_json::from_slice(&text_buf)
                        .with_context(|| format!("JSON CDP non valido per {method}"))?;
                    if val.get("id").and_then(Value::as_u64) == Some(id) {
                        if let Some(err) = val.get("error") {
                            let em = err.get("message").and_then(Value::as_str).unwrap_or("errore CDP");
                            return Err(anyhow!("Errore CDP in {method}: {em}"));
                        }
                        return Ok(val.get("result").cloned().unwrap_or(Value::Null));
                    } else {
                        self.record_event(&val);
                    }
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifica l'implementazione SHA-1 + Base64 usando il vettore ufficiale RFC 6455.
    #[test]
    fn test_ws_accept_rfc6455_vector() {
        assert_eq!(
            compute_ws_accept("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

    /// Verifica codifica e decodifica di frame WebSocket client mascherato.
    #[test]
    fn test_ws_client_frame_masking() {
        let payload = b"{\"id\":1}";
        let mask = [1, 2, 3, 4];
        let frame = encode_client_frame(0x01, payload, mask);
        assert_eq!(frame[0], 0x81);
        assert_eq!(frame[1], 0x80 | payload.len() as u8);
        let decoded: Vec<u8> = frame[6..].iter().enumerate().map(|(i, &b)| b ^ mask[i % 4]).collect();
        assert_eq!(decoded, payload);
    }

    /// Verifica che `http_get_localhost` ritorni subito su HTTP/1.1 keep-alive usando `Content-Length`.
    #[test]
    fn test_http_get_keepalive_content_length() {
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let body = r#"{"webSocketDebuggerUrl":"ws://127.0.0.1:9229/devtools/browser/abc"}"#;
        let server = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut br = BufReader::new(sock.try_clone().unwrap());
            loop {
                let mut line = String::new();
                br.read_line(&mut line).unwrap();
                if line == "\r\n" || line == "\n" || line.is_empty() { break; }
            }
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            sock.write_all(resp.as_bytes()).unwrap();
            sock.flush().unwrap();
            // Mantiene il socket aperto come fa Chrome DevTools
            std::thread::sleep(Duration::from_secs(2));
        });
        let t0 = Instant::now();
        let got = http_get_localhost(port, "/json/version").unwrap();
        assert!(t0.elapsed() < Duration::from_millis(800), "Non deve attendere EOF keep-alive");
        assert_eq!(got, body);
        let _ = server.join();
    }

    /// Verifica cattura di eventi OOPIF `Target.attachedToTarget` e successivo `Target.targetInfoChanged`.
    #[test]
    fn test_cdp_captures_attached_iframe_session() {
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut br = BufReader::new(sock.try_clone().unwrap());
            loop {
                let mut line = String::new();
                br.read_line(&mut line).unwrap();
                if line == "\r\n" || line == "\n" || line.is_empty() { break; }
            }
            let accept = compute_ws_accept("dGhlIHNhbXBsZSBub25jZQ==");
            let resp = format!("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n");
            sock.write_all(resp.as_bytes()).unwrap();
            let _ = read_server_frame(&mut br).unwrap();
            let send_text = |s: &mut TcpStream, txt: &str| {
                let b = txt.as_bytes();
                let mut f = vec![0x81, b.len() as u8];
                if b.len() > 125 {
                    f = vec![0x81, 126, ((b.len() >> 8) & 0xFF) as u8, (b.len() & 0xFF) as u8];
                }
                f.extend_from_slice(b);
                s.write_all(&f).unwrap();
            };
            let sw = r#"{"method":"Target.attachedToTarget","params":{"sessionId":"SID_SW","targetInfo":{"targetId":"TID_SW","type":"service_worker","url":"https://ippica-static.snai.it/ngsw-worker.js"}}}"#;
            let ev1 = r#"{"method":"Target.attachedToTarget","params":{"sessionId":"SID_IFRAME","targetInfo":{"targetId":"TID_IFR","type":"iframe","url":"about:blank"}}}"#;
            let ev2 = r#"{"method":"Target.targetInfoChanged","params":{"targetInfo":{"targetId":"TID_IFR","type":"iframe","url":"https://ippica-static.snai.it/?theme=dark"}}}"#;
            send_text(&mut sock, sw);
            send_text(&mut sock, ev1);
            send_text(&mut sock, ev2);
            send_text(&mut sock, r#"{"id":1,"result":{"ok":true}}"#);
        });
        let mut cdp = CdpClient::connect(port, "/devtools/browser/test").unwrap();
        let res = cdp.call("Target.setAutoAttach", json!({ "autoAttach": true }), Some("SID_PAGE")).unwrap();
        assert_eq!(res["ok"], json!(true));
        assert_eq!(cdp.find_attached_session("ippica-static.snai.it").as_deref(), Some("SID_IFRAME"));
        assert_eq!(cdp.find_session_by_target_id("TID_IFR").as_deref(), Some("SID_IFRAME"));
        server.join().unwrap();
    }

    /// Verifica cattura del contesto JS di un iframe same-site dentro `page_sid` tramite `Runtime.executionContextCreated`.
    #[test]
    fn test_cdp_captures_same_site_iframe_execution_context() {
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut br = BufReader::new(sock.try_clone().unwrap());
            loop {
                let mut line = String::new();
                br.read_line(&mut line).unwrap();
                if line == "\r\n" || line == "\n" || line.is_empty() { break; }
            }
            let accept = compute_ws_accept("dGhlIHNhbXBsZSBub25jZQ==");
            let resp = format!("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n");
            sock.write_all(resp.as_bytes()).unwrap();
            let _ = read_server_frame(&mut br).unwrap();
            let send_text = |s: &mut TcpStream, txt: &str| {
                let b = txt.as_bytes();
                let mut f = vec![0x81, b.len() as u8];
                if b.len() > 125 {
                    f = vec![0x81, 126, ((b.len() >> 8) & 0xFF) as u8, (b.len() & 0xFF) as u8];
                }
                f.extend_from_slice(b);
                s.write_all(&f).unwrap();
            };
            let ctx1 = r#"{"method":"Runtime.executionContextCreated","sessionId":"SID_PAGE","params":{"context":{"id":1,"origin":"https://www.snai.it","auxData":{"isDefault":true,"frameId":"F_MAIN"}}}}"#;
            let ctx2 = r#"{"method":"Runtime.executionContextCreated","sessionId":"SID_PAGE","params":{"context":{"id":7,"origin":"https://ippica-static.snai.it","auxData":{"isDefault":true,"frameId":"F_IPPICA"}}}}"#;
            send_text(&mut sock, ctx1);
            send_text(&mut sock, ctx2);
            send_text(&mut sock, r#"{"id":1,"result":{}}"#);
        });
        let mut cdp = CdpClient::connect(port, "/devtools/browser/test").unwrap();
        let _ = cdp.call("Runtime.enable", json!({}), Some("SID_PAGE")).unwrap();
        assert_eq!(
            cdp.find_execution_context("ippica-static.snai.it", None),
            Some(("SID_PAGE".to_string(), 7))
        );
        assert_eq!(
            cdp.find_execution_context("other-frame", Some("F_IPPICA")),
            Some(("SID_PAGE".to_string(), 7))
        );
        server.join().unwrap();
    }
}
