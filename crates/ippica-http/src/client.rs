//! Client HTTP asincrono riutilizzabile con semaforo di concorrenza, delay e retry con backoff.

use anyhow::{bail, Context, Result};
use ippica_contracts::{HttpBatchRequest, HttpFetchItem};
use reqwest::header::{HeaderMap, HeaderValue, ACCEPT, ACCEPT_LANGUAGE};
use reqwest::{Client, StatusCode};
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tokio::runtime::Runtime;
use tokio::sync::Semaphore;
use tokio::time::sleep;
use url::Url;

const BASE_URL: &str = "https://ippica.snai.it";

/// Restituisce un runtime Tokio condiviso per l'esecuzione dei batch nella DLL.
fn shared_runtime() -> Result<&'static Runtime> {
    static RT: OnceLock<std::result::Result<Runtime, String>> = OnceLock::new();
    let res = RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
            .enable_all()
            .build()
            .map_err(|e| e.to_string())
    });
    res.as_ref()
        .map_err(|e| anyhow::anyhow!("Impossibile avviare runtime Tokio: {e}"))
}

/// Costruisce un client `reqwest` configurato con cookie store e compressione gzip/brotli.
fn build_http_client() -> Result<Client> {
    let mut headers = HeaderMap::new();
    headers.insert(
        ACCEPT,
        HeaderValue::from_static(
            "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        ),
    );
    headers.insert(
        ACCEPT_LANGUAGE,
        HeaderValue::from_static("it-IT,it;q=0.9,en-US;q=0.8,en;q=0.7"),
    );

    Client::builder()
        .cookie_store(true)
        .default_headers(headers)
        .user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
        .timeout(Duration::from_secs(25))
        .connect_timeout(Duration::from_secs(12))
        .redirect(reqwest::redirect::Policy::limited(6))
        .build()
        .context("Impossibile creare client reqwest")
}

/// Restituisce il client HTTP persistente per mantenere i cookie di sessione tra chiamate.
fn shared_client() -> Result<&'static Client> {
    static CLIENT: OnceLock<std::result::Result<Client, String>> = OnceLock::new();
    let res = CLIENT.get_or_init(|| build_http_client().map_err(|e| format!("{e:#}")));
    res.as_ref()
        .map_err(|e| anyhow::anyhow!("Client HTTP non disponibile: {e}"))
}

/// Risolve un URL relativo rispetto al dominio base `https://ippica.snai.it`.
fn resolve_url(base: &Url, href: &str) -> Result<String> {
    let trimmed = href.trim();
    if trimmed.is_empty() {
        bail!("URL vuoto");
    }
    let resolved = if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        Url::parse(trimmed)?
    } else {
        base.join(trimmed)?
    };
    Ok(resolved.to_string())
}

/// Scarica una singola pagina HTML con fino a 3 tentativi e backoff progressivo.
async fn fetch_single(
    client: Client,
    base: Url,
    sem: Arc<Semaphore>,
    url: String,
    delay: Duration,
) -> HttpFetchItem {
    let full_url = match resolve_url(&base, &url) {
        Ok(u) => u,
        Err(e) => {
            return HttpFetchItem {
                url,
                html: None,
                error: Some(format!("{e:#}")),
            };
        }
    };

    let _permit = match sem.acquire().await {
        Ok(p) => p,
        Err(_) => {
            return HttpFetchItem {
                url: full_url,
                html: None,
                error: Some("Semaforo HTTP chiuso".into()),
            };
        }
    };

    let backoffs = [400u64, 1200, 3000];
    let mut last_err = String::from("Errore HTTP sconosciuto");

    for attempt in 0..=backoffs.len() {
        if attempt > 0 {
            sleep(Duration::from_millis(backoffs[attempt - 1])).await;
        } else if !delay.is_zero() {
            sleep(delay).await;
        }

        let resp = match client.get(&full_url).send().await {
            Ok(r) => r,
            Err(e) => {
                last_err = format!("GET {full_url}: {e}");
                continue;
            }
        };

        let status = resp.status();
        if status.is_success() {
            return match resp.text().await {
                Ok(html) => HttpFetchItem {
                    url: full_url,
                    html: Some(html),
                    error: None,
                },
                Err(e) => HttpFetchItem {
                    url: full_url,
                    html: None,
                    error: Some(format!("Lettura body fallita: {e}")),
                },
            };
        }

        if status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error() {
            last_err = format!("HTTP {status} su {full_url}");
            continue;
        }

        return HttpFetchItem {
            url: full_url.clone(),
            html: None,
            error: Some(format!("HTTP {status} non recuperabile su {full_url}")),
        };
    }

    HttpFetchItem {
        url: full_url,
        html: None,
        error: Some(last_err),
    }
}

/// Esegue in parallelo il download di tutte le URL richieste preservando l'ordine originale.
pub fn execute_batch(req: &HttpBatchRequest) -> Result<Vec<HttpFetchItem>> {
    if req.urls.is_empty() {
        return Ok(Vec::new());
    }
    let rt = shared_runtime()?;
    let client = shared_client()?;
    let base = Url::parse(BASE_URL)?;
    let sem = Arc::new(Semaphore::new(req.concurrency.max(1)));
    let delay = Duration::from_millis(req.delay_ms);

    let items = rt.block_on(async {
        let mut handles = Vec::with_capacity(req.urls.len());
        for url in req.urls.iter().cloned() {
            let c = client.clone();
            let b = base.clone();
            let s = Arc::clone(&sem);
            handles.push(tokio::spawn(fetch_single(c, b, s, url, delay)));
        }
        let mut out = Vec::with_capacity(handles.len());
        for h in handles {
            match h.await {
                Ok(item) => out.push(item),
                Err(e) => out.push(HttpFetchItem {
                    url: String::new(),
                    html: None,
                    error: Some(format!("Task HTTP interrotto: {e}")),
                }),
            }
        }
        out
    });
    Ok(items)
}
