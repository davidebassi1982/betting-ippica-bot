use anyhow::{bail, Context, Result};
use reqwest::header::{HeaderMap, HeaderValue, ACCEPT, ACCEPT_LANGUAGE};
use reqwest::{Client, StatusCode};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Semaphore;
use tokio::time::sleep;
use tracing::{debug, warn};
use url::Url;

pub const BASE_URL: &str = "https://ippica.snai.it";

#[derive(Clone)]
pub struct SnaiClient {
    http: Client,
    base_url: Url,
    semaphore: Arc<Semaphore>,
    delay: Duration,
}

impl SnaiClient {
    pub fn new(concurrency: usize, delay_ms: u64) -> Result<Self> {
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

        let http = Client::builder()
            .cookie_store(true)
            .default_headers(headers)
            .user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
            .timeout(Duration::from_secs(25))
            .connect_timeout(Duration::from_secs(12))
            .redirect(reqwest::redirect::Policy::limited(6))
            .build()
            .context("Impossibile creare il client HTTP reqwest")?;

        let base_url = Url::parse(BASE_URL)?;
        let permits = concurrency.max(1);
        Ok(Self {
            http,
            base_url,
            semaphore: Arc::new(Semaphore::new(permits)),
            delay: Duration::from_millis(delay_ms),
        })
    }

    pub fn resolve_url(&self, href: &str) -> Result<String> {
        resolve_url_against(&self.base_url, href)
    }

    pub async fn fetch_html(&self, url: &str) -> Result<String> {
        let full_url = self.resolve_url(url)?;
        let _permit = self
            .semaphore
            .acquire()
            .await
            .context("Semaforo HTTP chiuso")?;

        let backoffs = [400u64, 1200, 3000];
        let mut last_err: Option<anyhow::Error> = None;

        for attempt in 0..=backoffs.len() {
            if attempt > 0 {
                let wait_ms = backoffs[attempt - 1];
                warn!(url = %full_url, attempt, wait_ms, "Nuovo tentativo HTTP");
                sleep(Duration::from_millis(wait_ms)).await;
            } else if !self.delay.is_zero() {
                sleep(self.delay).await;
            }

            debug!(url = %full_url, attempt, "GET HTML");
            let resp = match self.http.get(&full_url).send().await {
                Ok(r) => r,
                Err(e) => {
                    last_err = Some(anyhow::Error::new(e).context(format!("GET {full_url}")));
                    continue;
                }
            };

            let status = resp.status();
            if status.is_success() {
                let text = resp
                    .text()
                    .await
                    .with_context(|| format!("Lettura body HTTP da {full_url}"))?;
                return Ok(text);
            }

            if status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error() {
                last_err = Some(anyhow::anyhow!("HTTP {status} su {full_url}"));
                continue;
            }

            bail!("HTTP {status} non recuperabile su {full_url}");
        }

        Err(last_err.unwrap_or_else(|| anyhow::anyhow!("Errore HTTP sconosciuto su {full_url}")))
    }
}

pub fn resolve_url_against(base: &Url, href: &str) -> Result<String> {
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
