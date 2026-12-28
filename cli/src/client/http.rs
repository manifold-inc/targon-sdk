use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use reqwest::header::{HeaderMap, HeaderValue, ACCEPT, AUTHORIZATION, CONTENT_TYPE};
use reqwest::{Client, Method, Request, RequestBuilder, Response, Url};
use serde::de::DeserializeOwned;
use serde::Serialize;

use crate::auth::{hotkey, Auth};

use super::config::ClientConfig;
use super::error::{ClientError, Result};

#[derive(Debug, Clone)]
pub struct HttpClient {
    inner: Client,
    /// Used for public service-document fetches: never follows redirects.
    no_redirect: Client,
    config: ClientConfig,
}

impl HttpClient {
    pub fn new(config: ClientConfig) -> Result<Self> {
        let mut builder =
            Client::builder().user_agent(concat!("targon-cli/", env!("CARGO_PKG_VERSION")));
        // A signed request must never be replayed to a redirect target: the
        // signature pins the original target and a 3xx is an error to report.
        if matches!(config.auth, Some(Auth::Hotkey(_))) {
            builder = builder.redirect(reqwest::redirect::Policy::none());
        }
        let inner = builder.build()?;
        let no_redirect = Client::builder()
            .user_agent(concat!("targon-cli/", env!("CARGO_PKG_VERSION")))
            .redirect(reqwest::redirect::Policy::none())
            .build()?;

        Ok(Self {
            inner,
            no_redirect,
            config,
        })
    }

    pub fn auth(&self) -> Option<&Auth> {
        self.config.auth.as_ref()
    }

    pub async fn get<T: DeserializeOwned>(&self, path: &str) -> Result<T> {
        self.send_json(self.request(Method::GET, path)).await
    }

    pub async fn get_query<T: DeserializeOwned>(
        &self,
        path: &str,
        query: &[(&str, String)],
    ) -> Result<T> {
        self.send_json(self.request(Method::GET, path).query(query))
            .await
    }

    pub async fn post<T: DeserializeOwned, B: Serialize>(&self, path: &str, body: &B) -> Result<T> {
        self.send_json(self.json_request(Method::POST, path, body)?)
            .await
    }

    pub async fn post_empty<T: DeserializeOwned>(&self, path: &str) -> Result<T> {
        self.send_json(self.request(Method::POST, path)).await
    }

    pub async fn patch<T: DeserializeOwned, B: Serialize>(
        &self,
        path: &str,
        body: &B,
    ) -> Result<T> {
        self.send_json(self.json_request(Method::PATCH, path, body)?)
            .await
    }

    pub async fn put<T: DeserializeOwned, B: Serialize>(&self, path: &str, body: &B) -> Result<T> {
        self.send_json(self.json_request(Method::PUT, path, body)?)
            .await
    }

    pub async fn put_empty<T: DeserializeOwned>(&self, path: &str) -> Result<T> {
        self.send_json(self.request(Method::PUT, path)).await
    }

    pub async fn delete(&self, path: &str) -> Result<()> {
        self.send(
            self.request(Method::DELETE, path)
                .timeout(self.config.timeout),
        )
        .await?;
        Ok(())
    }

    pub async fn get_text(&self, path: &str, query: &[(&str, String)]) -> Result<String> {
        let resp = self
            .send(self.request(Method::GET, path).query(query))
            .await?;
        Ok(resp.text().await?)
    }

    pub async fn stream(
        &self,
        path: &str,
        query: &[(&str, String)],
    ) -> Result<impl Stream<Item = reqwest::Result<Bytes>>> {
        // Log following stays open indefinitely, so no per-request timeout is applied.
        let resp = self
            .send(
                self.request(Method::GET, path)
                    .query(query)
                    .header(ACCEPT, "text/plain"),
            )
            .await?;
        Ok(resp.bytes_stream())
    }

    pub async fn post_stream(
        &self,
        path: &str,
        query: &[(&str, String)],
    ) -> Result<impl Stream<Item = reqwest::Result<Bytes>>> {
        // Exec keeps the connection open while the command runs, so no timeout is applied.
        let resp = self
            .send(
                self.request(Method::POST, path)
                    .query(query)
                    .header(ACCEPT, "text/plain"),
            )
            .await?;
        Ok(resp.bytes_stream())
    }

    /// GET an absolute URL (a service document's balance URL, for example),
    /// not a path under the configured base URL.
    pub async fn get_absolute<T: DeserializeOwned>(&self, url: &str) -> Result<T> {
        self.send_json(
            self.inner
                .request(Method::GET, url)
                .timeout(self.config.timeout),
        )
        .await
    }

    /// GET an absolute URL with extra query parameters appended to whatever
    /// query it already carries.
    pub async fn get_absolute_query<T: DeserializeOwned>(
        &self,
        url: &str,
        query: &[(&str, String)],
    ) -> Result<T> {
        let mut url =
            Url::parse(url).map_err(|e| ClientError::InvalidConfig(format!("{url}: {e}")))?;
        {
            let mut pairs = url.query_pairs_mut();
            for (name, value) in query {
                pairs.append_pair(name, value);
            }
        }
        self.send_json(
            self.inner
                .request(Method::GET, url)
                .timeout(self.config.timeout),
        )
        .await
    }

    /// GET an absolute URL as raw bytes, refusing responses larger than
    /// `max_bytes` before buffering them in full. Service documents are public:
    /// the request is unsigned and redirects are not followed.
    pub async fn get_absolute_bytes(&self, url: &str, max_bytes: usize) -> Result<Vec<u8>> {
        let resp = self
            .no_redirect
            .request(Method::GET, url)
            .timeout(self.config.timeout)
            .send()
            .await?;
        let resp = self.check(resp).await?;

        if let Some(length) = resp.content_length() {
            if length > max_bytes as u64 {
                return Err(ClientError::Decode(format!(
                    "response from {url} is {length} bytes; limit is {max_bytes}"
                )));
            }
        }

        let mut body =
            Vec::with_capacity(resp.content_length().unwrap_or(0).min(max_bytes as u64) as usize);
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            if body.len() + chunk.len() > max_bytes {
                return Err(ClientError::Decode(format!(
                    "response from {url} exceeds {max_bytes} bytes"
                )));
            }
            body.extend_from_slice(&chunk);
        }
        Ok(body)
    }

    fn request(&self, method: Method, path: &str) -> RequestBuilder {
        self.inner.request(method, self.config.url(path))
    }

    /// Serialize the body ourselves so the bytes that get hashed and signed are
    /// the bytes on the wire.
    fn json_request<B: Serialize>(
        &self,
        method: Method,
        path: &str,
        body: &B,
    ) -> Result<RequestBuilder> {
        let bytes = serde_json::to_vec(body).map_err(|e| ClientError::Encode(e.to_string()))?;
        Ok(self
            .request(method, path)
            .header(CONTENT_TYPE, "application/json")
            .body(bytes))
    }

    async fn send_json<T: DeserializeOwned>(&self, req: RequestBuilder) -> Result<T> {
        let resp = self.send(req.timeout(self.config.timeout)).await?;
        let bytes = resp.bytes().await?;
        serde_json::from_slice(&bytes).map_err(|e| ClientError::Decode(e.to_string()))
    }

    async fn send(&self, builder: RequestBuilder) -> Result<Response> {
        // Only idempotent methods are safe to retry, and every retry re-builds
        // the request so a signed request gets a fresh nonce. Bearer and
        // unknown auth keep the pre-btauth no-retry behaviour.
        let max_retries =
            if matches!(self.config.auth, Some(Auth::Hotkey(_))) && allows_retry(&builder) {
                self.config.max_retries
            } else {
                0
            };
        let mut retries = 0;
        let mut builder = builder;
        loop {
            let next = if retries < max_retries {
                builder.try_clone()
            } else {
                None
            };
            match self.send_once(builder).await {
                Ok(resp) => return Ok(resp),
                Err(err) if err.is_retryable() && next.is_some() => {
                    retries += 1;
                    builder = next.expect("checked above");
                }
                Err(err) => return Err(err),
            }
        }
    }

    async fn send_once(&self, builder: RequestBuilder) -> Result<Response> {
        let request = self.authorize(builder.build()?)?;
        let resp = self.inner.execute(request).await?;
        self.check(resp).await
    }

    /// Add the credential to a built request. `btauth/1` signs the target and
    /// body exactly as reqwest is about to send them, so nothing re-encodes
    /// them afterwards.
    fn authorize(&self, mut request: Request) -> Result<Request> {
        match &self.config.auth {
            None => {}
            Some(Auth::Bearer(token)) => {
                // The bearer API key is only ever sent to the configured Targon
                // API origin, never to a host named by a service document.
                if same_origin(&self.config.base_url, request.url()) {
                    let mut value = HeaderValue::from_str(&format!("Bearer {token}"))
                        .map_err(|e| ClientError::InvalidConfig(e.to_string()))?;
                    value.set_sensitive(true);
                    request.headers_mut().insert(AUTHORIZATION, value);
                }
            }
            Some(Auth::Hotkey(signer)) => {
                let target = target(request.url());
                let signed = {
                    let body = match request.body() {
                        None => &[][..],
                        Some(body) => body.as_bytes().ok_or_else(|| {
                            ClientError::Encode(
                                "cannot sign a request whose body is not in-memory bytes"
                                    .to_string(),
                            )
                        })?,
                    };
                    signer.sign(request.method().as_str(), &target, body)
                };

                let headers = request.headers_mut();
                headers.remove(AUTHORIZATION);
                insert(headers, hotkey::HDR_VERSION, hotkey::VERSION, false)?;
                insert(headers, hotkey::HDR_HOTKEY, signer.ss58(), false)?;
                insert(headers, hotkey::HDR_RECEIVER, signer.receiver(), false)?;
                insert(headers, hotkey::HDR_NONCE, &signed.nonce.to_string(), false)?;
                if let Some(crypto) = signer.scheme().crypto_header() {
                    insert(headers, hotkey::HDR_CRYPTO, crypto, false)?;
                }
                insert(headers, hotkey::HDR_SIGNATURE, &signed.signature, true)?;
            }
        }
        Ok(request)
    }

    async fn check(&self, resp: Response) -> Result<Response> {
        if resp.status().is_success() {
            return Ok(resp);
        }
        let org_prefix = format!("{}/orgs/", super::config::API_VERSION);
        let org_scoped = resp.url().path().starts_with(&org_prefix);
        let mut error = error_from_response(resp).await;
        // A hotkey that is not an active member of the org in the path is
        // indistinguishable from a bad signature on the wire: both are 401.
        if org_scoped
            && self.config.auth.as_ref().is_some_and(Auth::is_hotkey)
            && matches!(&error, ClientError::Api { status: 401, .. })
        {
            if let ClientError::Api { message, .. } = &mut error {
                message.push_str(
                    "\nthe signing hotkey may not be a member of this organization; list them with: targon org list",
                );
            }
        }
        Err(error)
    }
}

fn allows_retry(builder: &RequestBuilder) -> bool {
    builder
        .try_clone()
        .and_then(|clone| clone.build().ok())
        .is_some_and(|request| matches!(*request.method(), Method::GET | Method::HEAD))
}

/// Scheme, host and port must match the configured API base URL before a
/// bearer token is attached to a request.
fn same_origin(base_url: &str, url: &Url) -> bool {
    let Ok(base) = Url::parse(base_url) else {
        return false;
    };
    base.scheme() == url.scheme()
        && base.host_str() == url.host_str()
        && base.port_or_known_default() == url.port_or_known_default()
}

/// Path plus query exactly as the request line will carry them.
fn target(url: &Url) -> String {
    match url.query() {
        Some(query) => format!("{}?{query}", url.path()),
        None => url.path().to_string(),
    }
}

fn insert(headers: &mut HeaderMap, name: &'static str, value: &str, sensitive: bool) -> Result<()> {
    let mut value = HeaderValue::from_str(value)
        .map_err(|e| ClientError::InvalidConfig(format!("{name}: {e}")))?;
    if sensitive {
        value.set_sensitive(true);
    }
    headers.insert(name, value);
    Ok(())
}

#[derive(serde::Deserialize)]
struct ErrorBody {
    #[serde(default)]
    error: String,
    #[serde(default)]
    reason: String,
}

async fn error_from_response(resp: Response) -> ClientError {
    let status = resp.status().as_u16();
    let body = resp.text().await.unwrap_or_default();

    let parsed = serde_json::from_str::<ErrorBody>(&body).ok();
    let reason = parsed
        .as_ref()
        .map(|parsed| parsed.reason.clone())
        .unwrap_or_default();
    let message = match parsed {
        Some(parsed) if !parsed.error.is_empty() => parsed.error,
        _ => body,
    };

    if status == 402 {
        // Keep the server's reason (e.g. INSUFFICIENT_BALANCE) visible in the
        // rendered error, the same way 4xx `Api` errors show theirs.
        let mut message = if reason.is_empty() {
            message
        } else {
            format!("{reason}: {message}")
        };
        message.push_str(
            "\nthe signing hotkey cannot cover this request; check the balance with: targon gamma balance",
        );
        return ClientError::InsufficientBalance { reason, message };
    }

    let mut error = ClientError::Api {
        status,
        reason,
        message,
    };

    if let ClientError::Api {
        reason, message, ..
    } = &mut error
    {
        if reason == "STALE_SIGNATURE" {
            message.push_str(
                "\nthe request was signed outside the accepted window; check the system clock",
            );
        }
    }
    error
}
