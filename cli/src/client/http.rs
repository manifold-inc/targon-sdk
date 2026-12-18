use bytes::Bytes;
use futures_util::Stream;
use reqwest::header::{HeaderMap, HeaderValue, ACCEPT, AUTHORIZATION, CONTENT_TYPE};
use reqwest::{Client, Method, Request, RequestBuilder, Response, Url};
use serde::de::DeserializeOwned;
use serde::Serialize;

use crate::auth::{hotkey, Auth};

use super::config::ClientConfig;
use super::error::{ClientError, Result};

const HDR_VERSION: &str = "x-bittensor-version";
const HDR_HOTKEY: &str = "x-bittensor-hotkey";
const HDR_RECEIVER: &str = "x-bittensor-receiver";
const HDR_NONCE: &str = "x-bittensor-nonce";
const HDR_SIGNATURE: &str = "x-bittensor-signature";

#[derive(Debug, Clone)]
pub struct HttpClient {
    inner: Client,
    config: ClientConfig,
}

impl HttpClient {
    pub fn new(config: ClientConfig) -> Result<Self> {
        let inner = Client::builder()
            .user_agent(concat!("targon-cli/", env!("CARGO_PKG_VERSION")))
            .build()?;

        Ok(Self { inner, config })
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
                let mut value = HeaderValue::from_str(&format!("Bearer {token}"))
                    .map_err(|e| ClientError::InvalidConfig(e.to_string()))?;
                value.set_sensitive(true);
                request.headers_mut().insert(AUTHORIZATION, value);
            }
            Some(Auth::Hotkey(signer)) => {
                let target = target(request.url());
                let body = request
                    .body()
                    .and_then(reqwest::Body::as_bytes)
                    .unwrap_or_default();
                let signed = signer.sign(request.method().as_str(), &target, body);

                let headers = request.headers_mut();
                insert(headers, HDR_VERSION, hotkey::VERSION, false)?;
                insert(headers, HDR_HOTKEY, signer.ss58(), false)?;
                insert(headers, HDR_RECEIVER, signer.receiver(), false)?;
                insert(headers, HDR_NONCE, &signed.nonce.to_string(), false)?;
                insert(headers, HDR_SIGNATURE, &signed.signature, true)?;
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

    let mut error = match serde_json::from_str::<ErrorBody>(&body) {
        Ok(parsed) if !parsed.error.is_empty() => ClientError::Api {
            status,
            reason: parsed.reason,
            message: parsed.error,
        },
        _ => ClientError::Api {
            status,
            reason: String::new(),
            message: body,
        },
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
