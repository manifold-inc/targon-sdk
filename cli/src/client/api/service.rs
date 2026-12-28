use reqwest::Url;

use crate::client::error::{ClientError, Result};
use crate::client::http::HttpClient;
use crate::client::types::{ServiceDocument, MAX_SERVICE_DOCUMENT_BYTES};

#[derive(Debug, Clone)]
pub struct ServiceApi {
    http: HttpClient,
}

impl ServiceApi {
    pub(crate) fn new(http: HttpClient) -> Self {
        Self { http }
    }

    /// Fetch and validate a gamma service document. Relative URLs inside the
    /// document are resolved against `document_url`.
    pub async fn fetch(&self, document_url: &str) -> Result<ServiceDocument> {
        validate_document_url(document_url)?;
        let bytes = self
            .http
            .get_absolute_bytes(document_url, MAX_SERVICE_DOCUMENT_BYTES)
            .await?;
        let mut document: ServiceDocument =
            serde_json::from_slice(&bytes).map_err(|e| ClientError::Decode(e.to_string()))?;
        document
            .resolve_urls(document_url)
            .map_err(|e| ClientError::InvalidConfig(e.to_string()))?;
        Ok(document)
    }
}

/// Service documents must come over TLS; plain HTTP is only accepted on the
/// loopback interface (the mock server used by tests and local development).
pub fn validate_document_url(url: &str) -> Result<Url> {
    let parsed = Url::parse(url).map_err(|e| ClientError::InvalidConfig(format!("{url}: {e}")))?;
    match parsed.scheme() {
        "https" => Ok(parsed),
        "http" if is_loopback(&parsed) => Ok(parsed),
        scheme => Err(ClientError::InvalidConfig(format!(
            "{url}: service document url must be https (http is only allowed for localhost); got {scheme}"
        ))),
    }
}

fn is_loopback(url: &Url) -> bool {
    matches!(
        url.host_str(),
        Some("localhost" | "127.0.0.1" | "::1" | "[::1]")
    )
}
