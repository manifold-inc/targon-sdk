use std::time::Duration;

use crate::auth::Auth;

pub const DEFAULT_BASE_URL: &str = "https://api.targon.com";
pub const API_VERSION: &str = "/tha/v3";
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);
pub const DEFAULT_MAX_RETRIES: u32 = 2;
pub const DEFAULT_SERVICE_DOCUMENT_URL: &str = "https://targon.com/bittensor/gamma.json";

#[derive(Debug, Clone)]
pub struct ClientConfig {
    pub base_url: String,
    /// `None` for the unauthenticated endpoints; every other request carries
    /// either a bearer token or a `btauth/1` signature.
    pub auth: Option<Auth>,
    pub timeout: Duration,
    pub max_retries: u32,
}

impl ClientConfig {
    pub fn new(auth: Option<Auth>) -> Self {
        Self {
            base_url: DEFAULT_BASE_URL.to_string(),
            auth,
            timeout: DEFAULT_TIMEOUT,
            max_retries: DEFAULT_MAX_RETRIES,
        }
    }

    pub fn url(&self, path: &str) -> String {
        format!(
            "{}{}{}",
            self.base_url.trim_end_matches('/'),
            API_VERSION,
            path
        )
    }
}
