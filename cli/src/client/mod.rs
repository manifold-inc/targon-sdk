use std::time::Duration;

use crate::auth::Auth;

pub mod api;
pub mod config;
pub mod error;
pub mod http;
pub mod pagination;
pub mod types;

pub use config::{ClientConfig, DEFAULT_BASE_URL};
pub use error::{ClientError, Result};
pub use pagination::{List, Page};

use api::{
    ApiTokens, BalanceApi, CreditsApi, InventoryApi, Members, Orgs, Projects, ServiceTokens,
    SshKeys, VersionApi, WalletApi, Workloads,
};
use http::HttpClient;

#[derive(Debug, Clone)]
pub struct Client {
    http: HttpClient,
}

impl Client {
    pub fn new(config: ClientConfig) -> Result<Self> {
        Ok(Self {
            http: HttpClient::new(config)?,
        })
    }

    pub fn builder() -> ClientBuilder {
        ClientBuilder::default()
    }

    pub fn auth(&self) -> Option<&Auth> {
        self.http.auth()
    }

    pub fn workloads(&self, org: impl Into<String>) -> Workloads {
        Workloads::new(self.http.clone(), org)
    }

    pub fn ssh_keys(&self, org: impl Into<String>) -> SshKeys {
        SshKeys::new(self.http.clone(), org)
    }

    pub fn projects(&self, org: impl Into<String>) -> Projects {
        Projects::new(self.http.clone(), org)
    }

    pub fn orgs(&self) -> Orgs {
        Orgs::new(self.http.clone())
    }

    pub fn members(&self, org: impl Into<String>) -> Members {
        Members::new(self.http.clone(), org)
    }

    pub fn service_tokens(&self, org: impl Into<String>) -> ServiceTokens {
        ServiceTokens::new(self.http.clone(), org)
    }

    pub fn api_tokens(&self) -> ApiTokens {
        ApiTokens::new(self.http.clone())
    }

    pub fn wallet(&self, org: impl Into<String>) -> WalletApi {
        WalletApi::new(self.http.clone(), org)
    }

    pub fn credits(&self, org: impl Into<String>) -> CreditsApi {
        CreditsApi::new(self.http.clone(), org)
    }

    pub fn balance(&self) -> BalanceApi {
        BalanceApi::new(self.http.clone())
    }

    pub fn inventory(&self) -> InventoryApi {
        InventoryApi::new(self.http.clone())
    }

    pub fn version(&self) -> VersionApi {
        VersionApi::new(self.http.clone())
    }
}

#[derive(Debug, Default)]
pub struct ClientBuilder {
    base_url: Option<String>,
    auth: Option<Auth>,
    timeout: Option<Duration>,
}

impl ClientBuilder {
    pub fn auth(mut self, auth: Option<Auth>) -> Self {
        self.auth = auth;
        self
    }

    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    pub fn build(self) -> Result<Client> {
        let mut config = ClientConfig::new(self.auth);
        if let Some(base_url) = self.base_url {
            config.base_url = base_url;
        }
        if let Some(timeout) = self.timeout {
            config.timeout = timeout;
        }

        Client::new(config)
    }
}
