use crate::client::error::Result;
use crate::client::http::HttpClient;
use crate::client::types::{Balance, Balances};

#[derive(Debug, Clone)]
pub struct BalanceApi {
    http: HttpClient,
}

impl BalanceApi {
    pub(crate) fn new(http: HttpClient) -> Self {
        Self { http }
    }

    /// Spendable balance of the signing hotkey, however it was funded. Unlike
    /// the unparameterized call this needs no account: an uncredited hotkey
    /// reads as zeros, which is what the gamma balance URL promises.
    pub async fn for_hotkey(&self, hotkey: &str) -> Result<Balance> {
        self.http
            .get_query("/me/balance", &[("hotkey", hotkey.to_string())])
            .await
    }

    /// Balance of one organization the caller is a member of.
    pub async fn for_org(&self, org: &str) -> Result<Balance> {
        self.http
            .get_query("/me/balance", &[("org", org.to_string())])
            .await
    }

    /// Every org the bearer token's user belongs to.
    pub async fn list(&self) -> Result<Balances> {
        self.http.get("/me/balance").await
    }

    /// Balance fetched from a service document's payment balance URL, with the
    /// hotkey appended while preserving any query the URL already carries.
    pub async fn get(&self, balance_url: &str, hotkey: &str) -> Result<Balance> {
        self.http
            .get_absolute_query(balance_url, &[("hotkey", hotkey.to_string())])
            .await
    }
}
