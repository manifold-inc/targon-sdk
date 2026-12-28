//! The gamma service document: who publishes it, what services it exposes and
//! how payment for them works. Unknown fields and unknown service/payment types
//! are preserved so newer documents remain readable.

use reqwest::Url;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::auth::hotkey::DEFAULT_SERVICE_HOTKEY;
use crate::auth::validate_address;
use crate::client::error::{ClientError, Result};

pub const MAX_SERVICE_DOCUMENT_BYTES: usize = 8 * 1024 * 1024;
const BTAUTH_SIGNATURE: &str = "btauth/1";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ServiceDocument {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub publishers: Vec<Publisher>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub services: Vec<ServiceEntry>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub payments: Vec<Payment>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pricing: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub docs: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keys: Option<Value>,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Publisher {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub netuid: Option<u32>,
    #[serde(default)]
    pub hotkey: String,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServiceEntry {
    #[serde(rename = "type", default, skip_serializing_if = "String::is_empty")]
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec: Option<String>,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Payment {
    #[serde(rename = "type", default, skip_serializing_if = "String::is_empty")]
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub balance: Option<String>,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, Value>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct GammaPayment {
    pub balance_url: String,
    pub signature: String,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ServiceError {
    #[error("the service document has no gamma payment")]
    MissingGammaPayment,
    #[error("the gamma payment does not use btauth/1 (found: {0:?})")]
    MissingBtauthSignature(Option<String>),
    #[error("the gamma payment has no balance URL")]
    MissingBalanceUrl,
    #[error("balance URL must be https (http is only allowed on loopback): {0}")]
    InvalidBalanceUrl(String),
    #[error("the service document lists no publishers")]
    MissingPublishers,
    #[error("publisher hotkey '{0}' is not a valid ss58 address")]
    InvalidPublisher(String),
    #[error("receiver hotkey '{0}' is not a valid ss58 address")]
    InvalidReceiver(String),
    #[error("receiver hotkey '{0}' is not listed in the service document's publishers")]
    ReceiverNotListed(String),
    #[error("cannot choose a receiver hotkey: the service document lists several publishers ({0}); pass --receiver or configure a service hotkey")]
    AmbiguousReceiver(String),
    #[error("invalid url: {0}")]
    InvalidUrl(String),
}

impl ServiceDocument {
    pub fn gamma_payment(&self) -> Result<GammaPayment, ServiceError> {
        let gamma: Vec<&Payment> = self
            .payments
            .iter()
            .filter(|payment| payment.kind == "gamma")
            .collect();
        if gamma.is_empty() {
            return Err(ServiceError::MissingGammaPayment);
        }
        let payment = match gamma
            .iter()
            .find(|payment| payment.signature.as_deref() == Some(BTAUTH_SIGNATURE))
        {
            Some(payment) => *payment,
            None => {
                return Err(ServiceError::MissingBtauthSignature(
                    gamma[0].signature.clone(),
                ))
            }
        };

        let balance_url = payment
            .balance
            .as_deref()
            .map(str::trim)
            .filter(|balance| !balance.is_empty())
            .ok_or(ServiceError::MissingBalanceUrl)?
            .to_string();

        if self.publishers.is_empty() {
            return Err(ServiceError::MissingPublishers);
        }
        self.validate_publishers()?;
        validate_document_url(&balance_url)
            .map_err(|_| ServiceError::InvalidBalanceUrl(balance_url.clone()))?;

        Ok(GammaPayment {
            balance_url,
            signature: BTAUTH_SIGNATURE.to_string(),
        })
    }

    pub fn resolve_receiver(&self, configured: Option<&str>) -> Result<String, ServiceError> {
        if let Some(receiver) = configured {
            let receiver = validate_address(receiver)
                .map_err(|_| ServiceError::InvalidReceiver(receiver.to_string()))?;
            let listed = self
                .publishers
                .iter()
                .any(|publisher| publisher.hotkey.trim() == receiver);
            if !listed {
                return Err(ServiceError::ReceiverNotListed(receiver));
            }
            return Ok(receiver);
        }

        self.validate_publishers()?;
        let mut unique: Vec<&str> = Vec::new();
        for publisher in &self.publishers {
            let hotkey = publisher.hotkey.trim();
            if !unique.contains(&hotkey) {
                unique.push(hotkey);
            }
        }
        match unique.as_slice() {
            [only] => Ok((*only).to_string()),
            _ if unique.contains(&DEFAULT_SERVICE_HOTKEY) => Ok(DEFAULT_SERVICE_HOTKEY.to_string()),
            _ => Err(ServiceError::AmbiguousReceiver(unique.join(", "))),
        }
    }

    /// Resolve relative service endpoints, payment balance URLs and the docs
    /// link against the document URL.
    pub fn resolve_urls(&mut self, document_url: &str) -> Result<(), ServiceError> {
        let base = reqwest::Url::parse(document_url)
            .map_err(|_| ServiceError::InvalidUrl(document_url.to_string()))?;

        let resolve = |value: &mut Option<String>| -> Result<(), ServiceError> {
            let Some(raw) = value
                .as_deref()
                .map(str::trim)
                .filter(|raw| !raw.is_empty())
            else {
                return Ok(());
            };
            let joined = base
                .join(raw)
                .map_err(|_| ServiceError::InvalidUrl(raw.to_string()))?;
            *value = Some(joined.to_string());
            Ok(())
        };

        for service in &mut self.services {
            resolve(&mut service.endpoint)?;
            resolve(&mut service.spec)?;
        }
        for payment in &mut self.payments {
            // Unknown payment types are preserved and ignored; only the gamma
            // payment's balance URL is resolved and checked.
            if payment.kind != "gamma" {
                continue;
            }
            resolve(&mut payment.balance)?;
            if let Some(balance) = &payment.balance {
                validate_document_url(balance)
                    .map_err(|_| ServiceError::InvalidBalanceUrl(balance.clone()))?;
            }
        }
        resolve(&mut self.pricing)?;
        resolve(&mut self.docs)?;
        Ok(())
    }

    fn validate_publishers(&self) -> Result<(), ServiceError> {
        for publisher in &self.publishers {
            validate_address(&publisher.hotkey)
                .map_err(|_| ServiceError::InvalidPublisher(publisher.hotkey.clone()))?;
        }
        Ok(())
    }
}

/// URLs the CLI fetches or signs requests to must come over TLS; plain HTTP is
/// only accepted on the loopback interface (the mock server used by tests and
/// local development).
pub fn validate_document_url(url: &str) -> Result<Url> {
    let parsed = Url::parse(url).map_err(|e| ClientError::InvalidConfig(format!("{url}: {e}")))?;
    match parsed.scheme() {
        "https" => Ok(parsed),
        "http" if is_loopback(&parsed) => Ok(parsed),
        scheme => Err(ClientError::InvalidConfig(format!(
            "{url}: url must be https (http is only allowed on loopback); got {scheme}"
        ))),
    }
}

fn is_loopback(url: &Url) -> bool {
    matches!(
        url.host_str(),
        Some("localhost" | "127.0.0.1" | "::1" | "[::1]")
    )
}
