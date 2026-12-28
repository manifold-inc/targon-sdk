//! `btauth/1`, the Bittensor signed-request scheme: a hotkey signs a payload
//! that pins the method, the exact request target, a hash of the exact body and
//! a single-use nonce. The server verifies it with the service hotkey as the
//! named receiver.

use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};

use super::SigningKey;

pub const PROTOCOL: &str = "btauth/1";
/// The sr25519 scheme name, kept for callers that only need the default.
pub const SCHEME: &str = "sr25519";
pub const VERSION: &str = "1";

/// The default gamma service hotkey (netuid 4).
pub const DEFAULT_SERVICE_HOTKEY: &str = "5ERJLYPFSqWb7pv2NF64AnGjz5dL6DmJrsQ9WjiWy7ANrsJ8";

pub const HDR_VERSION: &str = "x-bittensor-version";
pub const HDR_HOTKEY: &str = "x-bittensor-hotkey";
pub const HDR_RECEIVER: &str = "x-bittensor-receiver";
pub const HDR_NONCE: &str = "x-bittensor-nonce";
pub const HDR_CRYPTO: &str = "x-bittensor-crypto";
pub const HDR_SIGNATURE: &str = "x-bittensor-signature";

/// Signing scheme a hotkey uses, echoed in the payload and (for ed25519) in the
/// `X-Bittensor-Crypto` header.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Default,
    serde::Serialize,
    serde::Deserialize,
    clap::ValueEnum,
)]
#[serde(rename_all = "lowercase")]
pub enum Scheme {
    #[default]
    #[value(name = "sr25519")]
    Sr25519,
    #[value(name = "ed25519")]
    Ed25519,
}

impl Scheme {
    pub fn as_str(self) -> &'static str {
        match self {
            Scheme::Sr25519 => "sr25519",
            Scheme::Ed25519 => "ed25519",
        }
    }

    /// The `X-Bittensor-Crypto` value, or `None` when the header is omitted
    /// (sr25519 is the implicit default).
    pub fn crypto_header(self) -> Option<&'static str> {
        match self {
            Scheme::Sr25519 => None,
            Scheme::Ed25519 => Some("ed25519"),
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "sr25519" => Some(Scheme::Sr25519),
            "ed25519" => Some(Scheme::Ed25519),
            _ => None,
        }
    }

    pub fn is_sr25519(&self) -> bool {
        matches!(self, Scheme::Sr25519)
    }
}

impl fmt::Display for Scheme {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Scheme {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s).ok_or_else(|| {
            format!("unsupported signing scheme '{s}' (expected sr25519 or ed25519)")
        })
    }
}

/// Signer for one hotkey and the service hotkey it spends at. Cheap to share:
/// signing only touches the nonce counter.
pub struct HotkeySigner {
    key: SigningKey,
    ss58: String,
    receiver: String,
    last_nonce: AtomicU64,
}

/// The per-request values that go out as headers.
#[derive(Debug, Clone)]
pub struct SignedHeaders {
    pub scheme: Scheme,
    pub nonce: u64,
    pub sender: String,
    pub receiver: String,
    /// Exact 8-line UTF-8 payload that was signed, no trailing newline.
    pub payload: String,
    /// Lowercase hex SHA-256 of the raw body bytes.
    pub body_sha256: String,
    /// `0x` + 128 lowercase hex characters.
    pub signature: String,
}

impl HotkeySigner {
    pub fn new(key: SigningKey, receiver: impl Into<String>) -> Self {
        let ss58 = key.ss58();
        Self {
            key,
            ss58,
            receiver: receiver.into(),
            last_nonce: AtomicU64::new(0),
        }
    }

    pub fn ss58(&self) -> &str {
        &self.ss58
    }

    pub fn receiver(&self) -> &str {
        &self.receiver
    }

    pub fn scheme(&self) -> Scheme {
        self.key.scheme()
    }

    /// Same key, different receiver and a fresh nonce counter.
    pub fn with_receiver(&self, receiver: impl Into<String>) -> Self {
        Self {
            key: self.key.clone(),
            ss58: self.ss58.clone(),
            receiver: receiver.into(),
            last_nonce: AtomicU64::new(0),
        }
    }

    /// Sign the request as it will be sent. `method` is upper-cased; `target` is
    /// the path plus query string, byte for byte.
    pub fn sign(&self, method: &str, target: &str, body: &[u8]) -> SignedHeaders {
        let nonce = self.next_nonce();
        self.sign_with_nonce(method, target, body, nonce)
    }

    pub fn sign_with_nonce(
        &self,
        method: &str,
        target: &str,
        body: &[u8],
        nonce: u64,
    ) -> SignedHeaders {
        let scheme = self.scheme();
        let payload_bytes = payload(
            scheme,
            method,
            target,
            body,
            nonce,
            &self.ss58,
            Some(&self.receiver),
        );
        let signature = self.key.sign_raw(&payload_bytes);
        SignedHeaders {
            scheme,
            nonce,
            sender: self.ss58.clone(),
            receiver: self.receiver.clone(),
            payload: String::from_utf8(payload_bytes).expect("btauth payload is UTF-8"),
            body_sha256: body_sha256_hex(body),
            signature: format!("0x{}", hex::encode(signature)),
        }
    }

    /// Unix nanoseconds, strictly increasing so two requests in the same
    /// nanosecond cannot share a nonce.
    pub fn next_nonce(&self) -> u64 {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| elapsed.as_nanos() as u64)
            .unwrap_or(0);
        loop {
            let last = self.last_nonce.load(Ordering::Relaxed);
            let next = now.max(last.saturating_add(1));
            if self
                .last_nonce
                .compare_exchange_weak(last, next, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                return next;
            }
        }
    }
}

impl fmt::Debug for HotkeySigner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HotkeySigner")
            .field("ss58", &self.ss58)
            .field("receiver", &self.receiver)
            .field("scheme", &self.scheme())
            .finish_non_exhaustive()
    }
}

/// Lowercase hex SHA-256 of the raw body bytes.
pub fn body_sha256_hex(body: &[u8]) -> String {
    hex::encode(Sha256::digest(body))
}

/// The eight values a `btauth/1` client signs, joined by newlines with no
/// trailing newline. An unbound receiver is written as `-`.
pub fn payload(
    scheme: Scheme,
    method: &str,
    target: &str,
    body: &[u8],
    nonce: u64,
    sender: &str,
    receiver: Option<&str>,
) -> Vec<u8> {
    [
        PROTOCOL.to_string(),
        scheme.as_str().to_string(),
        method.to_uppercase(),
        target.to_string(),
        body_sha256_hex(body),
        nonce.to_string(),
        sender.to_string(),
        receiver.unwrap_or("-").to_string(),
    ]
    .join("\n")
    .into_bytes()
}
