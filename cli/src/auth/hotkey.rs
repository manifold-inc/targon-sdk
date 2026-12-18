//! `btauth/1`, the Bittensor signed-request scheme: a hotkey signs a payload
//! that pins the method, the exact request target, a hash of the exact body and
//! a single-use nonce. The server verifies it with the service hotkey as the
//! named receiver.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};
use subxt_signer::sr25519::Keypair;

use super::ss58;

pub const PROTOCOL: &str = "btauth/1";
pub const SCHEME: &str = "sr25519";
pub const VERSION: &str = "1";

/// Signer for one hotkey and the service hotkey it spends at. Cheap to share:
/// signing only touches the nonce counter.
pub struct HotkeySigner {
    keypair: Keypair,
    ss58: String,
    receiver: String,
    last_nonce: AtomicU64,
}

/// The per-request values that go out as headers.
#[derive(Debug)]
pub struct SignedHeaders {
    pub nonce: u64,
    pub signature: String,
}

impl HotkeySigner {
    pub fn new(keypair: Keypair, receiver: impl Into<String>) -> Self {
        let ss58 = ss58::encode(&keypair.public_key().0);
        Self {
            keypair,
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

    /// Sign the request as it will be sent. `method` is upper-cased; `target` is
    /// the path plus query string, byte for byte.
    pub fn sign(&self, method: &str, target: &str, body: &[u8]) -> SignedHeaders {
        let nonce = self.next_nonce();
        let payload = payload(method, target, body, nonce, &self.ss58, &self.receiver);
        let signature = self.keypair.sign(&payload);
        SignedHeaders {
            nonce,
            signature: hex::encode(signature.0),
        }
    }

    /// Unix nanoseconds, strictly increasing so two requests in the same
    /// nanosecond cannot share a nonce.
    fn next_nonce(&self) -> u64 {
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

impl std::fmt::Debug for HotkeySigner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HotkeySigner")
            .field("ss58", &self.ss58)
            .field("receiver", &self.receiver)
            .finish_non_exhaustive()
    }
}

/// The eight values a `btauth/1` client signs, joined by newlines with no
/// trailing newline.
pub fn payload(
    method: &str,
    target: &str,
    body: &[u8],
    nonce: u64,
    hotkey: &str,
    receiver: &str,
) -> Vec<u8> {
    let body_hash = Sha256::digest(body);
    [
        PROTOCOL.to_string(),
        SCHEME.to_string(),
        method.to_uppercase(),
        target.to_string(),
        hex::encode(body_hash),
        nonce.to_string(),
        hotkey.to_string(),
        receiver.to_string(),
    ]
    .join("\n")
    .into_bytes()
}
