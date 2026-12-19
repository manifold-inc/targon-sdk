pub mod credentials;
pub mod hotkey;
pub mod ss58;

use std::fs;
use std::path::Path;
use std::str::FromStr;
use std::sync::Arc;

use subxt_signer::bip39::Mnemonic;
use subxt_signer::sr25519::Keypair;
use subxt_signer::SecretUri;

pub use credentials::{HotkeySecret, StoredCredential};
pub use hotkey::HotkeySigner;

/// How requests authenticate: a bearer API token, or a hotkey signing each
/// request (`btauth/1`).
#[derive(Clone)]
pub enum Auth {
    Bearer(String),
    Hotkey(Arc<HotkeySigner>),
}

impl Auth {
    /// Load the key material behind a stored credential. The derived ss58 must
    /// match the one recorded at login, so a swapped secret is refused rather
    /// than silently signing as another hotkey.
    pub fn from_stored(stored: StoredCredential) -> Result<Self, AuthError> {
        match stored {
            StoredCredential::Bearer { token } => Ok(Auth::Bearer(token)),
            StoredCredential::Hotkey {
                secret,
                hotkey,
                receiver,
            } => {
                let keypair = load_keypair(&secret)?;
                let derived = ss58::encode(&keypair.public_key().0);
                if !derived.eq_ignore_ascii_case(&hotkey) {
                    return Err(AuthError::Mismatch {
                        expected: hotkey,
                        actual: derived,
                    });
                }
                Ok(Auth::Hotkey(Arc::new(HotkeySigner::new(keypair, receiver))))
            }
        }
    }

    pub fn hotkey_ss58(&self) -> Option<&str> {
        match self {
            Auth::Bearer(_) => None,
            Auth::Hotkey(signer) => Some(signer.ss58()),
        }
    }

    pub fn is_hotkey(&self) -> bool {
        self.hotkey_ss58().is_some()
    }
}

impl std::fmt::Debug for Auth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Auth::Bearer(_) => f.write_str("Auth::Bearer(<redacted>)"),
            Auth::Hotkey(signer) => f.debug_tuple("Auth::Hotkey").field(signer).finish(),
        }
    }
}

/// The ss58 a secret belongs to, without keeping the key pair.
pub fn ss58_of(secret: &HotkeySecret) -> Result<String, AuthError> {
    Ok(ss58::encode(&load_keypair(secret)?.public_key().0))
}

/// Accepts only a well-formed Bittensor ss58 address and returns it trimmed.
pub fn validate_address(address: &str) -> Result<String, AuthError> {
    let address = address.trim();
    ss58::decode(address).map_err(|e| AuthError::Address(e.to_string()))?;
    Ok(address.to_string())
}

fn load_keypair(secret: &HotkeySecret) -> Result<Keypair, AuthError> {
    match secret {
        HotkeySecret::Uri { value } => keypair_from_uri(value),
        HotkeySecret::Wallet {
            path,
            wallet,
            hotkey,
        } => keypair_from_wallet(path, wallet, hotkey),
    }
}

fn keypair_from_uri(value: &str) -> Result<Keypair, AuthError> {
    let value = value.trim();
    if value.is_empty() {
        return Err(AuthError::Secret("secret is empty".to_string()));
    }
    let uri = SecretUri::from_str(value).map_err(|e| AuthError::Secret(e.to_string()))?;
    Keypair::from_uri(&uri).map_err(|e| AuthError::Secret(e.to_string()))
}

#[derive(serde::Deserialize)]
struct WalletFile {
    #[serde(rename = "secretPhrase", default)]
    secret_phrase: Option<String>,
    /// btcli writes `cryptoType` as an integer; the scheme is this string.
    #[serde(rename = "signingScheme", default)]
    signing_scheme: Option<String>,
    #[serde(rename = "ss58Address", default)]
    ss58_address: Option<String>,
}

fn keypair_from_wallet(path: &str, wallet: &str, hotkey: &str) -> Result<Keypair, AuthError> {
    let file = Path::new(path).join(wallet).join("hotkeys").join(hotkey);
    let raw = fs::read_to_string(&file)
        .map_err(|e| AuthError::Wallet(format!("{}: {e}", file.display())))?;
    let parsed: WalletFile = serde_json::from_str(&raw)
        .map_err(|e| AuthError::Wallet(format!("{}: {e}", file.display())))?;

    if let Some(scheme) = parsed.signing_scheme.as_deref() {
        if !scheme.eq_ignore_ascii_case("sr25519") {
            return Err(AuthError::UnsupportedCrypto(scheme.to_string()));
        }
    }
    let phrase = parsed
        .secret_phrase
        .ok_or_else(|| AuthError::Wallet(format!("{}: no secretPhrase", file.display())))?;
    let mnemonic = Mnemonic::parse(phrase.trim())
        .map_err(|e| AuthError::Wallet(format!("{}: {e}", file.display())))?;
    let keypair =
        Keypair::from_phrase(&mnemonic, None).map_err(|e| AuthError::Secret(e.to_string()))?;

    if let Some(expected) = parsed.ss58_address {
        let derived = ss58::encode(&keypair.public_key().0);
        if !derived.eq_ignore_ascii_case(expected.trim()) {
            return Err(AuthError::Mismatch {
                expected: expected.trim().to_string(),
                actual: derived,
            });
        }
    }
    Ok(keypair)
}

#[derive(Debug, thiserror::Error)]
pub enum AuthError {
    #[error("invalid hotkey secret: {0}")]
    Secret(String),
    #[error("cannot read wallet key: {0}")]
    Wallet(String),
    #[error("hotkey secret belongs to {actual}, not {expected}")]
    Mismatch { expected: String, actual: String },
    #[error("wallet key uses {0}; only sr25519 hotkeys are accepted")]
    UnsupportedCrypto(String),
    #[error("{0}")]
    Address(String),
}
