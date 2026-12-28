pub mod credentials;
pub mod hotkey;
pub mod ss58;

use std::fs;
use std::path::Path;
use std::str::FromStr;
use std::sync::Arc;

use ed25519_dalek::{Signer as _, Verifier as _};
use pbkdf2::pbkdf2_hmac;
use sha2::Sha512;
use subxt_signer::bip39::Mnemonic;
use subxt_signer::sr25519::Keypair;
use subxt_signer::SecretUri;

pub use credentials::{HotkeySecret, StoredCredential};
pub use hotkey::{body_sha256_hex, payload, HotkeySigner, Scheme};

/// The signing key material for a hotkey secret. ed25519 keys are raw RFC 8032
/// seeds; sr25519 keys are derived with Substrate's junction rules.
#[derive(Clone)]
pub enum SigningKey {
    Sr25519(Keypair),
    Ed25519(ed25519_dalek::SigningKey),
}

impl SigningKey {
    pub fn scheme(&self) -> Scheme {
        match self {
            SigningKey::Sr25519(_) => Scheme::Sr25519,
            SigningKey::Ed25519(_) => Scheme::Ed25519,
        }
    }

    pub fn public_key(&self) -> [u8; 32] {
        match self {
            SigningKey::Sr25519(keypair) => keypair.public_key().0,
            SigningKey::Ed25519(key) => key.verifying_key().to_bytes(),
        }
    }

    pub fn ss58(&self) -> String {
        ss58::encode(&self.public_key())
    }

    /// Sign the raw payload bytes. sr25519 uses Substrate's signing context;
    /// ed25519 is plain RFC 8032.
    pub fn sign_raw(&self, payload: &[u8]) -> [u8; 64] {
        match self {
            SigningKey::Sr25519(keypair) => keypair.sign(payload).0,
            SigningKey::Ed25519(key) => key.sign(payload).to_bytes(),
        }
    }
}

impl std::fmt::Debug for SigningKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SigningKey")
            .field("scheme", &self.scheme())
            .field("ss58", &self.ss58())
            .finish_non_exhaustive()
    }
}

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
                let key = load_signing_key(&secret)?;
                let derived = key.ss58();
                if !derived.eq_ignore_ascii_case(&hotkey) {
                    return Err(AuthError::Mismatch {
                        expected: hotkey,
                        actual: derived,
                    });
                }
                Ok(Auth::Hotkey(Arc::new(HotkeySigner::new(key, receiver))))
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

    pub fn signer(&self) -> Option<&Arc<HotkeySigner>> {
        match self {
            Auth::Bearer(_) => None,
            Auth::Hotkey(signer) => Some(signer),
        }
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
    Ok(load_signing_key(secret)?.ss58())
}

/// The signing scheme a secret uses.
pub fn scheme_of(secret: &HotkeySecret) -> Result<Scheme, AuthError> {
    Ok(load_signing_key(secret)?.scheme())
}

/// Accepts only a well-formed Bittensor ss58 address and returns it trimmed.
pub fn validate_address(address: &str) -> Result<String, AuthError> {
    let address = address.trim();
    ss58::decode(address).map_err(|e| AuthError::Address(e.to_string()))?;
    Ok(address.to_string())
}

/// Verify a raw signature over `payload` for the given ss58 hotkey. Returns
/// `Ok(false)` when the signature or public key does not verify; only a
/// malformed address is an error.
pub fn verify_raw(
    scheme: Scheme,
    ss58_address: &str,
    payload: &[u8],
    signature: &[u8; 64],
) -> Result<bool, AuthError> {
    let public =
        ss58::decode(ss58_address.trim()).map_err(|e| AuthError::Address(e.to_string()))?;
    match scheme {
        Scheme::Sr25519 => Ok(subxt_signer::sr25519::verify(
            &subxt_signer::sr25519::Signature(*signature),
            payload,
            &subxt_signer::sr25519::PublicKey(public),
        )),
        Scheme::Ed25519 => {
            let Ok(verifying_key) = ed25519_dalek::VerifyingKey::from_bytes(&public) else {
                return Ok(false);
            };
            let signature = ed25519_dalek::Signature::from_bytes(signature);
            Ok(verifying_key.verify(payload, &signature).is_ok())
        }
    }
}

/// Load the signing key for a stored secret.
pub fn load_signing_key(secret: &HotkeySecret) -> Result<SigningKey, AuthError> {
    match secret {
        HotkeySecret::Uri { value, scheme } => signing_key_from_uri(value, *scheme),
        HotkeySecret::Wallet {
            path,
            wallet,
            hotkey,
        } => signing_key_from_wallet(path, wallet, hotkey),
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

fn signing_key_from_uri(value: &str, scheme: Scheme) -> Result<SigningKey, AuthError> {
    match scheme {
        Scheme::Sr25519 => keypair_from_uri(value).map(SigningKey::Sr25519),
        Scheme::Ed25519 => {
            let value = value.trim();
            if value.is_empty() {
                return Err(AuthError::Secret("secret is empty".to_string()));
            }
            let seed = parse_ed25519_seed(value).ok_or_else(|| {
                AuthError::Secret(
                    "ed25519 takes a 0x 32-byte seed; //URI derivation and mnemonics are unsupported"
                        .to_string(),
                )
            })?;
            signing_key_from_seed(&seed, Scheme::Ed25519)
        }
    }
}

/// Parse a 32-byte hex seed, optionally prefixed with `0x`.
fn parse_ed25519_seed(value: &str) -> Option<[u8; 32]> {
    let trimmed = value.trim();
    let hex_part = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if hex_part.len() != 64 || !hex_part.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let bytes = hex::decode(hex_part).ok()?;
    bytes.try_into().ok()
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct WalletFile {
    #[serde(default)]
    secret_phrase: Option<String>,
    #[serde(default)]
    secret_seed: Option<String>,
    #[serde(default)]
    private_key: Option<String>,
    /// btcli writes `cryptoType` as an integer or a numeric string.
    #[serde(default)]
    crypto_type: Option<serde_json::Value>,
    #[serde(default)]
    signing_scheme: Option<String>,
    #[serde(default)]
    ss58_address: Option<String>,
}

fn signing_key_from_wallet(
    path: &str,
    wallet: &str,
    hotkey: &str,
) -> Result<SigningKey, AuthError> {
    let file = Path::new(path).join(wallet).join("hotkeys").join(hotkey);
    let raw = fs::read_to_string(&file)
        .map_err(|e| AuthError::Wallet(format!("{}: {e}", file.display())))?;
    if raw.contains("$NACL") || raw.contains("$ANSIBLE_VAULT") || raw.contains("gAAAAA") {
        return Err(AuthError::Encrypted(format!(
            "{} is encrypted; decrypt it before use",
            file.display()
        )));
    }
    let parsed: WalletFile = serde_json::from_str(&raw)
        .map_err(|e| AuthError::Wallet(format!("{}: {e}", file.display())))?;

    let scheme = wallet_scheme(&parsed, &file)?;
    let key = if let Some(phrase) = parsed.secret_phrase.as_deref() {
        signing_key_from_mnemonic(phrase, None, scheme)?
    } else if let Some(seed) = parsed.secret_seed.as_deref() {
        signing_key_from_seed_str(seed, scheme)?
    } else if let Some(private_key) = parsed.private_key.as_deref() {
        signing_key_from_private_key(private_key, scheme)?
    } else {
        return Err(AuthError::Wallet(format!(
            "{}: no secretPhrase, secretSeed, or privateKey",
            file.display()
        )));
    };

    if let Some(expected) = parsed.ss58_address {
        let derived = key.ss58();
        if !derived.eq_ignore_ascii_case(expected.trim()) {
            return Err(AuthError::Mismatch {
                expected: expected.trim().to_string(),
                actual: derived,
            });
        }
    }
    Ok(key)
}

fn wallet_scheme(parsed: &WalletFile, file: &Path) -> Result<Scheme, AuthError> {
    let from_crypto = match parsed.crypto_type.as_ref() {
        None | Some(serde_json::Value::Null) => None,
        Some(value) => Some(scheme_from_crypto_type(value)?),
    };
    let from_signing = match parsed
        .signing_scheme
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(scheme) => Some(scheme_from_signing_scheme(scheme)?),
        None => None,
    };
    match (from_crypto, from_signing) {
        (Some(a), Some(b)) if a != b => Err(AuthError::Wallet(format!(
            "{}: cryptoType and signingScheme disagree ({a} vs {b})",
            file.display()
        ))),
        (Some(scheme), _) | (_, Some(scheme)) => Ok(scheme),
        (None, None) => Ok(Scheme::Sr25519),
    }
}

fn scheme_from_crypto_type(value: &serde_json::Value) -> Result<Scheme, AuthError> {
    let number = match value {
        serde_json::Value::Number(n) => n.as_u64(),
        serde_json::Value::String(s) => s.trim().parse::<u64>().ok(),
        _ => None,
    }
    .ok_or_else(|| AuthError::Wallet(format!("invalid cryptoType {value}")))?;
    match number {
        0 => Ok(Scheme::Ed25519),
        1 => Ok(Scheme::Sr25519),
        2 => Err(AuthError::UnsupportedCrypto(
            "ecdsa (cryptoType 2) is not supported".to_string(),
        )),
        4 | 6 => Err(AuthError::UnsupportedCrypto(format!(
            "hashed crypto (cryptoType {number}) is not supported"
        ))),
        7..=13 => Err(AuthError::UnsupportedCrypto(format!(
            "post-quantum crypto (cryptoType {number}) is not supported"
        ))),
        _ => Err(AuthError::UnsupportedCrypto(format!(
            "cryptoType {number} is not supported"
        ))),
    }
}

fn scheme_from_signing_scheme(scheme: &str) -> Result<Scheme, AuthError> {
    match scheme.to_ascii_lowercase().as_str() {
        "sr25519" => Ok(Scheme::Sr25519),
        "ed25519" => Ok(Scheme::Ed25519),
        _ => Err(AuthError::UnsupportedCrypto(format!(
            "{scheme} is not supported (expected sr25519 or ed25519)"
        ))),
    }
}

/// Substrate mnemonic-to-seed derivation: PBKDF2-HMAC-SHA512 over the entropy
/// with salt `mnemonic<password>`, 2048 rounds; the first 32 bytes are the seed.
fn seed_from_mnemonic(mnemonic: &str, password: Option<&str>) -> Result<[u8; 32], AuthError> {
    let parsed = Mnemonic::parse(mnemonic.trim())
        .map_err(|e| AuthError::Secret(format!("invalid mnemonic: {e}")))?;
    let (entropy, len) = parsed.to_entropy_array();
    let salt = format!("mnemonic{}", password.unwrap_or(""));
    let mut derived = [0u8; 64];
    pbkdf2_hmac::<Sha512>(&entropy[..len], salt.as_bytes(), 2048, &mut derived);
    let mut seed = [0u8; 32];
    seed.copy_from_slice(&derived[..32]);
    Ok(seed)
}

/// Derive a signing key from a BIP-39 mnemonic with Substrate's derivation.
pub fn signing_key_from_mnemonic(
    mnemonic: &str,
    password: Option<&str>,
    scheme: Scheme,
) -> Result<SigningKey, AuthError> {
    let seed = seed_from_mnemonic(mnemonic, password)?;
    signing_key_from_seed(&seed, scheme)
}

/// Build a signing key from a raw 32-byte seed.
pub fn signing_key_from_seed(seed: &[u8; 32], scheme: Scheme) -> Result<SigningKey, AuthError> {
    match scheme {
        Scheme::Sr25519 => Keypair::from_secret_key(*seed)
            .map(SigningKey::Sr25519)
            .map_err(|e| AuthError::Secret(e.to_string())),
        Scheme::Ed25519 => Ok(SigningKey::Ed25519(ed25519_dalek::SigningKey::from_bytes(
            seed,
        ))),
    }
}

fn signing_key_from_seed_str(seed: &str, scheme: Scheme) -> Result<SigningKey, AuthError> {
    let bytes = parse_ed25519_seed(seed).ok_or_else(|| {
        AuthError::Secret("secretSeed must be a 0x-prefixed 32-byte hex seed".to_string())
    })?;
    signing_key_from_seed(&bytes, scheme)
}

fn signing_key_from_private_key(
    private_key: &str,
    scheme: Scheme,
) -> Result<SigningKey, AuthError> {
    if scheme != Scheme::Ed25519 {
        return Err(AuthError::Secret(
            "wallet privateKey is only supported for ed25519 32-byte seeds; use secretPhrase or secretSeed for sr25519".to_string(),
        ));
    }
    let bytes = parse_ed25519_seed(private_key).ok_or_else(|| {
        AuthError::Secret("wallet privateKey must be a 32-byte ed25519 hex seed".to_string())
    })?;
    signing_key_from_seed(&bytes, scheme)
}

#[derive(Debug, thiserror::Error)]
pub enum AuthError {
    #[error("invalid hotkey secret: {0}")]
    Secret(String),
    #[error("cannot read wallet key: {0}")]
    Wallet(String),
    #[error("hotkey secret belongs to {actual}, not {expected}")]
    Mismatch { expected: String, actual: String },
    #[error("unsupported wallet crypto: {0}")]
    UnsupportedCrypto(String),
    #[error("wallet key is encrypted: {0}")]
    Encrypted(String),
    #[error("{0}")]
    Address(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uri(value: &str, scheme: Scheme) -> HotkeySecret {
        HotkeySecret::Uri {
            value: value.to_string(),
            scheme,
        }
    }

    #[test]
    fn dev_keys_derive_expected_ss58() {
        assert_eq!(
            ss58_of(&uri("//Alice", Scheme::Sr25519)).unwrap(),
            "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"
        );
        assert_eq!(
            ss58_of(&uri("//Bob", Scheme::Sr25519)).unwrap(),
            "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty"
        );
        assert_eq!(
            ss58_of(&uri(
                "abf8e5bdbe30c65656c0a3cbd181ff8a56294a69dfedd27982aace4a76909115",
                Scheme::Ed25519
            ))
            .unwrap(),
            "5FA9nQDVg267DEd8m1ZypXLBnvN7SFxYwV7ndqSYGiN9TTpu"
        );
        assert_eq!(
            ss58_of(&uri(
                "0xabf8e5bdbe30c65656c0a3cbd181ff8a56294a69dfedd27982aace4a76909115",
                Scheme::Ed25519
            ))
            .unwrap(),
            "5FA9nQDVg267DEd8m1ZypXLBnvN7SFxYwV7ndqSYGiN9TTpu"
        );
    }

    #[test]
    fn mnemonic_derives_expected_ss58() {
        let phrase = "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about";
        assert_eq!(
            signing_key_from_mnemonic(phrase, None, Scheme::Sr25519)
                .unwrap()
                .ss58(),
            "5EPCUjPxiHAcNooYipQFWr9NmmXJKpNG5RhcntXwbtUySrgH"
        );
        assert_eq!(
            signing_key_from_mnemonic(phrase, None, Scheme::Ed25519)
                .unwrap()
                .ss58(),
            "5FM25N8HGtacre9TnWQGRK32d1kUp1Gs6Dd7YiYpSPZLjmj6"
        );
    }

    #[test]
    fn ed25519_rejects_uri_and_mnemonic() {
        assert!(matches!(
            load_signing_key(&uri("//Alice", Scheme::Ed25519)),
            Err(AuthError::Secret(_))
        ));
        assert!(matches!(
            load_signing_key(&uri(
                "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about",
                Scheme::Ed25519
            )),
            Err(AuthError::Secret(_))
        ));
    }

    #[test]
    fn signatures_verify_raw() {
        for scheme in [Scheme::Sr25519, Scheme::Ed25519] {
            let key = signing_key_from_seed(&[9u8; 32], scheme).unwrap();
            let signature = key.sign_raw(b"hello");
            assert!(verify_raw(scheme, &key.ss58(), b"hello", &signature).unwrap());
            assert!(!verify_raw(scheme, &key.ss58(), b"other", &signature).unwrap());
        }
    }

    #[test]
    fn signed_headers_and_payload_shape() {
        let key = signing_key_from_seed(&[1u8; 32], Scheme::Ed25519).unwrap();
        let signer = HotkeySigner::new(key, hotkey::DEFAULT_SERVICE_HOTKEY);
        let signed = signer.sign_with_nonce("get", "/a?b=1", b"body", 42);
        assert_eq!(
            signed.payload,
            format!(
                "btauth/1\ned25519\nGET\n/a?b=1\n{}\n42\n{}\n{}",
                hotkey::body_sha256_hex(b"body"),
                signed.sender,
                hotkey::DEFAULT_SERVICE_HOTKEY
            )
        );
        assert!(signed.signature.starts_with("0x"));
        assert_eq!(signed.signature.len(), 130);
        let receiver = signer.with_receiver("5Receiver");
        assert_eq!(receiver.receiver(), "5Receiver");
        assert_eq!(
            String::from_utf8(hotkey::payload(
                Scheme::Sr25519,
                "post",
                "/x",
                b"",
                7,
                "alice",
                None
            ))
            .unwrap(),
            format!(
                "btauth/1\nsr25519\nPOST\n/x\n{}\n7\nalice\n-",
                hotkey::body_sha256_hex(b"")
            )
        );
    }
}
