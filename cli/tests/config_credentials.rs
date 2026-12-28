//! Credential storage, environment precedence, profile context and btcli
//! wallet parsing. Every test that touches process environment holds the
//! `serial` lock and runs against a throwaway `HOME`.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use serial_test::serial;
use tempfile::TempDir;

use targon_cli::auth::{self, AuthError, HotkeySecret, Scheme, StoredCredential};
use targon_cli::config::{self, Config, CredentialSource};

const ALICE_SR: &str = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY";
const BOB_SR: &str = "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty";
const ALICE_ED: &str = "5FA9nQDVg267DEd8m1ZypXLBnvN7SFxYwV7ndqSYGiN9TTpu";
const ALICE_SR_SEED: &str = "e5be9a5092b81bca64be81d212e7f2f9eba183bb7a90954f7b76361f6edb5c0a";
const ALICE_ED_SEED: &str = "abf8e5bdbe30c65656c0a3cbd181ff8a56294a69dfedd27982aace4a76909115";
const MNEMONIC: &str =
    "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about";
const MNEMONIC_SR: &str = "5EPCUjPxiHAcNooYipQFWr9NmmXJKpNG5RhcntXwbtUySrgH";
const MNEMONIC_ED: &str = "5FM25N8HGtacre9TnWQGRK32d1kUp1Gs6Dd7YiYpSPZLjmj6";

const ENV_KEYS: [&str; 8] = [
    "HOME",
    "TARGON_PROFILE",
    "TARGON_API_KEY",
    "TARGON_HOTKEY_URI",
    "TARGON_SERVICE_HOTKEY",
    "TARGON_SERVICE_URL",
    "TARGON_WALLET_PATH",
    "TARGON_ORG",
];

struct Sandbox {
    home: TempDir,
    saved: Vec<(&'static str, Option<String>)>,
}

impl Sandbox {
    fn new() -> Self {
        let saved = ENV_KEYS
            .iter()
            .map(|key| (*key, std::env::var(key).ok()))
            .collect();
        for key in ENV_KEYS {
            std::env::remove_var(key);
        }
        let home = tempfile::tempdir().expect("tempdir");
        std::env::set_var("HOME", home.path());
        Self { home, saved }
    }

    fn home(&self) -> &Path {
        self.home.path()
    }

    fn config_dir(&self) -> PathBuf {
        self.home().join(".targon")
    }

    fn credentials_file(&self, profile: &str) -> PathBuf {
        self.config_dir().join(format!("credentials-{profile}"))
    }

    fn write_file(&self, path: &Path, content: &str) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, content).unwrap();
    }

    fn write_wallet_hotkey(
        &self,
        wallet: &str,
        name: &str,
        content: &Value,
    ) -> (String, String, String) {
        let root = self.home().join("wallets");
        let file = root.join(wallet).join("hotkeys").join(name);
        self.write_file(&file, &content.to_string());
        (
            root.display().to_string(),
            wallet.to_string(),
            name.to_string(),
        )
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..) {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
    }
}

fn hotkey_credential(uri: &str, scheme: Scheme, hotkey: &str, receiver: &str) -> StoredCredential {
    StoredCredential::Hotkey {
        secret: HotkeySecret::Uri {
            value: uri.to_string(),
            scheme,
        },
        hotkey: hotkey.to_string(),
        receiver: receiver.to_string(),
    }
}

fn fixture() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../fixtures/gamma/btauth-v1.json");
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
#[serial]
fn credential_roundtrip_mode_and_legacy_token() {
    let sandbox = Sandbox::new();
    let credential = hotkey_credential("//Alice", Scheme::Sr25519, ALICE_SR, BOB_SR);
    config::store_credential("default", &credential, Some("https://api.example.com")).unwrap();

    let path = sandbox.credentials_file("default");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "hotkey credentials must be stored 0600");
    }

    let loaded = config::load_credential("default").unwrap().expect("stored");
    match &loaded {
        StoredCredential::Hotkey {
            secret: HotkeySecret::Uri { value, scheme },
            hotkey,
            receiver,
        } => {
            assert_eq!(value, "//Alice");
            assert_eq!(*scheme, Scheme::Sr25519);
            assert_eq!(hotkey, ALICE_SR);
            assert_eq!(receiver, BOB_SR);
        }
        other => panic!("unexpected credential: {other:?}"),
    }
    assert_eq!(
        auth::ss58_of(&match &loaded {
            StoredCredential::Hotkey { secret, .. } => secret.clone(),
            _ => unreachable!(),
        })
        .unwrap(),
        ALICE_SR
    );

    let resolved = config::resolve(None, None).unwrap();
    assert_eq!(resolved.profile, "default");
    assert_eq!(resolved.base_url, "https://api.example.com");
    assert_eq!(resolved.credential_source, Some(CredentialSource::Profile));
    assert!(resolved.credential.is_some());

    // A pre-JSON credentials file is a bare bearer token.
    sandbox.write_file(&sandbox.credentials_file("legacy"), "targon_legacy_token\n");
    match config::load_credential("legacy").unwrap().unwrap() {
        StoredCredential::Bearer { token } => assert_eq!(token, "targon_legacy_token"),
        other => panic!("expected bearer, got {other:?}"),
    }

    // Credential JSON written before `scheme` existed defaults to sr25519.
    sandbox.write_file(
        &sandbox.credentials_file("old"),
        &json!({
            "kind": "hotkey",
            "secret": {"source": "uri", "value": "//Alice"},
            "hotkey": ALICE_SR,
            "receiver": BOB_SR
        })
        .to_string(),
    );
    let old = config::load_credential("old").unwrap().unwrap();
    match &old {
        StoredCredential::Hotkey {
            secret: HotkeySecret::Uri { scheme, .. },
            ..
        } => assert_eq!(*scheme, Scheme::Sr25519),
        other => panic!("unexpected old credential: {other:?}"),
    }
    let auth = auth::Auth::from_stored(old).unwrap();
    assert_eq!(auth.hotkey_ss58(), Some(ALICE_SR));
    assert_eq!(auth.signer().unwrap().receiver(), BOB_SR);
}

#[test]
#[serial]
fn hotkey_credential_rejects_swapped_secret() {
    let sandbox = Sandbox::new();
    let credential = hotkey_credential("//Bob", Scheme::Sr25519, ALICE_SR, BOB_SR);
    config::store_credential("default", &credential, None).unwrap();
    let stored = config::load_credential("default").unwrap().unwrap();
    let err = match auth::Auth::from_stored(stored) {
        Err(err) => err,
        Ok(_) => panic!("a secret that derives another hotkey must be refused"),
    };
    match &err {
        AuthError::Mismatch { expected, actual } => {
            assert_eq!(expected, ALICE_SR);
            assert_eq!(actual, BOB_SR);
        }
        other => panic!("expected Mismatch, got {other:?}"),
    }
    assert!(err.to_string().contains(ALICE_SR));
    let _ = sandbox;
}

#[test]
#[serial]
fn env_credentials_take_precedence() {
    let sandbox = Sandbox::new();
    config::store_credential(
        "default",
        &StoredCredential::Bearer {
            token: "stored_token".to_string(),
        },
        None,
    )
    .unwrap();

    std::env::set_var("TARGON_API_KEY", "env_token");
    std::env::set_var("TARGON_HOTKEY_URI", "//Alice");
    std::env::set_var("TARGON_SERVICE_HOTKEY", BOB_SR);
    let resolved = config::resolve(None, None).unwrap();
    assert_eq!(resolved.credential_source, Some(CredentialSource::Env));
    match resolved.credential.unwrap() {
        StoredCredential::Bearer { token } => assert_eq!(token, "env_token"),
        other => panic!("TARGON_API_KEY must win, got {other:?}"),
    }
    assert_eq!(resolved.org, None, "a bearer token has no hotkey org");

    std::env::remove_var("TARGON_API_KEY");
    let resolved = config::resolve(None, None).unwrap();
    assert_eq!(resolved.credential_source, Some(CredentialSource::Env));
    match resolved.credential.unwrap() {
        StoredCredential::Hotkey {
            secret: HotkeySecret::Uri { value, scheme },
            hotkey,
            receiver,
        } => {
            assert_eq!(value, "//Alice");
            assert_eq!(scheme, Scheme::Sr25519);
            assert_eq!(hotkey, ALICE_SR);
            assert_eq!(receiver, BOB_SR);
        }
        other => panic!("unexpected env credential: {other:?}"),
    }
    assert_eq!(resolved.org.as_deref(), Some(ALICE_SR));

    // TARGON_HOTKEY_URI without TARGON_SERVICE_HOTKEY is a config error that
    // names the missing variable.
    std::env::remove_var("TARGON_SERVICE_HOTKEY");
    let err = config::resolve(None, None).err().expect("missing receiver");
    assert!(err.to_string().contains("TARGON_SERVICE_HOTKEY"), "{err}");
    assert_eq!(err.exit_code(), 2);

    // An invalid receiver is rejected before any request is built.
    std::env::set_var("TARGON_SERVICE_HOTKEY", "not-an-address");
    let err = config::resolve(None, None).err().expect("bad receiver");
    assert!(err.to_string().contains("TARGON_SERVICE_HOTKEY"), "{err}");
    assert_eq!(err.exit_code(), 2);

    // Without env credentials the stored profile credential is used.
    std::env::remove_var("TARGON_HOTKEY_URI");
    std::env::remove_var("TARGON_SERVICE_HOTKEY");
    let resolved = config::resolve(None, None).unwrap();
    assert_eq!(resolved.credential_source, Some(CredentialSource::Profile));
    match resolved.credential.unwrap() {
        StoredCredential::Bearer { token } => assert_eq!(token, "stored_token"),
        other => panic!("unexpected profile credential: {other:?}"),
    }
    let _ = sandbox;
}

#[test]
#[serial]
fn default_org_is_signer_ss58_and_overridable() {
    let sandbox = Sandbox::new();
    config::store_credential(
        "default",
        &hotkey_credential("//Alice", Scheme::Sr25519, ALICE_SR, BOB_SR),
        None,
    )
    .unwrap();

    assert_eq!(
        config::resolve(None, None).unwrap().org.as_deref(),
        Some(ALICE_SR)
    );
    assert_eq!(
        config::resolve(None, Some("acme")).unwrap().org.as_deref(),
        Some("acme")
    );

    std::env::set_var("TARGON_ORG", "visible-org");
    assert_eq!(
        config::resolve(None, None).unwrap().org.as_deref(),
        Some("visible-org")
    );
    assert_eq!(
        config::resolve(None, Some("flag-org"))
            .unwrap()
            .org
            .as_deref(),
        Some("flag-org"),
        "the flag beats TARGON_ORG and the stored profile org"
    );
    std::env::remove_var("TARGON_ORG");

    config::set_org(Some("default"), Some("chosen".to_string())).unwrap();
    assert_eq!(
        config::resolve(None, None).unwrap().org.as_deref(),
        Some("chosen"),
        "an explicitly saved org is not overwritten by the hotkey default"
    );
    let _ = sandbox;
}

#[test]
#[serial]
fn service_url_and_service_hotkey_persist_in_profile() {
    let sandbox = Sandbox::new();
    config::set_service_hotkey(Some("default"), Some(BOB_SR.to_string())).unwrap();
    config::set_service_url(
        Some("default"),
        Some("https://example.com/services/gamma.json".to_string()),
    )
    .unwrap();

    let config = Config::load().unwrap();
    let profile = config.profile("default").unwrap();
    assert_eq!(profile.service_hotkey.as_deref(), Some(BOB_SR));
    assert_eq!(
        profile.service_url.as_deref(),
        Some("https://example.com/services/gamma.json")
    );
    let toml = fs::read_to_string(sandbox.config_dir().join("config.toml")).unwrap();
    assert!(toml.contains("service_hotkey"));
    assert!(toml.contains("service_url"));

    config::set_service_url(Some("default"), None).unwrap();
    let config = Config::load().unwrap();
    assert_eq!(config.profile("default").unwrap().service_url, None);
    let toml = fs::read_to_string(sandbox.config_dir().join("config.toml")).unwrap();
    assert!(
        !toml.contains("service_url"),
        "cleared URL must be omitted: {toml}"
    );
    let _ = sandbox;
}

#[test]
#[serial]
fn wallet_loader_reads_supported_keys_and_vectors() {
    let sandbox = Sandbox::new();
    let doc = fixture();
    let vector = &doc["mnemonic_vectors"][0];
    assert_eq!(vector["mnemonic"], MNEMONIC);
    assert_eq!(vector["sr25519_ss58"], MNEMONIC_SR);
    assert_eq!(vector["ed25519_ss58"], MNEMONIC_ED);
    let ed_payload = doc["vectors"]["ed25519"]["payload"].as_str().unwrap();
    let ed_signature = doc["vectors"]["ed25519"]["signature"].as_str().unwrap();

    // sr25519 wallet from a mnemonic, cryptoType as integer and numeric string.
    for crypto in [json!(1), json!("1")] {
        let (path, wallet, hotkey) = sandbox.write_wallet_hotkey(
            "sr-mnemonic",
            "default",
            &json!({"secretPhrase": MNEMONIC, "cryptoType": crypto, "ss58Address": MNEMONIC_SR}),
        );
        let secret = HotkeySecret::Wallet {
            path,
            wallet,
            hotkey,
        };
        assert_eq!(auth::scheme_of(&secret).unwrap(), Scheme::Sr25519);
        let key = auth::load_signing_key(&secret).unwrap();
        assert_eq!(key.ss58(), MNEMONIC_SR);
    }

    // ed25519 wallet from a mnemonic.
    {
        let (path, wallet, hotkey) = sandbox.write_wallet_hotkey(
            "ed-mnemonic",
            "default",
            &json!({"secretPhrase": MNEMONIC, "cryptoType": 0, "ss58Address": MNEMONIC_ED}),
        );
        let key = auth::load_signing_key(&HotkeySecret::Wallet {
            path,
            wallet,
            hotkey,
        })
        .unwrap();
        assert_eq!(key.scheme(), Scheme::Ed25519);
        assert_eq!(key.ss58(), MNEMONIC_ED);
    }

    // sr25519 from a 0x secretSeed.
    {
        let (path, wallet, hotkey) = sandbox.write_wallet_hotkey(
            "sr-seed",
            "default",
            &json!({"secretSeed": format!("0x{ALICE_SR_SEED}"), "cryptoType": 1, "ss58Address": ALICE_SR}),
        );
        let key = auth::load_signing_key(&HotkeySecret::Wallet {
            path,
            wallet,
            hotkey,
        })
        .unwrap();
        assert_eq!(key.scheme(), Scheme::Sr25519);
        assert_eq!(key.ss58(), ALICE_SR);
    }

    // ed25519 from a bare secretSeed: signs the golden vector.
    {
        let (path, wallet, hotkey) = sandbox.write_wallet_hotkey(
            "ed-seed",
            "default",
            &json!({"secretSeed": ALICE_ED_SEED, "cryptoType": 0, "ss58Address": ALICE_ED}),
        );
        let secret = HotkeySecret::Wallet {
            path,
            wallet,
            hotkey,
        };
        let key = auth::load_signing_key(&secret).unwrap();
        assert_eq!(key.scheme(), Scheme::Ed25519);
        assert_eq!(key.ss58(), ALICE_ED);
        let raw = key.sign_raw(ed_payload.as_bytes());
        assert_eq!(format!("0x{}", hex::encode(raw)), ed_signature);

        // The full Auth loader accepts the wallet credential.
        let auth = auth::Auth::from_stored(StoredCredential::Hotkey {
            secret,
            hotkey: ALICE_ED.to_string(),
            receiver: BOB_SR.to_string(),
        })
        .unwrap();
        assert_eq!(auth.hotkey_ss58(), Some(ALICE_ED));
        assert_eq!(auth.signer().unwrap().scheme(), Scheme::Ed25519);
    }

    // ed25519 from privateKey + signingScheme (no cryptoType).
    {
        let (path, wallet, hotkey) = sandbox.write_wallet_hotkey(
            "ed-private",
            "default",
            &json!({"privateKey": format!("0x{ALICE_ED_SEED}"), "signingScheme": "ed25519"}),
        );
        let key = auth::load_signing_key(&HotkeySecret::Wallet {
            path,
            wallet,
            hotkey,
        })
        .unwrap();
        assert_eq!(key.scheme(), Scheme::Ed25519);
        assert_eq!(key.ss58(), ALICE_ED);
    }
}

#[test]
#[serial]
fn wallet_loader_rejects_unsupported_and_malformed_keys() {
    let sandbox = Sandbox::new();

    // Hashed schemes (4, 6), ECDSA (2), post-quantum (7..=13) and unknown.
    for (crypto, needle) in [
        (json!(2), "ecdsa"),
        (json!(4), "hashed"),
        (json!("6"), "hashed"),
        (json!(7), "post-quantum"),
        (json!(8), "post-quantum"),
        (json!(13), "post-quantum"),
        (json!(99), "not supported"),
        (json!("abc"), "invalid cryptotype"),
    ] {
        let (path, wallet, hotkey) = sandbox.write_wallet_hotkey(
            "unsupported",
            "default",
            &json!({"secretSeed": format!("0x{ALICE_SR_SEED}"), "cryptoType": crypto, "ss58Address": ALICE_SR}),
        );
        let err = auth::load_signing_key(&HotkeySecret::Wallet {
            path,
            wallet,
            hotkey,
        })
        .expect_err("unsupported crypto must be refused");
        assert!(
            matches!(err, AuthError::UnsupportedCrypto(_) | AuthError::Wallet(_)),
            "cryptoType {crypto}: {err:?}"
        );
        assert!(
            err.to_string().to_ascii_lowercase().contains(needle),
            "cryptoType {crypto}: {err}"
        );
    }

    // Encrypted wallet files are refused with an explicit message.
    for content in [
        "$NACL_SECRET: abc",
        "$ANSIBLE_VAULT;1.1;AES256",
        "{\"cryptoType\":1,\"secretSeed\":\"gAAAAAB...\"}",
    ] {
        let (path, wallet, hotkey) =
            sandbox.write_wallet_hotkey("encrypted", "default", &json!({"encrypted": content}));
        let file = Path::new(&path).join(&wallet).join("hotkeys").join(&hotkey);
        fs::write(&file, content).unwrap();
        let err = auth::load_signing_key(&HotkeySecret::Wallet {
            path,
            wallet,
            hotkey,
        })
        .expect_err("encrypted wallets must be refused");
        assert!(matches!(err, AuthError::Encrypted(_)), "{content}: {err:?}");
        assert!(err.to_string().contains("decrypt"), "{err}");
    }

    // Address mismatch: secret belongs to Alice, file claims Bob.
    {
        let (path, wallet, hotkey) = sandbox.write_wallet_hotkey(
            "mismatch",
            "default",
            &json!({"secretSeed": format!("0x{ALICE_SR_SEED}"), "cryptoType": 1, "ss58Address": BOB_SR}),
        );
        let err = auth::load_signing_key(&HotkeySecret::Wallet {
            path,
            wallet,
            hotkey,
        })
        .expect_err("mismatched ss58Address must be refused");
        match err {
            AuthError::Mismatch { expected, actual } => {
                assert_eq!(expected, BOB_SR);
                assert_eq!(actual, ALICE_SR);
            }
            other => panic!("expected Mismatch, got {other:?}"),
        }
    }

    // Missing secret material.
    {
        let (path, wallet, hotkey) =
            sandbox.write_wallet_hotkey("empty", "default", &json!({"cryptoType": 1}));
        let err = auth::load_signing_key(&HotkeySecret::Wallet {
            path,
            wallet,
            hotkey,
        })
        .expect_err("no secret must be refused");
        assert!(matches!(err, AuthError::Wallet(_)), "{err:?}");
        assert!(err.to_string().contains("secretPhrase"), "{err}");
    }

    // cryptoType and signingScheme disagree.
    {
        let (path, wallet, hotkey) = sandbox.write_wallet_hotkey(
            "disagree",
            "default",
            &json!({
                "secretSeed": format!("0x{ALICE_SR_SEED}"),
                "cryptoType": 1,
                "signingScheme": "ed25519"
            }),
        );
        let err = auth::load_signing_key(&HotkeySecret::Wallet {
            path,
            wallet,
            hotkey,
        })
        .expect_err("disagreeing schemes must be refused");
        assert!(matches!(err, AuthError::Wallet(_)), "{err:?}");
        assert!(err.to_string().contains("disagree"), "{err}");
    }

    // Missing wallet file.
    let err = auth::load_signing_key(&HotkeySecret::Wallet {
        path: sandbox.home().join("wallets").display().to_string(),
        wallet: "absent".to_string(),
        hotkey: "default".to_string(),
    })
    .expect_err("missing file");
    assert!(matches!(err, AuthError::Wallet(_)), "{err:?}");
}

#[test]
#[serial]
fn wallet_private_key_rejected_for_sr25519() {
    let sandbox = Sandbox::new();
    let (path, wallet, hotkey) = sandbox.write_wallet_hotkey(
        "sr-private",
        "default",
        &json!({"privateKey": ALICE_SR_SEED, "cryptoType": 1}),
    );
    let err = auth::load_signing_key(&HotkeySecret::Wallet {
        path,
        wallet,
        hotkey,
    })
    .expect_err("raw privateKey is ed25519-only");
    assert!(matches!(err, AuthError::Secret(_)), "{err:?}");
    assert!(err.to_string().contains("ed25519"), "{err}");
}
