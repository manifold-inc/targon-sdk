//! Golden `btauth/1` vectors from `fixtures/gamma/btauth-v1.json`.
//!
//! Every claim in the signed payload is pinned: the exact eight-line UTF-8
//! payload (no trailing newline), the body SHA-256, the ed25519 deterministic
//! signature, and the reference sr25519 signatures (verification inputs only —
//! sr25519 signing is randomized).

use std::fs;
use std::path::PathBuf;

use serde_json::Value;

use targon_cli::auth::{self, body_sha256_hex, payload, ss58, HotkeySecret, HotkeySigner, Scheme};

fn fixture(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../fixtures/gamma")
        .join(name);
    let raw = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_str(&raw).expect("valid fixture json")
}

fn signature_bytes(hex_str: &str) -> [u8; 64] {
    let raw = hex::decode(hex_str.strip_prefix("0x").unwrap_or(hex_str)).expect("hex signature");
    let mut out = [0u8; 64];
    out.copy_from_slice(&raw);
    out
}

fn seed_bytes(hex_str: &str) -> [u8; 32] {
    let raw = hex::decode(hex_str.strip_prefix("0x").unwrap_or(hex_str)).expect("hex seed");
    let mut out = [0u8; 32];
    out.copy_from_slice(&raw);
    out
}

#[test]
fn golden_payloads_rebuild_byte_for_byte() {
    let doc = fixture("btauth-v1.json");
    assert_eq!(doc["protocol"], "btauth/1");
    assert_eq!(doc["version"], "1");

    for scheme_key in ["sr25519", "ed25519"] {
        let vector = &doc["vectors"][scheme_key];
        let scheme = Scheme::parse(vector["scheme"].as_str().unwrap()).unwrap();
        let method = vector["method"].as_str().unwrap();
        let target = vector["target"].as_str().unwrap();
        let body = vector["body"].as_str().unwrap().as_bytes();
        let nonce: u64 = vector["nonce"].as_str().unwrap().parse().unwrap();
        let sender = vector["sender_ss58"].as_str().unwrap();
        let receiver = vector["receiver_ss58"].as_str().unwrap();

        assert_eq!(body_sha256_hex(body), vector["body_sha256"]);
        assert_eq!(method, method.to_uppercase());

        let built = payload(scheme, method, target, body, nonce, sender, Some(receiver));
        let built = String::from_utf8(built).expect("payload is UTF-8");
        assert_eq!(built, vector["payload"].as_str().unwrap());
        assert_eq!(built.lines().count(), 8);
        assert!(!built.ends_with('\n'));
    }

    // Unbound requests put "-" on the receiver line.
    let sr = &doc["vectors"]["sr25519"];
    let unbound = String::from_utf8(payload(
        Scheme::Sr25519,
        "GET",
        "/x",
        b"",
        1,
        sr["sender_ss58"].as_str().unwrap(),
        None,
    ))
    .unwrap();
    assert_eq!(unbound.lines().nth(7), Some("-"));
}

#[test]
fn ed25519_golden_signature_is_deterministic() {
    let doc = fixture("btauth-v1.json");
    let vector = &doc["vectors"]["ed25519"];
    let fixture_payload = vector["payload"].as_str().unwrap();
    let expected_signature = vector["signature"].as_str().unwrap();
    let expected_ss58 = vector["sender_ss58"].as_str().unwrap();
    let receiver = vector["receiver_ss58"].as_str().unwrap();

    let seed = seed_bytes(doc["keys"]["alice_ed25519"]["seed_hex"].as_str().unwrap());
    let key = auth::signing_key_from_seed(&seed, Scheme::Ed25519).expect("ed25519 key from seed");
    assert_eq!(key.scheme(), Scheme::Ed25519);
    assert_eq!(key.ss58(), expected_ss58);
    assert_eq!(
        hex::encode(key.public_key()),
        doc["keys"]["alice_ed25519"]["public_key_hex"]
            .as_str()
            .unwrap()
    );

    // The URI loader accepts an ed25519 `0x` seed and nothing else.
    let secret = HotkeySecret::Uri {
        value: format!(
            "0x{}",
            doc["keys"]["alice_ed25519"]["seed_hex"].as_str().unwrap()
        ),
        scheme: Scheme::Ed25519,
    };
    let from_uri = auth::load_signing_key(&secret).expect("ed25519 key from 0x seed");
    assert_eq!(from_uri.ss58(), expected_ss58);

    let raw = key.sign_raw(fixture_payload.as_bytes());
    assert_eq!(
        format!("0x{}", hex::encode(raw)),
        expected_signature,
        "ed25519 golden signature"
    );
    assert!(auth::verify_raw(
        Scheme::Ed25519,
        expected_ss58,
        fixture_payload.as_bytes(),
        &raw
    )
    .unwrap());

    // A tampered payload must not verify.
    let mut tampered = fixture_payload.as_bytes().to_vec();
    tampered[0] ^= 0x01;
    assert!(!auth::verify_raw(Scheme::Ed25519, expected_ss58, &tampered, &raw).unwrap());

    // Signing through the request signer produces the same pinned signature
    // and the spec header values.
    let signer = HotkeySigner::new(key, receiver);
    let signed = signer.sign_with_nonce(
        "POST",
        vector["target"].as_str().unwrap(),
        vector["body"].as_str().unwrap().as_bytes(),
        vector["nonce"].as_str().unwrap().parse().unwrap(),
    );
    assert_eq!(signed.scheme, Scheme::Ed25519);
    assert_eq!(signed.scheme.crypto_header(), Some("ed25519"));
    assert_eq!(signed.payload, fixture_payload);
    assert_eq!(signed.signature, expected_signature);
    assert!(signed.signature.starts_with("0x"));
    assert_eq!(signed.signature.len(), 130);
    assert_eq!(signed.sender, expected_ss58);
    assert_eq!(signed.receiver, receiver);
}

#[test]
fn sr25519_reference_signatures_verify() {
    let doc = fixture("btauth-v1.json");
    let vector = &doc["vectors"]["sr25519"];
    let fixture_payload = vector["payload"].as_str().unwrap();
    let sender = vector["sender_ss58"].as_str().unwrap();
    let public_key = doc["keys"]["alice_sr25519"]["public_key_hex"]
        .as_str()
        .unwrap();

    // The ss58 address encodes Alice's public key.
    assert_eq!(hex::encode(ss58::decode(sender).unwrap()), public_key);

    let signatures = vector["reference_signatures"].as_array().unwrap();
    assert!(!signatures.is_empty());
    for signature in signatures {
        let raw = signature_bytes(signature.as_str().unwrap());
        assert!(
            auth::verify_raw(Scheme::Sr25519, sender, fixture_payload.as_bytes(), &raw).unwrap(),
            "reference signature {signature} must verify against Alice"
        );
    }

    // A tampered payload must not verify under any reference signature.
    let mut tampered = fixture_payload.as_bytes().to_vec();
    tampered[0] ^= 0x01;
    let first = signature_bytes(signatures[0].as_str().unwrap());
    assert!(!auth::verify_raw(Scheme::Sr25519, sender, &tampered, &first).unwrap());
}

#[test]
fn sr25519_signs_with_substrate_context_and_verifies() {
    let doc = fixture("btauth-v1.json");
    let vector = &doc["vectors"]["sr25519"];
    let fixture_payload = vector["payload"].as_str().unwrap();
    let alice = vector["sender_ss58"].as_str().unwrap();
    let bob = vector["receiver_ss58"].as_str().unwrap();

    let key = auth::load_signing_key(&HotkeySecret::Uri {
        value: "//Alice".to_string(),
        scheme: Scheme::Sr25519,
    })
    .expect("//Alice sr25519");
    assert_eq!(key.scheme(), Scheme::Sr25519);
    assert_eq!(key.ss58(), alice);
    assert_eq!(
        hex::encode(key.public_key()),
        doc["keys"]["alice_sr25519"]["public_key_hex"]
            .as_str()
            .unwrap()
    );

    // The same key loads from the pinned 32-byte mini-secret.
    let seed = seed_bytes(doc["keys"]["alice_sr25519"]["seed_hex"].as_str().unwrap());
    let from_seed = auth::signing_key_from_seed(&seed, Scheme::Sr25519).expect("sr25519 seed");
    assert_eq!(from_seed.ss58(), alice);

    let signer = HotkeySigner::new(key, bob);
    let signed = signer.sign_with_nonce(
        "post", // must be upper-cased in the payload
        vector["target"].as_str().unwrap(),
        vector["body"].as_str().unwrap().as_bytes(),
        vector["nonce"].as_str().unwrap().parse().unwrap(),
    );
    assert_eq!(signed.scheme, Scheme::Sr25519);
    assert_eq!(signed.scheme.crypto_header(), None);
    assert_eq!(signed.payload, fixture_payload);
    assert!(signed.signature.starts_with("0x"));
    assert_eq!(signed.signature.len(), 130);
    assert!(signed
        .signature
        .chars()
        .skip(2)
        .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c)));

    let raw = signature_bytes(&signed.signature);
    assert!(auth::verify_raw(Scheme::Sr25519, alice, signed.payload.as_bytes(), &raw).unwrap());

    // Randomized signatures: two signs of the same payload carry fresh nonces
    // and both verify.
    let first = signer.sign("GET", "/x", b"");
    let second = signer.sign("GET", "/x", b"");
    assert_ne!(first.nonce, second.nonce);
    assert!(first.nonce < second.nonce);
    assert_ne!(first.signature, second.signature);
    for signed in [&first, &second] {
        let raw = signature_bytes(&signed.signature);
        assert!(auth::verify_raw(Scheme::Sr25519, alice, signed.payload.as_bytes(), &raw).unwrap());
    }
}

#[test]
fn ed25519_rejects_uri_derivation() {
    let err = auth::load_signing_key(&HotkeySecret::Uri {
        value: "//Alice".to_string(),
        scheme: Scheme::Ed25519,
    })
    .expect_err("//URI derivation is not available for ed25519");
    let message = err.to_string();
    assert!(
        message.contains("seed") && message.to_lowercase().contains("ed25519"),
        "unexpected error: {message}"
    );
}

#[test]
fn key_addresses_and_mnemonics_match_fixture() {
    let doc = fixture("btauth-v1.json");
    let keys = &doc["keys"];

    // Dev URIs.
    for (name, uri) in [("alice_sr25519", "//Alice"), ("bob_sr25519", "//Bob")] {
        let key = auth::load_signing_key(&HotkeySecret::Uri {
            value: uri.to_string(),
            scheme: Scheme::Sr25519,
        })
        .unwrap();
        assert_eq!(key.ss58(), keys[name]["ss58"].as_str().unwrap());
        assert_eq!(
            hex::encode(key.public_key()),
            keys[name]["public_key_hex"].as_str().unwrap()
        );
    }

    // Raw 32-byte seeds for all three fixture keys.
    for (name, scheme) in [
        ("alice_sr25519", Scheme::Sr25519),
        ("bob_sr25519", Scheme::Sr25519),
        ("alice_ed25519", Scheme::Ed25519),
    ] {
        let seed = seed_bytes(keys[name]["seed_hex"].as_str().unwrap());
        let key = auth::signing_key_from_seed(&seed, scheme).unwrap();
        assert_eq!(key.ss58(), keys[name]["ss58"].as_str().unwrap());
        assert_eq!(
            hex::encode(key.public_key()),
            keys[name]["public_key_hex"].as_str().unwrap()
        );
    }

    // Substrate mnemonic derivation for both schemes, with and without a
    // password.
    for vector in doc["mnemonic_vectors"].as_array().unwrap() {
        let mnemonic = vector["mnemonic"].as_str().unwrap();
        let password = vector["password"].as_str().unwrap();
        let password = if password.is_empty() {
            None
        } else {
            Some(password)
        };

        let sr = auth::signing_key_from_mnemonic(mnemonic, password, Scheme::Sr25519).unwrap();
        assert_eq!(sr.ss58(), vector["sr25519_ss58"].as_str().unwrap());
        assert_eq!(
            hex::encode(sr.public_key()),
            hex::encode(
                auth::signing_key_from_seed(
                    &seed_bytes(vector["mini_secret_hex"].as_str().unwrap()),
                    Scheme::Sr25519,
                )
                .unwrap()
                .public_key()
            ),
            "sr25519 mnemonic seed equals the pinned mini-secret"
        );

        let ed = auth::signing_key_from_mnemonic(mnemonic, password, Scheme::Ed25519).unwrap();
        assert_eq!(ed.ss58(), vector["ed25519_ss58"].as_str().unwrap());
    }
}

#[test]
fn invalid_ss58_cases_are_rejected() {
    let doc = fixture("btauth-v1.json");
    for case in doc["invalid_ss58"].as_array().unwrap() {
        let value = case["value"].as_str().unwrap();
        let label = case["label"].as_str().unwrap();
        assert!(
            ss58::decode(value).is_err(),
            "{label}: ss58::decode must reject {value:?}"
        );
        assert!(
            auth::validate_address(value).is_err(),
            "{label}: validate_address must reject {value:?}"
        );
    }

    // The three fixture addresses decode to their pinned public keys.
    for (name, address) in [
        (
            "alice_sr25519",
            doc["addresses"]["alice_sr25519"].as_str().unwrap(),
        ),
        (
            "bob_sr25519",
            doc["addresses"]["bob_sr25519"].as_str().unwrap(),
        ),
        (
            "alice_ed25519",
            doc["addresses"]["alice_ed25519"].as_str().unwrap(),
        ),
    ] {
        assert_eq!(
            hex::encode(ss58::decode(address).unwrap()),
            doc["keys"][name]["public_key_hex"].as_str().unwrap()
        );
    }
}
