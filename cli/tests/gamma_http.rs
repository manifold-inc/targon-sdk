//! Wire-level tests for `btauth/1` signing, retries, error mapping and gamma
//! service documents against a local mock server (no live network).

use std::fs;
use std::path::PathBuf;

use serde_json::{json, Value};
use wiremock::matchers::{any, method, path, query_param};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

use targon_cli::auth::{self, payload, Auth, HotkeySecret, Scheme, StoredCredential};
use targon_cli::client::api::service::validate_document_url;
use targon_cli::client::types::{ServiceDocument, ServiceError, MAX_SERVICE_DOCUMENT_BYTES};
use targon_cli::client::{Client, ClientConfig, ClientError};

fn fixture_text(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../fixtures/gamma")
        .join(name);
    fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn fixture(name: &str) -> Value {
    serde_json::from_str(&fixture_text(name)).expect("valid fixture json")
}

fn hotkey_auth(uri: &str, scheme: Scheme, receiver: &str) -> Auth {
    let secret = HotkeySecret::Uri {
        value: uri.to_string(),
        scheme,
    };
    let hotkey = auth::ss58_of(&secret).expect("derive hotkey ss58");
    Auth::from_stored(StoredCredential::Hotkey {
        secret,
        hotkey,
        receiver: receiver.to_string(),
    })
    .expect("hotkey auth")
}

fn client_for(server: &MockServer, auth: Option<Auth>) -> Client {
    Client::builder()
        .base_url(server.uri())
        .auth(auth)
        .max_retries(2)
        .build()
        .expect("client")
}

fn http_client_for(
    server: &MockServer,
    auth: Option<Auth>,
) -> targon_cli::client::http::HttpClient {
    let mut config = ClientConfig::new(auth);
    config.base_url = server.uri();
    config.max_retries = 2;
    targon_cli::client::http::HttpClient::new(config).expect("http client")
}

fn header<'a>(request: &'a Request, name: &str) -> Option<&'a str> {
    request.headers.get(name).and_then(|v| v.to_str().ok())
}

/// Checks every `btauth/1` header on a received request and verifies the
/// signature over the method, target and body bytes that actually arrived on
/// the wire. Returns the signed payload text.
fn verify_signed_request(
    request: &Request,
    scheme: Scheme,
    sender: &str,
    receiver: &str,
) -> String {
    assert_eq!(header(request, "x-bittensor-version"), Some("1"));
    assert_eq!(header(request, "x-bittensor-hotkey"), Some(sender));
    assert_eq!(header(request, "x-bittensor-receiver"), Some(receiver));
    assert!(
        request.headers.get("authorization").is_none(),
        "hotkey mode must not send Authorization"
    );
    match scheme.crypto_header() {
        Some(crypto) => assert_eq!(header(request, "x-bittensor-crypto"), Some(crypto)),
        None => assert!(
            request.headers.get("x-bittensor-crypto").is_none(),
            "X-Bittensor-Crypto must be omitted for sr25519"
        ),
    }

    let nonce_text = header(request, "x-bittensor-nonce").expect("nonce header");
    assert!(
        !nonce_text.is_empty() && nonce_text.chars().all(|c| c.is_ascii_digit()),
        "nonce must be a decimal integer, got {nonce_text:?}"
    );
    let nonce: u64 = nonce_text.parse().expect("nonce fits u64");

    let signature_text = header(request, "x-bittensor-signature").expect("signature header");
    assert!(
        signature_text.starts_with("0x"),
        "signature must carry the 0x prefix: {signature_text}"
    );
    assert_eq!(signature_text.len(), 130);
    assert!(signature_text[2..]
        .chars()
        .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c)));
    let raw = hex::decode(&signature_text[2..]).expect("hex signature");
    let mut signature = [0u8; 64];
    signature.copy_from_slice(&raw);

    let target = match request.url.query() {
        Some(query) => format!("{}?{query}", request.url.path()),
        None => request.url.path().to_string(),
    };
    let built = String::from_utf8(payload(
        scheme,
        request.method.as_str(),
        &target,
        &request.body,
        nonce,
        sender,
        Some(receiver),
    ))
    .expect("payload is UTF-8");
    assert!(
        auth::verify_raw(scheme, sender, built.as_bytes(), &signature).unwrap(),
        "signature must verify over the received method/target/body"
    );
    built
}

fn addresses() -> (String, String, String) {
    let doc = fixture("btauth-v1.json");
    (
        doc["addresses"]["alice_sr25519"]
            .as_str()
            .unwrap()
            .to_string(),
        doc["addresses"]["bob_sr25519"]
            .as_str()
            .unwrap()
            .to_string(),
        doc["addresses"]["alice_ed25519"]
            .as_str()
            .unwrap()
            .to_string(),
    )
}

#[tokio::test]
async fn signed_get_headers_and_payload_verify() {
    let server = MockServer::start().await;
    let (alice, bob, _) = addresses();
    let balance = fixture("balance-samples.json")["full"].clone();
    Mock::given(method("GET"))
        .and(path("/tha/v3/me/balance"))
        .and(query_param("hotkey", alice.as_str()))
        .respond_with(ResponseTemplate::new(200).set_body_json(balance))
        .expect(1)
        .mount(&server)
        .await;

    let client = client_for(&server, Some(hotkey_auth("//Alice", Scheme::Sr25519, &bob)));
    let got = client.balance().for_hotkey(&alice).await.expect("balance");
    assert_eq!(got.remaining_usd.as_deref(), Some("3.75"));

    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 1);
    let built = verify_signed_request(&requests[0], Scheme::Sr25519, &alice, &bob);
    let lines: Vec<&str> = built.lines().collect();
    assert_eq!(lines[0], "btauth/1");
    assert_eq!(lines[1], "sr25519");
    assert_eq!(lines[2], "GET");
    assert_eq!(lines[3], format!("/tha/v3/me/balance?hotkey={alice}"));
    assert_eq!(lines[4], auth::body_sha256_hex(b""));
    assert_eq!(lines[5], header(&requests[0], "x-bittensor-nonce").unwrap());
    assert_eq!(lines[6], alice);
    assert_eq!(lines[7], bob);
}

#[tokio::test]
async fn ed25519_http_sends_crypto_header_and_signature_verifies() {
    let server = MockServer::start().await;
    let doc = fixture("btauth-v1.json");
    let alice_ed = doc["addresses"]["alice_ed25519"]
        .as_str()
        .unwrap()
        .to_string();
    let bob = doc["addresses"]["bob_sr25519"]
        .as_str()
        .unwrap()
        .to_string();
    let seed = doc["keys"]["alice_ed25519"]["seed_hex"].as_str().unwrap();
    let balance = fixture("balance-samples.json")["missing_fields"].clone();

    Mock::given(method("GET"))
        .and(path("/tha/v3/me/balance"))
        .and(query_param("hotkey", alice_ed.as_str()))
        .respond_with(ResponseTemplate::new(200).set_body_json(balance))
        .expect(1)
        .mount(&server)
        .await;

    let auth = hotkey_auth(&format!("0x{seed}"), Scheme::Ed25519, &bob);
    assert_eq!(auth.hotkey_ss58(), Some(alice_ed.as_str()));
    let client = client_for(&server, Some(auth));
    let got = client
        .balance()
        .for_hotkey(&alice_ed)
        .await
        .expect("balance");
    assert_eq!(got.remaining_usd.as_deref(), Some("3.75"));
    assert!(got.credited_usd.is_none());

    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 1);
    assert_eq!(header(&requests[0], "x-bittensor-crypto"), Some("ed25519"));
    verify_signed_request(&requests[0], Scheme::Ed25519, &alice_ed, &bob);
}

#[tokio::test]
async fn signed_post_body_hash_matches_wire_bytes() {
    let server = MockServer::start().await;
    let (alice, bob, _) = addresses();

    Mock::given(method("POST"))
        .and(path("/tha/v3/echo"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/tha/v3/empty"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
        .expect(1)
        .mount(&server)
        .await;

    let http = http_client_for(&server, Some(hotkey_auth("//Alice", Scheme::Sr25519, &bob)));
    let body = json!({"b": 1, "a": "héllo ✓", "nested": {"x": [1, 2, 3]}});
    let expected_wire = serde_json::to_vec(&body).unwrap();
    let _: Value = http.post("/echo", &body).await.expect("post json");
    let _: Value = http.post_empty("/empty").await.expect("post empty");

    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 2);

    let json_req = requests
        .iter()
        .find(|request| request.url.path() == "/tha/v3/echo")
        .expect("json request");
    assert_eq!(
        json_req.body, expected_wire,
        "serialized body must reach the wire unmodified"
    );
    assert_eq!(header(json_req, "content-type"), Some("application/json"));
    let built = verify_signed_request(json_req, Scheme::Sr25519, &alice, &bob);
    let lines: Vec<&str> = built.lines().collect();
    assert_eq!(lines[2], "POST");
    assert_eq!(lines[3], "/tha/v3/echo");
    assert_eq!(lines[4], auth::body_sha256_hex(&expected_wire));
    assert_eq!(lines[4].len(), 64);

    let empty_req = requests
        .iter()
        .find(|request| request.url.path() == "/tha/v3/empty")
        .expect("empty request");
    assert!(empty_req.body.is_empty());
    let built = verify_signed_request(empty_req, Scheme::Sr25519, &alice, &bob);
    assert_eq!(
        built.lines().nth(4),
        Some("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
        "sha256 of the empty body"
    );
}

#[tokio::test]
async fn signed_target_uses_percent_encoded_wire_form() {
    let server = MockServer::start().await;
    let (alice, bob, _) = addresses();

    Mock::given(any())
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
        .expect(1)
        .mount(&server)
        .await;

    let http = http_client_for(&server, Some(hotkey_auth("//Alice", Scheme::Sr25519, &bob)));
    let _: Value = http
        .get_query(
            "/echo path",
            &[
                ("q", "a b".to_string()),
                ("x", "1&2".to_string()),
                ("u", "héllo".to_string()),
            ],
        )
        .await
        .expect("get query");

    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 1);
    let request = &requests[0];
    assert_eq!(request.url.path(), "/tha/v3/echo%20path");
    assert_eq!(request.url.query(), Some("q=a+b&x=1%262&u=h%C3%A9llo"));

    let built = verify_signed_request(request, Scheme::Sr25519, &alice, &bob);
    assert_eq!(
        built.lines().nth(3),
        Some("/tha/v3/echo%20path?q=a+b&x=1%262&u=h%C3%A9llo"),
        "signed target must equal the exact wire path + query"
    );
}

#[tokio::test]
async fn insufficient_balance_402_maps_to_typed_error_and_is_not_retried() {
    let samples = fixture("balance-samples.json");
    for (key, sample) in samples["insufficient_balance_402"].as_object().unwrap() {
        let expected_reason = sample["reason"].as_str().unwrap_or_default();
        let server = MockServer::start().await;
        let (alice, bob, _) = addresses();
        Mock::given(any())
            .respond_with(ResponseTemplate::new(402).set_body_json(sample.clone()))
            .mount(&server)
            .await;

        let client = client_for(&server, Some(hotkey_auth("//Alice", Scheme::Sr25519, &bob)));
        let err = client
            .balance()
            .for_hotkey(&alice)
            .await
            .expect_err("402 must be an error");
        match &err {
            ClientError::InsufficientBalance { reason, message } => {
                assert_eq!(reason, expected_reason, "sample {key}");
                assert!(
                    message.contains("insufficient_balance"),
                    "sample {key}: {message}"
                );
                assert!(
                    message.contains("targon gamma balance"),
                    "sample {key}: {message}"
                );
            }
            other => panic!("sample {key}: expected InsufficientBalance, got {other:?}"),
        }
        assert!(err.is_insufficient_balance());
        assert_eq!(err.status(), Some(402));
        assert_eq!(err.reason(), Some(expected_reason));
        assert!(!err.is_retryable());
        assert_eq!(
            server.received_requests().await.unwrap().len(),
            1,
            "sample {key}: 402 must not be retried"
        );
    }
}

#[tokio::test]
async fn unauthorized_401_preserves_reason_and_is_not_retried() {
    let errors = fixture("error-samples.json");
    for (key, sample) in errors.as_object().unwrap() {
        let status = sample["status"].as_u64().unwrap();
        if status != 401 {
            continue;
        }
        let body = sample["body"].clone();
        let expected_reason = body["reason"].as_str().unwrap();
        let server = MockServer::start().await;
        let (alice, bob, _) = addresses();
        Mock::given(any())
            .respond_with(ResponseTemplate::new(401).set_body_json(body.clone()))
            .mount(&server)
            .await;

        let client = client_for(&server, Some(hotkey_auth("//Alice", Scheme::Sr25519, &bob)));
        let err = client.balance().for_hotkey(&alice).await.expect_err("401");
        match &err {
            ClientError::Api {
                status,
                reason,
                message,
            } => {
                assert_eq!(*status, 401, "sample {key}");
                assert_eq!(reason, expected_reason, "sample {key}");
                assert!(
                    message.contains(body["error"].as_str().unwrap()),
                    "sample {key}: message keeps the server error: {message}"
                );
            }
            other => panic!("sample {key}: expected Api 401, got {other:?}"),
        }
        assert!(err.is_unauthorized());
        assert_eq!(err.status(), Some(401));
        assert_eq!(err.reason(), Some(expected_reason));
        assert!(!err.is_retryable());
        if expected_reason == "STALE_SIGNATURE" {
            assert!(err.to_string().contains("clock"), "stale hint: {err}");
        }
        assert_eq!(
            server.received_requests().await.unwrap().len(),
            1,
            "sample {key}: 401 must not be retried"
        );
    }
}

#[tokio::test]
async fn bad_request_400_preserves_reason() {
    let sample = &fixture("error-samples.json")["400_invalid_query_param"];
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(ResponseTemplate::new(400).set_body_json(sample["body"].clone()))
        .mount(&server)
        .await;

    let client = client_for(&server, None);
    let err = client
        .balance()
        .for_hotkey("not-a-valid-address")
        .await
        .expect_err("400");
    assert_eq!(err.status(), Some(400));
    assert_eq!(err.reason(), Some("INVALID_QUERY_PARAM"));
    assert!(err.to_string().contains("Invalid query parameter provided"));
    assert_eq!(server.received_requests().await.unwrap().len(), 1);
}

#[tokio::test]
async fn get_retry_re_signs_with_distinct_nonces() {
    let server = MockServer::start().await;
    let (alice, bob, _) = addresses();
    let error = &fixture("error-samples.json")["401_unauthorized"];
    let mut unavailable = error["body"].clone();
    unavailable["error"] = json!("Service unavailable");
    unavailable["reason"] = json!("AUTH_UNAVAILABLE");
    let balance = fixture("balance-samples.json")["full"].clone();

    // First GET fails with a retryable 503; the fallback returns 200.
    Mock::given(method("GET"))
        .and(path("/tha/v3/me/balance"))
        .respond_with(ResponseTemplate::new(503).set_body_json(unavailable))
        .up_to_n_times(1)
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/tha/v3/me/balance"))
        .respond_with(ResponseTemplate::new(200).set_body_json(balance))
        .expect(1)
        .mount(&server)
        .await;

    let client = client_for(&server, Some(hotkey_auth("//Alice", Scheme::Sr25519, &bob)));
    let got = client
        .balance()
        .for_hotkey(&alice)
        .await
        .expect("retried balance");
    assert_eq!(got.remaining_usd.as_deref(), Some("3.75"));

    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 2, "one failed attempt plus one retry");
    let first = verify_signed_request(&requests[0], Scheme::Sr25519, &alice, &bob);
    let second = verify_signed_request(&requests[1], Scheme::Sr25519, &alice, &bob);
    let first_nonce: u64 = first.lines().nth(5).unwrap().parse().unwrap();
    let second_nonce: u64 = second.lines().nth(5).unwrap().parse().unwrap();
    assert_ne!(
        first_nonce, second_nonce,
        "each attempt must be re-signed with a fresh nonce"
    );
    assert!(second_nonce > first_nonce);
    assert_ne!(first, second);
}

#[tokio::test]
async fn post_is_not_retried_on_503() {
    let server = MockServer::start().await;
    let (_, bob, _) = addresses();
    Mock::given(any())
        .respond_with(ResponseTemplate::new(503).set_body_json(json!({
            "error": "Service unavailable",
            "reason": "AUTH_UNAVAILABLE"
        })))
        .mount(&server)
        .await;

    let http = http_client_for(&server, Some(hotkey_auth("//Alice", Scheme::Sr25519, &bob)));
    let err = http
        .post::<Value, _>("/echo", &json!({"prompt": "hi"}))
        .await
        .expect_err("503");
    assert_eq!(err.status(), Some(503));
    assert!(err.is_retryable());
    assert_eq!(
        server.received_requests().await.unwrap().len(),
        1,
        "POST must never be retried"
    );
}

#[tokio::test]
async fn signed_redirect_is_surfaced_not_followed() {
    let server = MockServer::start().await;
    let (alice, bob, _) = addresses();
    Mock::given(method("GET"))
        .and(path("/tha/v3/me/balance"))
        .respond_with(ResponseTemplate::new(302).insert_header("location", "/elsewhere"))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/elsewhere"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
        .mount(&server)
        .await;

    let client = client_for(&server, Some(hotkey_auth("//Alice", Scheme::Sr25519, &bob)));
    let err = client
        .balance()
        .for_hotkey(&alice)
        .await
        .expect_err("3xx must be an error for signed requests");
    assert_eq!(err.status(), Some(302));
    let requests = server.received_requests().await.unwrap();
    assert_eq!(
        requests.len(),
        1,
        "the redirect target must not be requested"
    );
    assert_eq!(requests[0].url.path(), "/tha/v3/me/balance");
}

#[tokio::test]
async fn absolute_balance_url_preserves_existing_query_and_signs_wire_target() {
    let server = MockServer::start().await;
    let (alice, bob, _) = addresses();
    let sample = fixture("balance-samples.json")["missing_fields"].clone();
    Mock::given(method("GET"))
        .and(path("/custom/balance"))
        .and(query_param("x", "1"))
        .and(query_param("hotkey", alice.as_str()))
        .respond_with(ResponseTemplate::new(200).set_body_json(sample))
        .expect(1)
        .mount(&server)
        .await;

    let client = client_for(&server, Some(hotkey_auth("//Alice", Scheme::Sr25519, &bob)));
    let url = format!("{}/custom/balance?x=1", server.uri());
    let balance = client
        .balance()
        .get(&url, &alice)
        .await
        .expect("absolute balance");
    assert_eq!(balance.remaining_usd.as_deref(), Some("3.75"));
    assert!(balance.credited_usd.is_none());
    assert!(balance.used_usd.is_none());

    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 1);
    let request = &requests[0];
    assert_eq!(request.url.path(), "/custom/balance");
    assert_eq!(
        request.url.query(),
        Some(format!("x=1&hotkey={alice}").as_str())
    );
    let built = verify_signed_request(request, Scheme::Sr25519, &alice, &bob);
    assert_eq!(
        built.lines().nth(3),
        Some(format!("/custom/balance?x=1&hotkey={alice}").as_str()),
        "absolute balance URL is signed with its real path and query"
    );
}

#[tokio::test]
async fn balance_samples_deserialize_losslessly() {
    let samples = fixture("balance-samples.json");
    for key in [
        "full",
        "zeros",
        "unknown_hotkey_zeros",
        "missing_fields",
        "only_hotkey",
        "empty",
        "unknown_fields",
    ] {
        let sample = &samples[key];
        let parsed: targon_cli::client::types::Balance =
            serde_json::from_value(sample.clone()).unwrap_or_else(|e| panic!("{key}: {e}"));
        assert_eq!(
            parsed.hotkey.as_deref(),
            sample["hotkey"].as_str(),
            "{key}: hotkey"
        );
        assert_eq!(
            parsed.credited_usd.as_deref(),
            sample["credited_usd"].as_str(),
            "{key}: credited_usd"
        );
        assert_eq!(
            parsed.used_usd.as_deref(),
            sample["used_usd"].as_str(),
            "{key}: used_usd"
        );
        assert_eq!(
            parsed.remaining_usd.as_deref(),
            sample["remaining_usd"].as_str(),
            "{key}: remaining_usd"
        );
        // Unknown fields survive a round trip untouched.
        let reencoded = serde_json::to_value(&parsed).unwrap();
        let known = [
            "hotkey",
            "org",
            "org_type",
            "role",
            "credited_usd",
            "used_usd",
            "remaining_usd",
        ];
        for (name, value) in sample.as_object().unwrap() {
            if !known.contains(&name.as_str()) {
                assert_eq!(&reencoded[name], value, "{key}: unknown field {name}");
            }
        }
    }

    let unknown: targon_cli::client::types::Balance =
        serde_json::from_value(samples["unknown_fields"].clone()).unwrap();
    assert_eq!(unknown.extra.get("bonus_usd"), Some(&json!("0.50")));
    assert_eq!(unknown.extra.get("extra"), Some(&json!({"nested": true})));
}

#[test]
fn service_document_fixtures_validate() {
    let targon: ServiceDocument =
        serde_json::from_str(&fixture_text("service-document.json")).unwrap();
    let payment = targon.gamma_payment().expect("targon gamma payment");
    assert_eq!(payment.signature, "btauth/1");
    assert_eq!(
        payment.balance_url,
        "https://api.targon.com/tha/v3/me/balance"
    );
    let service = &fixture("btauth-v1.json")["service"];
    assert_eq!(
        payment.balance_url,
        service["balance_url"].as_str().unwrap()
    );
    assert_eq!(
        targon.resolve_receiver(None).unwrap(),
        auth::hotkey::DEFAULT_SERVICE_HOTKEY
    );
    assert_eq!(
        auth::hotkey::DEFAULT_SERVICE_HOTKEY,
        service["receiver"].as_str().unwrap()
    );
    assert_eq!(
        targon
            .resolve_receiver(Some(service["receiver"].as_str().unwrap()))
            .unwrap(),
        service["receiver"].as_str().unwrap()
    );

    let minimal: ServiceDocument =
        serde_json::from_str(&fixture_text("service-document-minimal.json")).unwrap();
    assert_eq!(
        minimal.gamma_payment().unwrap().balance_url,
        "https://api.targon.com/tha/v3/me/balance"
    );
    assert_eq!(
        minimal.resolve_receiver(None).unwrap(),
        auth::hotkey::DEFAULT_SERVICE_HOTKEY
    );

    let other_text = fixture_text("service-document-other-publisher.json");
    let other: ServiceDocument = serde_json::from_str(&other_text).unwrap();
    let (alice, _, _) = addresses();
    assert_eq!(other.resolve_receiver(None).unwrap(), alice);
    assert_eq!(other.resolve_receiver(Some(&alice)).unwrap(), alice);
    assert!(matches!(
        other.resolve_receiver(Some(auth::hotkey::DEFAULT_SERVICE_HOTKEY)),
        Err(ServiceError::ReceiverNotListed(_))
    ));
    assert!(matches!(
        other.resolve_receiver(Some("not-an-address")),
        Err(ServiceError::InvalidReceiver(_))
    ));

    let no_publishers: ServiceDocument =
        serde_json::from_str(&fixture_text("service-document-invalid-no-publishers.json")).unwrap();
    assert_eq!(
        no_publishers.gamma_payment().unwrap_err(),
        ServiceError::MissingPublishers
    );

    let missing_btauth: ServiceDocument = serde_json::from_str(&fixture_text(
        "service-document-invalid-missing-btauth.json",
    ))
    .unwrap();
    assert_eq!(
        missing_btauth.gamma_payment().unwrap_err(),
        ServiceError::MissingBtauthSignature(None)
    );

    let missing_balance: ServiceDocument = serde_json::from_str(&fixture_text(
        "service-document-invalid-missing-balance.json",
    ))
    .unwrap();
    assert_eq!(
        missing_balance.gamma_payment().unwrap_err(),
        ServiceError::MissingBalanceUrl
    );
}

#[test]
fn service_document_relative_urls_resolve_against_document_url() {
    let mut doc: ServiceDocument =
        serde_json::from_str(&fixture_text("service-document-relative-urls.json")).unwrap();
    let document_url = "https://example.com/services/gamma.json";
    doc.resolve_urls(document_url).unwrap();

    assert_eq!(
        doc.services[0].endpoint.as_deref(),
        Some("https://example.com/services/openapi.json")
    );
    assert_eq!(
        doc.services[1].endpoint.as_deref(),
        Some("https://example.com/api")
    );
    assert_eq!(
        doc.services[1].spec.as_deref(),
        Some("https://example.com/services/spec.json")
    );
    assert_eq!(
        doc.gamma_payment().unwrap().balance_url,
        "https://example.com/balance"
    );
    assert_eq!(
        doc.pricing.as_deref(),
        Some("https://example.com/services/pricing.json")
    );
    assert_eq!(doc.docs.as_deref(), Some("https://example.com/docs"));
}

#[test]
fn service_document_unknown_fields_preserved() {
    let mut doc: ServiceDocument =
        serde_json::from_str(&fixture_text("service-document-unknown-fields.json")).unwrap();
    doc.resolve_urls("https://example.com/services/gamma.json")
        .unwrap();

    assert!(doc.extra.contains_key("extra_top_level"));
    assert!(doc.extra.contains_key("unknown"));
    assert_eq!(doc.services.len(), 3);
    let grpc = doc
        .services
        .iter()
        .find(|service| service.kind == "grpc")
        .expect("unknown service type kept");
    assert_eq!(grpc.extra.get("proto"), Some(&json!("example.proto")));
    let openapi = doc
        .services
        .iter()
        .find(|service| service.kind == "openapi")
        .expect("openapi service");
    assert_eq!(
        openapi.extra.get("unknown_service_field"),
        Some(&json!(true))
    );
    let x402 = doc
        .payments
        .iter()
        .find(|payment| payment.kind == "x402")
        .expect("unknown payment type kept");
    assert_eq!(x402.extra.get("price"), Some(&json!("0.01")));

    // The gamma payment is located among the unknown payment types.
    let payment = doc.gamma_payment().expect("gamma payment");
    assert_eq!(payment.balance_url, "https://example.com/balance");
    let gamma = doc
        .payments
        .iter()
        .find(|payment| payment.kind == "gamma")
        .unwrap();
    assert_eq!(
        gamma.extra.get("unknown_payment_field"),
        Some(&json!([1, 2, 3]))
    );
}

#[tokio::test]
async fn service_fetch_over_mock_resolves_relative_balance_and_hits_mock() {
    let server = MockServer::start().await;
    let (alice, _, _) = addresses();
    let doc_text = fixture_text("service-document-relative-urls.json");
    Mock::given(method("GET"))
        .and(path("/services/gamma.json"))
        .respond_with(ResponseTemplate::new(200).set_body_string(doc_text))
        .expect(1)
        .mount(&server)
        .await;
    let balance = fixture("balance-samples.json")["full"].clone();
    Mock::given(method("GET"))
        .and(path("/balance"))
        .and(query_param("hotkey", alice.as_str()))
        .respond_with(ResponseTemplate::new(200).set_body_json(balance))
        .expect(1)
        .mount(&server)
        .await;

    let client = client_for(
        &server,
        Some(hotkey_auth(
            "//Alice",
            Scheme::Sr25519,
            auth::hotkey::DEFAULT_SERVICE_HOTKEY,
        )),
    );
    let document_url = format!("{}/services/gamma.json", server.uri());
    let doc = client
        .service()
        .fetch(&document_url)
        .await
        .expect("fetch doc");
    assert_eq!(doc.name.as_deref(), Some("Relative Example"));
    let payment = doc.gamma_payment().expect("gamma payment");
    assert_eq!(payment.balance_url, format!("{}/balance", server.uri()));

    let receiver = doc.resolve_receiver(None).unwrap();
    assert_eq!(receiver, auth::hotkey::DEFAULT_SERVICE_HOTKEY);
    let signed = client
        .balance()
        .get(&payment.balance_url, &alice)
        .await
        .expect("balance via document url");
    assert_eq!(signed.remaining_usd.as_deref(), Some("3.75"));

    let requests = server.received_requests().await.unwrap();
    let balance_request = requests
        .iter()
        .find(|request| request.url.path() == "/balance")
        .expect("balance request");
    verify_signed_request(
        balance_request,
        Scheme::Sr25519,
        &alice,
        auth::hotkey::DEFAULT_SERVICE_HOTKEY,
    );
}

#[tokio::test]
async fn service_fetch_rejects_oversized_body() {
    let server = MockServer::start().await;
    let oversized = vec![b' '; MAX_SERVICE_DOCUMENT_BYTES + 1];
    Mock::given(any())
        .respond_with(ResponseTemplate::new(200).set_body_bytes(oversized))
        .mount(&server)
        .await;

    let client = client_for(&server, None);
    let err = client
        .service()
        .fetch(&format!("{}/big.json", server.uri()))
        .await
        .expect_err("oversized documents are rejected");
    assert!(
        matches!(err, ClientError::Decode(_)),
        "expected Decode error, got {err:?}"
    );
}

#[test]
fn service_fetch_rejects_plain_http_non_loopback() {
    for url in [
        "http://example.com/gamma.json",
        "http://api.targon.com/gamma.json",
        "ftp://example.com/gamma.json",
        "not a url",
    ] {
        let err = validate_document_url(url).expect_err(url);
        assert!(
            matches!(err, ClientError::InvalidConfig(_)),
            "{url}: {err:?}"
        );
    }
    for url in [
        "https://targon.com/bittensor/gamma.json",
        "http://127.0.0.1:8080/gamma.json",
        "http://localhost:8080/gamma.json",
        "http://[::1]:8080/gamma.json",
    ] {
        validate_document_url(url).unwrap_or_else(|e| panic!("{url}: {e}"));
    }
}

#[test]
fn service_document_rejects_insecure_balance_url_and_bad_publisher() {
    // A document served over https must not name a plain-http balance URL.
    let mut doc: ServiceDocument =
        serde_json::from_str(&fixture_text("service-document.json")).unwrap();
    doc.payments
        .iter_mut()
        .find(|payment| payment.kind == "gamma")
        .unwrap()
        .balance = Some("http://example.com/balance".to_string());

    assert_eq!(
        doc.gamma_payment().unwrap_err(),
        ServiceError::InvalidBalanceUrl("http://example.com/balance".to_string())
    );
    let mut resolved = doc.clone();
    assert_eq!(
        resolved
            .resolve_urls("https://example.com/services/gamma.json")
            .unwrap_err(),
        ServiceError::InvalidBalanceUrl("http://example.com/balance".to_string())
    );

    // Relative balance URLs resolve against the document URL and are checked
    // after resolution: https base resolves to https, loopback http stays valid.
    let mut relative: ServiceDocument =
        serde_json::from_str(&fixture_text("service-document-relative-urls.json")).unwrap();
    relative
        .resolve_urls("https://example.com/services/gamma.json")
        .unwrap();
    assert_eq!(
        relative.gamma_payment().unwrap().balance_url,
        "https://example.com/balance"
    );

    // A sole publisher with a malformed hotkey is rejected by resolve_receiver
    // (not adopted) just as gamma_payment rejects it.
    let mut bad_publisher: ServiceDocument =
        serde_json::from_str(&fixture_text("service-document.json")).unwrap();
    bad_publisher.publishers = vec![targon_cli::client::types::Publisher {
        netuid: Some(4),
        hotkey: "not-an-address".to_string(),
        extra: Default::default(),
    }];
    assert_eq!(
        bad_publisher.resolve_receiver(None).unwrap_err(),
        ServiceError::InvalidPublisher("not-an-address".to_string())
    );
    assert_eq!(
        bad_publisher.gamma_payment().unwrap_err(),
        ServiceError::InvalidPublisher("not-an-address".to_string())
    );
    // AmbiguousReceiver surfaces the candidate hotkeys in its message.
    let mut several: ServiceDocument =
        serde_json::from_str(&fixture_text("service-document.json")).unwrap();
    several.publishers = vec![
        targon_cli::client::types::Publisher {
            netuid: Some(4),
            hotkey: "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY".to_string(),
            extra: Default::default(),
        },
        targon_cli::client::types::Publisher {
            netuid: Some(4),
            hotkey: "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty".to_string(),
            extra: Default::default(),
        },
    ];
    let err = several.resolve_receiver(None).unwrap_err();
    assert!(matches!(
        &err,
        ServiceError::AmbiguousReceiver(list)
            if list.contains("5GrwvaEF") && list.contains("5FHneW46")
    ));
    assert!(err.to_string().contains("5GrwvaEF"), "{err}");
    assert!(err.to_string().contains("5FHneW46"), "{err}");
}

#[test]
fn unknown_payment_types_keep_their_balance_without_url_validation() {
    let mut doc: ServiceDocument =
        serde_json::from_str(&fixture_text("service-document.json")).unwrap();
    doc.payments.push(targon_cli::client::types::Payment {
        kind: "x402".to_string(),
        signature: None,
        balance: Some("http://example.com/x".to_string()),
        extra: Default::default(),
    });
    doc.resolve_urls("https://example.com/services/gamma.json")
        .unwrap();
    let unknown = doc
        .payments
        .iter()
        .find(|payment| payment.kind == "x402")
        .unwrap();
    assert_eq!(unknown.balance.as_deref(), Some("http://example.com/x"));
    assert_eq!(
        doc.gamma_payment().unwrap().balance_url,
        "https://api.targon.com/tha/v3/me/balance"
    );
}

#[tokio::test]
async fn bearer_token_is_only_sent_to_the_configured_api_origin() {
    let api = MockServer::start().await;
    let other = MockServer::start().await;
    let (alice, _, _) = addresses();
    let balance = fixture("balance-samples.json")["full"].clone();

    Mock::given(method("GET"))
        .and(path("/tha/v3/me/balance"))
        .respond_with(ResponseTemplate::new(200).set_body_json(balance.clone()))
        .mount(&api)
        .await;
    Mock::given(method("GET"))
        .and(path("/doc-named/balance"))
        .respond_with(ResponseTemplate::new(200).set_body_json(balance.clone()))
        .mount(&other)
        .await;
    Mock::given(method("GET"))
        .and(path("/gamma.json"))
        .respond_with(
            ResponseTemplate::new(200).set_body_string(fixture_text("service-document.json")),
        )
        .mount(&api)
        .await;

    let client = client_for(&api, Some(Auth::Bearer("secret_api_key".to_string())));

    // Same-origin API calls carry the bearer token.
    let got = client.balance().for_org("acme").await.expect("org balance");
    assert_eq!(got.remaining_usd.as_deref(), Some("3.75"));

    // An absolute URL on another host (e.g. a document-named balance URL)
    // must never receive the bearer API key.
    let other_url = format!("{}/doc-named/balance", other.uri());
    let got = client
        .balance()
        .get(&other_url, &alice)
        .await
        .expect("cross-origin balance");
    assert_eq!(got.remaining_usd.as_deref(), Some("3.75"));

    // Service document fetches are public: unsigned even on the API origin and
    // even when the client holds a bearer token.
    let doc = client
        .service()
        .fetch(&format!("{}/gamma.json", api.uri()))
        .await
        .expect("document fetch");
    assert!(doc.gamma_payment().is_ok());

    let api_requests = api.received_requests().await.unwrap();
    let org_request = api_requests
        .iter()
        .find(|request| request.url.path() == "/tha/v3/me/balance")
        .expect("org balance request");
    assert_eq!(
        header(org_request, "authorization"),
        Some("Bearer secret_api_key")
    );
    let doc_request = api_requests
        .iter()
        .find(|request| request.url.path() == "/gamma.json")
        .expect("document request");
    assert!(
        doc_request.headers.get("authorization").is_none(),
        "service documents are fetched unsigned"
    );
    let other_requests = other.received_requests().await.unwrap();
    assert_eq!(other_requests.len(), 1);
    assert!(
        other_requests[0].headers.get("authorization").is_none(),
        "bearer key must not leak to a document-named host"
    );
}

#[tokio::test]
async fn bearer_and_anonymous_gets_are_not_retried() {
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(ResponseTemplate::new(503).set_body_json(json!({
            "error": "Service unavailable",
            "reason": "AUTH_UNAVAILABLE"
        })))
        .mount(&server)
        .await;

    let bearer = client_for(&server, Some(Auth::Bearer("secret_api_key".to_string())));
    let err = bearer.balance().list().await.expect_err("503");
    assert_eq!(err.status(), Some(503));
    assert_eq!(
        server.received_requests().await.unwrap().len(),
        1,
        "bearer requests keep main's no-retry behaviour"
    );

    let anonymous = client_for(&server, None);
    let err = anonymous.balance().list().await.expect_err("503");
    assert_eq!(err.status(), Some(503));
    assert_eq!(
        server.received_requests().await.unwrap().len(),
        2,
        "unauthenticated GETs are not retried either"
    );
}

#[tokio::test]
async fn service_document_redirect_is_not_followed() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/redirect.json"))
        .respond_with(ResponseTemplate::new(302).insert_header("location", "/gamma.json"))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/gamma.json"))
        .respond_with(
            ResponseTemplate::new(200).set_body_string(fixture_text("service-document.json")),
        )
        .mount(&server)
        .await;

    let client = client_for(&server, None);
    let err = client
        .service()
        .fetch(&format!("{}/redirect.json", server.uri()))
        .await
        .expect_err("a redirect must not be followed for a service document");
    assert_eq!(err.status(), Some(302));
    let requests = server.received_requests().await.unwrap();
    assert_eq!(
        requests.len(),
        1,
        "the redirect target must not be requested"
    );
    assert_eq!(requests[0].url.path(), "/redirect.json");
}
