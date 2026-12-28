//! Process-level tests for `targon gamma ...` and hotkey `auth login`.
//! Each test runs the real binary against a throwaway `HOME` and a local
//! wiremock server; nothing reaches the network.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use serde_json::{json, Value};
use tempfile::TempDir;
use wiremock::matchers::{method, path, query_param};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

use targon_cli::auth::{self, payload, Scheme};

const ALICE_SR: &str = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY";
const BOB_SR: &str = "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty";
const ALICE_ED: &str = "5FA9nQDVg267DEd8m1ZypXLBnvN7SFxYwV7ndqSYGiN9TTpu";
const ALICE_ED_SEED: &str = "abf8e5bdbe30c65656c0a3cbd181ff8a56294a69dfedd27982aace4a76909115";
const SERVICE_HOTKEY: &str = "5ERJLYPFSqWb7pv2NF64AnGjz5dL6DmJrsQ9WjiWy7ANrsJ8";
const MNEMONIC: &str =
    "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about";
const MNEMONIC_SR: &str = "5EPCUjPxiHAcNooYipQFWr9NmmXJKpNG5RhcntXwbtUySrgH";

const TARGON_ENV: [&str; 7] = [
    "TARGON_PROFILE",
    "TARGON_API_KEY",
    "TARGON_HOTKEY_URI",
    "TARGON_SERVICE_HOTKEY",
    "TARGON_SERVICE_URL",
    "TARGON_WALLET_PATH",
    "TARGON_ORG",
];

fn fixture_text(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../fixtures/gamma")
        .join(name);
    fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn fixture(name: &str) -> Value {
    serde_json::from_str(&fixture_text(name)).expect("valid fixture json")
}

fn command(home: &TempDir) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_targon"));
    command.env("HOME", home.path());
    command.env("NO_COLOR", "1");
    for key in TARGON_ENV {
        command.env_remove(key);
    }
    command
}

fn run(home: &TempDir, args: &[&str]) -> Output {
    command(home)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("run targon {args:?}: {e}"))
}

fn run_with_env(home: &TempDir, envs: &[(&str, &str)], args: &[&str]) -> Output {
    let mut command = command(home);
    for (key, value) in envs {
        command.env(key, value);
    }
    command
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("run targon {args:?}: {e}"))
}

fn run_with_stdin(home: &TempDir, envs: &[(&str, &str)], args: &[&str], stdin: &[u8]) -> Output {
    let mut command = command(home);
    for (key, value) in envs {
        command.env(key, value);
    }
    let mut child = command
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn targon");
    child.stdin.as_mut().unwrap().write_all(stdin).unwrap();
    child.wait_with_output().expect("wait for targon")
}

fn json_stdout(output: &Output) -> Value {
    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str(&stdout).unwrap_or_else(|e| {
        panic!(
            "stdout is not JSON ({e})\nstdout: {stdout}\nstderr: {}",
            String::from_utf8_lossy(&output.stderr)
        )
    })
}

fn json_stderr(output: &Output) -> Value {
    let stderr = String::from_utf8_lossy(&output.stderr);
    serde_json::from_str(&stderr).unwrap_or_else(|e| {
        panic!(
            "stderr is not JSON ({e})\nstderr: {stderr}\nstdout: {}",
            String::from_utf8_lossy(&output.stdout)
        )
    })
}

fn assert_exit(output: &Output, code: i32) {
    assert_eq!(
        output.status.code(),
        Some(code),
        "expected exit {code}\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn header<'a>(request: &'a Request, name: &str) -> Option<&'a str> {
    request.headers.get(name).and_then(|v| v.to_str().ok())
}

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
        None => assert!(request.headers.get("x-bittensor-crypto").is_none()),
    }
    let nonce: u64 = header(request, "x-bittensor-nonce")
        .expect("nonce")
        .parse()
        .expect("decimal nonce");
    let signature_text = header(request, "x-bittensor-signature").expect("signature");
    assert!(signature_text.starts_with("0x"));
    assert_eq!(signature_text.len(), 130);
    let mut signature = [0u8; 64];
    signature.copy_from_slice(&hex::decode(&signature_text[2..]).unwrap());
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
    .unwrap();
    assert!(auth::verify_raw(scheme, sender, built.as_bytes(), &signature).unwrap());
    built
}

fn write_credential(home: &TempDir, profile: &str, credential: &Value) {
    let dir = home.path().join(".targon");
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join(format!("credentials-{profile}")),
        serde_json::to_string_pretty(credential).unwrap(),
    )
    .unwrap();
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(
        &fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())),
    )
    .unwrap()
}

/// A valid service document whose only publisher is `hotkey`, so custom
/// receivers used by the golden vectors can be validated without a live fetch.
fn publisher_document(hotkey: &str) -> Value {
    json!({
        "version": 1,
        "name": "Test Publisher",
        "publishers": [{"netuid": 4, "hotkey": hotkey}],
        "payments": [{
            "type": "gamma",
            "signature": "btauth/1",
            "balance": "https://api.targon.com/tha/v3/me/balance"
        }]
    })
}

async fn mount_document(server: &MockServer, path_name: &str, document: &Value) {
    Mock::given(method("GET"))
        .and(path(path_name.to_string()))
        .respond_with(ResponseTemplate::new(200).set_body_json(document.clone()))
        .mount(server)
        .await;
}

#[tokio::test]
async fn gamma_sign_matches_sr25519_golden_vector() {
    let server = MockServer::start().await;
    mount_document(&server, "/bob.json", &publisher_document(BOB_SR)).await;
    let document_url = format!("{}/bob.json", server.uri());
    let home = TempDir::new().unwrap();
    let doc = fixture("btauth-v1.json");
    let vector = &doc["vectors"]["sr25519"];
    let envs = [
        ("TARGON_HOTKEY_URI", "//Alice"),
        ("TARGON_SERVICE_HOTKEY", BOB_SR),
        ("TARGON_SERVICE_URL", document_url.as_str()),
    ];
    let output = run_with_env(
        &home,
        &envs,
        &[
            "gamma",
            "sign",
            "--method",
            "POST",
            "--target",
            "/generate?stream=false",
            "--body",
            r#"{"prompt": "hello"}"#,
            "--receiver",
            BOB_SR,
            "--nonce",
            "1752076800000000000",
            "--json",
        ],
    );
    assert_exit(&output, 0);
    let signed = json_stdout(&output);

    assert_eq!(signed["method"], "POST");
    assert_eq!(signed["target"], "/generate?stream=false");
    assert_eq!(signed["scheme"], "sr25519");
    assert_eq!(signed["nonce"], 1752076800000000000u64);
    assert_eq!(signed["sender"], ALICE_SR);
    assert_eq!(signed["receiver"], BOB_SR);
    assert_eq!(signed["body_sha256"], vector["body_sha256"]);
    assert_eq!(signed["payload"], vector["payload"]);

    let signature_text = signed["signature"].as_str().unwrap();
    assert!(signature_text.starts_with("0x"));
    assert_eq!(signature_text.len(), 130);
    let mut signature = [0u8; 64];
    signature.copy_from_slice(&hex::decode(&signature_text[2..]).unwrap());
    assert!(auth::verify_raw(
        Scheme::Sr25519,
        ALICE_SR,
        signed["payload"].as_str().unwrap().as_bytes(),
        &signature
    )
    .unwrap());

    let headers = signed["headers"].as_object().unwrap();
    assert_eq!(
        headers.len(),
        5,
        "sr25519 omits X-Bittensor-Crypto: {headers:?}"
    );
    assert_eq!(headers["X-Bittensor-Version"], "1");
    assert_eq!(headers["X-Bittensor-Hotkey"], ALICE_SR);
    assert_eq!(headers["X-Bittensor-Receiver"], BOB_SR);
    assert_eq!(headers["X-Bittensor-Nonce"], "1752076800000000000");
    assert_eq!(headers["X-Bittensor-Signature"], signature_text);
    assert!(!headers.contains_key("X-Bittensor-Crypto"));

    // Human mode prints the payload lines verbatim.
    let human = run_with_env(
        &home,
        &envs,
        &[
            "gamma",
            "sign",
            "--method",
            "post",
            "--target",
            "/generate?stream=false",
            "--body",
            r#"{"prompt": "hello"}"#,
            "--receiver",
            BOB_SR,
            "--nonce",
            "1752076800000000000",
        ],
    );
    assert_exit(&human, 0);
    let stdout = String::from_utf8_lossy(&human.stdout);
    assert!(stdout.contains("POST"), "{stdout}");
    assert!(stdout.contains("btauth/1"), "{stdout}");
    assert!(
        stdout.contains(vector["body_sha256"].as_str().unwrap()),
        "{stdout}"
    );

    // Both runs validated the custom receiver against the configured document.
    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 2);
    assert!(requests
        .iter()
        .all(|request| request.url.path() == "/bob.json"));
}

#[tokio::test]
async fn gamma_sign_ed25519_matches_golden_vector_from_credentials_file() {
    let server = MockServer::start().await;
    mount_document(&server, "/bob.json", &publisher_document(BOB_SR)).await;
    let document_url = format!("{}/bob.json", server.uri());
    let home = TempDir::new().unwrap();
    let doc = fixture("btauth-v1.json");
    let vector = &doc["vectors"]["ed25519"];
    write_credential(
        &home,
        "default",
        &json!({
            "kind": "hotkey",
            "secret": {"source": "uri", "value": format!("0x{ALICE_ED_SEED}"), "scheme": "ed25519"},
            "hotkey": ALICE_ED,
            "receiver": BOB_SR
        }),
    );

    let output = run_with_env(
        &home,
        &[("TARGON_SERVICE_URL", &document_url)],
        &[
            "gamma",
            "sign",
            "--method",
            "POST",
            "--target",
            "/generate?stream=false",
            "--body",
            r#"{"prompt": "hello"}"#,
            "--receiver",
            BOB_SR,
            "--nonce",
            "1752076800000000000",
            "--json",
        ],
    );
    assert_exit(&output, 0);
    let signed = json_stdout(&output);
    assert_eq!(signed["scheme"], "ed25519");
    assert_eq!(signed["sender"], ALICE_ED);
    assert_eq!(signed["payload"], vector["payload"]);
    assert_eq!(signed["signature"], vector["signature"]);
    assert_eq!(signed["headers"]["X-Bittensor-Crypto"], "ed25519");
    assert_eq!(
        signed["headers"]["X-Bittensor-Signature"],
        vector["signature"]
    );
    assert_eq!(signed["headers"]["X-Bittensor-Hotkey"], ALICE_ED);
}

#[tokio::test]
async fn gamma_sign_reads_body_from_file_and_stdin() {
    let server = MockServer::start().await;
    mount_document(&server, "/bob.json", &publisher_document(BOB_SR)).await;
    let document_url = format!("{}/bob.json", server.uri());
    let home = TempDir::new().unwrap();
    let doc = fixture("btauth-v1.json");
    let expected_payload = doc["vectors"]["sr25519"]["payload"]
        .as_str()
        .unwrap()
        .to_string();
    let body_file = home.path().join("body.json");
    fs::write(&body_file, r#"{"prompt": "hello"}"#).unwrap();
    let envs = [
        ("TARGON_HOTKEY_URI", "//Alice"),
        ("TARGON_SERVICE_HOTKEY", BOB_SR),
        ("TARGON_SERVICE_URL", document_url.as_str()),
    ];
    let common = [
        "gamma",
        "sign",
        "--method",
        "POST",
        "--target",
        "/generate?stream=false",
        "--receiver",
        BOB_SR,
        "--nonce",
        "1752076800000000000",
        "--json",
    ];

    let mut args = common.to_vec();
    let file_arg = format!("@{}", body_file.display());
    args.extend(["--body", file_arg.as_str()]);
    let output = run_with_env(&home, &envs, &args);
    assert_exit(&output, 0);
    assert_eq!(json_stdout(&output)["payload"], expected_payload);

    let mut args = common.to_vec();
    args.extend(["--body", "@-"]);
    let output = run_with_stdin(&home, &envs, &args, br#"{"prompt": "hello"}"#);
    assert_exit(&output, 0);
    assert_eq!(json_stdout(&output)["payload"], expected_payload);

    // No --body signs the empty body.
    let output = run_with_env(&home, &envs, &common);
    assert_exit(&output, 0);
    let signed = json_stdout(&output);
    assert_eq!(
        signed["body_sha256"],
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        signed["payload"].as_str().unwrap().lines().nth(4),
        Some(signed["body_sha256"].as_str().unwrap())
    );
}

#[test]
fn gamma_sign_requires_a_hotkey() {
    // No credentials at all.
    let home = TempDir::new().unwrap();
    let output = run(
        &home,
        &[
            "gamma",
            "sign",
            "--target",
            "/x",
            "--receiver",
            BOB_SR,
            "--json",
        ],
    );
    assert_exit(&output, 3);

    // A bearer token cannot sign.
    write_credential(
        &home,
        "default",
        &json!({"kind": "bearer", "token": "targon_token"}),
    );
    let output = run(
        &home,
        &[
            "gamma",
            "sign",
            "--target",
            "/x",
            "--receiver",
            BOB_SR,
            "--json",
        ],
    );
    assert_exit(&output, 2);
    let stderr = json_stderr(&output);
    assert!(
        stderr["error"].as_str().unwrap().contains("hotkey login"),
        "{stderr}"
    );

    // An invalid receiver is a config error.
    let output = run_with_env(
        &home,
        &[
            ("TARGON_HOTKEY_URI", "//Alice"),
            ("TARGON_SERVICE_HOTKEY", "not-an-address"),
        ],
        &["gamma", "sign", "--target", "/x", "--json"],
    );
    assert_exit(&output, 2);
    assert!(json_stderr(&output)["error"]
        .as_str()
        .unwrap()
        .contains("TARGON_SERVICE_HOTKEY"));
}

#[tokio::test]
async fn gamma_balance_unsigned_json_passes_optional_fields_through() {
    let server = MockServer::start().await;
    let samples = fixture("balance-samples.json");
    Mock::given(method("GET"))
        .and(path("/balance"))
        .and(query_param("hotkey", ALICE_SR))
        .respond_with(ResponseTemplate::new(200).set_body_json(samples["missing_fields"].clone()))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/balance-unknown"))
        .and(query_param("hotkey", ALICE_SR))
        .respond_with(ResponseTemplate::new(200).set_body_json(samples["unknown_fields"].clone()))
        .expect(1)
        .mount(&server)
        .await;

    let home = TempDir::new().unwrap();
    let balance_url = format!("{}/balance", server.uri());
    let output = run(
        &home,
        &[
            "gamma",
            "balance",
            "--balance-url",
            &balance_url,
            "--hotkey",
            ALICE_SR,
            "--json",
        ],
    );
    assert_exit(&output, 0);
    let body = json_stdout(&output);
    assert_eq!(body, json!({"remaining_usd": "3.75"}));

    let unknown_url = format!("{}/balance-unknown", server.uri());
    let output = run(
        &home,
        &[
            "gamma",
            "balance",
            "--balance-url",
            &unknown_url,
            "--hotkey",
            ALICE_SR,
            "--json",
        ],
    );
    assert_exit(&output, 0);
    let body = json_stdout(&output);
    assert_eq!(body["remaining_usd"], "3.75");
    assert_eq!(body["extra"], json!({"nested": true}));
    assert_eq!(body["bonus_usd"], "0.50");

    // Unsigned requests carry no credential headers at all.
    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 2);
    for request in &requests {
        assert!(request.headers.get("authorization").is_none());
        assert!(request.headers.get("x-bittensor-signature").is_none());
    }
}

#[tokio::test]
async fn gamma_balance_human_mode_shows_remaining_usd() {
    let server = MockServer::start().await;
    let sample = fixture("balance-samples.json")["full"].clone();
    Mock::given(method("GET"))
        .and(path("/balance"))
        .respond_with(ResponseTemplate::new(200).set_body_json(sample))
        .mount(&server)
        .await;

    let home = TempDir::new().unwrap();
    let balance_url = format!("{}/balance", server.uri());
    let output = run(
        &home,
        &[
            "gamma",
            "balance",
            "--balance-url",
            &balance_url,
            "--hotkey",
            ALICE_SR,
        ],
    );
    assert_exit(&output, 0);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("remaining"), "{stdout}");
    assert!(stdout.contains("$3.75"), "{stdout}");
    assert!(stdout.contains(ALICE_SR), "{stdout}");

    // Missing optional USD fields are omitted, not printed as empty values.
    Mock::given(method("GET"))
        .and(path("/partial"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"hotkey": ALICE_SR, "remaining_usd": "3.75"})),
        )
        .mount(&server)
        .await;
    let partial_url = format!("{}/partial", server.uri());
    let output = run(
        &home,
        &[
            "gamma",
            "balance",
            "--balance-url",
            &partial_url,
            "--hotkey",
            ALICE_SR,
        ],
    );
    assert_exit(&output, 0);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("remaining"), "{stdout}");
    assert!(stdout.contains("$3.75"), "{stdout}");
    assert!(!stdout.contains("credited"), "{stdout}");
    assert!(!stdout.contains("used"), "{stdout}");

    // Without --hotkey and without a login there is nothing to query.
    let output = run(&home, &["gamma", "balance", "--balance-url", &balance_url]);
    assert_exit(&output, 2);
    assert!(String::from_utf8_lossy(&output.stderr).contains("no hotkey"));
}

#[tokio::test]
async fn gamma_balance_other_hotkey_is_public_even_when_logged_in() {
    let server = MockServer::start().await;
    let sample = fixture("balance-samples.json")["full"].clone();
    Mock::given(method("GET"))
        .and(path("/balance"))
        .respond_with(ResponseTemplate::new(200).set_body_json(sample))
        .mount(&server)
        .await;

    let home = TempDir::new().unwrap();
    write_config(&home, &hotkey_profile_config(None, None));
    write_alice_credential(&home, SERVICE_HOTKEY);
    let balance_url = format!("{}/balance", server.uri());

    // Signed in as Alice, querying Bob's balance: a signed request must use
    // the signer as the hotkey, so Bob's public balance goes out unsigned.
    let output = run(
        &home,
        &[
            "gamma",
            "balance",
            "--balance-url",
            &balance_url,
            "--hotkey",
            BOB_SR,
            "--json",
        ],
    );
    assert_exit(&output, 0);
    assert_eq!(json_stdout(&output)["remaining_usd"], "3.75");

    // Querying the signed-in hotkey itself is signed with the resolved receiver.
    let output = run(
        &home,
        &[
            "gamma",
            "balance",
            "--balance-url",
            &balance_url,
            "--hotkey",
            ALICE_SR,
            "--json",
        ],
    );
    assert_exit(&output, 0);

    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 2);
    let other = &requests[0];
    assert_eq!(other.url.query(), Some(format!("hotkey={BOB_SR}").as_str()));
    assert!(other.headers.get("authorization").is_none());
    assert!(other.headers.get("x-bittensor-signature").is_none());
    assert!(other.headers.get("x-bittensor-hotkey").is_none());
    let own = &requests[1];
    assert_eq!(own.url.query(), Some(format!("hotkey={ALICE_SR}").as_str()));
    verify_signed_request(own, Scheme::Sr25519, ALICE_SR, SERVICE_HOTKEY);
}

#[tokio::test]
async fn gamma_rejects_insecure_document_balance_url_and_malformed_publisher() {
    let server = MockServer::start().await;
    let mut insecure = publisher_document(SERVICE_HOTKEY);
    insecure["payments"][0]["balance"] = json!("http://example.com/balance");
    Mock::given(method("GET"))
        .and(path("/insecure.json"))
        .respond_with(ResponseTemplate::new(200).set_body_json(insecure))
        .mount(&server)
        .await;
    let mut bad_publisher = publisher_document(SERVICE_HOTKEY);
    bad_publisher["publishers"] = json!([{"netuid": 4, "hotkey": "not-an-address"}]);
    Mock::given(method("GET"))
        .and(path("/bad-publisher.json"))
        .respond_with(ResponseTemplate::new(200).set_body_json(bad_publisher))
        .mount(&server)
        .await;
    let insecure_url = format!("{}/insecure.json", server.uri());
    let bad_publisher_url = format!("{}/bad-publisher.json", server.uri());

    // A document naming a plain-http balance URL is rejected before any
    // balance request could be made.
    let home = TempDir::new().unwrap();
    let output = run(
        &home,
        &[
            "gamma",
            "balance",
            "--service-url",
            &insecure_url,
            "--hotkey",
            ALICE_SR,
            "--json",
        ],
    );
    assert_exit(&output, 2);
    assert!(json_stderr(&output)["error"]
        .as_str()
        .unwrap()
        .contains("https"));
    let output = run(
        &home,
        &["gamma", "service", "--url", &insecure_url, "--json"],
    );
    assert_exit(&output, 2);
    assert!(json_stderr(&output)["error"]
        .as_str()
        .unwrap()
        .contains("https"));

    // A malformed sole publisher is not adopted as the receiver.
    let home = TempDir::new().unwrap();
    write_config(
        &home,
        &hotkey_profile_config(Some(&bad_publisher_url), None),
    );
    write_alice_credential(&home, SERVICE_HOTKEY);
    let output = run(&home, &["gamma", "sign", "--target", "/x", "--json"]);
    assert_exit(&output, 2);
    let stderr = json_stderr(&output);
    assert!(
        stderr["error"]
            .as_str()
            .unwrap()
            .contains("not a valid ss58"),
        "{stderr}"
    );

    let home = TempDir::new().unwrap();
    let output = run(
        &home,
        &[
            "auth",
            "login",
            "--hotkey",
            "//Alice",
            "--service-url",
            &bad_publisher_url,
            "--yes",
        ],
    );
    assert_exit(&output, 2);
    assert!(String::from_utf8_lossy(&output.stderr).contains("not a valid ss58"));

    // Only the document fetches were made; no balance or other requests.
    let requests = server.received_requests().await.unwrap();
    assert!(
        requests
            .iter()
            .all(|request| request.url.path().ends_with(".json")),
        "{requests:?}"
    );
}

#[tokio::test]
async fn gamma_balance_resolves_service_document_and_receiver() {
    let server = MockServer::start().await;
    let doc_text = fixture_text("service-document-relative-urls.json");
    Mock::given(method("GET"))
        .and(path("/services/gamma.json"))
        .respond_with(ResponseTemplate::new(200).set_body_string(doc_text))
        .expect(2)
        .mount(&server)
        .await;
    let sample = fixture("balance-samples.json")["full"].clone();
    Mock::given(method("GET"))
        .and(path("/balance"))
        .and(query_param("hotkey", ALICE_SR))
        .respond_with(ResponseTemplate::new(200).set_body_json(sample))
        .expect(1)
        .mount(&server)
        .await;

    let home = TempDir::new().unwrap();
    let document_url = format!("{}/services/gamma.json", server.uri());
    let output = run(
        &home,
        &[
            "gamma",
            "balance",
            "--service-url",
            &document_url,
            "--hotkey",
            ALICE_SR,
            "--json",
        ],
    );
    assert_exit(&output, 0);
    assert_eq!(json_stdout(&output)["remaining_usd"], "3.75");

    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].url.path(), "/services/gamma.json");
    assert_eq!(requests[1].url.path(), "/balance");
    assert_eq!(
        requests[1].url.query(),
        Some(format!("hotkey={ALICE_SR}").as_str())
    );

    // A receiver that is not a publisher of the document is refused.
    let output = run(
        &home,
        &[
            "gamma",
            "balance",
            "--service-url",
            &document_url,
            "--hotkey",
            ALICE_SR,
            "--receiver",
            ALICE_SR,
            "--json",
        ],
    );
    assert_exit(&output, 2);
    let stderr = json_stderr(&output);
    assert!(
        stderr["error"].as_str().unwrap().contains("publishers"),
        "{stderr}"
    );
}

#[tokio::test]
async fn gamma_balance_signed_with_hotkey_sends_btauth_headers_only() {
    let server = MockServer::start().await;
    let sample = fixture("balance-samples.json")["full"].clone();
    Mock::given(method("GET"))
        .and(path("/balance"))
        .and(query_param("hotkey", ALICE_SR))
        .respond_with(ResponseTemplate::new(200).set_body_json(sample))
        .expect(2)
        .mount(&server)
        .await;

    // Env credentials: receiver defaults to TARGON_SERVICE_HOTKEY.
    let home = TempDir::new().unwrap();
    let balance_url = format!("{}/balance", server.uri());
    let output = run_with_env(
        &home,
        &[
            ("TARGON_HOTKEY_URI", "//Alice"),
            ("TARGON_SERVICE_HOTKEY", SERVICE_HOTKEY),
        ],
        &["gamma", "balance", "--balance-url", &balance_url, "--json"],
    );
    assert_exit(&output, 0);
    assert_eq!(json_stdout(&output)["remaining_usd"], "3.75");

    // Profile credentials with a configured service document: the receiver is
    // validated against the document's publishers before signing.
    let document_url = format!("{}/other-publisher.json", server.uri());
    Mock::given(method("GET"))
        .and(path("/other-publisher.json"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_string(fixture_text("service-document-other-publisher.json")),
        )
        .expect(1)
        .mount(&server)
        .await;
    fs::create_dir_all(home.path().join(".targon")).unwrap();
    fs::write(
        home.path().join(".targon").join("config.toml"),
        format!(
            "current = \"default\"\n\n[profiles.default]\nbase_url = \"https://api.targon.com\"\nservice_hotkey = \"{ALICE_SR}\"\nservice_url = \"{document_url}\"\n"
        ),
    )
    .unwrap();
    write_credential(
        &home,
        "default",
        &json!({
            "kind": "hotkey",
            "secret": {"source": "uri", "value": "//Alice"},
            "hotkey": ALICE_SR,
            "receiver": ALICE_SR
        }),
    );
    let output = run(
        &home,
        &["gamma", "balance", "--balance-url", &balance_url, "--json"],
    );
    assert_exit(&output, 0);
    assert_eq!(json_stdout(&output)["remaining_usd"], "3.75");

    let requests = server.received_requests().await.unwrap();
    let document_requests: Vec<&Request> = requests
        .iter()
        .filter(|request| request.url.path() == "/other-publisher.json")
        .collect();
    assert_eq!(
        document_requests.len(),
        1,
        "the configured document is fetched once"
    );
    assert!(
        document_requests[0]
            .headers
            .get("x-bittensor-signature")
            .is_none(),
        "service document fetches are unsigned"
    );
    let balance_requests: Vec<&Request> = requests
        .iter()
        .filter(|request| request.url.path() == "/balance")
        .collect();
    assert_eq!(balance_requests.len(), 2);
    verify_signed_request(
        balance_requests[0],
        Scheme::Sr25519,
        ALICE_SR,
        SERVICE_HOTKEY,
    );
    verify_signed_request(balance_requests[1], Scheme::Sr25519, ALICE_SR, ALICE_SR);
}

#[tokio::test]
async fn gamma_balance_402_exits_5_with_single_request() {
    let server = MockServer::start().await;
    let body = fixture("balance-samples.json")["insufficient_balance_402"]["targon"].clone();
    Mock::given(method("GET"))
        .and(path("/balance"))
        .respond_with(ResponseTemplate::new(402).set_body_json(body))
        .mount(&server)
        .await;

    let home = TempDir::new().unwrap();
    let balance_url = format!("{}/balance", server.uri());
    let output = run(
        &home,
        &[
            "gamma",
            "balance",
            "--balance-url",
            &balance_url,
            "--hotkey",
            ALICE_SR,
            "--json",
        ],
    );
    assert_exit(&output, 5);
    let stderr = json_stderr(&output);
    assert_eq!(stderr["exit_code"], 5);
    let message = stderr["error"].as_str().unwrap();
    assert!(message.contains("INSUFFICIENT_BALANCE"), "{message}");
    assert!(message.contains("insufficient_balance"), "{message}");
    assert!(message.contains("targon gamma balance"), "{message}");
    assert_eq!(
        server.received_requests().await.unwrap().len(),
        1,
        "402 must not be retried"
    );
}

#[tokio::test]
async fn gamma_balance_401_and_403_exit_3_and_keep_reason() {
    for (status, reason) in [(401, "UNAUTHORIZED"), (403, "FORBIDDEN")] {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/balance"))
            .respond_with(
                ResponseTemplate::new(status)
                    .set_body_json(json!({"error": "denied", "reason": reason})),
            )
            .mount(&server)
            .await;

        let home = TempDir::new().unwrap();
        let balance_url = format!("{}/balance", server.uri());
        let output = run(
            &home,
            &[
                "gamma",
                "balance",
                "--balance-url",
                &balance_url,
                "--hotkey",
                ALICE_SR,
                "--json",
            ],
        );
        assert_exit(&output, 3);
        let stderr = json_stderr(&output);
        assert_eq!(stderr["exit_code"], 3);
        let message = stderr["error"].as_str().unwrap();
        assert!(message.contains(reason), "{status}: {message}");
        assert_eq!(server.received_requests().await.unwrap().len(), 1);
    }
}

#[tokio::test]
async fn gamma_service_parses_validates_and_saves_the_document() {
    let server = MockServer::start().await;
    let doc_text = fixture_text("service-document-relative-urls.json");
    Mock::given(method("GET"))
        .and(path("/services/gamma.json"))
        .respond_with(ResponseTemplate::new(200).set_body_string(doc_text))
        .expect(3)
        .mount(&server)
        .await;

    let home = TempDir::new().unwrap();
    let document_url = format!("{}/services/gamma.json", server.uri());
    let output = run(
        &home,
        &[
            "gamma",
            "service",
            "--url",
            &document_url,
            "--json",
            "--use",
        ],
    );
    assert_exit(&output, 0);
    let document = json_stdout(&output);
    assert_eq!(document["name"], "Relative Example");
    assert_eq!(
        document["payments"][0]["balance"],
        format!("{}/balance", server.uri())
    );
    assert_eq!(
        document["services"][0]["endpoint"],
        format!("{}/services/openapi.json", server.uri())
    );
    assert_eq!(
        document["services"][1]["spec"],
        format!("{}/services/spec.json", server.uri())
    );
    assert_eq!(
        document["pricing"],
        format!("{}/services/pricing.json", server.uri())
    );
    assert_eq!(document["docs"], format!("{}/docs", server.uri()));

    // --use saved the URL and the single publisher as the receiver.
    let config = fs::read_to_string(home.path().join(".targon").join("config.toml")).unwrap();
    assert!(config.contains("service_url"), "{config}");
    assert!(config.contains(&document_url), "{config}");
    assert!(config.contains("service_hotkey"), "{config}");
    assert!(config.contains(SERVICE_HOTKEY), "{config}");

    // A follow-up call without --url uses the saved service_url.
    let output = run(&home, &["gamma", "service", "--json"]);
    assert_exit(&output, 0);
    assert_eq!(json_stdout(&output)["name"], "Relative Example");

    // TARGON_SERVICE_URL is the next fallback.
    let output = run_with_env(
        &home,
        &[("TARGON_SERVICE_URL", &document_url)],
        &["gamma", "service"],
    );
    assert_exit(&output, 0);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Relative Example"), "{stdout}");
    assert!(stdout.contains("receiver"), "{stdout}");
    assert!(stdout.contains(SERVICE_HOTKEY), "{stdout}");
    assert!(stdout.contains("openapi"), "{stdout}");
}

#[tokio::test]
async fn gamma_service_rejects_invalid_documents_and_unlisted_receivers() {
    let server = MockServer::start().await;
    for (path_name, fixture_name) in [
        (
            "/no-publishers.json",
            "service-document-invalid-no-publishers.json",
        ),
        (
            "/no-btauth.json",
            "service-document-invalid-missing-btauth.json",
        ),
        (
            "/no-balance.json",
            "service-document-invalid-missing-balance.json",
        ),
    ] {
        Mock::given(method("GET"))
            .and(path(path_name))
            .respond_with(ResponseTemplate::new(200).set_body_string(fixture_text(fixture_name)))
            .mount(&server)
            .await;
    }
    Mock::given(method("GET"))
        .and(path("/other-publisher.json"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_string(fixture_text("service-document-other-publisher.json")),
        )
        .mount(&server)
        .await;

    let home = TempDir::new().unwrap();
    for (path_name, needle) in [
        ("/no-publishers.json", "no publishers"),
        ("/no-btauth.json", "btauth/1"),
        ("/no-balance.json", "balance URL"),
    ] {
        let url = format!("{}{path_name}", server.uri());
        let output = run(&home, &["gamma", "service", "--url", &url, "--json"]);
        assert_exit(&output, 2);
        let stderr = json_stderr(&output);
        assert!(
            stderr["error"].as_str().unwrap().contains(needle),
            "{path_name}: {stderr}"
        );
    }

    // Other-publisher document resolves to its single publisher.
    let url = format!("{}/other-publisher.json", server.uri());
    let output = run(&home, &["gamma", "service", "--url", &url, "--json"]);
    assert_exit(&output, 0);
    assert_eq!(json_stdout(&output)["publishers"][0]["hotkey"], ALICE_SR);

    // Once a different service_hotkey is saved, that document is rejected.
    fs::create_dir_all(home.path().join(".targon")).unwrap();
    fs::write(
        home.path().join(".targon").join("config.toml"),
        format!(
            "current = \"default\"\n\n[profiles.default]\nbase_url = \"https://api.targon.com\"\nservice_hotkey = \"{SERVICE_HOTKEY}\"\n"
        ),
    )
    .unwrap();
    let output = run(&home, &["gamma", "service", "--url", &url, "--json"]);
    assert_exit(&output, 2);
    let stderr = json_stderr(&output);
    assert!(
        stderr["error"].as_str().unwrap().contains("not listed"),
        "{stderr}"
    );
}

#[tokio::test]
async fn auth_login_schemes_receivers_and_status() {
    // ed25519 login from a 0x seed with an explicit receiver validated against
    // a service document's publishers.
    let server = MockServer::start().await;
    mount_document(&server, "/bob.json", &publisher_document(BOB_SR)).await;
    let document_url = format!("{}/bob.json", server.uri());
    let home = TempDir::new().unwrap();
    let output = run(
        &home,
        &[
            "auth",
            "login",
            "--hotkey",
            &format!("0x{ALICE_ED_SEED}"),
            "--scheme",
            "ed25519",
            "--receiver",
            BOB_SR,
            "--service-url",
            &document_url,
            "--yes",
        ],
    );
    assert_exit(&output, 0);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains(ALICE_ED), "{stdout}");
    assert!(stdout.contains(BOB_SR), "{stdout}");

    let credential = read_json(&home.path().join(".targon").join("credentials-default"));
    assert_eq!(credential["kind"], "hotkey");
    assert_eq!(credential["secret"]["source"], "uri");
    assert_eq!(credential["secret"]["scheme"], "ed25519");
    assert_eq!(credential["hotkey"], ALICE_ED);
    assert_eq!(credential["receiver"], BOB_SR);
    let config = fs::read_to_string(home.path().join(".targon").join("config.toml")).unwrap();
    assert!(config.contains(&document_url), "{config}");

    let status = run(&home, &["auth", "status"]);
    assert_exit(&status, 0);
    let status_text = String::from_utf8_lossy(&status.stdout);
    assert!(status_text.contains("ed25519"), "{status_text}");
    assert!(status_text.contains(ALICE_ED), "{status_text}");
    assert!(status_text.contains(BOB_SR), "{status_text}");

    // Default receiver is the Targon service hotkey; sr25519 omits `scheme`.
    let sr_home = TempDir::new().unwrap();
    let output = run(&sr_home, &["auth", "login", "--hotkey", "//Alice", "--yes"]);
    assert_exit(&output, 0);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains(ALICE_SR), "{stdout}");
    assert!(stdout.contains(SERVICE_HOTKEY), "{stdout}");
    let credential = read_json(&sr_home.path().join(".targon").join("credentials-default"));
    assert_eq!(credential["receiver"], SERVICE_HOTKEY);
    assert!(
        credential["secret"].get("scheme").is_none(),
        "sr25519 is the default and must stay implicit: {credential}"
    );
    let status = run(&sr_home, &["auth", "status"]);
    let status_text = String::from_utf8_lossy(&status.stdout);
    assert!(status_text.contains("sr25519"), "{status_text}");

    // ed25519 refuses non-seed secrets.
    let bad_home = TempDir::new().unwrap();
    let output = run(
        &bad_home,
        &[
            "auth", "login", "--hotkey", "//Alice", "--scheme", "ed25519", "--yes",
        ],
    );
    assert_exit(&output, 2);
    assert!(String::from_utf8_lossy(&output.stderr).contains("ed25519"));
}

#[tokio::test]
async fn auth_login_validates_custom_receivers_and_document_urls() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/other.json"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_string(fixture_text("service-document-other-publisher.json")),
        )
        .mount(&server)
        .await;
    mount_document(&server, "/bob.json", &publisher_document(BOB_SR)).await;
    let other_url = format!("{}/other.json", server.uri());
    let bob_url = format!("{}/bob.json", server.uri());

    // Explicit receiver not listed in the configured document is refused.
    let home = TempDir::new().unwrap();
    let output = run(
        &home,
        &[
            "auth",
            "login",
            "--hotkey",
            "//Alice",
            "--receiver",
            SERVICE_HOTKEY,
            "--service-url",
            &other_url,
            "--yes",
        ],
    );
    assert_exit(&output, 2);
    assert!(String::from_utf8_lossy(&output.stderr).contains("not listed"));

    // TARGON_SERVICE_URL alone adopts the document's sole publisher.
    let home = TempDir::new().unwrap();
    let output = run_with_env(
        &home,
        &[("TARGON_SERVICE_URL", &other_url)],
        &["auth", "login", "--hotkey", "//Alice", "--yes"],
    );
    assert_exit(&output, 0);
    let credential = read_json(&home.path().join(".targon").join("credentials-default"));
    assert_eq!(credential["receiver"], ALICE_SR);

    // The pinned receiver is only trusted without a configured document; with
    // a document that does not list it, login fails.
    let home = TempDir::new().unwrap();
    let output = run_with_env(
        &home,
        &[("TARGON_SERVICE_URL", &other_url)],
        &[
            "auth",
            "login",
            "--hotkey",
            "//Alice",
            "--receiver",
            SERVICE_HOTKEY,
            "--yes",
        ],
    );
    assert_exit(&output, 2);
    assert!(String::from_utf8_lossy(&output.stderr).contains("not listed"));

    // A custom receiver listed in the configured document is accepted.
    let home = TempDir::new().unwrap();
    let output = run_with_env(
        &home,
        &[("TARGON_SERVICE_URL", &bob_url)],
        &[
            "auth",
            "login",
            "--hotkey",
            "//Alice",
            "--receiver",
            BOB_SR,
            "--yes",
        ],
    );
    assert_exit(&output, 0);
    let credential = read_json(&home.path().join(".targon").join("credentials-default"));
    assert_eq!(credential["receiver"], BOB_SR);

    // A non-loopback plain-http document URL is a config error, not a fetch.
    let home = TempDir::new().unwrap();
    let output = run(
        &home,
        &[
            "auth",
            "login",
            "--hotkey",
            "//Alice",
            "--service-url",
            "http://example.com/gamma.json",
            "--yes",
        ],
    );
    assert_exit(&output, 2);
    assert!(String::from_utf8_lossy(&output.stderr).contains("https"));
}

#[tokio::test]
async fn auth_login_with_service_url_resolves_receiver_and_saves_url() {
    let server = MockServer::start().await;
    let doc_text = fixture_text("service-document-other-publisher.json");
    Mock::given(method("GET"))
        .and(path("/services/gamma.json"))
        .respond_with(ResponseTemplate::new(200).set_body_string(doc_text))
        .expect(1)
        .mount(&server)
        .await;

    let home = TempDir::new().unwrap();
    let document_url = format!("{}/services/gamma.json", server.uri());
    let output = run(
        &home,
        &[
            "auth",
            "login",
            "--hotkey",
            "//Alice",
            "--service-url",
            &document_url,
            "--yes",
        ],
    );
    assert_exit(&output, 0);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains(ALICE_SR), "{stdout}");

    let credential = read_json(&home.path().join(".targon").join("credentials-default"));
    assert_eq!(credential["receiver"], ALICE_SR);
    let config = fs::read_to_string(home.path().join(".targon").join("config.toml")).unwrap();
    assert!(config.contains(&document_url), "{config}");
    assert!(config.contains(ALICE_SR), "{config}");
}

#[test]
fn auth_login_wallet_then_sign_uses_wallet_key() {
    let home = TempDir::new().unwrap();
    let wallet_root = home.path().join(".bittensor").join("wallets");
    let hotkey_dir = wallet_root.join("mywallet").join("hotkeys");
    fs::create_dir_all(&hotkey_dir).unwrap();
    fs::write(
        hotkey_dir.join("default"),
        json!({
            "secretPhrase": MNEMONIC,
            "cryptoType": 1,
            "ss58Address": MNEMONIC_SR
        })
        .to_string(),
    )
    .unwrap();

    // Wrong --scheme for the wallet's cryptoType is rejected.
    let output = run(
        &home,
        &[
            "auth", "login", "--wallet", "mywallet", "--scheme", "ed25519", "--yes",
        ],
    );
    assert_exit(&output, 2);
    assert!(String::from_utf8_lossy(&output.stderr).contains("sr25519"));

    // The only wallet and only hotkey are picked without a terminal; the
    // receiver defaults to the pinned Targon service hotkey without any fetch.
    let output = run(&home, &["auth", "login", "--wallet", "mywallet", "--yes"]);
    assert_exit(&output, 0);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains(MNEMONIC_SR), "{stdout}");

    let credential = read_json(&home.path().join(".targon").join("credentials-default"));
    assert_eq!(credential["kind"], "hotkey");
    assert_eq!(credential["secret"]["source"], "wallet");
    assert_eq!(credential["secret"]["wallet"], "mywallet");
    assert_eq!(credential["secret"]["hotkey"], "default");
    assert_eq!(
        credential["secret"]["path"],
        wallet_root.display().to_string()
    );
    assert_eq!(credential["hotkey"], MNEMONIC_SR);

    // Signing loads the wallet key through the stored credential and trusts
    // the pinned receiver from the profile without fetching a document.
    let output = run(
        &home,
        &[
            "gamma", "sign", "--method", "GET", "--target", "/x", "--json",
        ],
    );
    assert_exit(&output, 0);
    let signed = json_stdout(&output);
    assert_eq!(signed["sender"], MNEMONIC_SR);
    assert_eq!(signed["receiver"], SERVICE_HOTKEY);
    let headers = signed["headers"].as_object().unwrap();
    assert_eq!(headers["X-Bittensor-Receiver"], SERVICE_HOTKEY);
    assert!(!headers.contains_key("X-Bittensor-Crypto"));
}

fn write_config(home: &TempDir, body: &str) {
    fs::create_dir_all(home.path().join(".targon")).unwrap();
    fs::write(home.path().join(".targon").join("config.toml"), body).unwrap();
}

fn hotkey_profile_config(service_url: Option<&str>, service_hotkey: Option<&str>) -> String {
    let mut config = String::from(
        "current = \"default\"\n\n[profiles.default]\nbase_url = \"https://api.targon.com\"\n",
    );
    if let Some(url) = service_url {
        config.push_str(&format!("service_url = \"{url}\"\n"));
    }
    if let Some(hotkey) = service_hotkey {
        config.push_str(&format!("service_hotkey = \"{hotkey}\"\n"));
    }
    config
}

fn write_alice_credential(home: &TempDir, receiver: &str) {
    write_credential(
        home,
        "default",
        &json!({
            "kind": "hotkey",
            "secret": {"source": "uri", "value": "//Alice"},
            "hotkey": ALICE_SR,
            "receiver": receiver
        }),
    );
}

#[tokio::test]
async fn gamma_sign_and_balance_validate_configured_documents_and_receivers() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/other.json"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_string(fixture_text("service-document-other-publisher.json")),
        )
        .mount(&server)
        .await;
    let other_url = format!("{}/other.json", server.uri());
    let bob_url = format!("{}/bob.json", server.uri());
    mount_document(&server, "/bob.json", &publisher_document(BOB_SR)).await;
    let balance = fixture("balance-samples.json")["full"].clone();
    Mock::given(method("GET"))
        .and(path("/balance"))
        .respond_with(ResponseTemplate::new(200).set_body_json(balance))
        .mount(&server)
        .await;
    let balance_url = format!("{}/balance", server.uri());

    // Configured document URL with no receiver: the document's sole publisher
    // is adopted and used as the receiver.
    let home = TempDir::new().unwrap();
    write_config(&home, &hotkey_profile_config(Some(&other_url), None));
    write_alice_credential(&home, SERVICE_HOTKEY);
    let output = run(&home, &["gamma", "sign", "--target", "/x", "--json"]);
    assert_exit(&output, 0);
    let signed = json_stdout(&output);
    assert_eq!(signed["sender"], ALICE_SR);
    assert_eq!(signed["receiver"], ALICE_SR);
    assert_eq!(signed["headers"]["X-Bittensor-Receiver"], ALICE_SR);

    // Configured document URL plus a receiver it does not list: error, no
    // signature produced.
    let home = TempDir::new().unwrap();
    write_config(
        &home,
        &hotkey_profile_config(Some(&other_url), Some(SERVICE_HOTKEY)),
    );
    write_alice_credential(&home, SERVICE_HOTKEY);
    let output = run(&home, &["gamma", "sign", "--target", "/x", "--json"]);
    assert_exit(&output, 2);
    let stderr = json_stderr(&output);
    assert!(
        stderr["error"].as_str().unwrap().contains("not listed"),
        "{stderr}"
    );

    // Same mismatch on `gamma balance --balance-url`: rejected before any
    // balance request is sent.
    let before = server.received_requests().await.unwrap().len();
    let output = run(
        &home,
        &["gamma", "balance", "--balance-url", &balance_url, "--json"],
    );
    assert_exit(&output, 2);
    let stderr = json_stderr(&output);
    assert!(
        stderr["error"].as_str().unwrap().contains("not listed"),
        "{stderr}"
    );
    let after = server.received_requests().await.unwrap();
    assert_eq!(after.len(), before + 1, "only the document fetch is made");
    assert_eq!(after.last().unwrap().url.path(), "/other.json");

    // A custom receiver listed in the configured document succeeds.
    let home = TempDir::new().unwrap();
    let output = run_with_env(
        &home,
        &[
            ("TARGON_HOTKEY_URI", "//Alice"),
            ("TARGON_SERVICE_HOTKEY", BOB_SR),
            ("TARGON_SERVICE_URL", &bob_url),
        ],
        &[
            "gamma",
            "sign",
            "--target",
            "/x",
            "--receiver",
            BOB_SR,
            "--json",
        ],
    );
    assert_exit(&output, 0);
    let signed = json_stdout(&output);
    assert_eq!(signed["receiver"], BOB_SR);
    assert_eq!(signed["headers"]["X-Bittensor-Receiver"], BOB_SR);

    // And a configured document that lists the receiver also validates the
    // balance path end to end.
    let home = TempDir::new().unwrap();
    write_config(&home, &hotkey_profile_config(Some(&bob_url), Some(BOB_SR)));
    write_alice_credential(&home, BOB_SR);
    let output = run(
        &home,
        &["gamma", "balance", "--balance-url", &balance_url, "--json"],
    );
    assert_exit(&output, 0);
    assert_eq!(json_stdout(&output)["remaining_usd"], "3.75");
}

#[tokio::test]
async fn regular_signed_commands_validate_the_receiver() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/other.json"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_string(fixture_text("service-document-other-publisher.json")),
        )
        .mount(&server)
        .await;
    mount_document(&server, "/bob.json", &publisher_document(BOB_SR)).await;
    let balance = fixture("balance-samples.json")["full"].clone();
    Mock::given(method("GET"))
        .and(path("/tha/v3/me/balance"))
        .respond_with(ResponseTemplate::new(200).set_body_json(balance))
        .mount(&server)
        .await;
    let other_url = format!("{}/other.json", server.uri());
    let bob_url = format!("{}/bob.json", server.uri());
    let base_url = server.uri();

    let balance_requests = |requests: &[Request]| -> usize {
        requests
            .iter()
            .filter(|request| request.url.path() == "/tha/v3/me/balance")
            .count()
    };

    // Env credential with a custom receiver not listed in the configured
    // document: the regular `balance` command exits 2 and sends nothing.
    let home = TempDir::new().unwrap();
    let output = run_with_env(
        &home,
        &[
            ("TARGON_HOTKEY_URI", "//Alice"),
            ("TARGON_SERVICE_HOTKEY", BOB_SR),
            ("TARGON_SERVICE_URL", &other_url),
        ],
        &["--base-url", &base_url, "balance", "--json"],
    );
    assert_exit(&output, 2);
    let stderr = json_stderr(&output);
    assert!(
        stderr["error"].as_str().unwrap().contains("not listed"),
        "{stderr}"
    );
    assert_eq!(
        balance_requests(&server.received_requests().await.unwrap()),
        0,
        "no signed balance request may be sent when the receiver is not listed"
    );

    // Same env credential with a document that lists the receiver: the
    // hotkey-only (no API key) request is signed with the validated receiver.
    let home = TempDir::new().unwrap();
    let output = run_with_env(
        &home,
        &[
            ("TARGON_HOTKEY_URI", "//Alice"),
            ("TARGON_SERVICE_HOTKEY", BOB_SR),
            ("TARGON_SERVICE_URL", &bob_url),
        ],
        &["--base-url", &base_url, "balance", "--json"],
    );
    assert_exit(&output, 0);
    assert_eq!(json_stdout(&output)["remaining_usd"], "3.75");
    let requests = server.received_requests().await.unwrap();
    let balance_request = requests
        .iter()
        .find(|request| request.url.path() == "/tha/v3/me/balance")
        .expect("balance request");
    verify_signed_request(balance_request, Scheme::Sr25519, ALICE_SR, BOB_SR);
    let doc_request = requests
        .iter()
        .rev()
        .find(|request| request.url.path() == "/bob.json")
        .expect("document fetched for validation");
    assert!(doc_request.headers.get("x-bittensor-signature").is_none());

    // Stored credential plus a profile service_url whose publishers do not
    // list the stored receiver: rejected before signing.
    let before = balance_requests(&server.received_requests().await.unwrap());
    let home = TempDir::new().unwrap();
    write_config(&home, &hotkey_profile_config(Some(&other_url), None));
    write_alice_credential(&home, SERVICE_HOTKEY);
    let output = run(&home, &["--base-url", &base_url, "balance", "--json"]);
    assert_exit(&output, 2);
    assert!(json_stderr(&output)["error"]
        .as_str()
        .unwrap()
        .contains("not listed"));
    assert_eq!(
        balance_requests(&server.received_requests().await.unwrap()),
        before
    );

    // Pinned default receiver with no document URL: trusted without a fetch.
    let before_docs = server
        .received_requests()
        .await
        .unwrap()
        .iter()
        .filter(|request| request.url.path().ends_with(".json"))
        .count();
    let home = TempDir::new().unwrap();
    write_config(&home, &hotkey_profile_config(None, None));
    write_alice_credential(&home, SERVICE_HOTKEY);
    let output = run(&home, &["--base-url", &base_url, "balance", "--json"]);
    assert_exit(&output, 0);
    let requests = server.received_requests().await.unwrap();
    assert_eq!(
        requests
            .iter()
            .filter(|request| request.url.path().ends_with(".json"))
            .count(),
        before_docs,
        "the pinned default with no document URL must not fetch gamma.json"
    );
    let balance_request = requests
        .iter()
        .rev()
        .find(|request| request.url.path() == "/tha/v3/me/balance")
        .expect("balance request");
    verify_signed_request(balance_request, Scheme::Sr25519, ALICE_SR, SERVICE_HOTKEY);
}

#[tokio::test]
async fn gamma_service_use_updates_the_stored_credential_receiver() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/alice.json"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_string(fixture_text("service-document-other-publisher.json")),
        )
        .mount(&server)
        .await;
    let balance = fixture("balance-samples.json")["full"].clone();
    Mock::given(method("GET"))
        .and(path("/tha/v3/me/balance"))
        .respond_with(ResponseTemplate::new(200).set_body_json(balance))
        .mount(&server)
        .await;
    let document_url = format!("{}/alice.json", server.uri());

    let home = TempDir::new().unwrap();
    write_config(&home, &hotkey_profile_config(None, None));
    write_alice_credential(&home, SERVICE_HOTKEY);
    let output = run(
        &home,
        &[
            "gamma",
            "service",
            "--url",
            &document_url,
            "--use",
            "--json",
        ],
    );
    assert_exit(&output, 0);

    let credential = read_json(&home.path().join(".targon").join("credentials-default"));
    assert_eq!(credential["receiver"], ALICE_SR);
    let config = fs::read_to_string(home.path().join(".targon").join("config.toml")).unwrap();
    assert!(config.contains(&document_url), "{config}");
    assert!(config.contains(ALICE_SR), "{config}");

    // The regular command now validates and signs with the same receiver.
    let output = run(&home, &["--base-url", &server.uri(), "balance", "--json"]);
    assert_exit(&output, 0);
    let requests = server.received_requests().await.unwrap();
    let balance_request = requests
        .iter()
        .find(|request| request.url.path() == "/tha/v3/me/balance")
        .expect("balance request");
    verify_signed_request(balance_request, Scheme::Sr25519, ALICE_SR, ALICE_SR);

    // A bearer credential is left untouched by --use.
    let bearer_home = TempDir::new().unwrap();
    write_credential(
        &bearer_home,
        "default",
        &json!({"kind": "bearer", "token": "secret_api_key"}),
    );
    let output = run(
        &bearer_home,
        &[
            "gamma",
            "service",
            "--url",
            &document_url,
            "--use",
            "--json",
        ],
    );
    assert_exit(&output, 0);
    let credential = read_json(
        &bearer_home
            .path()
            .join(".targon")
            .join("credentials-default"),
    );
    assert_eq!(credential["kind"], "bearer");
    assert_eq!(credential["token"], "secret_api_key");
}

#[test]
fn auth_status_does_not_load_the_wallet_key() {
    let home = TempDir::new().unwrap();
    write_credential(
        &home,
        "default",
        &json!({
            "kind": "hotkey",
            "secret": {
                "source": "wallet",
                "path": home.path().join(".bittensor").join("wallets").display().to_string(),
                "wallet": "missing",
                "hotkey": "default"
            },
            "hotkey": ALICE_SR,
            "receiver": SERVICE_HOTKEY
        }),
    );
    let output = run(&home, &["auth", "status"]);
    assert_exit(&output, 0);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("scheme"), "{stdout}");
    assert!(stdout.contains("unknown"), "{stdout}");
    assert!(stdout.contains("missing/default"), "{stdout}");
    assert!(stdout.contains("hotkey (btauth/1)"), "{stdout}");
}
