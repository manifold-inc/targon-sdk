use std::io::Read;
use std::sync::Arc;

use clap::Subcommand;
use comfy_table::Cell;
use reqwest::Url;
use serde_json::{json, Map, Value};

use crate::auth::hotkey::{self, DEFAULT_SERVICE_HOTKEY};
use crate::auth::{self, Auth, StoredCredential};
use crate::client::{Client, DEFAULT_SERVICE_DOCUMENT_URL};
use crate::commands::{balance, Context};
use crate::config::{self, default, Config};
use crate::error::{CliError, Result};
use crate::output::{format, style, table};

#[derive(Debug, Subcommand)]
pub enum GammaCommands {
    /// Show the spendable USD balance for a hotkey
    Balance {
        /// Hotkey ss58 to query (defaults to the logged-in hotkey)
        #[arg(long)]
        hotkey: Option<String>,
        /// Service document URL to resolve the gamma balance URL from
        #[arg(long = "service-url")]
        service_url: Option<String>,
        /// Use this balance URL directly instead of resolving it from a service document
        #[arg(long = "balance-url", conflicts_with = "service_url")]
        balance_url: Option<String>,
        /// Service hotkey (the btauth/1 receiver) that must be listed in the document
        #[arg(long)]
        receiver: Option<String>,
    },
    /// Fetch and inspect the gamma service document
    Service {
        /// Service document URL
        #[arg(long)]
        url: Option<String>,
        /// Save the service URL and resolved receiver to the current profile
        #[arg(long = "use")]
        use_profile: bool,
    },
    /// Build a btauth/1 signed request without sending it
    Sign {
        /// HTTP method to sign
        #[arg(long, default_value = "GET")]
        method: String,
        /// Request target (path plus optional query) to sign
        #[arg(long)]
        target: String,
        /// Request body: literal text, @FILE, or @- for stdin
        #[arg(long)]
        body: Option<String>,
        /// Service hotkey (the btauth/1 receiver)
        #[arg(long)]
        receiver: Option<String>,
        /// Explicit nonce (unix nanoseconds) instead of a fresh one
        #[arg(long)]
        nonce: Option<u64>,
    },
}

pub async fn handle(ctx: &Context, cmd: &GammaCommands) -> Result<()> {
    match cmd {
        GammaCommands::Balance {
            hotkey,
            service_url,
            balance_url,
            receiver,
        } => {
            balance_cmd(
                ctx,
                hotkey.as_deref(),
                service_url.as_deref(),
                balance_url.as_deref(),
                receiver.as_deref(),
            )
            .await
        }
        GammaCommands::Service { url, use_profile } => {
            service_cmd(ctx, url.as_deref(), *use_profile).await
        }
        GammaCommands::Sign {
            method,
            target,
            body,
            receiver,
            nonce,
        } => {
            sign_cmd(
                ctx,
                method,
                target,
                body.as_deref(),
                receiver.as_deref(),
                *nonce,
            )
            .await
        }
    }
}

async fn balance_cmd(
    ctx: &Context,
    hotkey: Option<&str>,
    service_url: Option<&str>,
    balance_url: Option<&str>,
    receiver: Option<&str>,
) -> Result<()> {
    let hotkey = match hotkey {
        Some(hotkey) => {
            auth::validate_address(hotkey).map_err(|e| CliError::Config(e.to_string()))?
        }
        None => ctx
            .client
            .auth()
            .and_then(Auth::hotkey_ss58)
            .map(str::to_string)
            .ok_or_else(|| {
                CliError::Config(
                    "no hotkey to query\npass --hotkey <SS58> or log in with a hotkey".to_string(),
                )
            })?,
    };

    let (balance_url, receiver) = match balance_url {
        Some(url) => {
            validate_url(url)?;
            // No document is fetched for an explicit balance URL, so the pinned
            // Targon receiver is trusted as-is; a configured document URL or a
            // different receiver is validated against the document's publishers.
            let receiver = resolve_receiver(&ctx.profile, receiver, None).await?;
            (url.to_string(), receiver)
        }
        None => {
            let document_url = service_document_url(&ctx.profile, service_url)?;
            validate_url(&document_url)?;
            let document = unauthenticated_client()?
                .service()
                .fetch(&document_url)
                .await?;
            let payment = document
                .gamma_payment()
                .map_err(|e| CliError::Config(e.to_string()))?;
            let configured = configured_receiver(receiver, &ctx.profile)?;
            let receiver = document
                .resolve_receiver(configured.as_deref())
                .map_err(|e| CliError::Config(e.to_string()))?;
            (payment.balance_url, receiver)
        }
    };

    // A signed request must use the signer as the hotkey; querying another
    // hotkey's balance is a public GET and goes out unsigned.
    let client = match ctx.client.auth() {
        Some(Auth::Hotkey(signer)) if signer.ss58() == hotkey => Client::builder()
            .auth(Some(Auth::Hotkey(Arc::new(
                signer.with_receiver(receiver.clone()),
            ))))
            .base_url(ctx.base_url.clone())
            .build()?,
        _ => unauthenticated_client()?,
    };
    let balance = client.balance().get(&balance_url, &hotkey).await?;
    if ctx.json() {
        format::print_json(&balance)
    } else {
        balance::print_one(&balance)
    }
}

async fn service_cmd(ctx: &Context, url: Option<&str>, use_profile: bool) -> Result<()> {
    let url = service_document_url(&ctx.profile, url)?;
    validate_url(&url)?;
    let document = unauthenticated_client()?.service().fetch(&url).await?;
    document
        .gamma_payment()
        .map_err(|e| CliError::Config(e.to_string()))?;
    let configured = configured_receiver(None, &ctx.profile)?;
    let receiver = document
        .resolve_receiver(configured.as_deref())
        .map_err(|e| CliError::Config(e.to_string()))?;

    if use_profile {
        config::set_service_url(Some(&ctx.profile), Some(url.clone()))?;
        config::set_service_hotkey(Some(&ctx.profile), Some(receiver.clone()))?;
        // Keep the stored hotkey credential's receiver in step so every
        // command validates and signs with the same receiver.
        if let Some(StoredCredential::Hotkey { secret, hotkey, .. }) =
            config::load_credential(&ctx.profile)?
        {
            config::store_credential(
                &ctx.profile,
                &StoredCredential::Hotkey {
                    secret,
                    hotkey,
                    receiver: receiver.clone(),
                },
                None,
            )?;
        }
        style::success(format!(
            "saved service document for profile '{}'",
            ctx.profile
        ));
    }

    if ctx.json() {
        return format::print_json(&document);
    }

    style::field("Service URL", &url);
    if let Some(name) = &document.name {
        style::field("Name", name);
    }
    if let Some(version) = document.version {
        style::field("Version", version.to_string());
    }
    if let Some(description) = &document.description {
        style::field("Description", description);
    }
    style::field("Receiver", &receiver);
    if let Some(pricing) = &document.pricing {
        style::field("Pricing", pricing);
    }
    if let Some(docs) = &document.docs {
        style::field("Docs", docs);
    }

    if !document.publishers.is_empty() {
        let mut output = table::table(&["NETUID", "HOTKEY"]);
        for publisher in &document.publishers {
            output.add_row(vec![
                Cell::new(
                    publisher
                        .netuid
                        .map(|netuid| netuid.to_string())
                        .unwrap_or_default(),
                ),
                Cell::new(&publisher.hotkey),
            ]);
        }
        table::print(&output);
    }
    if !document.services.is_empty() {
        let mut output = table::table(&["TYPE", "ENDPOINT", "SPEC"]);
        for service in &document.services {
            output.add_row(vec![
                Cell::new(&service.kind),
                Cell::new(service.endpoint.as_deref().unwrap_or_default()),
                Cell::new(service.spec.as_deref().unwrap_or_default()),
            ]);
        }
        table::print(&output);
    }
    if !document.payments.is_empty() {
        let mut output = table::table(&["TYPE", "SIGNATURE", "BALANCE"]);
        for payment in &document.payments {
            output.add_row(vec![
                Cell::new(&payment.kind),
                Cell::new(payment.signature.as_deref().unwrap_or_default()),
                Cell::new(payment.balance.as_deref().unwrap_or_default()),
            ]);
        }
        table::print(&output);
    }
    Ok(())
}

async fn sign_cmd(
    ctx: &Context,
    method: &str,
    target: &str,
    body: Option<&str>,
    receiver: Option<&str>,
    nonce: Option<u64>,
) -> Result<()> {
    let signer = match ctx.client.auth() {
        Some(Auth::Hotkey(signer)) => signer.clone(),
        Some(Auth::Bearer(_)) => {
            return Err(CliError::Config(
                "signing requires a hotkey login\nlog in with: targon auth login --hotkey"
                    .to_string(),
            ))
        }
        None => return Err(CliError::NotAuthenticated),
    };
    let receiver = resolve_receiver(&ctx.profile, receiver, None).await?;
    let signer = signer.with_receiver(receiver);

    let body = match body {
        None => Vec::new(),
        Some("@-") => {
            let mut bytes = Vec::new();
            std::io::stdin().read_to_end(&mut bytes)?;
            bytes
        }
        Some(raw) => match raw.strip_prefix('@') {
            Some(path) => std::fs::read(path)?,
            None => raw.as_bytes().to_vec(),
        },
    };
    let method = method.to_uppercase();
    let signed = match nonce {
        Some(nonce) => signer.sign_with_nonce(&method, target, &body, nonce),
        None => signer.sign(&method, target, &body),
    };

    let mut headers = Map::new();
    headers.insert("X-Bittensor-Version".to_string(), json!(hotkey::VERSION));
    headers.insert("X-Bittensor-Hotkey".to_string(), json!(&signed.sender));
    headers.insert("X-Bittensor-Receiver".to_string(), json!(&signed.receiver));
    headers.insert(
        "X-Bittensor-Nonce".to_string(),
        json!(signed.nonce.to_string()),
    );
    if let Some(crypto) = signed.scheme.crypto_header() {
        headers.insert("X-Bittensor-Crypto".to_string(), json!(crypto));
    }
    headers.insert(
        "X-Bittensor-Signature".to_string(),
        json!(&signed.signature),
    );

    if ctx.json() {
        return format::print_json(&json!({
            "method": &method,
            "target": target,
            "body_sha256": &signed.body_sha256,
            "scheme": signed.scheme.as_str(),
            "nonce": signed.nonce,
            "sender": &signed.sender,
            "receiver": &signed.receiver,
            "payload": &signed.payload,
            "signature": &signed.signature,
            "headers": Value::Object(headers),
        }));
    }

    style::field("Method", &method);
    style::field("Target", target);
    style::field("Body SHA-256", &signed.body_sha256);
    style::field("Scheme", signed.scheme.as_str());
    style::field("Nonce", signed.nonce.to_string());
    style::field("Sender", &signed.sender);
    style::field("Receiver", &signed.receiver);
    style::field("Payload", &signed.payload);
    style::field("Signature", &signed.signature);
    style::field("X-Bittensor-Version", hotkey::VERSION);
    style::field("X-Bittensor-Hotkey", &signed.sender);
    style::field("X-Bittensor-Receiver", &signed.receiver);
    style::field("X-Bittensor-Nonce", signed.nonce.to_string());
    if let Some(crypto) = signed.scheme.crypto_header() {
        style::field("X-Bittensor-Crypto", crypto);
    }
    style::field("X-Bittensor-Signature", &signed.signature);
    Ok(())
}

fn unauthenticated_client() -> Result<Client> {
    Ok(Client::builder().build()?)
}

fn validate_url(raw: &str) -> Result<Url> {
    crate::client::api::service::validate_document_url(raw)
        .map_err(|e| CliError::Config(e.to_string()))
}

fn service_document_url(profile: &str, flag: Option<&str>) -> Result<String> {
    Ok(configured_service_document_url(profile, flag)?
        .unwrap_or_else(|| DEFAULT_SERVICE_DOCUMENT_URL.to_string()))
}

/// A service document URL configured by flag, environment or profile, if any.
fn configured_service_document_url(profile: &str, flag: Option<&str>) -> Result<Option<String>> {
    if let Some(url) = flag.map(str::trim).filter(|url| !url.is_empty()) {
        return Ok(Some(url.to_string()));
    }
    if let Some(url) = env_non_empty(default::SERVICE_URL_ENV) {
        return Ok(Some(url));
    }
    let config = Config::load()?;
    Ok(config
        .profile(profile)
        .ok()
        .and_then(|profile| profile.service_url.clone())
        .filter(|url| !url.is_empty()))
}

/// Resolve the `btauth/1` receiver for commands that otherwise would not
/// fetch a service document.
///
/// The pinned Targon service hotkey is trusted as-is, without fetching
/// `gamma.json`, when nothing else is configured. A configured service-document
/// URL (`TARGON_SERVICE_URL` or the profile's `service_url`) or a receiver
/// other than the pinned one (`--receiver`, `TARGON_SERVICE_HOTKEY`, profile
/// `service_hotkey`) is validated against the document's `publishers`, from the
/// configured document URL or the default Targon service document, and a
/// mismatch is an error.
pub async fn resolve_receiver(
    profile: &str,
    receiver_flag: Option<&str>,
    service_url_flag: Option<&str>,
) -> Result<String> {
    let configured = configured_receiver(receiver_flag, profile)?
        .map(|receiver| {
            auth::validate_address(&receiver).map_err(|e| CliError::Config(e.to_string()))
        })
        .transpose()?;
    let document_url = configured_service_document_url(profile, service_url_flag)?;

    let trusts_pinned = document_url.is_none()
        && configured
            .as_deref()
            .is_none_or(|receiver| receiver == DEFAULT_SERVICE_HOTKEY);
    if trusts_pinned {
        return Ok(DEFAULT_SERVICE_HOTKEY.to_string());
    }

    let url = document_url.unwrap_or_else(|| DEFAULT_SERVICE_DOCUMENT_URL.to_string());
    validate_url(&url)?;
    let document = unauthenticated_client()?.service().fetch(&url).await?;
    document
        .resolve_receiver(configured.as_deref())
        .map_err(|e| CliError::Config(e.to_string()))
}

fn configured_receiver(flag: Option<&str>, profile: &str) -> Result<Option<String>> {
    if let Some(receiver) = flag.filter(|receiver| !receiver.is_empty()) {
        return Ok(Some(receiver.to_string()));
    }
    if let Some(receiver) = env_non_empty(default::SERVICE_HOTKEY_ENV) {
        return Ok(Some(receiver));
    }
    let config = Config::load()?;
    Ok(config
        .profile(profile)
        .ok()
        .and_then(|profile| profile.service_hotkey.clone())
        .filter(|receiver| !receiver.is_empty()))
}

fn env_non_empty(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|value| !value.is_empty())
}
