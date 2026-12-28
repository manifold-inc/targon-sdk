use std::fs;
use std::path::{Path, PathBuf};

use clap::Subcommand;

use crate::auth::{self, HotkeySecret, Scheme, StoredCredential};
use crate::client::{Client, DEFAULT_BASE_URL};
use crate::config::{self, default, Config};
use crate::error::{CliError, Result};
use crate::output::{prompt, style};

#[derive(Debug, Subcommand)]
pub enum AuthCommands {
    /// Authenticate with a Bittensor hotkey, or store an API token
    ///
    /// A hotkey is the account: spend gamma at the service hotkey and sign
    /// requests with the hotkey alone. Nothing is registered or linked.
    Login {
        /// Hotkey secret: mnemonic phrase, 0x seed or //URI
        #[arg(long, value_name = "SECRET", conflicts_with_all = ["wallet", "api_key"])]
        hotkey: Option<String>,
        /// Use a btcli wallet from ~/.bittensor/wallets
        #[arg(
            long,
            value_name = "WALLET",
            num_args = 0..=1,
            default_missing_value = "default",
            conflicts_with_all = ["hotkey", "api_key"]
        )]
        wallet: Option<String>,
        /// Directory holding btcli wallets
        #[arg(long = "wallet-path", value_name = "DIR", requires = "wallet")]
        wallet_path: Option<String>,
        /// Hotkey name inside the wallet
        #[arg(
            long = "hotkey-name",
            value_name = "NAME",
            default_value = "default",
            requires = "wallet"
        )]
        hotkey_name: String,
        /// Store a bearer API token instead of a hotkey
        #[arg(long = "api-key", value_name = "TOKEN", conflicts_with_all = ["hotkey", "wallet"])]
        api_key: Option<String>,
        /// Service hotkey (the btauth/1 receiver) the hotkey spends at
        #[arg(long, value_name = "SS58")]
        receiver: Option<String>,
        /// Signing scheme for a hotkey secret (wallet files carry their own)
        #[arg(long, value_enum)]
        scheme: Option<Scheme>,
        /// Service document URL used to resolve the receiver and saved on login
        #[arg(long = "service-url", value_name = "URL")]
        service_url: Option<String>,
        /// Replace the profile's stored credentials without asking
        #[arg(long, short = 'y')]
        yes: bool,
    },
    /// Remove the stored credentials for the current profile
    Logout,
    /// Show authentication status for the current profile
    Status,
    /// Print the resolved API token (for scripting)
    Token,
}

pub async fn handle(
    cmd: &AuthCommands,
    base_url_override: Option<&str>,
    org_override: Option<&str>,
) -> Result<()> {
    let config = Config::load()?;
    let profile = config::active_profile(&config)?;

    match cmd {
        AuthCommands::Login {
            hotkey,
            wallet,
            wallet_path,
            hotkey_name,
            api_key,
            receiver,
            scheme,
            service_url,
            yes,
        } => {
            login(
                LoginArgs {
                    hotkey: hotkey.as_deref(),
                    wallet: wallet.as_deref(),
                    wallet_path: wallet_path.as_deref(),
                    hotkey_name,
                    api_key: api_key.as_deref(),
                    receiver: receiver.as_deref(),
                    scheme: *scheme,
                    service_url: service_url.as_deref(),
                    yes: *yes,
                },
                &profile,
                base_url_override,
            )
            .await
        }
        AuthCommands::Logout => logout(&profile),
        AuthCommands::Status => status(&config, &profile, base_url_override, org_override),
        AuthCommands::Token => token(&profile),
    }
}

struct LoginArgs<'a> {
    hotkey: Option<&'a str>,
    wallet: Option<&'a str>,
    wallet_path: Option<&'a str>,
    hotkey_name: &'a str,
    api_key: Option<&'a str>,
    receiver: Option<&'a str>,
    scheme: Option<Scheme>,
    service_url: Option<&'a str>,
    yes: bool,
}

enum Method {
    Wallet,
    Secret,
    ApiKey,
}

async fn login(args: LoginArgs<'_>, profile: &str, base_url_override: Option<&str>) -> Result<()> {
    let method = match (args.api_key, args.hotkey, args.wallet) {
        (Some(_), _, _) => Method::ApiKey,
        (_, Some(_), _) => Method::Secret,
        (_, _, Some(_)) => Method::Wallet,
        _ => choose_method()?,
    };
    // An unreadable credentials file is one of the things a login repairs.
    let old = config::load_credential(profile).ok().flatten();

    match method {
        Method::ApiKey => {
            let token = match args.api_key {
                Some(token) => token.trim().to_string(),
                None => {
                    prompt::require_tty("api-key")?;
                    prompt::password("API token")?.trim().to_string()
                }
            };
            if token.is_empty() {
                return Err(CliError::Config("api token cannot be empty".to_string()));
            }
            let same = |old: &StoredCredential| matches!(old, StoredCredential::Bearer { token: stored } if *stored == token);
            confirm_replace(profile, old.as_ref(), same, args.yes)?;
            config::store_credential(
                profile,
                &StoredCredential::Bearer { token },
                base_url_override,
            )?;
            // A token has no receiver, and it is not the hotkey whose own org
            // the profile may have selected.
            config::set_service_hotkey(Some(profile), None)?;
            drop_personal_org(profile, old.as_ref())?;
            style::success(format!("stored API token for profile '{profile}'"));
            Ok(())
        }
        Method::Secret => {
            let value = match args.hotkey {
                Some(value) => value.trim().to_string(),
                None => {
                    prompt::require_tty("hotkey")?;
                    prompt::password("Hotkey mnemonic, 0x seed or //URI")?
                        .trim()
                        .to_string()
                }
            };
            if value.is_empty() {
                return Err(CliError::Config(
                    "hotkey secret cannot be empty".to_string(),
                ));
            }
            store_hotkey(
                profile,
                HotkeySecret::Uri {
                    value,
                    scheme: args.scheme.unwrap_or(Scheme::Sr25519),
                },
                &args,
                base_url_override,
                old.as_ref(),
            )
            .await
        }
        Method::Wallet => {
            let root = wallet_root(args.wallet_path);
            let wallet = match args.wallet {
                Some(wallet) => wallet.to_string(),
                None => pick_wallet(&root)?,
            };
            let hotkey = pick_hotkey(&root, &wallet, args.hotkey_name)?;
            let secret = HotkeySecret::Wallet {
                path: root.display().to_string(),
                wallet,
                hotkey,
            };
            if let Some(scheme) = args.scheme {
                let actual = auth::scheme_of(&secret)?;
                if scheme != actual {
                    return Err(CliError::Config(format!(
                        "wallet hotkey uses {} but --scheme {} was given",
                        actual.as_str(),
                        scheme.as_str()
                    )));
                }
            }
            store_hotkey(profile, secret, &args, base_url_override, old.as_ref()).await
        }
    }
}

/// Logging in replaces whatever the profile held. When that is a different
/// identity, say so first: a second identity belongs in its own profile.
/// Nothing is asked with `--yes` or without a terminal.
fn confirm_replace(
    profile: &str,
    old: Option<&StoredCredential>,
    same: impl Fn(&StoredCredential) -> bool,
    yes: bool,
) -> Result<()> {
    let Some(old) = old.filter(|old| !same(old)) else {
        return Ok(());
    };
    if yes || !prompt::is_tty() {
        return Ok(());
    }
    let held = match old {
        StoredCredential::Bearer { token } => format!("API token {}", mask(token)),
        StoredCredential::Hotkey { hotkey, .. } => format!("hotkey {hotkey}"),
    };
    style::warn(format!("profile '{profile}' is logged in with {held}"));
    style::hint("to keep both, use another profile: targon profile create <name>");
    if prompt::confirm(&format!("Replace the login of profile '{profile}'?"), false)? {
        Ok(())
    } else {
        Err(CliError::Cancelled)
    }
}

/// A profile that had selected its hotkey's own org does not keep that
/// selection once the hotkey is gone; an org chosen with `org use` stays.
fn drop_personal_org(profile: &str, old: Option<&StoredCredential>) -> Result<()> {
    let Some(StoredCredential::Hotkey { hotkey, .. }) = old else {
        return Ok(());
    };
    let config = Config::load()?;
    let org = config.profile(profile).ok().and_then(|p| p.org.as_deref());
    if org == Some(hotkey.as_str()) {
        config::set_org(Some(profile), None)?;
    }
    Ok(())
}

async fn store_hotkey(
    profile: &str,
    secret: HotkeySecret,
    args: &LoginArgs<'_>,
    base_url_override: Option<&str>,
    old: Option<&StoredCredential>,
) -> Result<()> {
    let hotkey = auth::ss58_of(&secret)?;
    let same = |old: &StoredCredential| matches!(old, StoredCredential::Hotkey { hotkey: stored, .. } if *stored == hotkey);
    confirm_replace(profile, old, same, args.yes)?;
    let receiver = resolve_receiver(args.receiver, args.service_url, profile).await?;

    config::store_credential(
        profile,
        &StoredCredential::Hotkey {
            secret,
            hotkey: hotkey.clone(),
            receiver: receiver.clone(),
        },
        base_url_override,
    )?;
    config::set_service_hotkey(Some(profile), Some(receiver.clone()))?;
    if let Some(url) = args.service_url {
        config::set_service_url(Some(profile), Some(url.to_string()))?;
    }
    drop_personal_org(profile, old)?;

    let personal_org = hotkey.clone();
    let org = match Config::load()?.profile(profile)?.org.clone() {
        Some(org) => org,
        None => {
            config::set_org(Some(profile), Some(personal_org.clone()))?;
            personal_org.clone()
        }
    };

    style::success(format!("stored hotkey credentials for profile '{profile}'"));
    style::field("Hotkey", &hotkey);
    style::field("Receiver", &receiver);
    style::field("Organization", &org);
    if org != personal_org {
        style::hint(format!(
            "the signing hotkey's own org is '{personal_org}'; org-scoped commands need a membership: targon org use {personal_org}"
        ));
    }
    Ok(())
}

fn choose_method() -> Result<Method> {
    prompt::require_tty("auth")?;
    let items = vec![
        "Bittensor hotkey - pick a btcli wallet".to_string(),
        "Bittensor hotkey - paste a mnemonic or URI".to_string(),
        "API token (bearer)".to_string(),
    ];
    Ok(match prompt::select("Authenticate with", &items)? {
        0 => Method::Wallet,
        1 => Method::Secret,
        _ => Method::ApiKey,
    })
}

fn wallet_root(path_override: Option<&str>) -> PathBuf {
    if let Some(path) = path_override {
        return PathBuf::from(path);
    }
    if let Some(path) = std::env::var(default::WALLET_PATH_ENV)
        .ok()
        .filter(|path| !path.is_empty())
    {
        return PathBuf::from(path);
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".bittensor")
        .join("wallets")
}

fn pick_wallet(root: &Path) -> Result<String> {
    let wallets = subdirs(root);
    if wallets.is_empty() {
        return Err(CliError::Config(format!(
            "no bittensor wallets in {}\ncreate one with: btcli wallet new_hotkey (or pass --hotkey)",
            root.display()
        )));
    }
    pick(&wallets, "Wallet")
}

fn pick_hotkey(root: &Path, wallet: &str, hotkey_name: &str) -> Result<String> {
    let hotkeys = files(&root.join(wallet).join("hotkeys"));
    if hotkeys.is_empty() {
        return Err(CliError::Config(format!(
            "wallet '{wallet}' has no hotkeys in {}",
            root.join(wallet).join("hotkeys").display()
        )));
    }
    if hotkeys.iter().any(|name| name == hotkey_name) {
        return Ok(hotkey_name.to_string());
    }
    if hotkey_name != "default" {
        return Err(CliError::Config(format!(
            "wallet '{wallet}' has no hotkey '{hotkey_name}'"
        )));
    }
    pick(&hotkeys, "Hotkey")
}

fn subdirs(root: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(root)
        .map(|entries| {
            entries
                .filter_map(|entry| entry.ok())
                .filter(|entry| entry.path().is_dir())
                .filter_map(|entry| entry.file_name().to_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    names
}

/// btcli writes each hotkey as a JSON file, not a directory.
fn files(root: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(root)
        .map(|entries| {
            entries
                .filter_map(|entry| entry.ok())
                .filter(|entry| entry.path().is_file())
                .filter_map(|entry| entry.file_name().to_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    names
}

fn pick(items: &[String], label: &str) -> Result<String> {
    if items.len() == 1 {
        return Ok(items[0].clone());
    }
    prompt::require_tty(label)?;
    Ok(items[prompt::select(label, items)?].clone())
}

/// Receiver for the stored hotkey credential.
///
/// The pinned Targon service hotkey is trusted as-is, without fetching
/// `gamma.json`, when nothing else is configured. A service-document URL
/// (`--service-url`, `TARGON_SERVICE_URL` or the profile's `service_url`) or a
/// different receiver (`--receiver`, `TARGON_SERVICE_HOTKEY` or the profile's
/// `service_hotkey`) is validated against the document's `publishers`, from the
/// configured document URL or the default Targon service document.
async fn resolve_receiver(
    flag: Option<&str>,
    service_url: Option<&str>,
    profile: &str,
) -> Result<String> {
    let stored = Config::load()
        .ok()
        .and_then(|config| config.profile(profile).ok().cloned());
    let non_empty = |value: Option<&str>| {
        value
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_string)
    };

    let configured = non_empty(flag)
        .or_else(|| {
            std::env::var(default::SERVICE_HOTKEY_ENV)
                .ok()
                .filter(|value| !value.is_empty())
        })
        .or_else(|| {
            stored
                .as_ref()
                .and_then(|profile| profile.service_hotkey.clone())
        });
    let configured = configured
        .map(|receiver| {
            auth::validate_address(&receiver).map_err(|e| CliError::Config(e.to_string()))
        })
        .transpose()?;

    let document_url = non_empty(service_url)
        .or_else(|| {
            std::env::var(default::SERVICE_URL_ENV)
                .ok()
                .filter(|value| !value.is_empty())
        })
        .or_else(|| {
            stored
                .as_ref()
                .and_then(|profile| profile.service_url.clone())
        });

    let pinned = crate::auth::hotkey::DEFAULT_SERVICE_HOTKEY;
    let trusts_pinned = document_url.is_none()
        && configured
            .as_deref()
            .is_none_or(|receiver| receiver == pinned);
    if trusts_pinned {
        return Ok(pinned.to_string());
    }

    let url =
        document_url.unwrap_or_else(|| crate::client::DEFAULT_SERVICE_DOCUMENT_URL.to_string());
    crate::client::api::service::validate_document_url(&url)
        .map_err(|e| CliError::Config(e.to_string()))?;
    let document = Client::builder().build()?.service().fetch(&url).await?;
    document
        .resolve_receiver(configured.as_deref())
        .map_err(|e| CliError::Config(e.to_string()))
}

fn logout(profile: &str) -> Result<()> {
    let old = config::load_credential(profile).ok().flatten();
    config::clear_credential(profile)?;
    config::set_service_hotkey(Some(profile), None)?;
    drop_personal_org(profile, old.as_ref())?;
    style::success(format!("cleared credentials for profile '{profile}'"));
    Ok(())
}

fn status(
    config: &Config,
    profile: &str,
    base_url_override: Option<&str>,
    org_override: Option<&str>,
) -> Result<()> {
    let base_url = base_url_override
        .map(str::to_string)
        .or_else(|| config.profile(profile).ok().map(|p| p.base_url.clone()))
        .unwrap_or_else(|| DEFAULT_BASE_URL.to_string());

    style::field("Profile", profile);
    style::field("Base URL", &base_url);
    let org = org_override
        .map(str::to_string)
        .or_else(|| {
            std::env::var(default::ORG_ENV)
                .ok()
                .filter(|org| !org.is_empty())
        })
        .or_else(|| config.profile(profile).ok().and_then(|p| p.org.clone()));
    style::field("Organization", org.as_deref().unwrap_or("not set"));

    let (credential, source) = config::resolve_credential(profile)?;
    match credential {
        None => style::field("Auth", "not set"),
        Some(StoredCredential::Bearer { token }) => style::field(
            "Auth",
            format!("API token {} ({})", mask(&token), source_label(source)),
        ),
        Some(StoredCredential::Hotkey {
            secret,
            hotkey,
            receiver,
        }) => {
            let scheme = auth::scheme_of(&secret)?;
            style::field("Auth", "hotkey (btauth/1)");
            style::field("Scheme", scheme.as_str());
            style::field("Hotkey", hotkey);
            style::field("Receiver", receiver);
            style::field(
                "Key",
                match source {
                    Some(config::CredentialSource::Env) => default::HOTKEY_URI_ENV.to_string(),
                    _ => secret_label(&secret),
                },
            );
        }
    }
    Ok(())
}

fn token(profile: &str) -> Result<()> {
    let (credential, _) = config::resolve_credential(profile)?;
    match credential {
        Some(StoredCredential::Bearer { token }) => {
            println!("{token}");
            Ok(())
        }
        Some(StoredCredential::Hotkey { hotkey, .. }) => Err(CliError::Config(format!(
            "profile '{profile}' signs with hotkey {hotkey}; there is no token to print\nuse: targon auth status"
        ))),
        None => Err(CliError::NotAuthenticated),
    }
}

fn source_label(source: Option<config::CredentialSource>) -> &'static str {
    match source {
        Some(config::CredentialSource::Env) => default::API_KEY_ENV,
        _ => "stored",
    }
}

fn secret_label(secret: &HotkeySecret) -> String {
    match secret {
        HotkeySecret::Uri { .. } => "stored secret".to_string(),
        HotkeySecret::Wallet { wallet, hotkey, .. } => format!("{wallet}/{hotkey}"),
    }
}

fn mask(key: &str) -> String {
    let count = key.chars().count();
    if count <= 4 {
        return "•".repeat(count.max(1));
    }
    let tail: String = key.chars().skip(count - 4).collect();
    format!("{}{tail}", "•".repeat(4))
}
