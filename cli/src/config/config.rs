use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;

use serde::{Deserialize, Serialize};

use crate::auth::{self, HotkeySecret, StoredCredential};
use crate::client::DEFAULT_BASE_URL;
use crate::config::default;
use crate::error::{CliError, Result};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Profile {
    pub base_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub org: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_hotkey: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub projects: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub current: String,
    pub profiles: BTreeMap<String, Profile>,
}

impl Default for Config {
    fn default() -> Self {
        let mut profiles = BTreeMap::new();
        profiles.insert(
            default::DEFAULT_PROFILE.to_string(),
            Profile {
                base_url: DEFAULT_BASE_URL.to_string(),
                org: None,
                service_hotkey: None,
                projects: BTreeMap::new(),
            },
        );
        Self {
            current: default::DEFAULT_PROFILE.to_string(),
            profiles,
        }
    }
}

impl Config {
    pub fn load() -> Result<Self> {
        let path = default::config_file();
        match fs::read_to_string(&path) {
            Ok(contents) => toml::from_str(&contents).map_err(|e| {
                CliError::Config(format!("invalid config at {}: {e}", path.display()))
            }),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(CliError::Io(e)),
        }
    }

    pub fn save(&self) -> Result<()> {
        fs::create_dir_all(default::config_dir())?;
        let contents = toml::to_string_pretty(self).map_err(|e| CliError::Config(e.to_string()))?;
        fs::write(default::config_file(), contents)?;
        Ok(())
    }

    pub fn profile(&self, name: &str) -> Result<&Profile> {
        self.profiles
            .get(name)
            .ok_or_else(|| CliError::Config(format!("unknown profile '{name}'")))
    }
}

/// Where the credential being used came from, for `auth status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CredentialSource {
    Env,
    Profile,
}

pub struct Resolved {
    pub profile: String,
    pub base_url: String,
    pub org: Option<String>,
    pub project: Option<String>,
    pub credential: Option<StoredCredential>,
    pub credential_source: Option<CredentialSource>,
}

pub fn resolve(
    profile_override: Option<&str>,
    base_url_override: Option<&str>,
    org_override: Option<&str>,
) -> Result<Resolved> {
    let config = Config::load()?;
    let profile_name = profile_override
        .map(str::to_string)
        .unwrap_or_else(|| config.current.clone());

    let (credential, credential_source) = resolve_credential(&profile_name)?;

    // A credentials file may exist without a config entry.
    if !config.profiles.contains_key(&profile_name) && credential.is_some() {
        ensure_profile(&profile_name, base_url_override)?;
    }

    let config = Config::load()?;
    let profile = config.profile(&profile_name)?;

    let base_url = base_url_override
        .map(str::to_string)
        .unwrap_or_else(|| profile.base_url.clone());

    let mut org = resolve_org(profile, org_override, env_org().as_deref());
    if org.is_none() {
        // A hotkey's personal org has the hotkey address as its slug, and that
        // is where gamma is credited, so it is the default for hotkey
        // credentials. Slugs are matched without regard to case.
        if let Some(StoredCredential::Hotkey { hotkey, .. }) = &credential {
            org = Some(hotkey.clone());
        }
    }
    let project = project_for_org(profile, org.as_deref());

    Ok(Resolved {
        profile: profile_name,
        base_url,
        org,
        project,
        credential,
        credential_source,
    })
}

/// Environment first, then the profile's stored credential.
pub fn resolve_credential(
    profile: &str,
) -> Result<(Option<StoredCredential>, Option<CredentialSource>)> {
    if let Some(credential) = env_credential()? {
        return Ok((Some(credential), Some(CredentialSource::Env)));
    }
    let credential = load_credential(profile)?;
    let source = credential.as_ref().map(|_| CredentialSource::Profile);
    Ok((credential, source))
}

/// Ensure `name` exists in config.toml, creating it with the given (or default) base URL.
pub fn ensure_profile(name: &str, base_url: Option<&str>) -> Result<()> {
    let mut config = Config::load()?;
    match config.profiles.get_mut(name) {
        Some(profile) => {
            if let Some(url) = base_url {
                profile.base_url = url.to_string();
                config.save()?;
            }
        }
        None => {
            config.profiles.insert(
                name.to_string(),
                Profile {
                    base_url: base_url.unwrap_or(DEFAULT_BASE_URL).to_string(),
                    org: None,
                    service_hotkey: None,
                    projects: BTreeMap::new(),
                },
            );
            config.save()?;
        }
    }
    Ok(())
}

/// Persist the active organization for a profile.
pub fn set_org(profile_override: Option<&str>, org: Option<String>) -> Result<String> {
    let mut config = Config::load()?;
    let profile_name = selected_profile_name(&config, profile_override);
    config.profile(&profile_name)?;
    if let Some(profile) = config.profiles.get_mut(&profile_name) {
        profile.org = org;
    }
    config.save()?;
    Ok(profile_name)
}

/// Persist the service hotkey (the `btauth/1` receiver) for a profile.
pub fn set_service_hotkey(
    profile_override: Option<&str>,
    receiver: Option<String>,
) -> Result<String> {
    let mut config = Config::load()?;
    let profile_name = selected_profile_name(&config, profile_override);
    config.profile(&profile_name)?;
    if let Some(profile) = config.profiles.get_mut(&profile_name) {
        profile.service_hotkey = receiver;
    }
    config.save()?;
    Ok(profile_name)
}

/// Persist (or clear) the default project for one organization in a profile.
pub fn set_project(
    profile_override: Option<&str>,
    org: &str,
    project: Option<String>,
) -> Result<String> {
    let mut config = Config::load()?;
    let profile_name = selected_profile_name(&config, profile_override);
    config.profile(&profile_name)?;
    if let Some(profile) = config.profiles.get_mut(&profile_name) {
        match project {
            Some(project) => {
                profile.projects.insert(org.to_string(), project);
            }
            None => {
                profile.projects.remove(org);
            }
        }
    }
    config.save()?;
    Ok(profile_name)
}

/// Move locally persisted context when an organization slug is renamed.
pub fn rename_org_slug(
    profile_override: Option<&str>,
    old_slug: &str,
    new_slug: &str,
) -> Result<String> {
    let mut config = Config::load()?;
    let profile_name = selected_profile_name(&config, profile_override);
    config.profile(&profile_name)?;
    if let Some(profile) = config.profiles.get_mut(&profile_name) {
        rename_org_context(profile, old_slug, new_slug);
    }
    config.save()?;
    Ok(profile_name)
}

/// Remove an organization's remembered project and clear it if it is active.
pub fn clear_org_context(profile_override: Option<&str>, org: &str) -> Result<String> {
    let mut config = Config::load()?;
    let profile_name = selected_profile_name(&config, profile_override);
    config.profile(&profile_name)?;
    if let Some(profile) = config.profiles.get_mut(&profile_name) {
        clear_org(profile, org);
    }
    config.save()?;
    Ok(profile_name)
}

fn selected_profile_name(config: &Config, profile_override: Option<&str>) -> String {
    profile_override
        .map(str::to_string)
        .unwrap_or_else(|| config.current.clone())
}

fn resolve_org(
    profile: &Profile,
    org_override: Option<&str>,
    org_from_env: Option<&str>,
) -> Option<String> {
    org_override
        .filter(|org| !org.is_empty())
        .or_else(|| org_from_env.filter(|org| !org.is_empty()))
        .map(str::to_string)
        .or_else(|| profile.org.clone().filter(|org| !org.is_empty()))
}

fn project_for_org(profile: &Profile, org: Option<&str>) -> Option<String> {
    org.and_then(|org_slug| profile.projects.get(org_slug))
        .cloned()
}

fn rename_org_context(profile: &mut Profile, old_slug: &str, new_slug: &str) {
    if old_slug == new_slug {
        return;
    }
    if profile.org.as_deref() == Some(old_slug) {
        profile.org = Some(new_slug.to_string());
    }
    if let Some(project) = profile.projects.remove(old_slug) {
        profile.projects.insert(new_slug.to_string(), project);
    }
}

fn clear_org(profile: &mut Profile, org: &str) {
    if profile.org.as_deref() == Some(org) {
        profile.org = None;
    }
    profile.projects.remove(org);
}

fn env_non_empty(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|value| !value.is_empty())
}

fn env_org() -> Option<String> {
    env_non_empty(default::ORG_ENV)
}

/// `TARGON_API_KEY` wins, then `TARGON_HOTKEY_URI`; both are whole credentials.
fn env_credential() -> Result<Option<StoredCredential>> {
    if let Some(token) = env_non_empty(default::API_KEY_ENV) {
        return Ok(Some(StoredCredential::Bearer { token }));
    }
    let Some(value) = env_non_empty(default::HOTKEY_URI_ENV) else {
        return Ok(None);
    };
    let receiver = env_non_empty(default::SERVICE_HOTKEY_ENV).ok_or_else(|| {
        CliError::Config(format!(
            "{} is set but {} is not\nset the Targon service hotkey, the ss58 gamma is spent at",
            default::HOTKEY_URI_ENV,
            default::SERVICE_HOTKEY_ENV
        ))
    })?;
    let receiver = auth::validate_address(&receiver)
        .map_err(|e| CliError::Config(format!("{}: {e}", default::SERVICE_HOTKEY_ENV)))?;
    let secret = HotkeySecret::Uri { value };
    let hotkey = auth::ss58_of(&secret)
        .map_err(|e| CliError::Config(format!("{}: {e}", default::HOTKEY_URI_ENV)))?;
    Ok(Some(StoredCredential::Hotkey {
        secret,
        hotkey,
        receiver,
    }))
}

/// Reads `~/.targon/credentials-<profile>`. Older versions wrote a bare API
/// token there, so a file that is not JSON is read as a bearer credential.
pub fn load_credential(profile: &str) -> Result<Option<StoredCredential>> {
    let path = default::credentials_file(profile);
    let raw = match fs::read_to_string(&path) {
        Ok(raw) => raw,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(CliError::Io(e)),
    };
    let raw = raw.trim();
    if raw.is_empty() {
        return Ok(None);
    }
    if raw.starts_with('{') {
        return serde_json::from_str(raw).map(Some).map_err(|e| {
            CliError::Config(format!(
                "invalid credentials at {}: {e}\nrun: targon auth login",
                path.display()
            ))
        });
    }
    Ok(Some(StoredCredential::Bearer {
        token: raw.to_string(),
    }))
}

pub fn store_credential(
    profile: &str,
    credential: &StoredCredential,
    base_url: Option<&str>,
) -> Result<()> {
    fs::create_dir_all(default::config_dir())?;
    let path = default::credentials_file(profile);
    let contents =
        serde_json::to_string_pretty(credential).map_err(|e| CliError::Config(e.to_string()))?;
    fs::write(&path, contents)?;
    #[cfg(unix)]
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
    ensure_profile(profile, base_url)?;
    Ok(())
}

pub fn clear_credential(profile: &str) -> Result<()> {
    let path = default::credentials_file(profile);
    if path.exists() {
        fs::remove_file(path)?;
    }
    Ok(())
}
