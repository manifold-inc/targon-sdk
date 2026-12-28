use std::path::PathBuf;

pub const DEFAULT_PROFILE: &str = "default";
pub const CONFIG_FILE: &str = "config.toml";
pub const CREDENTIALS_PREFIX: &str = "credentials-";
pub const PROFILE_ENV: &str = "TARGON_PROFILE";
pub const API_KEY_ENV: &str = "TARGON_API_KEY";
pub const HOTKEY_URI_ENV: &str = "TARGON_HOTKEY_URI";
pub const SERVICE_HOTKEY_ENV: &str = "TARGON_SERVICE_HOTKEY";
pub const SERVICE_URL_ENV: &str = "TARGON_SERVICE_URL";
pub const WALLET_PATH_ENV: &str = "TARGON_WALLET_PATH";
pub const ORG_ENV: &str = "TARGON_ORG";

pub fn config_dir() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".targon")
}

pub fn config_file() -> PathBuf {
    config_dir().join(CONFIG_FILE)
}

pub fn credentials_file(profile: &str) -> PathBuf {
    config_dir().join(format!("{CREDENTIALS_PREFIX}{profile}"))
}
