use serde::{Deserialize, Serialize};

use super::hotkey::Scheme;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum StoredCredential {
    Bearer {
        token: String,
    },
    Hotkey {
        secret: HotkeySecret,
        /// ss58 of the signing hotkey, recorded so the secret can be checked
        /// against it on every load.
        hotkey: String,
        /// Service hotkey that gamma is spent at, echoed as the receiver.
        receiver: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "kebab-case")]
pub enum HotkeySecret {
    /// Mnemonic phrase, seed or `//URI`, in clear text at mode 0600. Files
    /// written before `scheme` existed omit it and are sr25519.
    Uri {
        value: String,
        #[serde(default, skip_serializing_if = "Scheme::is_sr25519")]
        scheme: Scheme,
    },
    /// A btcli wallet on disk; nothing secret is copied here.
    Wallet {
        path: String,
        wallet: String,
        hotkey: String,
    },
}
