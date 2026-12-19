use serde::{Deserialize, Serialize};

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
    /// Mnemonic phrase, `0x` seed or `//URI`, in clear text at mode 0600.
    Uri { value: String },
    /// A btcli wallet on disk; nothing secret is copied here.
    Wallet {
        path: String,
        wallet: String,
        hotkey: String,
    },
}
