use std::io;

use crate::auth::AuthError;
use crate::client::ClientError;

pub type Result<T, E = CliError> = std::result::Result<T, E>;

#[derive(Debug, thiserror::Error)]
pub enum CliError {
    #[error(transparent)]
    Client(#[from] ClientError),

    #[error(transparent)]
    Auth(#[from] AuthError),

    #[error("not authenticated\nlog in with: targon auth login (or set TARGON_HOTKEY_URI + TARGON_SERVICE_HOTKEY)")]
    NotAuthenticated,

    #[error("{0} is required; pass it as a flag when running non-interactively")]
    NotInteractive(String),

    #[error("{0}")]
    Config(String),

    #[error("cancelled")]
    Cancelled,

    #[error(transparent)]
    Io(#[from] io::Error),
}

impl CliError {
    pub fn exit_code(&self) -> u8 {
        match self {
            CliError::NotAuthenticated => 3,
            CliError::Client(ClientError::InsufficientBalance { .. }) => 5,
            CliError::Client(ClientError::Api { status, .. }) => match status {
                401 | 403 => 3,
                404 => 4,
                402 => 5,
                _ => 1,
            },
            CliError::Auth(_)
            | CliError::Config(_)
            | CliError::NotInteractive(_)
            | CliError::Client(ClientError::InvalidConfig(_)) => 2,
            CliError::Cancelled => 130,
            _ => 1,
        }
    }
}
