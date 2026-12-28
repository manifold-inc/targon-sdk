pub type Result<T, E = ClientError> = std::result::Result<T, E>;

#[derive(Debug, thiserror::Error)]
pub enum ClientError {
    #[error("request failed: {0}")]
    Transport(#[from] reqwest::Error),

    #[error("insufficient balance (402): {message}")]
    InsufficientBalance { reason: String, message: String },

    #[error("api error {status} ({reason}): {message}")]
    Api {
        status: u16,
        reason: String,
        message: String,
    },

    #[error("failed to decode response: {0}")]
    Decode(String),

    #[error("failed to encode request: {0}")]
    Encode(String),

    #[error("invalid client config: {0}")]
    InvalidConfig(String),
}

impl ClientError {
    pub fn status(&self) -> Option<u16> {
        match self {
            Self::Api { status, .. } => Some(*status),
            Self::InsufficientBalance { .. } => Some(402),
            _ => None,
        }
    }

    pub fn reason(&self) -> Option<&str> {
        match self {
            Self::Api { reason, .. } | Self::InsufficientBalance { reason, .. } => {
                Some(reason.as_str())
            }
            _ => None,
        }
    }

    pub fn is_insufficient_balance(&self) -> bool {
        matches!(self, Self::InsufficientBalance { .. })
    }

    pub fn is_unauthorized(&self) -> bool {
        matches!(self, Self::Api { status: 401, .. })
    }

    pub fn is_forbidden(&self) -> bool {
        matches!(self, Self::Api { status: 403, .. })
    }

    /// Only server-side and rate-limit responses are worth retrying; auth and
    /// balance failures never are.
    pub fn is_retryable(&self) -> bool {
        matches!(
            self,
            Self::Api {
                status: 429 | 500 | 502 | 503 | 504,
                ..
            }
        )
    }
}
