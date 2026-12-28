use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::client::pagination::Page;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Org {
    pub uid: String,
    pub slug: String,
    pub name: String,
    pub org_type: String,
    pub role: OrgRole,
    #[serde(default)]
    pub billing_email: String,
    pub credits: f64,
    pub overage: i64,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CreateOrgRequest {
    pub slug: String,
    pub name: String,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct UpdateOrgRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slug: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub billing_email: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum OrgRole {
    Owner,
    Admin,
    Member,
}

impl OrgRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Owner => "OWNER",
            Self::Admin => "ADMIN",
            Self::Member => "MEMBER",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum MembershipStatus {
    Active,
    Invited,
    Suspended,
}

impl MembershipStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Active => "ACTIVE",
            Self::Invited => "INVITED",
            Self::Suspended => "SUSPENDED",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MembershipUser {
    pub username: String,
    pub email: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Membership {
    pub uid: String,
    pub user: MembershipUser,
    pub invited_by_user: MembershipUser,
    pub role: OrgRole,
    pub status: MembershipStatus,
    #[serde(default)]
    pub joined_at: Option<DateTime<Utc>>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Default)]
pub struct ListMembersParams {
    pub page: Page,
    pub role: Option<OrgRole>,
    pub status: Option<MembershipStatus>,
}

#[derive(Debug, Clone, Serialize)]
pub struct UpdateMemberRequest {
    pub role: OrgRole,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Wallet {
    pub address: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Credits {
    pub credits: f64,
    pub currency: String,
}

/// `GET /me/balance` for the signing hotkey: USD decimal strings. Every field
/// is optional because the service document's balance URL may return only the
/// remaining balance, and unknown fields are preserved verbatim.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Balance {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hotkey: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub org: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub org_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub credited_usd: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub used_usd: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_usd: Option<String>,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// `GET /me/balance` for a bearer token with no parameter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Balances {
    #[serde(default)]
    pub orgs: Vec<Balance>,
}
