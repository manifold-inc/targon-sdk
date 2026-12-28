use colored::Colorize;

use crate::client::ClientError;
use crate::commands::Context;
use crate::error::Result;
use crate::output::{format, palettes, style};

pub async fn handle(ctx: &Context) -> Result<()> {
    let org = ctx.org()?;
    // A personal org created by a gamma spend has no billing wallet yet (404),
    // and a hotkey that has not spent gamma has no account at all (402).
    // Neither is an authentication or context error, so it must not hide the
    // rest.
    let wallet = match ctx.client.wallet(org).get().await {
        Ok(wallet) => Some(wallet.address),
        Err(ClientError::Api {
            status: 402 | 404, ..
        })
        | Err(ClientError::InsufficientBalance { .. }) => None,
        Err(e) => return Err(e.into()),
    };
    let credits = match ctx.client.credits(org).get().await {
        Ok(credits) => Some(credits),
        Err(ClientError::Api {
            status: 402 | 404, ..
        })
        | Err(ClientError::InsufficientBalance { .. }) => None,
        Err(e) => return Err(e.into()),
    };
    // A hotkey-signed balance is the hotkey's own credit, and an uncredited
    // hotkey reads as zeros. A bearer token reads the selected org's balance,
    // which a service token (401) or a non-member (404) cannot do.
    let api = ctx.client.balance();
    let balance = match ctx.client.auth().and_then(crate::auth::Auth::hotkey_ss58) {
        Some(hotkey) => api.for_hotkey(hotkey).await?.remaining_usd,
        None => match api.for_org(org).await {
            Ok(balance) => balance.remaining_usd,
            Err(ClientError::Api {
                status: 401 | 404, ..
            })
            | Err(ClientError::InsufficientBalance { .. }) => None,
            Err(e) => return Err(e.into()),
        },
    };

    if ctx.json() {
        return format::print_json(&serde_json::json!({
            "address": wallet,
            "credits": credits.as_ref().map(|credits| credits.credits),
            "currency": credits.as_ref().map(|credits| &credits.currency),
            "balance_usd": balance,
            "profile": ctx.profile,
            "base_url": ctx.base_url,
            "org": org,
            "project": ctx.project,
        }));
    }

    if let Some(address) = &wallet {
        style::field("Wallet", address);
    }
    if let Some(credits) = &credits {
        style::field(
            "Credits",
            format::credits_badge(credits.credits, &credits.currency),
        );
    }
    if let Some(balance) = &balance {
        style::field("Balance", format!("${balance} remaining"));
    }
    style::field(
        "Profile",
        format!(
            "{} {}",
            ctx.profile,
            format!("{} {}", style::ARROW, ctx.base_url).color(palettes::DIM)
        ),
    );
    style::field("Organization", org.color(palettes::ACCENT).to_string());
    if let Some(project) = &ctx.project {
        style::field("Project", project.color(palettes::ACCENT).to_string());
    }
    Ok(())
}
