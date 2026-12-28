use comfy_table::Cell;

use crate::auth::Auth;
use crate::client::types::Balance;
use crate::commands::Context;
use crate::error::Result;
use crate::output::{format, style, table};

/// Spendable balance in USD: the hotkey's own credit when signed by a hotkey,
/// the selected org's, or every org of a bearer token's user.
pub async fn handle(ctx: &Context) -> Result<()> {
    let api = ctx.client.balance();
    let hotkey = ctx.client.auth().and_then(Auth::hotkey_ss58);
    let org = ctx.org.as_deref().filter(|org| hotkey != Some(*org));

    if let Some(org) = org {
        let balance = api.for_org(org).await?;
        if ctx.json() {
            return format::print_json(&balance);
        }
        return print_one(&balance);
    }

    if let Some(hotkey) = hotkey {
        let balance = api.for_hotkey(hotkey).await?;
        if ctx.json() {
            return format::print_json(&balance);
        }
        return print_one(&balance);
    }

    let balances = api.list().await?;
    if ctx.json() {
        return format::print_json(&balances);
    }
    if balances.orgs.is_empty() {
        style::dim("no balances");
        return Ok(());
    }

    let mut output = table::table(&["ORG", "TYPE", "ROLE", "CREDITED", "USED", "REMAINING"]);
    for balance in &balances.orgs {
        output.add_row(vec![
            Cell::new(balance.org.as_deref().unwrap_or_default()),
            Cell::new(balance.org_type.as_deref().unwrap_or_default()),
            Cell::new(balance.role.as_deref().unwrap_or_default()),
            Cell::new(balance.credited_usd.as_deref().unwrap_or_default()),
            Cell::new(balance.used_usd.as_deref().unwrap_or_default()),
            Cell::new(balance.remaining_usd.as_deref().unwrap_or_default()),
        ]);
    }
    table::print(&output);
    Ok(())
}

pub(crate) fn print_one(balance: &Balance) -> Result<()> {
    if let Some(hotkey) = &balance.hotkey {
        style::field("Hotkey", hotkey);
    }
    if let Some(org) = &balance.org {
        style::field("Organization", org);
    }
    if let Some(credited) = &balance.credited_usd {
        style::field("Credited", format!("${credited}"));
    }
    if let Some(used) = &balance.used_usd {
        style::field("Used", format!("${used}"));
    }
    if let Some(remaining) = &balance.remaining_usd {
        style::field("Remaining", format!("${remaining}"));
    }
    Ok(())
}
