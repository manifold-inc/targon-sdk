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
    // The hotkey's own org is just its address; asking for it by name would
    // require an account, while the hotkey balance reads as zeros.
    let personal = hotkey.map(str::to_lowercase);
    let org = ctx
        .org
        .as_deref()
        .filter(|org| personal.as_deref() != Some(org.to_lowercase().as_str()));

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
            Cell::new(&balance.credited_usd),
            Cell::new(&balance.used_usd),
            Cell::new(&balance.remaining_usd),
        ]);
    }
    table::print(&output);
    Ok(())
}

fn print_one(balance: &Balance) -> Result<()> {
    if let Some(hotkey) = &balance.hotkey {
        style::field("Hotkey", hotkey);
    }
    if let Some(org) = &balance.org {
        style::field("Organization", org);
    }
    style::field("Credited", format!("${}", balance.credited_usd));
    style::field("Used", format!("${}", balance.used_usd));
    style::field("Remaining", format!("${}", balance.remaining_usd));
    Ok(())
}
