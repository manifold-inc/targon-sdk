use clap::Subcommand;
use colored::Colorize;
use comfy_table::Cell;

use crate::auth::StoredCredential;
use crate::client::DEFAULT_BASE_URL;
use crate::commands::workload;
use crate::config::{self, default, Config};
use crate::error::{CliError, Result};
use crate::output::{format, palettes, prompt, style, table};

#[derive(Debug, Subcommand)]
pub enum ProfileCommands {
    /// List profiles
    #[command(alias = "ls")]
    List,
    /// Create a profile and switch to it
    ///
    /// The new profile is empty: log in to it with `targon auth login`.
    /// Pass --base-url to save an API base URL with it.
    Create { name: String },
    /// Switch to a profile
    Use { name: String },
    /// Rename a profile
    Rename { old: String, new: String },
    /// Delete a profile and its stored credentials
    #[command(alias = "rm")]
    Delete {
        name: String,
        #[arg(long, short = 'y')]
        yes: bool,
    },
}

/// Profile commands only read and write `~/.targon`, so they need no login.
pub fn handle(cmd: &ProfileCommands, base_url: Option<&str>, json: bool) -> Result<()> {
    match cmd {
        ProfileCommands::List => list(json),
        ProfileCommands::Create { name } => create(name, base_url),
        ProfileCommands::Use { name } => switch(name),
        ProfileCommands::Rename { old, new } => rename(old, new),
        ProfileCommands::Delete { name, yes } => delete(name, *yes),
    }
}

fn list(json: bool) -> Result<()> {
    let config = Config::load()?;
    let current = config::profile_override().unwrap_or_else(|| config.current.clone());
    let names = config::profile_names(&config);
    let base_url = |name: &str| {
        config
            .profiles
            .get(name)
            .map_or(DEFAULT_BASE_URL, |profile| profile.base_url.as_str())
    };
    let org = |name: &str| {
        config
            .profiles
            .get(name)
            .and_then(|profile| profile.org.as_deref())
    };

    if json {
        let profiles: Vec<_> = names
            .iter()
            .map(|name| {
                serde_json::json!({
                    "name": name,
                    "current": *name == current,
                    "base_url": base_url(name),
                    "org": org(name),
                    "auth": auth_kind(name),
                })
            })
            .collect();
        return format::print_json(&serde_json::json!({
            "current": current,
            "profiles": profiles,
        }));
    }

    let mut output = table::table(&["", "NAME", "BASE URL", "ORG", "AUTH"]);
    for name in &names {
        let active = *name == current;
        output.add_row(vec![
            table::active_org_cell(active),
            table::org_slug_cell(name, active),
            Cell::new(base_url(name)),
            Cell::new(org(name).unwrap_or_default()),
            match auth_kind(name) {
                Some(kind) => Cell::new(kind),
                None => table::dim_cell("not logged in"),
            },
        ]);
    }
    table::print(&output);
    let marker = "➜".color(palettes::ACCENT).to_string();
    let mut summary = format!(
        "{} {} {marker} = current",
        workload::plural(names.len(), "profile"),
        style::SEP
    );
    if let Some(other) = names.iter().find(|name| **name != current) {
        summary.push_str(&format!(
            " {} targon profile use {other} to switch",
            style::SEP
        ));
    }
    table::summary(summary);
    Ok(())
}

/// What a profile's stored credentials are, never the credentials themselves.
fn auth_kind(name: &str) -> Option<&'static str> {
    match config::load_credential(name) {
        Ok(Some(StoredCredential::Hotkey { .. })) => Some("hotkey"),
        Ok(Some(StoredCredential::Bearer { .. })) => Some("api token"),
        Ok(None) => None,
        Err(_) => Some("unreadable"),
    }
}

fn create(name: &str, base_url: Option<&str>) -> Result<()> {
    config::create_profile(name, base_url)?;
    style::success(format!("created profile '{name}' and switched to it"));
    style::next_action("log in", "targon auth login");
    warn_override(name);
    Ok(())
}

fn switch(name: &str) -> Result<()> {
    config::use_profile(name)?;
    style::success(format!("switched to profile '{name}'"));
    warn_override(name);
    Ok(())
}

fn rename(old: &str, new: &str) -> Result<()> {
    config::rename_profile(old, new)?;
    style::success(format!("renamed profile '{old}' to '{new}'"));
    Ok(())
}

fn delete(name: &str, yes: bool) -> Result<()> {
    config::check_deletable(name)?;
    if prompt::is_tty()
        && !yes
        && !prompt::confirm(
            &format!("Delete profile '{name}' and its stored credentials?"),
            false,
        )?
    {
        return Err(CliError::Cancelled);
    }
    config::delete_profile(name)?;
    style::success(format!("deleted profile '{name}'"));
    Ok(())
}

/// `TARGON_PROFILE` outranks the saved choice, so say when it hides it.
fn warn_override(name: &str) {
    if let Some(other) = config::profile_override().filter(|other| other != name) {
        style::warn(format!(
            "{} is set to '{other}' and still selects the profile in this shell",
            default::PROFILE_ENV
        ));
    }
}
