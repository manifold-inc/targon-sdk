use std::process::ExitCode;
use std::sync::Arc;

use clap::error::ErrorKind;
use clap::{CommandFactory, Parser};
use clap_complete::generate;

use targon_cli::auth::Auth;
use targon_cli::cli::{Cli, Commands};
use targon_cli::client::Client;
use targon_cli::commands::gamma::GammaCommands;
use targon_cli::commands::{self, Context};
use targon_cli::config;
use targon_cli::error::{CliError, Result};
use targon_cli::output::{style, OutputFormat};

#[tokio::main]
async fn main() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(e) => return handle_parse_error(e),
    };
    let json = cli.json;
    match run(cli).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            report_error(&e, json);
            ExitCode::from(e.exit_code())
        }
    }
}

/// Human mode: red `✗ fact` line, then dim `→` recovery hints (any extra
/// lines in the error message). JSON mode: a JSON object on stderr.
fn report_error(e: &CliError, json: bool) {
    if json {
        let payload = serde_json::json!({
            "error": e.to_string(),
            "exit_code": e.exit_code(),
        });
        eprintln!("{payload}");
        return;
    }
    let message = e.to_string();
    let mut lines = message.lines();
    if let Some(fact) = lines.next() {
        style::error(fact);
    }
    for hint in lines {
        style::hint(hint);
    }
}

fn handle_parse_error(e: clap::Error) -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let family = args.first().map(String::as_str);
    if e.kind() == ErrorKind::InvalidSubcommand && matches!(family, Some("vm") | Some("bm")) {
        let verb = args.get(1).cloned().unwrap_or_default();
        let uid = args
            .get(2)
            .map(|u| format!(" {u}"))
            .unwrap_or_else(|| " <uid>".to_string());
        let noun = if family == Some("bm") {
            "Bare metal servers"
        } else {
            "VMs"
        };
        style::error(format!("unrecognized subcommand '{verb}'"));
        style::hint(format!(
            "{noun} are managed as workloads: targon workload {verb}{uid}"
        ));
        return ExitCode::from(2);
    }
    e.exit()
}

async fn run(cli: Cli) -> Result<()> {
    let format = if cli.json {
        OutputFormat::Json
    } else {
        OutputFormat::Human
    };

    match &cli.command {
        Commands::Auth(cmd) => {
            return commands::auth::handle(cmd, cli.base_url.as_deref(), cli.org.as_deref()).await;
        }
        Commands::Profile(cmd) => {
            return commands::profile::handle(cmd, cli.base_url.as_deref(), cli.json);
        }
        Commands::Completion { shell } => {
            generate(
                *shell,
                &mut Cli::command(),
                "targon",
                &mut std::io::stdout(),
            );
            return Ok(());
        }
        _ => {}
    }

    let requires_auth = !matches!(
        cli.command,
        Commands::Version
            | Commands::Inventory(_)
            | Commands::Region
            | Commands::Gamma(GammaCommands::Service { .. })
            | Commands::Gamma(GammaCommands::Balance { .. })
    );
    let resolved = config::resolve(cli.base_url.as_deref(), cli.org.as_deref())?;
    let mut auth = match resolved.credential {
        Some(credential) => Some(Auth::from_stored(credential)?),
        None => None,
    };
    if requires_auth && auth.is_none() {
        return Err(CliError::NotAuthenticated);
    }
    // Every signed command validates its btauth/1 receiver: the pinned default
    // is trusted without a fetch, while a configured service-document URL or
    // any other receiver must be listed in the document's publishers. Gamma
    // commands resolve and validate their own receiver.
    if !matches!(cli.command, Commands::Gamma(_)) {
        if let Some(Auth::Hotkey(signer)) = &auth {
            let receiver =
                commands::gamma::resolve_receiver(&resolved.profile, Some(signer.receiver()), None)
                    .await?;
            if receiver != signer.receiver() {
                auth = Some(Auth::Hotkey(Arc::new(signer.with_receiver(receiver))));
            }
        }
    }

    let client = Client::builder()
        .auth(auth)
        .base_url(resolved.base_url.clone())
        .build()?;
    let ctx = Context::new(
        client,
        format,
        resolved.profile,
        resolved.base_url,
        resolved.org,
        resolved.project,
    );

    match &cli.command {
        Commands::Auth(_) | Commands::Profile(_) | Commands::Completion { .. } => {
            unreachable!("handled above")
        }
        Commands::Workload(cmd) => commands::workload::handle(&ctx, cmd).await,
        Commands::Org(cmd) => commands::org::handle(&ctx, cmd).await,
        Commands::Member(cmd) => commands::member::handle(&ctx, cmd).await,
        Commands::ApiToken(cmd) => commands::api_token::handle(&ctx, cmd).await,
        Commands::ServiceToken(cmd) => commands::service_token::handle(&ctx, cmd).await,
        Commands::Vm(cmd) => commands::vm::handle(&ctx, cmd).await,
        Commands::Bm(cmd) => commands::bm::handle(&ctx, cmd).await,
        Commands::SshKey(cmd) => commands::ssh_key::handle(&ctx, cmd).await,
        Commands::Project(cmd) => commands::project::handle(&ctx, cmd).await,
        Commands::Inventory(cmd) => commands::inventory::handle(&ctx, cmd).await,
        Commands::Region => commands::region::handle(&ctx).await,
        Commands::Balance => commands::balance::handle(&ctx).await,
        Commands::Gamma(cmd) => commands::gamma::handle(&ctx, cmd).await,
        Commands::Whoami => commands::whoami::handle(&ctx).await,
        Commands::Version => commands::version::handle(&ctx).await,
    }
}
