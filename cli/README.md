# Targon CLI

Command-line interface to interact with Targon workloads.

Written in Rust and distributed as a standalone binary (the CLI is no longer
shipped with the Python package).

## Build

```bash
cargo build --release
```

The binary is produced at `target/release/targon`.

## Usage

```bash
targon --help
```

The v3 API scopes workloads, projects, and SSH keys to an
organization. Authenticate, select an organization, and optionally select a
default project:

```bash
targon auth login
targon org list
targon org use acme
targon project list
targon project use proj_123
targon vm deploy --name dev --image ubuntu --resource gpu-small
```

## Authentication

A Bittensor hotkey is the account. Spend gamma at the Targon service hotkey and
every request signed by that hotkey is paid from the credit — no signup, no API
key, no linking. The CLI signs each request with `btauth/1` (sr25519 over the
method, target, body hash and a single-use nonce), naming the service hotkey as
the receiver.

```bash
# Pick a wallet from ~/.bittensor/wallets
targon auth login --wallet gamma --hotkey-name default --receiver <SERVICE_HOTKEY_SS58>

# Or paste the secret: mnemonic, 0x seed, or //URI
targon auth login --hotkey "<MNEMONIC>"

# API token (bearer)
targon auth login --api-key <TOKEN>

targon auth status
targon auth logout

targon balance
```

`targon balance` prints spendable USD: the hotkey's own credit when the
profile signs with a hotkey, the selected org's with `--org <slug>`, or every
org under a bearer token. `--json` emits the raw balance object.

A hotkey's personal organization has the hotkey's ss58 as its slug, exactly as
the address is written, and that is what `targon auth login` selects when the
profile has no organization yet. The receiver is remembered per profile; it can
also be supplied with `TARGON_SERVICE_HOTKEY`.

Credentials live in `~/.targon/credentials-<profile>` as JSON at mode 0600. A
file holding only a bare API token, as older versions wrote it, is still read
as a bearer token.

## Profiles

A profile is one login together with its organization, default projects and API
base URL. Every command acts on the current profile, and `targon auth login`
logs in to it. Keep a second identity in its own profile instead of logging in
over the first:

```bash
targon profile create hotkey      # creates it and switches to it
targon auth login --wallet gamma --receiver <SERVICE_HOTKEY_SS58>

targon profile list
targon profile use default
targon profile rename hotkey gamma
targon profile delete gamma       # not the current one
```

`targon --base-url <URL> profile create <name>` saves the base URL with the new
profile. Names use letters, digits, `-` and `_`.

`TARGON_PROFILE=<name>` selects a profile for one command or one shell without
changing the current one.

Logging in to a profile that holds a different identity asks first on a
terminal; `--yes` skips the question. If the profile had selected the old
hotkey's own organization, that selection is dropped, and so it is on
`targon auth logout`. An organization chosen with `targon org use` is kept.

## Bare metal

Bare metal servers are region-scoped and always require at least one SSH key —
there is no password path, and the keys are injected via cloud-init at deploy.

```bash
targon region
targon inventory --type bm --region aus --available
targon bm images
targon bm deploy \
  --name training-node-1 \
  --image ubuntu-24.04-noble \
  --resource bm-h100-sxm5-8x \
  --region aus \
  --ssh-key sshkey_2ac93b6f
```

Run `targon bm deploy` with no flags on a terminal to pick the region, image,
hardware class and SSH keys interactively.

Servers are workloads, so `targon workload get|state|events|delete <UID>`
applies. The BM-specific verbs live under `targon bm`:

```bash
targon bm list
targon bm reinstall wrk_123 --image rocky-9.4   # wipes every disk
targon bm power-off wrk_123                     # stays claimed and billed
targon bm power-on wrk_123
targon bm reboot wrk_123                        # out-of-band power cycle
targon workload delete wrk_123                  # release and stop billing
```

Changing the OS image, SSH keys or hostname on a running server is a reinstall —
`targon bm reinstall` is the only path, and it destroys all data on the machine.
Add `--reservation <UID>` to `bm deploy` to place the server on one of the
organization's reservations instead of on-demand capacity.

## Reservations

With an organization selected, `targon inventory` opens with a
`RESERVED FOR YOU` section for the SKUs it holds reservations on —
`2 of 6 free · ends 2027-07-01` is six reservations, two of which can still
take a workload. The same SKUs are listed again below with their on-demand
stock. A free reservation counts as stock, so `--available` keeps a SKU whose
on-demand capacity is sold out.

```bash
targon inventory --reserved              # one row per reservation
targon inventory get b300-xlarge         # the reservations on one SKU
targon vm deploy --name train-1 --image ubuntu-24.04-noble \
  --resource b300-xlarge --reservation rsv-cknpvu49ww6p
```

`--reserved` shows each reservation's UID, status, workload and end date; add
`--available` to list only the free ones. Piped, `targon inventory` carries the
counts in the `RESERVED` and `RESERVED_FREE` columns.

The interactive resource picker of `targon vm deploy` and `targon bm deploy`
lists the SKUs with a free reservation first, marked `reserved · 2 free`.
Picking one of those rows deploys on a free reservation; picking the SKU's
plain row below uses on-demand capacity. With `--reservation` and no
`--resource`, the SKU is taken from the reservation and the picker is skipped.

The organization is resolved in this order:

1. `--org <slug>` for a one-off command
2. `TARGON_ORG`
3. The organization saved by `targon org use <slug>` for the active profile

Projects are remembered separately for each organization. A command that
requires an organization prints a setup hint if none is selected.

```bash
# One-off organization override
targon --org personal workload list

# Organization administration
targon org get
targon member list
targon service-token create ci

# Personal tokens are user-scoped and do not require an organization
targon api-token list
```

Run `targon <command> --help` for all options. Use `--json` for
machine-readable output.

## License

Apache 2.0 — see [LICENSE](../LICENSE) for details.
