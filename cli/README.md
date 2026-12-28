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

Top-level commands include `auth`, `profile`, `org`, `vm`, `bm`, `workload`,
`balance`, `gamma` (`balance|service|sign`), `inventory`, and `region`.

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
# Pick a wallet from ~/.bittensor/wallets (receiver defaults to the Targon service hotkey)
targon auth login --wallet gamma --hotkey-name default

# Or paste the secret: mnemonic, 0x seed, or //URI (sr25519, the default scheme)
targon auth login --hotkey "<MNEMONIC>"

# ed25519 takes a 0x-prefixed 32-byte seed (no //URI or mnemonic derivation)
targon auth login --hotkey 0x<64_HEX_SEED> --scheme ed25519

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

The receiver (the service hotkey gamma is spent at) is resolved in this order:
`--receiver`, `TARGON_SERVICE_HOTKEY`, the profile's saved `service_hotkey`,
then the pinned default Targon service hotkey
`5ERJLYPFSqWb7pv2NF64AnGjz5dL6DmJrsQ9WjiWy7ANrsJ8`. The pinned default is
trusted as-is, without fetching `gamma.json`, when no service-document URL and
no other receiver is configured. Whenever a service document is fetched, or a
service-document URL (`--service-url`, `TARGON_SERVICE_URL`, or the profile's
`service_url`) or a different receiver is configured, the receiver is validated
against that document's `publishers` — a configured receiver must be listed,
an unset receiver adopts the document's sole publisher, a multi-publisher
document uses the pinned default when it is listed (otherwise the command
errors and lists the candidates), and a mismatch is an error. This validation
runs for every signed command: `targon balance`, `whoami`, `org`, `workload`,
`vm` and the rest validate the credential's receiver before signing whenever
that receiver is not the pinned default or a service-document URL is
configured. An explicit `--service-url` also stores the URL on the profile;
`targon gamma service --use` saves the URL, the profile's `service_hotkey`, and
the stored credential's receiver together so every command signs with the same
receiver.

### Wallets

`targon auth login --wallet <name>` (or `--wallet-path <DIR>`, or
`TARGON_WALLET_PATH`) reads `~/.bittensor/wallets/<wallet>/hotkeys/<hotkey>`
without copying the secret. `targon auth status` reports the scheme for `Uri`
secrets without loading the key, and prints `unknown (<reason>)` for a wallet
file that cannot be loaded rather than failing. The signing scheme comes from the file's
`cryptoType` (`0` ed25519, `1` sr25519; a numeric string is accepted too) or
`signingScheme` (`sr25519` / `ed25519`); the secret comes from `secretPhrase`
(Substrate BIP-39 derivation), `secretSeed`, or an ed25519 `privateKey`, and
`ss58Address` is cross-checked against the derived key. ECDSA (`2`), hashed
(`4`, `6`) and post-quantum (`7`–`13`) keys are rejected with an explicit
error, as are encrypted wallet files.

## Gamma payments (`btauth/1`)

Gamma is Targon's USD-denominated credit on Bittensor subnet 4 (`1 gamma =
$1`), paid to the service hotkey. The CLI signs requests with `btauth/1`,
reads the service document and balance, and maps HTTP 402/401 to typed
errors with distinct exit codes. It never touches the chain: minting and
spending gamma are `btcli` operations (below).

Defaults, each overridable:

- Service document: `https://targon.com/bittensor/gamma.json` (`--service-url`,
  `TARGON_SERVICE_URL`, or a profile saved with `targon gamma service --use`)
- Service hotkey (netuid 4, the `btauth/1` receiver):
  `5ERJLYPFSqWb7pv2NF64AnGjz5dL6DmJrsQ9WjiWy7ANrsJ8` (`--receiver`,
  `TARGON_SERVICE_HOTKEY`, or the profile's `service_hotkey`)
- Balance URL: the gamma payment's `balance` field in the service document
  (currently `https://api.targon.com/tha/v3/me/balance`)

```bash
# Inspect and validate the service document; --use saves the URL, the
# profile's service_hotkey, and the stored credential's receiver
targon gamma service
targon gamma service --url https://targon.com/bittensor/gamma.json --use

# Spendable USD balance for a hotkey (unsigned when no hotkey is logged in)
targon gamma balance
targon gamma balance --hotkey 5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY
targon gamma balance --balance-url https://api.targon.com/tha/v3/me/balance --json

# Build a btauth/1 signed request without sending it
targon gamma sign --method POST --target '/generate?stream=false' \
  --body '{"prompt": "hello"}' --json
```

- `targon gamma balance` fetches the service document (`--service-url`,
  `TARGON_SERVICE_URL`, the profile's `service_url`, else
  `https://targon.com/bittensor/gamma.json`), validates its `btauth/1` gamma
  payment (8 MiB document cap), resolves the receiver against `publishers` and
  reads the payment's `balance` URL. With `--balance-url` the document is not
  fetched unless a receiver other than the pinned default or a service-document
  URL is configured. Existing query parameters on the balance URL are preserved
  and `hotkey=<ss58>` is appended. Without a hotkey login the request is
  unauthenticated; with one it is signed with the resolved receiver and sends
  no `Authorization` header, except that `--hotkey <other>` while signed in as
  a different hotkey queries that hotkey's public balance unsigned (a signed
  request must use the signer as the hotkey). Every USD field (`credited_usd`,
  `used_usd`, `remaining_usd`) is optional and only printed when present;
  unknown fields pass through `--json`.
- `targon gamma service` fetches the document over HTTPS (plain HTTP is only
  allowed on loopback for local mock servers), resolves relative URLs against
  the document URL, validates the gamma payment (`"signature": "btauth/1"`,
  a `balance` URL, at least one valid publisher) and resolves the receiver
  against `publishers`. Unknown fields, services and payment types are kept.
- `targon gamma sign` requires a hotkey credential and prints the eight-line
  payload, the `0x`-prefixed lowercase hex signature and the
  `X-Bittensor-*` headers. It signs locally with the pinned default receiver
  when no service-document URL or other receiver is configured; otherwise it
  fetches the configured (or default) service document and validates the
  receiver against `publishers` first. To reproduce the golden vectors from
  `../fixtures/gamma/btauth-v1.json` offline, point `TARGON_SERVICE_URL` at a
  local document whose `publishers` lists the vector's receiver hotkey (the
  golden vectors use `//Bob`, `5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty`,
  so start from `../fixtures/gamma/service-document.json` and set that
  publisher; plain HTTP is accepted on loopback, as used by tests). `--body`
  accepts literal text, `@FILE` or `@-` (stdin);
  `--nonce <UNIX_NANOS>` pins the nonce; `--json` prints
  `{method, target, body_sha256, scheme, nonce, sender, receiver, payload,
  signature, headers}`. `../fixtures/gamma/service-document-other-publisher.json`
  lists `//Alice` (`5GrwvaEF…KutQY`) as its publisher for custom-receiver
  examples.

### Signed requests

The signature covers the UTF-8 bytes of eight `\n`-joined lines with no
trailing newline:

```
btauth/1
<scheme: sr25519 | ed25519>
<uppercase HTTP method>
<percent-encoded path + ?query exactly as sent>
<sha256 of the raw body bytes, lowercase hex>
<nonce: unix nanoseconds, decimal>
<sender hotkey ss58>
<receiver hotkey ss58, or "-" if unbound>
```

Headers: `X-Bittensor-Version: 1`, `X-Bittensor-Hotkey`,
`X-Bittensor-Receiver`, `X-Bittensor-Nonce`, `X-Bittensor-Signature`
(`0x` + 128 lowercase hex digits), and `X-Bittensor-Crypto: ed25519` for
ed25519 only — omitted for sr25519. sr25519 signs with the Substrate signing
context; ed25519 is plain RFC 8032 (deterministic).

Targon's live API currently accepts **sr25519 only** and rejects ed25519 and
unknown schemes with `401 INVALID_SIGNATURE_HEADERS`; ed25519 signing and
verification exist for protocol conformance. In hotkey mode:

- `Authorization` is never sent.
- A bearer API token (`TARGON_API_KEY` or a stored token) is only sent to the
  configured API base origin; an absolute URL on another host (for example a
  service document's balance URL) never receives it. Bearer requests are never
  retried (the pre-btauth behaviour).
- Service documents are fetched unsigned, with redirects disabled (a 3xx is an
  error), and must be https or loopback http.
- The signed target is the wire path plus query, and the body hash is computed
  from the bytes actually sent.
- Every attempt, including a retry, gets a fresh nonce. Only hotkey-signed
  `GET`/`HEAD` are retried (429/500/502/503/504, at most 2 retries);
  `POST`/`PUT`/`PATCH`/`DELETE` and 401/402/403 are never retried.
- Redirects are not followed: a signed 3xx is reported as an error.
- The default organization for hotkey-scoped commands is the signer's ss58
  address (pending backend confirmation), overridable with `--org` or
  `TARGON_ORG`.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | Other API or I/O error |
| 2 | Configuration or credential error, bad service document, not interactive |
| 3 | Not authenticated, or HTTP 401/403 (the server's `reason` is preserved) |
| 4 | HTTP 404 |
| 5 | HTTP 402 insufficient balance (the error names the reason and `targon gamma balance`) |
| 130 | Cancelled |

With `--json`, errors print `{"error": "...", "exit_code": N}` on stderr.

### Chain steps with `btcli`

Gamma lives in per-hotkey deposits owned by a coldkey. Mint or spend gamma
with `btcli` (the CLI itself never calls the chain); then log the hotkey in
with `targon auth login --wallet <WALLET> --hotkey-name <HOTKEY>`:

```bash
# Create a spending hotkey, or use an existing one (never a staking hotkey or coldkey)
btcli wallet new-hotkey -H <HOTKEY_NAME>

# Mint gamma on SN4 by burning alpha bought with TAO ($1 per gamma)
btcli gamma mint --netuid 4 --hotkey <HOTKEY_NAME> --amount-tao 10

# Or deposit existing gamma from your coldkey's SN4 balance into the deposit
btcli gamma deposit --netuid 4 --hotkey <HOTKEY_NAME> --all

# Spend gamma at Targon's SN4 service hotkey. The first spend creates the
# hotkey's Targon account and credits it $1 per gamma; later spends add to it.
btcli gamma spend --netuid 4 \
  --service-hotkey 5ERJLYPFSqWb7pv2NF64AnGjz5dL6DmJrsQ9WjiWy7ANrsJ8 \
  --amount-gamma 5 -H <HOTKEY_NAME>

# Inspect the service and the deposit
btcli query services --netuid 4
btcli service show --netuid 4 --service-hotkey 5ERJLYPFSqWb7pv2NF64AnGjz5dL6DmJrsQ9WjiWy7ANrsJ8
btcli gamma list
btcli gamma show --netuid 4 --hotkey <HOTKEY_NAME>
```

Spends are fee-free and must be at least 0.1 gamma unless the spend empties
the deposit; gamma cannot be converted back into alpha or TAO. Credits belong
to the hotkey's own Targon account, not to an existing organization. A deposit
is controlled by the hotkey's coldkey, which can cap daily spending with
`btcli gamma set-cap --netuid 4 --hotkey <HOTKEY_NAME> --daily-spend-cap-gamma 20`.

Shared, language-neutral test vectors for `btauth/1` and the service document
live in [`fixtures/gamma`](../fixtures/gamma/README.md).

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
