# Targon Go SDK

Go SDK to interact with Targon workloads.

## Installation

```bash
go get github.com/manifold-inc/targon-sdk/libs/go/v4@v4.0.0
```

## Quickstart

```go
package main

import (
	"context"
	"fmt"
	"log"

	targon "github.com/manifold-inc/targon-sdk/libs/go/v4"
)

func main() {
	client, err := targon.NewFromEnv()
	if err != nil {
		log.Fatal(err)
	}
	defer client.Close()

	ctx := context.Background()
	vm, err := client.VMs.Create(ctx, targon.VMCreateParams{
		Name:         "my-vm",
		Image:        "ubuntu-24.04",
		ResourceName: targon.H100Small,
		SSHKeys:      []string{"ssh-key-uid"},
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("created VM", vm.UID)
}
```

`VMs.Create`, `BareMetal.Create`, and `Sandboxes.Create` register, deploy, and
optionally wait for a typed workload. `Workloads` remains the common service
for operations every workload type supports: get, list, state, events,
`WaitUntilReady`, `Verify`, SSH key attach/detach, and delete.
`WaitUntilReady` fails only on `error`, `suspended`, and `deleted`; `stopped`
and `frozen` can still transition, so it keeps waiting. `SSHKeys` entries must
be non-empty SSH key UIDs; blank entries fail validation before any request and
surrounding whitespace is trimmed.

The Go SDK uses the v3 organization-scoped API. Set credentials and an
organization directly:

```go
client, err := targon.New(targon.Config{
	APIKey: "...",
	Org:    "acme",
})
```

or resolve them from the environment and the active Targon CLI profile:

```bash
export TARGON_API_KEY="..."
export TARGON_ORG="acme"
```

Organization precedence is:

1. `Config.Org` or `Client.ForOrg("acme")`
2. `TARGON_ORG`
3. The active profile selected with `targon org use <slug>`

User-scoped services do not require an organization:

- `Orgs` for organization discovery and management
- `APITokens` for personal API tokens
- `Inventory` for available capacity

Typed workloads (`VMs`, `BareMetal`, and `Sandboxes`), projects, SSH keys,
members, service tokens, wallet, and credits are organization-bound. Use
`ForOrg` to create an organization-bound view without mutating the original
client:

```go
orgs, err := client.Orgs.List(ctx, targon.Page{})
if err != nil {
	log.Fatal(err)
}
fmt.Println("organizations", len(orgs.Items))

acme, err := client.ForOrg("acme")
if err != nil {
	log.Fatal(err)
}
members, err := acme.Members.List(ctx, "", "", targon.Page{})
if err != nil {
	log.Fatal(err)
}
credits, err := acme.Credits.Get(ctx)
if err != nil {
	log.Fatal(err)
}
fmt.Println("members", len(members.Items), "credits", credits)
```

## Typed workloads

Use the typed service that matches the compute you are creating:

```go
vm, err := client.VMs.Create(ctx, targon.VMCreateParams{
	Name:         "my-vm",
	Image:        "ubuntu-24.04", // see client.VMs.Images
	ResourceName: targon.H100Small,
	VMConfig:     &targon.VMConfigInput{Hostname: "my-vm"},
	SSHKeys:      []string{"ssh-key-uid"},
	// Ports are TCP/UDP only, unique per port/protocol, and 22 is reserved for SSH.
	Ports: []targon.PortConfig{{Port: 8080, Protocol: "TCP"}},
})

// Bare Metal capacity is regional; pick an available resource and region.
items, err := client.Inventory.List(ctx, targon.InventoryListParams{
	Type: "bm", Region: os.Getenv("TARGON_REGION"),
})
if err != nil {
	return err
}
var capacity *targon.Inventory
for i := range items {
	if items[i].Available > 0 && items[i].Region != nil {
		capacity = &items[i]
		break
	}
}
if capacity == nil {
	return errors.New("no Bare Metal inventory available")
}

metal, err := client.BareMetal.Create(ctx, targon.BareMetalCreateParams{
	Name:         "gpu-host",
	Image:        "ubuntu-24.04", // see client.BareMetal.Images
	ResourceName: capacity.Name,
	Region:       capacity.Region.UID,
	BMConfig:     &targon.BMConfigInput{Hostname: "gpu-host"},
	SSHKeys:      []string{"ssh-key-uid"},
})
```

VM registration accepts an optional `VMConfig.Hostname`; there is no VM
password. Bare Metal hostnames are sent as `bm_config.hostname`. Both accept an
optional `ReservationUID`. `BareMetal.Create` and `BareMetal.Deploy` wait up to
`targon.DefaultBareMetalWaitTimeout` (30 minutes) unless `WaitOptions.Timeout`
is set; VM and Sandbox waits default to 5 minutes.

Typed operations follow backend support:

| Service | Operations |
| --- | --- |
| `VMs` | `Register`, `Deploy`, `Create`, `Get`, `Update`, `Reboot`, `Logs`, `StreamLogs`, `Images` |
| `BareMetal` | `Register`, `Deploy`, `Create`, `Get`, `Reboot`, `PowerOn`, `PowerOff`, `Reinstall`, `Images` |
| `Workloads` | `Get`, `List`, `Delete`, `GetState`, `GetEvents`, `WaitUntilReady`, `Verify`, `AttachSSHKey`, `DetachSSHKey` |

`Inventory.List` accepts `Type` (`vm` or `bm`), `GPU`, and `Region`.
Deprecated `rental`, `storage`, and `serverless` types fail validation.

Common workload responses mirror the API: `ReservationUID`, `CreatedBy`, and
type-specific `VMConfig{Hostname}` or `BMConfig{Region, Hostname}`. There are no
top-level `Region` or `Hostname` fields.

### Migrating from v3

| v3 | v4 |
| --- | --- |
| `Workloads.Create` + `Workloads.Deploy` | `VMs.Create` or `BareMetal.Create` |
| `Workloads.Create` with type `SANDBOX` | `Sandboxes.Create` |
| `VMConfig{Password}` | removed; use SSH keys and optional `VMConfigInput{Hostname}` |
| `Workloads.GetLogs` / `StreamLogs` | `VMs.Logs` / `VMs.StreamLogs` (logs are VM-only) |
| `Workloads.VMImages` | `VMs.Images`; Bare Metal uses `BareMetal.Images` |
| `Workloads.Reboot` | `VMs.Reboot` or `BareMetal.Reboot` |
| `Workloads.WaitUntilReady(ctx, uid, timeout, interval)` | `Workloads.WaitUntilReady(ctx, uid, WaitOptions{...})` |
| `Inventory.List(ctx, type, gpu)` | `Inventory.List(ctx, InventoryListParams{...})` |
| `Workloads.Update`, `Suspend`, `Exec`, `ExecStream` | removed; Sandbox exec lives on `Sandboxes` |
| Rental, Volumes, `AttachVolume`, `DetachVolume` | removed; no current API equivalent |

## Sandboxes

Sandbox creation requires a fetched, ready template resource. The template
resource remains bound to its client and can create sandboxes directly:

```go
template, err := client.Sandboxes.Templates.Get(ctx, "sbt-example")
if err != nil {
	log.Fatal(err)
}

sandbox, err := template.CreateSandbox(ctx, targon.SandboxCreateParams{
	Name: "dev-box",
})
if err != nil {
	log.Fatal(err)
}
fmt.Println("created sandbox", sandbox.UID)
```

Template resources returned by `List`, `Get`, `Update`, and sandbox `Publish`
support `Refresh`, `Update`, `Delete`, and `CreateSandbox`:

```go
description := "Base image for development sandboxes"
template, err = template.Update(ctx, targon.UpdateSandboxTemplateParams{
	Description: &description,
})
if err != nil {
	log.Fatal(err)
}
```

## Gamma payments (`btauth/1`)

Targon's subnet 4 service accepts **gamma**, a USD-denominated credit paid to
the service's hotkey (`1 gamma = $1`). The SDK supports gamma payments over
HTTP: sign requests with a Bittensor hotkey using `btauth/1`, read the service
document and hotkey balance, and map HTTP 402/401 to typed errors. No SDK call
moves gamma or TAO; minting, depositing, and spending are `btcli` chain
operations (below).

Defaults (overridable via `Config` fields, options, or environment variables):

| Setting | Default | Env var |
| --- | --- | --- |
| Service document | `https://targon.com/bittensor/gamma.json` | `TARGON_SERVICE_DOCUMENT_URL` |
| Service hotkey / receiver | `5ERJLYPFSqWb7pv2NF64AnGjz5dL6DmJrsQ9WjiWy7ANrsJ8` | `TARGON_SERVICE_HOTKEY` (or `TARGON_RECEIVER`) |
| Balance URL | the gamma payment's `balance` field in the document | `TARGON_BALANCE_URL` |
| Hotkey URI | — | `TARGON_HOTKEY`, `TARGON_HOTKEY_SCHEME` |
| Wallet | `~/.bittensor/wallets` | `TARGON_WALLET`, `TARGON_WALLET_PATH` |
| Keyfile | — | `TARGON_HOTKEY_FILE` |

### Hotkey mode

Configure a hotkey instead of an API key. Hotkey-only clients sign API
requests with `btauth/1` by default (no opt-in flag) and omit `Authorization`
(service-document fetches stay unsigned):

```go
client, err := targon.New(targon.Config{}, targon.WithHotkeyURI("//Alice"))
// or: WithWallet("mywallet/myhotkey"), WithWalletPath(dir), WithHotkeyFile(path),
// WithKeypair(kp), WithSigner(s), WithHotkeyScheme(targon.SchemeEd25519).

doc, err := client.Gamma.ServiceDocument(ctx)
balance, err := client.Gamma.Balance(ctx)
other, err := client.Gamma.BalanceFor(ctx, "5FHneW...") // unsigned when not the signer
err = client.Gamma.DoSigned(ctx, http.MethodPost, "/tha/v3/orgs/acme/workloads", nil, body, &out)
```

- **Signer sources:** `//Alice`/`//Bob` dev URIs (tests only), a Substrate
  mnemonic (optionally with a `///password` junction), a `0x`-prefixed
  sr25519 mini-secret or ed25519 32-byte seed, a btcli hotkey JSON keyfile
  (`secretSeed`/`secretPhrase`/`privateKey`, verified against `ss58Address`),
  or a wallet under `~/.bittensor/wallets/<wallet>/hotkeys/<hotkey>`.
- **Schemes:** `sr25519` is the default and the only scheme Targon's live API
  accepts today; `//URI` junctions use go-schnorrkel's HDKD derivation
  (`DeriveKeyHard`/`DeriveKeySimple`). `ed25519` signing is implemented for
  protocol conformance and the shared golden vector; `ed25519` keys must come
  from a `0x` seed or mnemonic (Substrate `//URI` junction derivation is not
  supported for ed25519 in Go). Hashed (`cryptoType` 4/6, `hashed`,
  `hashed-ed25519`) and post-quantum keys are rejected with a clear error.
- **Encrypted keyfiles** (`$NACL`, `$ANSIBLE_VAULT`, `gAAAAA…`) are not
  supported; decrypt them with `btcli` or pass the seed/phrase directly.
- **Hotkey-only org:** when `Org` is empty, the default org slug is the
  signer's ss58 address as-is (overridable; pending backend confirmation).
- **Auth precedence:** an API key always takes precedence for regular API
  calls when both an API key and a hotkey are configured (hotkey mode requires
  no API key); `Gamma.DoSigned`/`Balance` always sign with the hotkey signer,
  and signed requests never carry `Authorization`. When only a hotkey is
  configured, requests are signed by default without an opt-in flag.
- **Bearer origin guard:** the API key is only sent as `Authorization: Bearer
  …` to the configured `BaseURL` origin (scheme, host, and port). Requests to
  any other origin — including a `BalanceURL` or balance URL taken from the
  service document, a service-document host, or a cross-origin redirect target
  — never receive `Authorization`.
- **Receiver:** by default the SDK trusts the pinned Targon receiver
  `5ERJLYPFSqWb7pv2NF64AnGjz5dL6DmJrsQ9WjiWy7ANrsJ8` without fetching
  `gamma.json`. This applies to every signed request: regular API calls from a
  hotkey-only client, `Gamma.DoSigned`/`Balance`, and signed WebSocket
  upgrades. Whenever the service document is fetched or already cached, or a
  custom service-document URL or receiver is configured, the receiver is
  validated against the document's `publishers` before signing: an explicit
  receiver must be listed; an unset receiver adopts the document's sole
  publisher and returns a `ConfigError` if the document lists zero or multiple
  publishers. `BalanceFor` only signs when the requested hotkey matches the
  signer; other hotkeys are fetched unsigned.
- **Errors:** HTTP 402 maps to `*InsufficientBalanceError`
  (`errors.Is(err, targon.ErrInsufficientBalance)`,
  `targon.IsInsufficientBalance(err)`); 401 maps to `*AuthenticationError`
  preserving `Reason` (`INVALID_SIGNATURE_HEADERS`, `STALE_SIGNATURE`,
  `UNAUTHORIZED`); 403 → `*AuthorizationError`; 413 → `*PayloadTooLargeError`.
- **Retries and redirects:** signed `GET`/`HEAD` retries re-sign with a fresh
  nonce; signed `POST`/`PUT`/`PATCH`/`DELETE` are never auto-retried (a
  re-signed paid call is not rejected as a replay and could double-charge).
  Signed requests (hotkey-mode regular calls, `Gamma.DoSigned`/`Balance`, and
  signed WebSocket upgrades) do not follow redirects; a 3xx surfaces as an
  `*APIError` on every signed path. API-key mode keeps Go's default redirect
  behavior. On 503 `AUTH_UNAVAILABLE`, retry at the application level with a
  fresh signature.
- **WebSocket (experimental):** `ConnectTerminalOptions{Signed: true}` signs
  the terminal WebSocket upgrade request with `btauth/1`. The Targon backend
  has not confirmed `btauth/1` on WebSocket upgrades.

The wire format is eight `\n`-joined lines with no trailing newline:
`btauth/1`, scheme (`sr25519`/`ed25519`), uppercase method, percent-encoded
path + query as sent, lowercase hex SHA-256 of the raw body bytes, unix-ns
nonce, sender ss58, receiver ss58 (`-` if unbound). `X-Bittensor-Crypto` is
omitted for `sr25519` and sent as `ed25519` otherwise; the signature header is
`0x` + lowercase hex. Never sign `<Bytes>…</Bytes>`-wrapped payloads.

### Chain steps with `btcli`

Gamma lives in per-hotkey deposits owned by a coldkey. Use a dedicated hotkey
for spending (never a staking hotkey or a coldkey). Minting requires gamma to
be enabled on the subnet and network-wide.

```bash
btcli wallet new-hotkey -H <HOTKEY_NAME>

# Mint gamma on SN4 by burning alpha bought with TAO ($1 per gamma).
btcli gamma mint --netuid 4 --hotkey <HOTKEY_NAME> --amount-tao 10

# Or deposit existing gamma from your coldkey's SN4 balance.
btcli gamma deposit --netuid 4 --hotkey <HOTKEY_NAME> --all

# Spend gamma at Targon's SN4 service hotkey.
btcli gamma spend --netuid 4 \
  --service-hotkey 5ERJLYPFSqWb7pv2NF64AnGjz5dL6DmJrsQ9WjiWy7ANrsJ8 \
  --amount-gamma 5 -H <HOTKEY_NAME>
```

Gamma cannot be converted back into alpha or TAO. Shared test vectors live in
[fixtures/gamma](../../fixtures/gamma/README.md).

## Development

```bash
make test
make lint
```

## License

Apache 2.0 — see [LICENSE](../../LICENSE) for details.
