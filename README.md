<h1 align="center">
  <img src="https://targon.com/targon-logo.svg" alt="Targon" width="32" style="vertical-align: bottom;">
  Targon SDK
</h1>

<p align="center">
  <strong>Build and deploy on GPUs — in seconds, not hours.</strong>
</p>

<p align="center">
  | <a href="#install-the-cli"><b>Install</b></a> |
  <a href="https://github.com/manifold-inc/targon-sdk/tree/main/examples"><b>Examples</b></a> |
  <a href="https://docs.targon.com"><b>Documentation</b></a> |
</p>

<p align="center">
  <a href="https://github.com/manifold-inc/homebrew-tap"><img alt="Homebrew" src="https://img.shields.io/badge/homebrew-targon-orange"></a>
  <a href="https://docs.targon.com"><img alt="Docs" src="https://img.shields.io/badge/docs-targon.com-56D4DD"></a>
  <a href="https://pypi.org/project/targon-sdk/"><img alt="PyPI" src="https://img.shields.io/pypi/v/targon-sdk"></a>
  <a href="https://crates.io/crates/targon-sdk"><img alt="crates.io" src="https://img.shields.io/crates/v/targon-sdk"></a>
  <a href="https://www.npmjs.com/package/@targon/sdk"><img alt="npm" src="https://img.shields.io/npm/v/@targon/sdk"></a>
  <a href="https://pkg.go.dev/github.com/manifold-inc/targon-sdk/libs/go/v4"><img alt="Go Reference" src="https://pkg.go.dev/badge/github.com/manifold-inc/targon-sdk/libs/go/v4.svg"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-blue"></a>
</p>

## Install the CLI
```bash
brew tap manifold-inc/tap
brew install targon
```
```bash
targon --version
targon auth login
```
Build from source:
```bash
make cli
```

## SDK v4

The v4 release exposes typed VM, Bare Metal, and Sandbox APIs. Go and
Python provide all three typed workload services; TypeScript provides the
Sandbox API.

Package sources:

- [Go](libs/go)
- [Python](libs/python)
- [TypeScript](libs/typescript)

In Go and Python, `Create` is the default operation: it registers, deploys,
and optionally waits for a typed workload. Advanced Go and Python callers can
use separate `Register` and `Deploy` operations. The common Workloads service
in Go and Python keeps operations every workload type supports: list, get,
state, events, delete, wait-until-ready, image digest verification, and SSH
key attach/detach. VM logs and VM images live on the VM service; Bare Metal
images, power, and reinstall live on the Bare Metal service. VMs are created
with SSH keys and an optional hostname; there is no VM password.

TypeScript currently exposes Sandbox only. It does not expose VM, Bare Metal,
the common Workloads service, or separate `Register`/`Deploy` operations.

Migrate generic VM or Bare Metal creation to `VMs.Create` in Go /
`client.vms.create()` in Python or `BareMetal.Create` in Go /
`client.bare_metal.create()` in Python. Migrate Sandbox creation to
`Sandboxes.Create`, `client.sandboxes.create()`, or
`client.sandboxes.create()` in TypeScript.

Organization discovery/management, personal API tokens, and inventory are
user-scoped and organization-optional. Typed workloads, projects, SSH keys,
members, service tokens, wallet, and credits are organization-bound; use
`ForOrg` in Go or `for_org` in Python to create an organization-bound client
view.

Rental and Volume APIs are unavailable in v4 and have no current replacement.

See the package README in each directory, the
[sandbox cookbook](cookbook/README.md), and the
[public Sandbox SDK documentation](https://docs.targon.com/sdk/sandboxes) for
installation and usage. The cookbook is the place to copy programmatic
create, exec, file, freeze, fork, and teardown flows.

Release maintainers should follow [RELEASING.md](RELEASING.md) for package
checks, GitHub environment secrets, component tags, and registry publication.

## Gamma payments

Targon's subnet 4 service accepts **gamma**, a USD-denominated credit paid to
the service's hotkey (`1 gamma = $1`). The SDKs support gamma payments over
HTTP: sign API requests with a Bittensor hotkey using `btauth/1`, read the
service document and your balance, and map HTTP 402/401 to typed errors. No
SDK call moves gamma or TAO; minting, depositing, and spending gamma are
`btcli` chain operations (below).

Defaults (overridable):

- Service document: `https://targon.com/bittensor/gamma.json`
- Service hotkey (netuid 4): `5ERJLYPFSqWb7pv2NF64AnGjz5dL6DmJrsQ9WjiWy7ANrsJ8`
- Balance URL: the gamma payment's `balance` field in the document (currently
  `https://api.targon.com/tha/v3/me/balance`)

### Signed requests (`btauth/1`)

A signed request carries `X-Bittensor-Version: 1`, `X-Bittensor-Hotkey`,
`X-Bittensor-Receiver`, `X-Bittensor-Nonce` (unix nanoseconds), and
`X-Bittensor-Signature` (`0x` + lowercase hex). `X-Bittensor-Crypto` is sent
for `ed25519` and omitted for `sr25519`. The signature covers eight
newline-joined lines with no trailing newline:

```
btauth/1
<scheme>
<uppercase HTTP method>
<percent-encoded path + ?query as sent>
<sha256 of raw body bytes, lowercase hex>
<nonce, decimal>
<sender hotkey ss58>
<receiver hotkey ss58, or "-" if unbound>
```

Sign a fresh nonce for every attempt, including retries; never resend an
already-signed request at the transport layer. Signed requests do not follow
redirects. The receiver must be listed in the service document's `publishers`
and defaults to Targon's service hotkey. In hotkey mode the SDK omits
`Authorization`, and the default organization for hotkey-scoped calls is the
signer's ss58 address (pending backend confirmation, overridable).

The Python, TypeScript, and Go SDKs add `btauth/1` signing (sr25519 by default;
ed25519 signing/verification for protocol conformance), btcli wallet keyfile
loading that rejects hashed and post-quantum keys with a clear error, service
document parsing/validation, balance reads, and typed insufficient-balance
(402) and authentication (401, preserving the server's `reason`) errors. See
each package README for its API:

- [Python](libs/python)
- [TypeScript](libs/typescript)
- [Go](libs/go)
- [CLI](cli)

Targon's live API currently accepts sr25519 signatures only; it rejects
ed25519 and unknown schemes with `401 INVALID_SIGNATURE_HEADERS`.

### Chain steps with `btcli`

Gamma lives in per-hotkey deposits owned by a coldkey. Use a dedicated hotkey
for spending (never a staking hotkey or a coldkey); the hotkey signs service
requests, and the coldkey controls the deposit and its daily spend cap. Minting
requires gamma to be enabled on the subnet and network-wide.

```bash
# Create a hotkey for spending (or use an existing one).
btcli wallet new-hotkey -H <HOTKEY_NAME>

# Mint gamma on SN4 by burning alpha bought with TAO ($1 per gamma).
btcli gamma mint --netuid 4 --hotkey <HOTKEY_NAME> --amount-tao 10

# Or deposit existing gamma from your coldkey's SN4 balance into the deposit.
btcli gamma deposit --netuid 4 --hotkey <HOTKEY_NAME> --amount-gamma 5

# Spend gamma at Targon's SN4 service hotkey. The first spend creates the
# hotkey's Targon account and credits it $1 per gamma (usually within a couple
# of minutes); later spends add to the same account.
btcli gamma spend --netuid 4 \
  --service-hotkey 5ERJLYPFSqWb7pv2NF64AnGjz5dL6DmJrsQ9WjiWy7ANrsJ8 \
  --amount-gamma 5 -H <HOTKEY_NAME>
```

Moves, deposits, and spends are at least 0.1 gamma unless a spend empties the
deposit; a spend is fee-free. Gamma cannot be converted back into alpha or TAO.
Inspect deposits with `btcli gamma list` and `btcli gamma show --netuid 4
--hotkey <HOTKEY_NAME>`, and validate a service document with `btcli service
show --document https://targon.com/bittensor/gamma.json --netuid 4
--service-hotkey <HOTKEY>`. Credits belong to the hotkey's own Targon account,
not to an existing organization. See the [Targon gamma guide](https://docs.targon.com/guides/how-to-pay#gamma)
and the [Bittensor gamma docs](https://www.bittensor.com/docs/guides/gamma) for
caps, transfers, withdrawals, and coldkey operations.

Shared test vectors live in [fixtures/gamma](fixtures/gamma/README.md).

## Contributing

We welcome contributions! Please see our contributing guidelines before submitting PRs.
1. Fork the repository
2. Create a feature branch
3. Make your changes with tests
4. Submit a pull request


## Changelog
See [CHANGELOG.md](CHANGELOG.md) for release notes.


## License
Apache 2.0 — see [LICENSE](LICENSE) for details.
