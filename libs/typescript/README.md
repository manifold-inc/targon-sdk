# Targon TypeScript Sandbox SDK

Zero-runtime-dependency, Fetch API based sandbox client for Node.js 18+, Bun,
Deno, and browsers.

## Installation

```bash
npm install @targon/sdk@4.0.0
```

## Quickstart

```ts
import { TargonClient } from "@targon/sdk";

const client = new TargonClient({
  organization: "my-org",
  apiKey: "pat_...", // Node may instead use TARGON_API_KEY
});

const templates = await client.sandboxTemplates.list({ status: "READY" });
const template = templates.items[0];
if (!template) throw new Error("No ready sandbox template is available");

const sandbox = await client.sandboxes.create({
  name: "agent-workspace",
  template,
});

const result = await client.sandboxes.exec(sandbox.uid, "python --version");
// The returned Sandbox is hydrated; service methods remain available too.
const sameResult = await sandbox.exec("python --version");
await client.sandboxes.files.write(
  sandbox.uid,
  "/tmp/input.bin",
  new Uint8Array([0, 1, 2]),
);
await sandbox.files.write("/tmp/other.bin", new Uint8Array([3, 4, 5]));
```

File access is available through `client.sandboxes.files.read/write(uid, ...)`
or the bound `sandbox.files.read/write(...)` helpers.

The client also supports listing/updating/deleting sandboxes, SSH keys,
freeze/thaw, fork, publish and template polling, binary files, access tickets,
terminal CRUD, desktop discovery, and typed API errors.

`requestTimeoutMs` defaults to 30 seconds for ordinary API requests. Exec uses
its requested `timeoutSec` plus response slack, and file transfers use a
10-minute deadline, so long-running sandbox operations are not cut off by the
ordinary client timeout.

Sandbox templates are service-bound resources. Template list/get/update and
sandbox publish operations return `SandboxTemplate` instances with `refresh()`,
`update()`, `delete()`, and `createSandbox()` methods:

```ts
const template = await client.sandboxTemplates.get("sbt-python");
const sandbox = await template.createSandbox({ name: "agent-workspace" });
const refreshed = await template.refresh();
```

Sandbox creation accepts a `SandboxTemplate` returned by the same client. The
template must have a nonempty UID and `READY` status; raw template UIDs are not
accepted.

`create`, `get`, `fork`, and lifecycle waits return a hydrated `Sandbox`.
`client.sandboxes.list()` intentionally returns `Page<SandboxSummary>` because
the backend list endpoint returns sparse operation records. Fetch a selected
summary with `client.sandboxes.get(summary.uid)` to hydrate it; listing never
performs hidden N+1 requests.

Sandbox ports support `TCP` and `UDP` only. On update,
`sandbox_config.idle_timeout_sec` must be positive when supplied; create and
fork continue to accept `0` as the disabled value.

## Terminals

The package does not depend on a WebSocket implementation. Supply the browser
global, Bun's implementation, or a compatible Node implementation. Every
`connect` call mints a new single-use access ticket immediately before opening
the socket. PTY messages are raw binary bytes.

```ts
const terminal = await client.sandboxes.terminals.create(sandbox.uid, {
  cols: 100,
  rows: 30,
});
const connection = await client.sandboxes.terminals.connect(
  sandbox.uid,
  terminal.id,
  {
    WebSocket,
    onData: (bytes) => console.log(new TextDecoder().decode(bytes)),
  },
);
await connection.ready;
connection.write("echo ready\n");
```

Terminal dimensions are fixed at creation. The backend has no live resize
protocol.

## Gamma payments (btauth/1)

The SDK implements the HTTP-only client side of the `btauth/1` protocol:
request signing, service-document resolution, balance lookup, and error
mapping. The root package remains zero-runtime-dependency. Key loading uses
two optional peer dependencies that are imported lazily only by the
`@targon/sdk/btauth` subpath (and by lazy signer loading in `GammaClient`):

```bash
npm install @polkadot/keyring@14.0.3 @polkadot/util-crypto@14.0.3
```

A prebuilt `BtauthSigner` works without installing those peers. (Bundlers
may warn about the lazy optional-peer import reached from the root entry;
mark `@polkadot/*` external when you supply a prebuilt signer.)

### Signing protocol

The protocol module is exported from the root `@targon/sdk` package. It
exposes the constants `BTAUTH_PROTOCOL` (`"btauth/1"`), `BTAUTH_VERSION`
(`"1"`), the `X-Bittensor-*` header names (`BT_HEADER_VERSION`,
`BT_HEADER_HOTKEY`, `BT_HEADER_RECEIVER`, `BT_HEADER_NONCE`,
`BT_HEADER_CRYPTO`, `BT_HEADER_SIGNATURE`, `BT_HEADER_NAMES`),
`DEFAULT_RECEIVER`
(`5ERJLYPFSqWb7pv2NF64AnGjz5dL6DmJrsQ9WjiWy7ANrsJ8`),
`DEFAULT_SERVICE_DOCUMENT_URL` (`https://targon.com/bittensor/gamma.json`),
`DEFAULT_BALANCE_URL` (`https://api.targon.com/tha/v3/me/balance`),
`DEFAULT_BASE_URL`, `MAX_SIGNED_BODY_BYTES` (1 MiB), and
`MAX_SERVICE_DOCUMENT_BYTES` (8 MiB).

The core types and helpers are:

```ts
interface BtauthSigner {
  readonly ss58Address: string;
  readonly scheme: "sr25519" | "ed25519";
  sign(payload: Uint8Array): Uint8Array | Promise<Uint8Array>;
}

formatBtauthPayload(input: BtauthPayloadInput): Uint8Array;
signBtauthRequest(
  signer: BtauthSigner,
  input: BtauthSignInput,
): Promise<BtauthHeaders>;
unixNonceNs(): bigint; // strictly increasing within the process
sha256Hex(data: Uint8Array): Promise<string>;
signWebSocketUpgrade(
  signer: BtauthSigner,
  url: string | URL,
  options?: SignWebSocketUpgradeOptions,
): Promise<BtauthHeaders>; // EXPERIMENTAL
```

The payload is exactly eight UTF-8 lines joined with `\n` and no trailing
newline:

1. `btauth/1`
2. signing scheme (`sr25519` or `ed25519`)
3. uppercase HTTP method
4. exact request target (percent-encoded path plus `?query`, no fragment)
5. lowercase hex SHA-256 of the exact raw request body bytes
6. decimal Unix nanoseconds nonce
7. sender SS58 address
8. receiver SS58 address, or `-` when unbound

Nonces are `bigint` or decimal strings end to end; never use a JavaScript
`number` for Unix nanoseconds. Signed headers are
`X-Bittensor-Version`, `X-Bittensor-Hotkey`, `X-Bittensor-Nonce`,
`X-Bittensor-Signature` (`0x` + lowercase hex), and `X-Bittensor-Receiver`
when a receiver is bound. `X-Bittensor-Crypto: ed25519` is sent for ed25519
and omitted for sr25519. An unbound request omits the receiver header and
uses `-` on payload line 8.

Targon currently accepts sr25519 signatures only. ed25519 remains supported
by the SDK for protocol conformance, but live Targon rejects ed25519 requests
with `401 INVALID_SIGNATURE_HEADERS`. Always sign the exact eight-line payload
bytes (Substrate signing context for sr25519, plain RFC 8032 for ed25519);
never sign a `<Bytes>`-wrapped payload, which Polkadot-JS `signRaw` produces
and which Targon will not accept. Nonces must be fresh: Targon rejects
nonces more than 10 seconds in the past or 2 seconds in the future.

### Loading a hotkey signer

`loadHotkeySigner` is exported from the `@targon/sdk/btauth` subpath. Provide
exactly one key source:

- `uri`: development URIs such as `"//Alice"` (dev only)
- `mnemonic` with optional `path` and `password`
- `seed`: a 32-byte `Uint8Array` or `0x`-prefixed hex string
- `wallet` + `hotkey`, with optional `walletPath` (default
  `~/.bittensor/wallets`)
- `keyfile`: path to a btcli hotkey JSON file
- `keyfileJson`: pre-parsed JSON object or JSON string

`scheme` defaults to `"sr25519"` and may be `"ed25519"`. Hashed and
post-quantum/ecdsa keyfiles are rejected with `UnsupportedCryptoTypeError`;
encrypted keyfiles and Polkadot-JS JSON exports are rejected. When a keyfile
includes `ss58Address`, it is validated against the address derived from the
secret.

```ts
import { loadHotkeySigner } from "@targon/sdk/btauth";

const signer = await loadHotkeySigner({
  mnemonic: process.env.BTAUTH_MNEMONIC!,
  path: "//0",
});
```

The `@targon/sdk/btauth` subpath also exports `isValidSs58Address(address)`
(returns `Promise<boolean>`) and re-exports the protocol module.

### GammaClient

`GammaClient` (or `createGammaClient(config)`) is exported from the root
package. Configuration accepts a prebuilt `signer` or exactly one key source
(`uri`, `mnemonic`, `seed`, `wallet` + `hotkey`, `keyfile`, or
`keyfileJson`), plus:

- `baseUrl`: service base URL, default `https://api.targon.com`
- `receiver` / `serviceHotkey`: service hotkey aliases; defaults to the
  pinned Targon receiver `DEFAULT_RECEIVER` (`5ERJ…rsJ8`). Signed requests
  on the default service document URL with no explicit receiver trust that
  pinned constant without fetching `gamma.json`. Whenever a service document
  is fetched (including `serviceDocument()`, `resolveGammaPayment()`,
  document-resolved `balance()`, a custom `serviceDocumentUrl`, or an
  explicit `receiver`), the receiver is validated against the document's
  `publishers` and a mismatch raises `ServiceDocumentError`.
- `organization`: defaults to the signer's SS58 address as-is; overridable
  (pending backend confirmation)
- `serviceDocumentUrl`: default
  `https://targon.com/bittensor/gamma.json`
- `balanceUrl`, `netuid`, `fetch`, `requestTimeoutMs`, `nonce`, `sha256Hex`
- `signRequests`: sign `request()` calls by default (`true`); `balance()`
  defaults to an unsigned public GET (pass `signed: true` to sign it)

```ts
import { GammaClient } from "@targon/sdk";

// Tests should pass a mock fetch implementation. "//Alice" is dev only.
const gamma = new GammaClient({ uri: "//Alice", fetch });
await gamma.ready();

const payment = await gamma.resolveGammaPayment(); // { serviceHotkey, balanceUrl, netuid? }
const balance = await gamma.balance(); // public GET by default
const hotkey = gamma.hotkey;
const me = await gamma.request<{ remaining_usd?: string }>(
  "GET",
  "/tha/v3/me/balance",
  { query: { hotkey } },
);
```

Methods:

- `await client.ready()` resolves the signer (lazy key loading) and returns
  the client; `client.hotkey` and `client.scheme` are available afterward.
- `serviceDocument({ url?, refresh?, signal?, timeoutMs? })` fetches and
  caches the service document, skips unknown fields/types, resolves relative
  URLs, and enforces an 8 MiB cap.
- `resolveGammaPayment()` returns `{ serviceHotkey, balanceUrl, netuid? }`,
  validating publishers and the `gamma` / `btauth/1` / balance entries.
- `balance({ hotkey?, url?, signed?, receiver? })` performs a public GET by
  default; pass `signed: true` to sign it. It appends or overrides
  `?hotkey=`, returns decimal-string fields, and signed requests must query
  the signer's own hotkey.
- `request<T>(method, path, { body?, rawBody?, contentType?, query?, headers?,
  signal?, timeoutMs?, receiver?, signed? })` sends a signed request by
  default. It performs no automatic retries, uses `redirect: "manual"` and
  rejects opaque redirects for signed requests. `body` is JSON-encoded;
  `rawBody` sends exact bytes; providing both is rejected. Signed bodies are
  limited to 1 MiB.
- `webSocketHeaders(url, options?)` is **EXPERIMENTAL**; WebSocket upgrade
  authentication is unconfirmed by the backend.

### TargonClient with btauth

Existing API-key usage is unchanged. `TargonClient` accepts:

- `auth?: "apiKey" | "btauth" | "none"`; defaults to `"btauth"` when
  `btauth` config is present, otherwise `"apiKey"`
- `btauth?: { signer, receiver?, nonce?, sha256Hex? }`
- `gamma?: GammaConfig`, mounted as `client.gamma`; it inherits
  `btauth.signer` and the client `baseUrl` when not overridden, but not
  `btauth.receiver` (set `gamma.receiver` for a non-Targon service)

In btauth mode `Authorization` is omitted, `organization` defaults to the
signer's SS58 address (overridable), and redirects are not followed
(`redirect: "manual"`, with opaque redirects rejected). Bodies are hashed
from the exact bytes sent, `rawBody` is supported, and signed bodies are
limited to 1 MiB. `client.signedHeaders(method, path, options?)` builds
signed headers without sending, and `client.webSocketHeaders(url)` is
**EXPERIMENTAL** (development/mock use only until the backend confirms
support).

```ts
import { TargonClient } from "@targon/sdk";
import { loadHotkeySigner } from "@targon/sdk/btauth";

const signer = await loadHotkeySigner({ mnemonic: process.env.BTAUTH_MNEMONIC! });
const client = new TargonClient({
  btauth: { signer },
  gamma: { signer },
});

const templates = await client.sandboxTemplates.list({ status: "READY" });
const balance = await client.gamma?.balance();
```

### Standalone signed fetch

`createBtauthFetch({ signer, receiver?, fetch?, nonce?, sha256Hex? })`
returns a Fetch-compatible function that signs every request with a fresh
nonce, strips stale `X-Bittensor-*` headers, and uses
`redirect: "manual"`. Unlike the clients, it does not default the receiver;
pass `receiver` explicitly when a request must be bound. It rejects
`FormData` and `ReadableStream` bodies because their exact bytes cannot be
hashed before sending; use a serialized string, `Uint8Array`, `ArrayBuffer`,
`Blob`, or `URLSearchParams`.

### Errors

These errors are exported from the root package:

- HTTP 402 → `InsufficientBalanceError`. The service did no work; do not
  retry the request.
- Signed HTTP 401 → `BtauthAuthError`, preserving the server `reason`
  (`INVALID_SIGNATURE_HEADERS`, `STALE_SIGNATURE`, `UNAUTHORIZED`).
- HTTP 403 remains a generic `TargonApiError`.
- HTTP 413 → `PayloadTooLargeError` (the local signed-body guard also
  rejects bodies over 1 MiB before sending).
- Client-side configuration, key loading, and document failures →
  `BtauthError` subclasses: `BtauthConfigError`,
  `UnsupportedCryptoTypeError`, `HotkeyLoadError`, and
  `ServiceDocumentError`.

### Chain operations (btcli)

The SDK is HTTP-only. Minting and spending gamma, deposits, transfers,
allowance caps, and service registration remain `btcli` chain extrinsics
(see the root `README.md` §"Chain steps with `btcli`"):

```bash
# Create a spending hotkey (or use an existing one).
btcli wallet new-hotkey -H <HOTKEY_NAME>

# Mint gamma on SN4 by burning alpha bought with TAO ($1 per gamma).
btcli gamma mint --netuid 4 --hotkey <HOTKEY_NAME> --amount-tao 10

# Or deposit existing gamma from your coldkey's SN4 balance.
btcli gamma deposit --netuid 4 --hotkey <HOTKEY_NAME> --amount-gamma 5

# Spend at Targon's SN4 service hotkey. The first spend creates the hotkey's
# Targon account and credits $1 per gamma (usually within a couple of minutes).
btcli gamma spend --netuid 4 \
  --service-hotkey 5ERJLYPFSqWb7pv2NF64AnGjz5dL6DmJrsQ9WjiWy7ANrsJ8 \
  --amount-gamma 5 -H <HOTKEY_NAME>
```

Credits belong to the hotkey's Targon account, not to an existing
organization.

Use mock servers in tests; never call `api.targon.com`, `targon.com`, or
chain RPC endpoints from tests.

## Development

```bash
npm install
npm run build
npm test
```

## License

Apache 2.0 — see [LICENSE](../../LICENSE) for details.
