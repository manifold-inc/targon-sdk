# Gamma payment fixtures (`btauth/1`)

Shared, language-neutral test vectors for Targon gamma payments and the
Bittensor `btauth/1` signed-request protocol. Every SDK test suite loads these
files and passes every vector. Normative sources:

- Bittensor docs, "Signed requests" (`/docs/guides/signed-requests`) and
  "Services" (`/docs/guides/services`).
- Targon service document: `https://targon.com/bittensor/gamma.json`.

Only dev keys (`//Alice`, `//Bob`) appear here. Never use real wallets, and
never call `api.targon.com`, `targon.com`, or a chain endpoint from tests; use
mock servers.

## Files

| File | Purpose |
|---|---|
| `btauth-v1.json` | Protocol constants, dev keys, golden sr25519 and ed25519 vectors, mnemonic→ss58 vectors, invalid ss58 cases. |
| `service-document.json` | The live Targon service document (netuid 4, publisher `5ERJ…rsJ8`, gamma/`btauth/1`, balance URL). |
| `service-document-minimal.json` | Valid document with only the required fields (`version`, `publishers`, gamma payment). |
| `service-document-unknown-fields.json` | Valid document with unknown fields, unknown service type (`grpc`), and unknown payment type (`x402`); readers skip unknown fields/types. |
| `service-document-relative-urls.json` | Valid document whose URLs are relative; resolve them against the document URL `https://example.com/services/gamma.json`. |
| `service-document-other-publisher.json` | Valid gamma document published by Alice's hotkey instead of Targon's; use it to test receiver/publisher mismatch and explicit receiver selection. |
| `service-document-invalid-no-publishers.json` | Invalid: a gamma payment with no `publishers`. |
| `service-document-invalid-missing-btauth.json` | Invalid: a gamma payment without `"signature": "btauth/1"`. |
| `service-document-invalid-missing-balance.json` | Invalid: a gamma `btauth/1` payment without a `balance` URL. |
| `balance-samples.json` | Balance response samples: full, zeros, unknown hotkey, missing optional fields, empty, unknown fields, and 402 bodies. |
| `error-samples.json` | Live-verified 400/401/402 error envelope samples (`{error, reason}`). |
| `verify-fixtures.mjs` | Dependency-free Node sanity check for this directory. |

## `btauth-v1.json`

### Signed payload

The signature covers the UTF-8 bytes of exactly eight lines joined by `\n`, with
no trailing newline:

```
btauth/1
<scheme: sr25519 | ed25519 | hashed | hashed-ed25519>
<HTTP method, uppercase>
<request target: percent-encoded path + ?query as sent>
<sha256 of the raw body bytes, lowercase hex>
<nonce: unix nanoseconds, decimal string>
<sender hotkey ss58>
<receiver hotkey ss58, or "-" if unbound>
```

Headers (`headers` map in the fixture; names are case-insensitive, values exact):

| Header | Value |
|---|---|
| `X-Bittensor-Version` | `1` |
| `X-Bittensor-Hotkey` | sender hotkey ss58 |
| `X-Bittensor-Receiver` | receiver hotkey ss58 (optional; `-` in payload if unbound) |
| `X-Bittensor-Nonce` | unix nanoseconds, decimal string |
| `X-Bittensor-Crypto` | `ed25519`, `hashed`, or `hashed-ed25519`; **omitted entirely for `sr25519`** |
| `X-Bittensor-Signature` | `0x` + lowercase hex signature |

Sign the exact payload bytes. Never sign `<Bytes>…</Bytes>`-wrapped payloads
(Polkadot-JS extension `signRaw` cannot produce a valid signature). sr25519
signs with the Substrate signing context (`b"substrate"`); ed25519 is plain
RFC 8032.

### Golden vectors

Both vectors use method `POST`, target `/generate?stream=false`, body
`{"prompt": "hello"}` (19 UTF-8 bytes, no trailing newline), nonce
`1752076800000000000`, receiver `//Bob`
(`5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty`), and body SHA-256
`341c57448e531310fbbe83f44cea2a5e838bd9e8a6b82b269f01d0dbbc23c3cc`.

- `vectors.sr25519`: sender `//Alice`
  (`5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY`). The payload is
  `vectors.sr25519.payload`. sr25519 signatures are randomized, so there is no
  single expected signature. `reference_signatures` holds three valid
  signatures (generated with `@scure/sr25519` and `@polkadot/keyring`) that
  every implementation must verify against Alice's public key. Do not pin
  freshly generated sr25519 bytes as expected output; pin them only as
  verification inputs.
- `vectors.ed25519`: sender `//Alice` with ed25519 derivation
  (`5FA9nQDVg267DEd8m1ZypXLBnvN7SFxYwV7ndqSYGiN9TTpu`). The payload is
  `vectors.ed25519.payload` (identical except line 2 is `ed25519` and line 7
  is that address). The deterministic signature is
  `vectors.ed25519.signature` and must match byte-for-byte.

Targon's live API currently accepts **sr25519 only** and rejects ed25519 and
unknown schemes with `401 INVALID_SIGNATURE_HEADERS`. ed25519 signing and
verification are required for protocol conformance and the golden vector.

### Keys

`keys` contains only deterministic dev keys:

| Key | uri | ss58 | public key | secret |
|---|---|---|---|---|
| `alice_sr25519` | `//Alice` | `5Grwva…utQY` | `d43593…a27d` | 32-byte seed `e5be9a…5c0a` |
| `bob_sr25519` | `//Bob` | `5FHneW…4ty` | `8eaf04…6a48` | 32-byte seed `398f0c…ef89` |
| `alice_ed25519` | `//Alice` | `5FA9nQ…TTpu` | `88dc34…b0ee` | 32-byte seed `abf8e5…9115` |

- sr25519 `seed_hex` is the 32-byte mini-secret; libraries expand it
  (`schnorrkel::MiniSecretKey::from_bytes` + `expand_ed25519`, or
  `Keypair::from_seed`, or `@scure/sr25519`'s `secretFromSeed`) and sign with
  the Substrate context.
- ed25519 `seed_hex` is the RFC 8032 32-byte seed.
- The `//Alice` and `//Bob` addresses are the standard Substrate dev accounts.
  ed25519 `//URI` derivation is only required where the library provides it for
  free (for example `@polkadot/keyring`); elsewhere use `seed_hex`.
- `addresses` repeats the three ss58 addresses for convenience.

### Mnemonic → ss58 vectors

`mnemonic_vectors` pins the Substrate mnemonic derivation. Decode the mnemonic
to BIP-39 entropy, then compute
`PBKDF2-HMAC-SHA512(password = entropy, salt = "mnemonic" + NFKD(password), 2048, 64)`;
the 32-byte mini secret is the first 32 bytes of that output. This is
substrate-bip39: the entropy (not the phrase) is the PBKDF2 password, unlike
BIP-39's own seed derivation. Each entry gives `mini_secret_hex` and the
resulting sr25519 and ed25519 ss58 addresses, with an empty password and with
password `"test"`.

### Invalid ss58 cases

`invalid_ss58` lists strings that must fail SS58 decoding for prefix 42. The
`reason` field names the failure class (`empty`, `invalid_base58`,
`invalid_length`, `invalid_checksum`, `wrong_prefix`). `wrong_prefix` is a valid
Polkadot (prefix 0) address of Alice's public key; it decodes with prefix 0 but
must be rejected when prefix 42 is expected.

## Service document fixtures

The document schema is `version`, optional `name`/`description`/`docs`/`keys`,
`publishers` (`{netuid, hotkey}`), `services` (`{type, endpoint, spec?}`),
`payments` (`{type, signature?, balance?}`), and `pricing`. Readers skip
unknown fields and unknown service/payment types. A `gamma` payment with
`"signature": "btauth/1"` requires a `balance` URL, and a gamma payment
requires a non-empty `publishers` list. Relative URLs resolve against the URL
the document was fetched from.

For `service-document-relative-urls.json` fetched from
`https://example.com/services/gamma.json`, the expected absolute URLs are:

| Field | Resolved URL |
|---|---|
| `services[0].endpoint` (`./openapi.json`) | `https://example.com/services/openapi.json` |
| `services[1].endpoint` (`../api`) | `https://example.com/api` |
| `services[1].spec` (`spec.json`) | `https://example.com/services/spec.json` |
| `payments[0].balance` (`../balance`) | `https://example.com/balance` |
| `pricing` (`pricing.json`) | `https://example.com/services/pricing.json` |
| `docs` (`/docs`) | `https://example.com/docs` |

Targon defaults (also in `btauth-v1.json` `service`):

- Service document URL: `https://targon.com/bittensor/gamma.json`
- Receiver / service hotkey: `5ERJLYPFSqWb7pv2NF64AnGjz5dL6DmJrsQ9WjiWy7ANrsJ8`
  (netuid 4)
- Balance URL: read the gamma payment's `balance` field (currently
  `https://api.targon.com/tha/v3/me/balance`)
- The receiver must appear in the document's `publishers`; a document fetched
  by URL is not chain-verified by itself.

## Balance and error samples

`balance-samples.json` covers `GET <balance>?hotkey=<ss58>` responses. All four
fields (`hotkey`, `credited_usd`, `used_usd`, `remaining_usd`) are optional;
amounts are decimal strings and must not be parsed through floats. An unknown
hotkey reads zeros; unknown response fields are ignored.

`error-samples.json` holds live-verified Targon error envelopes:

- `402` with `{"error":"insufficient_balance"}` (docs form) or
  `{"error":"insufficient_balance","reason":"INSUFFICIENT_BALANCE"}` must map
  to a typed insufficient-balance error and must never be retried.
- `401` reasons `MISSING_API_TOKEN`, `INVALID_SIGNATURE_HEADERS`,
  `STALE_SIGNATURE`, and `UNAUTHORIZED` must be preserved on the auth error.
- `400 INVALID_QUERY_PARAM` is returned when a signed request's `?hotkey=`
  differs from the signer.
- Targon also documents `403` (verified but policy-rejected),
  `413 REQUEST_BODY_TOO_LARGE` (over 1 MiB), and `503 AUTH_UNAVAILABLE`
  (retryable at application level only with a fresh signature); exact bodies
  for those are not pinned here.

## Cross-language verification

Every language test suite must:

1. Parse `btauth-v1.json`.
2. Rebuild both golden payloads from the individual fields and assert equality
   with `vectors.sr25519.payload` and `vectors.ed25519.payload`; assert
   `sha256(body) == body_sha256`; assert the uppercase method and wire target.
3. Sign the ed25519 payload with `keys.alice_ed25519.seed_hex` and assert the
   signature equals `vectors.ed25519.signature` byte-for-byte.
4. Verify all three `vectors.sr25519.reference_signatures` against
   `keys.alice_sr25519.public_key_hex` using the Substrate signing context.
5. Sign the sr25519 payload with `keys.alice_sr25519.seed_hex` (or `//Alice`)
   and verify the produced signature against Alice's public key; do not compare
   it to a fixed value.
6. Derive the three key addresses and the mnemonic vectors, and reject every
   `invalid_ss58` entry (prefix 42).
7. Load the valid service documents, reject the three invalid ones, and pass
   the balance/error samples through the SDK's error mapping.

To cross-check implementations, each language can sign the same sr25519
payload and emit `{ "language": "...", "signature": "0x..." }`; every other
language verifies every emitted signature against Alice's public key. Because
sr25519 is randomized, pin only verification inputs, never generated outputs.
This is documentation-level glue: each package's tests read this directory
directly (and CI path filters include `fixtures/**`).

Validate this directory locally with Node 18+:

```bash
node fixtures/gamma/verify-fixtures.mjs
```

It checks the golden payloads, SHA-256, ed25519 signature, ss58 vectors,
service-document fixtures, and JSON validity; if `@scure/sr25519` happens to
be installed, it also verifies the pinned sr25519 reference signatures.
