import {
  BtauthConfigError,
  BtauthError,
  UnsupportedCryptoTypeError,
} from "./errors.js";

export const BTAUTH_PROTOCOL = "btauth/1" as const;
export const BTAUTH_VERSION = "1" as const;

export const BT_HEADER_VERSION = "X-Bittensor-Version" as const;
export const BT_HEADER_HOTKEY = "X-Bittensor-Hotkey" as const;
export const BT_HEADER_RECEIVER = "X-Bittensor-Receiver" as const;
export const BT_HEADER_NONCE = "X-Bittensor-Nonce" as const;
export const BT_HEADER_CRYPTO = "X-Bittensor-Crypto" as const;
export const BT_HEADER_SIGNATURE = "X-Bittensor-Signature" as const;

/** Reserved headers owned by the signer; callers cannot override or strip them. */
export const BT_HEADER_NAMES: readonly string[] = [
  BT_HEADER_VERSION,
  BT_HEADER_HOTKEY,
  BT_HEADER_RECEIVER,
  BT_HEADER_NONCE,
  BT_HEADER_CRYPTO,
  BT_HEADER_SIGNATURE,
];

/** Targon (netuid 4) service hotkey published in https://targon.com/bittensor/gamma.json. */
export const DEFAULT_RECEIVER =
  "5ERJLYPFSqWb7pv2NF64AnGjz5dL6DmJrsQ9WjiWy7ANrsJ8" as const;
/** Targon service document URL. */
export const DEFAULT_SERVICE_DOCUMENT_URL =
  "https://targon.com/bittensor/gamma.json" as const;
/** Targon Hub API base URL. */
export const DEFAULT_BASE_URL = "https://api.targon.com" as const;
/** Targon balance endpoint (also advertised by the service document's gamma payment). */
export const DEFAULT_BALANCE_URL =
  "https://api.targon.com/tha/v3/me/balance" as const;
/** Targon rejects bodies above 1 MiB with 413 REQUEST_BODY_TOO_LARGE. */
export const MAX_SIGNED_BODY_BYTES = 1024 * 1024;
/** Service document cap from the services spec. */
export const MAX_SERVICE_DOCUMENT_BYTES = 8 * 1024 * 1024;

export type BtauthScheme = "sr25519" | "ed25519";
export type BtauthCryptoHeader = "ed25519" | "hashed" | "hashed-ed25519";

export interface BtauthSigner {
  /** Sender hotkey SS58 (prefix 42 for Bittensor). */
  readonly ss58Address: string;
  /** Signing scheme; sr25519 (default) and ed25519 are supported. */
  readonly scheme: BtauthScheme;
  /**
   * Sign the exact UTF-8 payload bytes and return the raw 64-byte signature.
   * sr25519 must use the substrate signing context; ed25519 is plain RFC 8032.
   * May be synchronous or asynchronous.
   */
  sign(payload: Uint8Array): Uint8Array | Promise<Uint8Array>;
}

export interface BtauthPayloadInput {
  scheme: BtauthScheme | string;
  /** HTTP method; normalized to uppercase. */
  method: string;
  /** Exact wire request target: percent-encoded path + "?" + query; no fragment. */
  target: string;
  /** Lowercase hex sha256 of the raw body bytes. */
  bodySha256Hex: string;
  /** Unix nanoseconds; bigint or decimal string (never a JS number). */
  nonceNs: bigint | string;
  sender: string;
  /** Receiver SS58; null/undefined/empty => unbound ("-" on line 8). */
  receiver?: string | null;
}

export interface BtauthSignInput {
  method: string;
  /** Exact wire request target: percent-encoded path + "?" + query; no fragment. */
  target: string;
  /** Exact raw body bytes; defaults to empty. */
  body?: Uint8Array;
  receiver?: string | null;
  /** Deterministic/test override; otherwise a fresh unix-ns nonce per call. */
  nonceNs?: bigint | string;
  nonce?: () => bigint | string;
  sha256Hex?: (data: Uint8Array) => Promise<string> | string;
}

export type BtauthHeaders = {
  "X-Bittensor-Version": "1";
  "X-Bittensor-Hotkey": string;
  "X-Bittensor-Receiver"?: string;
  "X-Bittensor-Nonce": string;
  "X-Bittensor-Crypto"?: BtauthCryptoHeader;
  "X-Bittensor-Signature": `0x${string}`;
};

const SCHEMES: ReadonlySet<string> = new Set(["sr25519", "ed25519"]);
const UNSUPPORTED_SCHEMES: ReadonlySet<string> = new Set([
  "hashed",
  "hashed-ed25519",
  "hashed-sr25519",
  "ecdsa",
  "mldsa65",
  "mldsa65-hashed",
  "falcon512",
  "falcon512-hashed",
  "falcon1024",
  "falcon1024-hashed",
  "p384",
]);
const HEX_64 = /^[0-9a-f]{64}$/;
const DECIMAL = /^[0-9]+$/;
const CONTROL_OR_SPACE = /[\u0000-\u0020\u007f]/;

export function assertSupportedScheme(
  scheme: string,
): asserts scheme is BtauthScheme {
  if (SCHEMES.has(scheme)) return;
  if (UNSUPPORTED_SCHEMES.has(scheme.toLowerCase())) {
    throw new UnsupportedCryptoTypeError(
      `btauth/1 signing scheme "${scheme}" is not supported; use sr25519 (default) or ed25519`,
    );
  }
  throw new UnsupportedCryptoTypeError(
    `unknown btauth/1 signing scheme "${scheme}"; supported schemes are sr25519 and ed25519`,
  );
}

export function formatNonce(nonceNs: bigint | string): string {
  if (typeof nonceNs === "bigint") {
    if (nonceNs < 0n) throw new BtauthConfigError("nonceNs must not be negative");
    return nonceNs.toString();
  }
  if (typeof nonceNs === "string") {
    if (!DECIMAL.test(nonceNs)) {
      throw new BtauthConfigError("nonceNs must be a decimal string");
    }
    return nonceNs;
  }
  throw new BtauthConfigError(
    "nonceNs must be a bigint or decimal string (JavaScript numbers cannot represent unix nanoseconds safely)",
  );
}

export function formatMethod(method: string): string {
  if (typeof method !== "string") throw new BtauthConfigError("method is required");
  const normalized = method.trim().toUpperCase();
  if (!normalized || CONTROL_OR_SPACE.test(normalized)) {
    throw new BtauthConfigError("method must be a non-empty HTTP method token");
  }
  return normalized;
}

export function assertRequestTarget(target: string): string {
  if (typeof target !== "string" || !target.startsWith("/")) {
    throw new BtauthConfigError(
      "request target must be the percent-encoded wire path beginning with '/' (path + optional ?query)",
    );
  }
  if (CONTROL_OR_SPACE.test(target)) {
    throw new BtauthConfigError(
      "request target must be percent-encoded and must not contain raw whitespace or control characters",
    );
  }
  return target;
}

function assertHotkey(value: string, label: string): string {
  if (typeof value !== "string" || !value.trim()) {
    throw new BtauthConfigError(`${label} must be a non-empty ss58 address`);
  }
  if (CONTROL_OR_SPACE.test(value)) {
    throw new BtauthConfigError(`${label} must not contain whitespace or control characters`);
  }
  return value;
}

/** Formats the exact 8-line btauth/1 payload (UTF-8, no trailing newline). */
export function formatBtauthPayload(input: BtauthPayloadInput): Uint8Array {
  assertSupportedScheme(input.scheme);
  const method = formatMethod(input.method);
  const target = assertRequestTarget(input.target);
  if (typeof input.bodySha256Hex !== "string" || !HEX_64.test(input.bodySha256Hex)) {
    throw new BtauthConfigError(
      "bodySha256Hex must be a 64-character lowercase hex sha256 digest",
    );
  }
  const nonce = formatNonce(input.nonceNs);
  const sender = assertHotkey(input.sender, "sender");
  const receiver =
    input.receiver === undefined || input.receiver === null || input.receiver === ""
      ? "-"
      : assertHotkey(input.receiver, "receiver");

  const payload = [
    BTAUTH_PROTOCOL,
    input.scheme,
    method,
    target,
    input.bodySha256Hex,
    nonce,
    sender,
    receiver,
  ].join("\n");
  return new TextEncoder().encode(payload);
}

let lastNonceNs = 0n;

/**
 * Unix nanoseconds as a BigInt, strictly increasing within the process so two
 * requests in the same millisecond never reuse a nonce.
 */
export function unixNonceNs(): bigint {
  const nowNs = BigInt(Date.now()) * 1_000_000n;
  lastNonceNs = nowNs > lastNonceNs ? nowNs : lastNonceNs + 1n;
  return lastNonceNs;
}

export function bytesToHex(bytes: Uint8Array): string {
  let out = "";
  for (let index = 0; index < bytes.length; index++) {
    out += bytes[index]!.toString(16).padStart(2, "0");
  }
  return out;
}

export function hexToBytes(hex: string): Uint8Array {
  const clean = hex.startsWith("0x") || hex.startsWith("0X") ? hex.slice(2) : hex;
  if (clean.length % 2 !== 0 || !/^[0-9a-fA-F]*$/.test(clean)) {
    throw new BtauthConfigError("invalid hex string");
  }
  const out = new Uint8Array(clean.length / 2);
  for (let index = 0; index < out.length; index++) {
    out[index] = Number.parseInt(clean.slice(index * 2, index * 2 + 2), 16);
  }
  return out;
}

function timingSafeEqualHex(a: string, b: string): boolean {
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let index = 0; index < a.length; index++) {
    diff |= a.charCodeAt(index) ^ b.charCodeAt(index);
  }
  return diff === 0;
}

/** Lowercase hex sha256 of raw bytes (WebCrypto first, node:crypto fallback for Node 18). */
export async function sha256Hex(data: Uint8Array): Promise<string> {
  if (!(data instanceof Uint8Array)) {
    throw new TypeError("sha256Hex expects a Uint8Array");
  }
  const subtle = globalThis.crypto?.subtle;
  if (subtle && typeof subtle.digest === "function") {
    try {
      const digest = await subtle.digest("SHA-256", data as unknown as BufferSource);
      return bytesToHex(new Uint8Array(digest));
    } catch {
      // Fall through to node:crypto when WebCrypto cannot hash this input.
    }
  }
  // Static import cannot work: browsers and non-Node runtimes lack node:crypto.
  const nodeCrypto = await import("node:crypto");
  return nodeCrypto.createHash("sha256").update(data).digest("hex");
}

function assertSigner(signer: BtauthSigner): BtauthSigner {
  if (typeof signer !== "object" || signer === null) {
    throw new BtauthConfigError("signer is required");
  }
  if (typeof signer.sign !== "function") {
    throw new BtauthConfigError("signer.sign must be a function");
  }
  assertHotkey(signer.ss58Address, "signer.ss58Address");
  assertSupportedScheme(signer.scheme);
  return signer;
}

/** Builds the signed btauth/1 headers for one request attempt (fresh nonce by default). */
export async function signBtauthRequest(
  signer: BtauthSigner,
  input: BtauthSignInput,
): Promise<BtauthHeaders> {
  const checked = assertSigner(signer);
  const body = input.body ?? new Uint8Array(0);
  if (!(body instanceof Uint8Array)) {
    throw new BtauthConfigError("body must be a Uint8Array");
  }
  if (input.body && input.body.byteLength > MAX_SIGNED_BODY_BYTES) {
    throw new BtauthConfigError("signed request body exceeds the 1 MiB btauth/1 limit");
  }
  const bodySha256Hex = input.sha256Hex
    ? await input.sha256Hex(body)
    : await sha256Hex(body);
  const nonceNs =
    input.nonceNs !== undefined
      ? input.nonceNs
      : input.nonce !== undefined
        ? input.nonce()
        : unixNonceNs();
  const nonce = formatNonce(nonceNs);

  const payload = formatBtauthPayload({
    scheme: checked.scheme,
    method: input.method,
    target: input.target,
    bodySha256Hex,
    nonceNs: nonce,
    sender: checked.ss58Address,
    receiver: input.receiver,
  });

  const rawSignature: unknown = await checked.sign(payload);
  let signature: Uint8Array;
  if (rawSignature instanceof Uint8Array) {
    signature = rawSignature;
  } else if (rawSignature instanceof ArrayBuffer) {
    signature = new Uint8Array(rawSignature);
  } else {
    throw new BtauthError("signer.sign must return a Uint8Array signature");
  }
  if (signature.byteLength !== 64) {
    throw new BtauthError(
      `signer.sign must return a 64-byte signature (got ${signature.byteLength} bytes)`,
    );
  }

  const headers: BtauthHeaders = {
    [BT_HEADER_VERSION]: BTAUTH_VERSION,
    [BT_HEADER_HOTKEY]: checked.ss58Address,
    [BT_HEADER_NONCE]: nonce,
    [BT_HEADER_SIGNATURE]: `0x${bytesToHex(signature)}` as `0x${string}`,
  };
  if (input.receiver !== undefined && input.receiver !== null && input.receiver !== "") {
    headers[BT_HEADER_RECEIVER] = input.receiver;
  }
  if (checked.scheme !== "sr25519") {
    headers[BT_HEADER_CRYPTO] = checked.scheme;
  }
  // Keep field order stable for header dumps/tests.
  return {
    [BT_HEADER_VERSION]: headers[BT_HEADER_VERSION],
    [BT_HEADER_HOTKEY]: headers[BT_HEADER_HOTKEY],
    ...(headers[BT_HEADER_RECEIVER] !== undefined
      ? { [BT_HEADER_RECEIVER]: headers[BT_HEADER_RECEIVER] }
      : {}),
    [BT_HEADER_NONCE]: headers[BT_HEADER_NONCE],
    ...(headers[BT_HEADER_CRYPTO] !== undefined
      ? { [BT_HEADER_CRYPTO]: headers[BT_HEADER_CRYPTO] }
      : {}),
    [BT_HEADER_SIGNATURE]: headers[BT_HEADER_SIGNATURE],
  };
}

export interface SignWebSocketUpgradeOptions {
  receiver?: string | null;
  nonceNs?: bigint | string;
  nonce?: () => bigint | string;
  sha256Hex?: (data: Uint8Array) => Promise<string> | string;
}

/**
 * EXPERIMENTAL: btauth/1 headers for a WebSocket upgrade request (GET, empty
 * body, target = url.pathname + url.search). Whether the service accepts
 * btauth/1 on WebSocket upgrades is unconfirmed by the backend; pass the
 * returned headers to a WebSocket client that supports custom HTTP headers
 * (e.g. `ws` with `{ headers }`). Browsers cannot set upgrade headers.
 */
export async function signWebSocketUpgrade(
  signer: BtauthSigner,
  url: string | URL,
  options: SignWebSocketUpgradeOptions = {},
): Promise<BtauthHeaders> {
  const parsed = url instanceof URL ? url : new URL(String(url));
  return signBtauthRequest(signer, {
    method: "GET",
    target: parsed.pathname + parsed.search,
    body: new Uint8Array(0),
    receiver: options.receiver,
    nonceNs: options.nonceNs,
    nonce: options.nonce,
    sha256Hex: options.sha256Hex,
  });
}

/** Returns true when two lowercase-hex digests match (constant-time comparison). */
export function hexDigestEqual(left: string, right: string): boolean {
  return timingSafeEqualHex(left, right);
}
