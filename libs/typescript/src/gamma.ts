import {
  BTAUTH_PROTOCOL,
  DEFAULT_BASE_URL,
  DEFAULT_RECEIVER,
  DEFAULT_SERVICE_DOCUMENT_URL,
  MAX_SERVICE_DOCUMENT_BYTES,
  MAX_SIGNED_BODY_BYTES,
  signBtauthRequest,
  signWebSocketUpgrade,
  type BtauthHeaders,
  type BtauthScheme,
  type BtauthSigner,
} from "./btauth.js";
import type { LoadHotkeyOptions } from "./btauth-keys.js";
import {
  BtauthConfigError,
  BtauthError,
  PayloadTooLargeError,
  ServiceDocumentError,
  TargonApiError,
  apiError,
  type ApiErrorBody,
} from "./errors.js";

const DEFAULT_REQUEST_TIMEOUT_MS = 30_000;
const DECIMAL_STRING = /^[0-9]+(?:\.[0-9]+)?$/;
// Static tables for entries this reader understands; unknown types are skipped.
const KNOWN_SERVICE_TYPES: Record<string, true> = {
  openapi: true,
  http: true,
  mcp: true,
};
const KNOWN_PAYMENT_TYPES: Record<string, true> = {
  gamma: true,
};

export interface ServicePublisher {
  netuid: number;
  hotkey: string;
}

export interface ServiceEntry {
  type: string;
  endpoint?: string;
  spec?: string;
  [key: string]: unknown;
}

export interface GammaPayment {
  type: "gamma";
  signature?: string;
  balance?: string;
  [key: string]: unknown;
}

export interface ServicePayment {
  type: string;
  signature?: string;
  balance?: string;
  [key: string]: unknown;
}

export interface ServiceKeys {
  create?: { operationId: string };
  list?: { operationId: string };
  revoke?: { operationId: string };
  [key: string]: unknown;
}

export interface ServiceDocument {
  version?: number;
  name?: string;
  description?: string;
  publishers?: ServicePublisher[];
  services?: ServiceEntry[];
  payments?: ServicePayment[];
  pricing?: string;
  docs?: string;
  keys?: ServiceKeys;
  [key: string]: unknown;
}

export interface GammaBalance {
  hotkey?: string;
  org?: string;
  org_type?: string;
  role?: string;
  credited_usd?: string;
  used_usd?: string;
  remaining_usd?: string;
  [key: string]: unknown;
}

export interface GammaConfig {
  /** Service base URL; defaults to https://api.targon.com. */
  baseUrl?: string;
  /** Pre-built signer. Exactly one of signer or a key source must be supplied. */
  signer?: BtauthSigner;
  uri?: string;
  mnemonic?: string;
  path?: string;
  password?: string;
  seed?: Uint8Array | `0x${string}`;
  scheme?: BtauthScheme;
  wallet?: string;
  hotkey?: string;
  walletPath?: string;
  keyfile?: string;
  keyfileJson?: string | Record<string, unknown>;
  /** Service hotkey bound as X-Bittensor-Receiver and payload line 8. */
  receiver?: string;
  /** Alias for receiver. */
  serviceHotkey?: string;
  /**
   * Organization slug for org-scoped paths. Defaults to the signer SS58 as-is
   * (matching the CLI prior art; pending backend confirmation on slug case).
   */
  organization?: string;
  /** Published service document URL; defaults to https://targon.com/bittensor/gamma.json. */
  serviceDocumentUrl?: string;
  /** Override for the balance endpoint (otherwise taken from the service document). */
  balanceUrl?: string;
  /** Subnet id used to select one publisher when the document lists several. */
  netuid?: number;
  fetch?: typeof fetch;
  requestTimeoutMs?: number;
  sha256Hex?: (data: Uint8Array) => Promise<string> | string;
  nonce?: () => bigint | string;
  /** Sign `request()` calls by default; default true. `balance()` defaults to unsigned (pass `signed: true`). */
  signRequests?: boolean;
}

export interface GammaServiceDocumentOptions {
  url?: string;
  signal?: AbortSignal;
  timeoutMs?: number;
  /** Bypass the per-client cached document. */
  refresh?: boolean;
}

export interface GammaBalanceOptions {
  /** Defaults to the signer's SS58. */
  hotkey?: string;
  /** Override balance URL (else config.balanceUrl or the document gamma payment). */
  url?: string;
  /** Sign the balance request; default false (the balance endpoint is public). */
  signed?: boolean;
  receiver?: string | null;
  signal?: AbortSignal;
  timeoutMs?: number;
}

export interface GammaRequestOptions {
  body?: unknown;
  rawBody?: Uint8Array;
  contentType?: string;
  query?: Record<string, string | number | undefined>;
  headers?: Record<string, string>;
  signal?: AbortSignal;
  timeoutMs?: number;
  /** Per-request receiver override; null sends an unbound request. */
  receiver?: string | null;
  /** Default true; false sends an unsigned request. */
  signed?: boolean;
}

export interface ResolvedGammaPayment {
  serviceHotkey: string;
  balanceUrl: string;
  netuid?: number;
}

export interface GammaWebSocketOptions {
  receiver?: string | null;
  nonceNs?: bigint | string;
}

const KEY_SOURCE_KEYS = [
  "uri",
  "mnemonic",
  "seed",
  "wallet",
  "keyfile",
  "keyfileJson",
] as const;

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseErrorBody(rawBody: string): ApiErrorBody {
  try {
    const parsed = JSON.parse(rawBody) as unknown;
    if (isPlainObject(parsed)) return parsed as ApiErrorBody;
  } catch {
    // fall through to plain-text handling
  }
  return rawBody.trim() ? { error: rawBody.trim() } : {};
}

function stripBtauthHeaders(headers: Record<string, string>): void {
  for (const key of Object.keys(headers)) {
    if (key.toLowerCase().startsWith("x-bittensor-")) delete headers[key];
  }
}

function resolveUrlValue(value: string, baseUrl: string): string {
  try {
    return new URL(value, baseUrl).toString();
  } catch {
    return value;
  }
}

function assertHttpUrl(value: string, label: string): URL {
  let url: URL;
  try {
    url = new URL(value);
  } catch {
    throw new BtauthConfigError(`${label} must be an absolute URL (got ${JSON.stringify(value)})`);
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") {
    throw new BtauthConfigError(`${label} must use http:// or https:// (got ${url.protocol})`);
  }
  return url;
}

/** Parses a service document JSON object. Unknown fields and unknown service/payment types are skipped. */
export function parseServiceDocument(
  raw: unknown,
  documentUrl?: string,
): ServiceDocument {
  if (!isPlainObject(raw)) {
    throw new ServiceDocumentError("service document must be a JSON object");
  }
  const doc: ServiceDocument = {};
  if (typeof raw.version === "number") doc.version = raw.version;
  if (typeof raw.name === "string") doc.name = raw.name;
  if (typeof raw.description === "string") doc.description = raw.description;
  if (typeof raw.pricing === "string") {
    doc.pricing = documentUrl ? resolveUrlValue(raw.pricing, documentUrl) : raw.pricing;
  }
  if (typeof raw.docs === "string") {
    doc.docs = documentUrl ? resolveUrlValue(raw.docs, documentUrl) : raw.docs;
  }
  if (Array.isArray(raw.publishers)) {
    const publishers: ServicePublisher[] = [];
    for (const item of raw.publishers) {
      if (!isPlainObject(item)) continue;
      if (typeof item.hotkey !== "string" || !item.hotkey) continue;
      if (typeof item.netuid !== "number" || !Number.isInteger(item.netuid)) continue;
      publishers.push({ netuid: item.netuid, hotkey: item.hotkey });
    }
    doc.publishers = publishers;
  }
  if (Array.isArray(raw.services)) {
    const services: ServiceEntry[] = [];
    for (const item of raw.services) {
      if (!isPlainObject(item) || typeof item.type !== "string" || !item.type) continue;
      if (!KNOWN_SERVICE_TYPES[item.type]) continue;
      const entry: ServiceEntry = { type: item.type };
      if (typeof item.endpoint === "string") {
        entry.endpoint = documentUrl
          ? resolveUrlValue(item.endpoint, documentUrl)
          : item.endpoint;
      }
      if (typeof item.spec === "string") {
        entry.spec = documentUrl ? resolveUrlValue(item.spec, documentUrl) : item.spec;
      }
      services.push(entry);
    }
    doc.services = services;
  }
  if (Array.isArray(raw.payments)) {
    const payments: ServicePayment[] = [];
    for (const item of raw.payments) {
      if (!isPlainObject(item) || typeof item.type !== "string" || !item.type) continue;
      if (!KNOWN_PAYMENT_TYPES[item.type]) continue;
      const entry: ServicePayment = { type: item.type };
      if (typeof item.signature === "string") entry.signature = item.signature;
      if (typeof item.balance === "string") {
        entry.balance = documentUrl
          ? resolveUrlValue(item.balance, documentUrl)
          : item.balance;
      }
      payments.push(entry);
    }
    doc.payments = payments;
  }
  if (isPlainObject(raw.keys)) {
    const keys: ServiceKeys = {};
    for (const name of ["create", "list", "revoke"] as const) {
      const value = raw.keys[name];
      if (
        isPlainObject(value) &&
        typeof value.operationId === "string" &&
        value.operationId
      ) {
        keys[name] = { operationId: value.operationId };
      }
    }
    doc.keys = keys;
  }
  return doc;
}

export function parseGammaBalance(raw: unknown): GammaBalance {
  if (!isPlainObject(raw)) {
    throw new BtauthError("balance response must be a JSON object");
  }
  const balance: GammaBalance = {};
  for (const [key, value] of Object.entries(raw)) {
    if (key === "credited_usd" || key === "used_usd" || key === "remaining_usd") {
      if (value === undefined || value === null) continue;
      if (typeof value !== "string" || !DECIMAL_STRING.test(value)) {
        throw new BtauthError(
          `balance field ${key} must be a decimal string (got ${JSON.stringify(value)})`,
        );
      }
      balance[key] = value;
      continue;
    }
    if (
      key === "hotkey" ||
      key === "org" ||
      key === "org_type" ||
      key === "role" ||
      key === "credited_usd" ||
      key === "used_usd" ||
      key === "remaining_usd"
    ) {
      if (typeof value === "string") balance[key] = value;
      continue;
    }
    balance[key] = value;
  }
  return balance;
}

export class GammaClient {
  private readonly config: GammaConfig;
  private readonly baseUrl: string;
  private readonly fetchImpl: typeof fetch;
  private readonly requestTimeoutMs: number;
  private readonly configuredReceiver?: string;
  private signer?: BtauthSigner;
  private signerPromise?: Promise<BtauthSigner>;
  private documentCache?: { url: string; document: ServiceDocument };
  private documentPromise?: { url: string; promise: Promise<ServiceDocument> };

  constructor(config: GammaConfig) {
    if (typeof config !== "object" || config === null || Array.isArray(config)) {
      throw new BtauthConfigError("GammaConfig is required");
    }
    const cfg: GammaConfig = config;
    this.config = { ...cfg };
    this.baseUrl = (cfg.baseUrl ?? DEFAULT_BASE_URL).replace(/\/+$/, "");
    assertHttpUrl(this.baseUrl, "baseUrl");
    this.fetchImpl = cfg.fetch ?? globalThis.fetch;
    if (typeof this.fetchImpl !== "function") {
      throw new BtauthConfigError("A Fetch API implementation is required");
    }
    this.requestTimeoutMs = cfg.requestTimeoutMs ?? DEFAULT_REQUEST_TIMEOUT_MS;
    if (!Number.isFinite(this.requestTimeoutMs) || this.requestTimeoutMs <= 0) {
      throw new RangeError("requestTimeoutMs must be greater than 0");
    }
    if (
      cfg.netuid !== undefined &&
      (!Number.isInteger(cfg.netuid) || cfg.netuid < 0)
    ) {
      throw new RangeError("netuid must be a non-negative integer");
    }
    if (
      cfg.receiver !== undefined &&
      cfg.serviceHotkey !== undefined &&
      cfg.receiver !== cfg.serviceHotkey
    ) {
      throw new BtauthConfigError(
        "receiver and serviceHotkey are aliases and must be equal when both are set",
      );
    }
    this.configuredReceiver = cfg.receiver ?? cfg.serviceHotkey;

    const hasSigner = cfg.signer !== undefined;
    const keySources = KEY_SOURCE_KEYS.filter(
      (key) => cfg[key] !== undefined && cfg[key] !== null && cfg[key] !== "",
    );
    if (hasSigner && keySources.length > 0) {
      throw new BtauthConfigError(
        "provide either a signer or a key source, not both",
      );
    }
    if (!hasSigner && keySources.length === 0) {
      throw new BtauthConfigError(
        "a signer or key source is required (signer, uri, mnemonic, seed, wallet+hotkey, keyfile, or keyfileJson)",
      );
    }
    if (!hasSigner && keySources.length > 1) {
      throw new BtauthConfigError(
        `provide exactly one key source (got ${keySources.join(", ")})`,
      );
    }
    if (cfg.wallet !== undefined && cfg.hotkey === undefined) {
      throw new BtauthConfigError("hotkey name is required when loading from a wallet");
    }
    if (cfg.hotkey !== undefined && cfg.wallet === undefined) {
      throw new BtauthConfigError("wallet name is required when loading by hotkey name");
    }
    if (cfg.signer !== undefined) {
      assertSignerShape(cfg.signer);
      this.signer = cfg.signer;
    }
  }

  /** Resolves the signer (lazy key loading) and returns this client. */
  async ready(): Promise<this> {
    await this.ensureSigner();
    return this;
  }

  /** Signer SS58 address once resolved. */
  get hotkey(): string {
    return this.requireSignerSync().ss58Address;
  }

  /** Signing scheme once resolved. */
  get scheme(): BtauthScheme {
    return this.requireSignerSync().scheme;
  }

  /** Default org slug: explicit organization, else the signer SS58 as-is. */
  async resolveOrganization(): Promise<string> {
    const explicit = this.config.organization?.trim();
    if (explicit) return explicit;
    return (await this.ensureSigner()).ss58Address;
  }

  /** Org-scoped API path using the resolved organization slug. */
  async orgPath(path: string): Promise<string> {
    const org = await this.resolveOrganization();
    return `/tha/v3/orgs/${encodeURIComponent(org)}${path}`;
  }

  /** Fetches and parses the service document (cached per client unless refresh). */
  async serviceDocument(
    options: GammaServiceDocumentOptions = {},
  ): Promise<ServiceDocument> {
    const url =
      options.url ?? this.config.serviceDocumentUrl ?? DEFAULT_SERVICE_DOCUMENT_URL;
    assertHttpUrl(url, "serviceDocumentUrl");
    if (
      !options.refresh &&
      options.url === undefined &&
      this.documentCache?.url === url
    ) {
      return this.documentCache.document;
    }
    if (!options.refresh && this.documentPromise?.url === url) {
      return this.documentPromise.promise;
    }
    const promise = this.fetchServiceDocument(url, options);
    this.documentPromise = { url, promise };
    try {
      return await promise;
    } finally {
      if (this.documentPromise?.promise === promise) this.documentPromise = undefined;
    }
  }

  /** Resolves the service hotkey and gamma balance URL from the service document. */
  async resolveGammaPayment(
    document?: ServiceDocument,
  ): Promise<ResolvedGammaPayment> {
    const doc = document ?? (await this.serviceDocument());
    const docUrl =
      this.documentCache?.document === doc
        ? this.documentCache.url
        : (this.config.serviceDocumentUrl ?? DEFAULT_SERVICE_DOCUMENT_URL);
    const { serviceHotkey, netuid } = this.selectPublisher(doc, docUrl);
    const balanceUrl = this.gammaPaymentBalanceUrl(doc, docUrl);
    return { serviceHotkey, balanceUrl, netuid };
  }

  private gammaPaymentBalanceUrl(doc: ServiceDocument, docUrl: string): string {
    const payment = doc.payments?.find((entry) => entry.type === "gamma");
    if (!payment) {
      throw new ServiceDocumentError(
        "service document has no gamma payment entry",
      );
    }
    if (payment.signature !== BTAUTH_PROTOCOL) {
      throw new ServiceDocumentError(
        `gamma payment signature ${JSON.stringify(payment.signature)} is not supported; expected ${BTAUTH_PROTOCOL}`,
      );
    }
    if (typeof payment.balance !== "string" || !payment.balance.trim()) {
      throw new ServiceDocumentError(
        "gamma payment is missing a balance URL",
      );
    }
    const balanceUrl = resolveUrlValue(payment.balance, docUrl);
    assertHttpUrl(balanceUrl, "gamma payment balance URL");
    return balanceUrl;
  }

  /** GET <balance>?hotkey=<ss58>; public by default, signed when `signed: true`. */
  async balance(options: GammaBalanceOptions = {}): Promise<GammaBalance> {
    const signed = options.signed ?? false;
    // Public lookups with an explicit hotkey must not force lazy key loading.
    const signer =
      signed || options.hotkey === undefined ? await this.ensureSigner() : undefined;
    const hotkey = options.hotkey ?? signer!.ss58Address;
    if (!hotkey) throw new BtauthConfigError("hotkey is required");
    if (signed && signer && hotkey !== signer.ss58Address) {
      throw new BtauthConfigError(
        "signed balance requests must query the signer's own hotkey (Targon rejects mismatched ?hotkey= with 400 INVALID_QUERY_PARAM)",
      );
    }

    let balanceUrl = options.url ?? this.config.balanceUrl;
    if (!balanceUrl) {
      if (options.receiver === undefined) {
        balanceUrl = (await this.resolveGammaPayment()).balanceUrl;
      } else {
        // Per-request receiver override: fetch/validate the document against
        // that receiver rather than the configured/default one.
        const docUrl =
          this.documentCache?.url ??
          this.config.serviceDocumentUrl ??
          DEFAULT_SERVICE_DOCUMENT_URL;
        let doc = this.documentCache?.document;
        if (!doc) {
          assertHttpUrl(docUrl, "serviceDocumentUrl");
          doc = await this.fetchServiceDocument(docUrl, {}, options.receiver);
        } else if (options.receiver !== null) {
          this.selectPublisher(doc, docUrl, options.receiver);
        }
        balanceUrl = this.gammaPaymentBalanceUrl(doc, docUrl);
      }
    }
    const url = assertHttpUrl(
      /^https?:\/\//i.test(balanceUrl)
        ? balanceUrl
        : `${this.baseUrl}${balanceUrl.startsWith("/") ? "" : "/"}${balanceUrl}`,
      "balanceUrl",
    );
    url.searchParams.set("hotkey", hotkey);

    const response = await this.send({
      method: "GET",
      url,
      bodyBytes: new Uint8Array(0),
      fetchBody: undefined,
      signed,
      receiver: options.receiver,
      signer,
      headers: {},
      signal: options.signal,
      timeoutMs: options.timeoutMs,
      fallback: `Balance request failed with status`,
    });
    return parseGammaBalance(await response.json());
  }

  /** Signed (default) or unsigned HTTP request to the service with exact btauth/1 signing. */
  async request<T>(
    method: string,
    path: string,
    options: GammaRequestOptions = {},
  ): Promise<T> {
    if (options.body !== undefined && options.rawBody !== undefined) {
      throw new BtauthConfigError("provide either body or rawBody, not both");
    }
    const signed = options.signed ?? this.config.signRequests ?? true;
    const signer = signed ? await this.ensureSigner() : undefined;
    const normalizedMethod = method.trim().toUpperCase();
    if (!normalizedMethod) throw new BtauthConfigError("method is required");

    let url: URL;
    if (/^https?:\/\//i.test(path)) {
      url = assertHttpUrl(path, "path");
    } else {
      url = assertHttpUrl(
        `${this.baseUrl}${path.startsWith("/") ? "" : "/"}${path}`,
        "path",
      );
    }
    for (const [key, value] of Object.entries(options.query ?? {})) {
      if (value !== undefined) url.searchParams.set(key, String(value));
    }

    let bodyBytes: Uint8Array = new Uint8Array(0);
    let fetchBody: BodyInit | undefined;
    let contentType = options.contentType;
    if (options.rawBody !== undefined) {
      if (!(options.rawBody instanceof Uint8Array)) {
        throw new BtauthConfigError("rawBody must be a Uint8Array");
      }
      bodyBytes = options.rawBody;
      fetchBody = options.rawBody as unknown as BodyInit;
      contentType ??= "application/octet-stream";
    } else if (options.body !== undefined) {
      const text = JSON.stringify(options.body);
      bodyBytes = new TextEncoder().encode(text);
      fetchBody = text;
      contentType ??= "application/json";
    }

    const headers: Record<string, string> = { Accept: "application/json" };
    if (contentType) headers["Content-Type"] = contentType;
    for (const [key, value] of Object.entries(options.headers ?? {})) {
      headers[key] = value;
    }

    const response = await this.send({
      method: normalizedMethod,
      url,
      bodyBytes,
      fetchBody,
      signed,
      receiver: options.receiver,
      signer,
      headers,
      signal: options.signal,
      timeoutMs: options.timeoutMs,
      fallback: `Targon API request failed with status`,
    });
    if (response.status === 204) return undefined as T;
    return (await response.json()) as T;
  }

  /**
   * EXPERIMENTAL: btauth/1 headers for a WebSocket upgrade request (GET, empty
   * body, target = path + query). Whether the service accepts btauth/1 on
   * WebSocket upgrades is unconfirmed; pass these to a header-capable
   * WebSocket client (e.g. `ws` with `{ headers }`). Browsers cannot set
   * upgrade headers.
   */
  async webSocketHeaders(
    url: string | URL,
    options: GammaWebSocketOptions = {},
  ): Promise<BtauthHeaders> {
    const signer = await this.ensureSigner();
    const receiver =
      options.receiver !== undefined
        ? await this.resolveExplicitReceiver(options.receiver)
        : await this.resolveReceiverForRequest();
    return signWebSocketUpgrade(signer, url, {
      receiver,
      nonceNs: options.nonceNs,
      nonce: this.config.nonce,
      sha256Hex: this.config.sha256Hex,
    });
  }

  private requireSignerSync(): BtauthSigner {
    if (!this.signer) {
      throw new BtauthConfigError(
        "GammaClient signer is not resolved yet; await client.ready() first",
      );
    }
    return this.signer;
  }

  private async ensureSigner(): Promise<BtauthSigner> {
    if (this.signer) return this.signer;
    if (!this.signerPromise) {
      const keyOptions: LoadHotkeyOptions = {};
      for (const key of KEY_SOURCE_KEYS) {
        const value = this.config[key];
        if (value !== undefined && value !== null && value !== "") {
          (keyOptions as Record<string, unknown>)[key] = value;
        }
      }
      if (this.config.path !== undefined) keyOptions.path = this.config.path;
      if (this.config.password !== undefined) keyOptions.password = this.config.password;
      if (this.config.scheme !== undefined) keyOptions.scheme = this.config.scheme;
      if (this.config.hotkey !== undefined) keyOptions.hotkey = this.config.hotkey;
      if (this.config.walletPath !== undefined) keyOptions.walletPath = this.config.walletPath;
      // Static import cannot work: btauth-keys loads optional @polkadot peers lazily.
      this.signerPromise = import("./btauth-keys.js")
        .then(({ loadHotkeySigner }) => loadHotkeySigner(keyOptions))
        .then((signer) => {
          assertSignerShape(signer);
          this.signer = signer;
          return signer;
        });
    }
    return this.signerPromise;
  }

  private isDefaultServiceDocumentUrl(): boolean {
    const url = this.config.serviceDocumentUrl ?? DEFAULT_SERVICE_DOCUMENT_URL;
    return url === DEFAULT_SERVICE_DOCUMENT_URL;
  }

  private async fetchServiceDocument(
    url: string,
    options: GammaServiceDocumentOptions,
    expectedReceiver: string | null = this.configuredReceiver ?? DEFAULT_RECEIVER,
  ): Promise<ServiceDocument> {
    const controller = new AbortController();
    const timeoutMs = options.timeoutMs ?? this.requestTimeoutMs;
    const timeout = setTimeout(() => controller.abort(), timeoutMs);
    const abort = () => controller.abort(options.signal?.reason);
    if (options.signal?.aborted) abort();
    options.signal?.addEventListener("abort", abort, { once: true });
    try {
      const response = await this.fetchImpl(url, {
        method: "GET",
        headers: { Accept: "application/json" },
        signal: controller.signal,
      });
      if (!response.ok) {
        const rawBody = await response.text();
        throw apiError(
          response.status,
          parseErrorBody(rawBody),
          `Service document request failed with status ${response.status}`,
        );
      }
      const rawBytes = new Uint8Array(await response.arrayBuffer());
      if (rawBytes.byteLength > MAX_SERVICE_DOCUMENT_BYTES) {
        throw new ServiceDocumentError(
          `service document exceeds the 8 MiB limit (${rawBytes.byteLength} bytes)`,
        );
      }
      let raw: unknown;
      try {
        raw = JSON.parse(new TextDecoder().decode(rawBytes));
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        throw new ServiceDocumentError(`service document is not valid JSON: ${message}`);
      }
      const document = parseServiceDocument(raw, url);
      const gammaPayment = document.payments?.find((entry) => entry.type === "gamma");
      if (gammaPayment) {
        if ((document.publishers ?? []).length === 0) {
          throw new ServiceDocumentError(
            "service document has a gamma payment but no publishers",
          );
        }
        if (gammaPayment.signature === BTAUTH_PROTOCOL && !gammaPayment.balance?.trim()) {
          throw new ServiceDocumentError(
            'gamma payment "btauth/1" requires a balance URL',
          );
        }
      }
      // Whenever a document is fetched, the receiver in use for this request
      // (per-request override, configured receiver, or the pinned Targon
      // default) must appear in its publishers. An unbound request (null) has
      // no receiver to validate.
      if (expectedReceiver !== null) {
        const listed = (document.publishers ?? []).some(
          (publisher) =>
            publisher.hotkey === expectedReceiver &&
            (this.config.netuid === undefined || publisher.netuid === this.config.netuid),
        );
        if (!listed) {
          throw new ServiceDocumentError(
            `receiver ${expectedReceiver} is not listed in the service document publishers${
              this.config.netuid !== undefined ? ` for netuid ${this.config.netuid}` : ""
            }`,
          );
        }
      }
      this.documentCache = { url, document };
      return document;
    } finally {
      clearTimeout(timeout);
      options.signal?.removeEventListener("abort", abort);
    }
  }

  private selectPublisher(
    doc: ServiceDocument,
    docUrl: string,
    receiverOverride?: string,
  ): { serviceHotkey: string; netuid?: number } {
    const publishers = (doc.publishers ?? []).filter(
      (publisher) => typeof publisher.hotkey === "string" && publisher.hotkey,
    );
    if (publishers.length === 0) {
      throw new ServiceDocumentError(
        "service document has no publishers; cannot resolve the service hotkey",
      );
    }
    const receiver = receiverOverride ?? this.configuredReceiver ?? DEFAULT_RECEIVER;
    const match = publishers.find(
      (publisher) =>
        publisher.hotkey === receiver &&
        (this.config.netuid === undefined || publisher.netuid === this.config.netuid),
    );
    if (!match) {
      throw new ServiceDocumentError(
        `receiver ${receiver} is not listed in the service document publishers${
          this.config.netuid !== undefined ? ` for netuid ${this.config.netuid}` : ""
        } (document ${docUrl})`,
      );
    }
    return { serviceHotkey: receiver, netuid: match.netuid };
  }

  private async resolveExplicitReceiver(receiver: string | null): Promise<string | null> {
    if (receiver === null) return null;
    if (this.documentCache) {
      return this.selectPublisher(
        this.documentCache.document,
        this.documentCache.url,
        receiver,
      ).serviceHotkey;
    }
    const url = this.config.serviceDocumentUrl ?? DEFAULT_SERVICE_DOCUMENT_URL;
    assertHttpUrl(url, "serviceDocumentUrl");
    const document = await this.fetchServiceDocument(url, {}, receiver);
    return this.selectPublisher(document, url, receiver).serviceHotkey;
  }

  private async resolveReceiverForRequest(): Promise<string | null> {
    // Trust the pinned Targon receiver without a network fetch only for the
    // default document URL with no explicit receiver. Any custom document URL
    // or explicit receiver validates against the fetched document's publishers.
    if (
      this.configuredReceiver === undefined &&
      this.isDefaultServiceDocumentUrl() &&
      this.documentCache === undefined
    ) {
      return DEFAULT_RECEIVER;
    }
    const doc = this.documentCache?.document ?? (await this.serviceDocument());
    const docUrl =
      this.documentCache?.url ??
      this.config.serviceDocumentUrl ??
      DEFAULT_SERVICE_DOCUMENT_URL;
    return this.selectPublisher(doc, docUrl).serviceHotkey;
  }

  private async send(input: {
    method: string;
    url: URL;
    bodyBytes: Uint8Array;
    fetchBody: BodyInit | undefined;
    signed: boolean;
    receiver?: string | null;
    signer?: BtauthSigner;
    headers: Record<string, string>;
    signal?: AbortSignal;
    timeoutMs?: number;
    fallback: string;
  }): Promise<Response> {
    const headers = { ...input.headers };
    let signed = input.signed;
    if (signed) {
      if (!input.signer) {
        throw new BtauthConfigError("signer is required for signed requests");
      }
      if (input.bodyBytes.byteLength > MAX_SIGNED_BODY_BYTES) {
        throw new PayloadTooLargeError(
          413,
          `request body exceeds the 1 MiB signed request limit (${input.bodyBytes.byteLength} bytes)`,
          "REQUEST_BODY_TOO_LARGE",
        );
      }
      const receiver =
        input.receiver !== undefined
          ? await this.resolveExplicitReceiver(input.receiver)
          : await this.resolveReceiverForRequest();
      const signedHeaders = await signBtauthRequest(input.signer, {
        method: input.method,
        target: input.url.pathname + input.url.search,
        body: input.bodyBytes,
        receiver,
        nonce: this.config.nonce,
        sha256Hex: this.config.sha256Hex,
      });
      stripBtauthHeaders(headers);
      for (const key of Object.keys(headers)) {
        if (key.toLowerCase() === "authorization") delete headers[key];
      }
      Object.assign(headers, signedHeaders);
    } else {
      signed = false;
    }

    const controller = new AbortController();
    const timeoutMs = input.timeoutMs ?? this.requestTimeoutMs;
    const timeout = setTimeout(() => controller.abort(), timeoutMs);
    const abort = () => controller.abort(input.signal?.reason);
    if (input.signal?.aborted) abort();
    input.signal?.addEventListener("abort", abort, { once: true });
    try {
      const response = await this.fetchImpl(input.url.toString(), {
        method: input.method,
        headers,
        body: input.fetchBody,
        signal: controller.signal,
        ...(signed ? { redirect: "manual" as const } : {}),
      });
      if (signed && (response.type === "opaqueredirect" || response.status === 0)) {
        throw new TargonApiError(
          0,
          "Signed request was redirected (opaque redirect); btauth/1 requests are not followed across redirects",
          "REDIRECT_NOT_ALLOWED",
        );
      }
      if (!response.ok) {
        const rawBody = await response.text();
        throw apiError(
          response.status,
          parseErrorBody(rawBody),
          `${input.fallback} ${response.status}`,
          undefined,
          { btauth: signed },
        );
      }
      return response;
    } finally {
      clearTimeout(timeout);
      input.signal?.removeEventListener("abort", abort);
    }
  }
}

function assertSignerShape(signer: BtauthSigner): void {
  if (typeof signer !== "object" || signer === null) {
    throw new BtauthConfigError("signer is required");
  }
  if (typeof signer.ss58Address !== "string" || !signer.ss58Address.trim()) {
    throw new BtauthConfigError("signer.ss58Address must be a non-empty ss58 address");
  }
  if (signer.scheme !== "sr25519" && signer.scheme !== "ed25519") {
    throw new BtauthConfigError(
      `unsupported signer scheme ${JSON.stringify(signer.scheme)}; expected sr25519 or ed25519`,
    );
  }
  if (typeof signer.sign !== "function") {
    throw new BtauthConfigError("signer.sign must be a function");
  }
}

export function createGammaClient(config: GammaConfig): GammaClient {
  return new GammaClient(config);
}
