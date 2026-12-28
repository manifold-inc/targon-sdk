import { resolveApiKey } from "./auth.js";
import {
  DEFAULT_RECEIVER,
  MAX_SIGNED_BODY_BYTES,
  formatMethod,
  signBtauthRequest,
  signWebSocketUpgrade,
  type BtauthHeaders,
  type BtauthSigner,
} from "./btauth.js";
import {
  BtauthConfigError,
  PayloadTooLargeError,
  TargonApiError,
  apiError,
  type ApiErrorBody,
} from "./errors.js";
import { GammaClient, type GammaConfig } from "./gamma.js";
import { SandboxesService } from "./sandboxes.js";
import { SandboxTemplatesService } from "./templates.js";

export const DEFAULT_BASE_URL = "https://api.targon.com";
export const API_VERSION = "/tha/v3";
export const DEFAULT_REQUEST_TIMEOUT_MS = 30_000;

export type TargonAuthMode = "apiKey" | "btauth" | "none";

export interface BtauthClientConfig {
  signer: BtauthSigner;
  /** Receiver/service hotkey; undefined uses DEFAULT_RECEIVER, null sends an unbound request. */
  receiver?: string | null;
  nonce?: () => bigint | string;
  sha256Hex?: (data: Uint8Array) => Promise<string> | string;
}

export interface TargonClientConfig {
  /** Required unless auth is "btauth" (defaults to the signer SS58 as-is). */
  organization?: string;
  apiKey?: string;
  baseUrl?: string;
  fetch?: typeof fetch;
  requestTimeoutMs?: number;
  /** Default "btauth" when btauth config is present, otherwise "apiKey". */
  auth?: TargonAuthMode;
  btauth?: BtauthClientConfig;
  /** Optional mounted gamma namespace (service document, balance, signed requests). */
  gamma?: GammaConfig;
}

export interface TargonRequestOptions {
  body?: unknown;
  rawBody?: Uint8Array;
  contentType?: string;
  query?: Record<string, string | number | undefined>;
  signal?: AbortSignal;
  timeoutMs?: number;
  workloadUID?: string;
  auth?: TargonAuthMode;
  /** Per-request receiver override for btauth mode; null sends an unbound request. */
  receiver?: string | null;
  headers?: Record<string, string>;
}

export interface TargonSignedHeadersOptions {
  body?: Uint8Array;
  query?: Record<string, string | number | undefined>;
  receiver?: string | null;
}

export class TargonClient {
  readonly organization: string;
  readonly sandboxes: SandboxesService;
  readonly sandboxTemplates: SandboxTemplatesService;
  readonly gamma?: GammaClient;
  private readonly apiKey?: string;
  private readonly authMode: TargonAuthMode;
  private readonly btauth?: BtauthClientConfig;
  private readonly baseUrl: string;
  private readonly fetchImpl: typeof fetch;
  private readonly requestTimeoutMs: number;

  constructor(config: TargonClientConfig) {
    const authMode: TargonAuthMode =
      config.auth ?? (config.btauth ? "btauth" : "apiKey");
    if (authMode !== "apiKey" && authMode !== "btauth" && authMode !== "none") {
      throw new BtauthConfigError(
        `auth must be "apiKey", "btauth", or "none" (got ${JSON.stringify(authMode)})`,
      );
    }
    this.authMode = authMode;
    const validateBtauth = (
      btauth: BtauthClientConfig | undefined,
    ): BtauthClientConfig => {
      if (!btauth || !btauth.signer) {
        throw new BtauthConfigError(
          'auth "btauth" requires btauth.signer (load one with loadHotkeySigner from @targon/sdk/btauth)',
        );
      }
      if (
        typeof btauth.signer.ss58Address !== "string" ||
        !btauth.signer.ss58Address.trim()
      ) {
        throw new BtauthConfigError("btauth.signer.ss58Address must be a non-empty ss58 address");
      }
      if (btauth.signer.scheme !== "sr25519" && btauth.signer.scheme !== "ed25519") {
        throw new BtauthConfigError(
          `unsupported signer scheme ${JSON.stringify(btauth.signer.scheme)}; expected sr25519 or ed25519`,
        );
      }
      if (typeof btauth.signer.sign !== "function") {
        throw new BtauthConfigError("btauth.signer.sign must be a function");
      }
      return btauth;
    };
    if (authMode === "btauth") {
      const btauth = validateBtauth(config.btauth);
      this.btauth = btauth;
      // Hotkey mode defaults the org slug to the signer SS58 as-is
      // (overridable; pending backend confirmation on slug case).
      this.organization =
        config.organization?.trim() || btauth.signer.ss58Address;
    } else {
      if (config.btauth) this.btauth = validateBtauth(config.btauth);
      this.organization = (config.organization ?? "").trim();
      if (!this.organization) throw new Error("organization is required");
      if (authMode === "apiKey") {
        this.apiKey = resolveApiKey(config.apiKey);
      } else if (config.apiKey?.trim()) {
        this.apiKey = config.apiKey.trim();
      }
    }
    if (authMode === "btauth" && config.apiKey?.trim() && !this.apiKey) {
      this.apiKey = config.apiKey.trim();
    }
    this.baseUrl = (config.baseUrl ?? DEFAULT_BASE_URL).replace(/\/+$/, "");
    this.fetchImpl = config.fetch ?? globalThis.fetch;
    if (typeof this.fetchImpl !== "function") {
      throw new Error("A Fetch API implementation is required");
    }
    this.requestTimeoutMs = config.requestTimeoutMs ?? DEFAULT_REQUEST_TIMEOUT_MS;
    if (!Number.isFinite(this.requestTimeoutMs) || this.requestTimeoutMs <= 0) {
      throw new RangeError("requestTimeoutMs must be greater than 0");
    }
    this.sandboxTemplates = new SandboxTemplatesService(this);
    this.sandboxes = new SandboxesService(this, this.sandboxTemplates);
    if (config.gamma) {
      const gammaConfig: GammaConfig = {
        fetch: config.fetch,
        requestTimeoutMs: config.requestTimeoutMs,
        baseUrl: this.baseUrl,
        ...config.gamma,
      };
      const isSet = (value: unknown): boolean =>
        value !== undefined && value !== null && value !== "";
      const hasGammaKeySource =
        isSet(gammaConfig.signer) ||
        isSet(gammaConfig.uri) ||
        isSet(gammaConfig.mnemonic) ||
        isSet(gammaConfig.seed) ||
        isSet(gammaConfig.wallet) ||
        isSet(gammaConfig.keyfile) ||
        isSet(gammaConfig.keyfileJson);
      // Mounted gamma inherits the btauth signer and baseUrl, but keeps its
      // own receiver (pinned Targon default unless gamma.receiver is set).
      if (!hasGammaKeySource && this.btauth?.signer) {
        gammaConfig.signer = this.btauth.signer;
      }
      this.gamma = new GammaClient(gammaConfig);
    }
  }

  orgPath(path: string): string {
    return `${API_VERSION}/orgs/${encodeURIComponent(this.organization)}${path}`;
  }

  absoluteUrl(
    path: string,
    query?: Record<string, string | number | undefined>,
  ): string {
    return this.buildUrl(path, query).toString();
  }

  private buildUrl(
    path: string,
    query?: Record<string, string | number | undefined>,
  ): URL {
    if (typeof path !== "string" || !path) {
      throw new BtauthConfigError("path is required");
    }
    if (/^[a-z][a-z0-9+.-]*:/i.test(path)) {
      throw new BtauthConfigError(
        `absolute URLs are not allowed here; pass a path relative to baseUrl (got ${JSON.stringify(path)})`,
      );
    }
    const base = new URL(this.baseUrl);
    let url: URL;
    try {
      url = new URL(
        `${this.baseUrl}${path.startsWith("/") ? "" : "/"}${path}`,
      );
    } catch {
      throw new BtauthConfigError(`invalid request path ${JSON.stringify(path)}`);
    }
    // Never let a path change the target origin: the Bearer API key is only
    // ever attached to requests on the configured API base origin.
    if (url.origin !== base.origin) {
      throw new BtauthConfigError(
        `refusing to send requests to ${url.origin}; configured API base origin is ${base.origin}`,
      );
    }
    for (const [key, value] of Object.entries(query ?? {})) {
      if (value !== undefined) url.searchParams.set(key, String(value));
    }
    return url;
  }

  websocketUrl(path: string): string {
    const url = this.buildUrl(path);
    url.protocol = url.protocol === "http:" ? "ws:" : "wss:";
    return url.toString();
  }

  private effectiveReceiver(receiver?: string | null): string | null {
    if (receiver !== undefined) return receiver;
    if (!this.btauth) return null;
    return this.btauth.receiver !== undefined
      ? this.btauth.receiver
      : DEFAULT_RECEIVER;
  }

  private assertBtauth(): BtauthClientConfig {
    if (!this.btauth) {
      throw new BtauthConfigError(
        'btauth signing requires auth "btauth" with a configured signer',
      );
    }
    return this.btauth;
  }

  /** Builds signed btauth/1 headers for an arbitrary method/path without sending. */
  async signedHeaders(
    method: string,
    path: string,
    options: TargonSignedHeadersOptions = {},
  ): Promise<BtauthHeaders> {
    const btauth = this.assertBtauth();
    const url = this.buildUrl(path, options.query);
    return signBtauthRequest(btauth.signer, {
      method,
      target: url.pathname + url.search,
      body: options.body,
      receiver: this.effectiveReceiver(options.receiver),
      nonce: btauth.nonce,
      sha256Hex: btauth.sha256Hex,
    });
  }

  /**
   * EXPERIMENTAL: btauth/1 headers for a WebSocket upgrade request (GET, empty
   * body, target = url.pathname + url.search). Whether the service accepts
   * btauth/1 on WebSocket upgrades is unconfirmed by the backend; pass these
   * to a header-capable WebSocket client (e.g. `ws` with `{ headers }`).
   */
  async webSocketHeaders(
    url: string | URL,
    options: { receiver?: string | null; nonceNs?: bigint | string } = {},
  ): Promise<BtauthHeaders> {
    const btauth = this.assertBtauth();
    return signWebSocketUpgrade(btauth.signer, url, {
      receiver: this.effectiveReceiver(options.receiver),
      nonceNs: options.nonceNs,
      nonce: btauth.nonce,
      sha256Hex: btauth.sha256Hex,
    });
  }

  async request<T>(
    method: string,
    path: string,
    options: TargonRequestOptions = {},
  ): Promise<T> {
    if (options.body !== undefined && options.rawBody !== undefined) {
      throw new TypeError("provide either body or rawBody, not both");
    }
    const authMode = options.auth ?? this.authMode;
    if (authMode !== "apiKey" && authMode !== "btauth" && authMode !== "none") {
      throw new BtauthConfigError(
        `auth must be "apiKey", "btauth", or "none" (got ${JSON.stringify(authMode)})`,
      );
    }
    const signed = authMode === "btauth";
    const normalizedMethod = formatMethod(method);
    const url = this.buildUrl(path, options.query);

    let bodyBytes: Uint8Array = new Uint8Array(0);
    let fetchBody: BodyInit | undefined;
    let contentType = options.contentType;
    if (options.rawBody !== undefined) {
      if (!(options.rawBody instanceof Uint8Array)) {
        throw new TypeError("rawBody must be a Uint8Array");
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
    if (contentType !== undefined) headers["Content-Type"] = contentType;
    if (authMode === "apiKey") {
      if (!this.apiKey) {
        throw new BtauthConfigError(
          'auth "apiKey" requires an apiKey (pass apiKey or set TARGON_API_KEY)',
        );
      }
      headers.Authorization = `Bearer ${this.apiKey}`;
    }
    for (const [key, value] of Object.entries(options.headers ?? {})) {
      headers[key] = value;
    }
    if (signed) {
      if (bodyBytes.byteLength > MAX_SIGNED_BODY_BYTES) {
        throw new PayloadTooLargeError(
          413,
          `request body exceeds the 1 MiB signed request limit (${bodyBytes.byteLength} bytes)`,
          "REQUEST_BODY_TOO_LARGE",
          options.workloadUID,
        );
      }
      const btauth = this.assertBtauth();
      for (const key of Object.keys(headers)) {
        const lower = key.toLowerCase();
        // Hotkey mode never sends Authorization and never lets callers inject X-Bittensor-*.
        if (lower === "authorization" || lower.startsWith("x-bittensor-")) {
          delete headers[key];
        }
      }
      const signedHeaders = await signBtauthRequest(btauth.signer, {
        method: normalizedMethod,
        target: url.pathname + url.search,
        body: bodyBytes,
        receiver: this.effectiveReceiver(options.receiver),
        nonce: btauth.nonce,
        sha256Hex: btauth.sha256Hex,
      });
      Object.assign(headers, signedHeaders);
    }

    const controller = new AbortController();
    const timeoutMs = options.timeoutMs ?? this.requestTimeoutMs;
    const timeout = setTimeout(() => controller.abort(), timeoutMs);
    const abort = () => controller.abort(options.signal?.reason);
    if (options.signal?.aborted) abort();
    options.signal?.addEventListener("abort", abort, { once: true });

    try {
      const response = await this.fetchImpl(url.toString(), {
        method: normalizedMethod,
        headers,
        body: fetchBody,
        signal: controller.signal,
        ...(signed ? { redirect: "manual" as const } : {}),
      });

      if (signed && (response.type === "opaqueredirect" || response.status === 0)) {
        throw new TargonApiError(
          0,
          "Signed request was redirected (opaque redirect); btauth/1 requests are not followed across redirects",
          "REDIRECT_NOT_ALLOWED",
          options.workloadUID,
        );
      }
      if (!response.ok) {
        let body: ApiErrorBody = {};
        const rawBody = await response.text();
        try {
          body = JSON.parse(rawBody) as ApiErrorBody;
        } catch {
          if (rawBody.trim()) {
            body = { error: rawBody.trim() };
          }
        }
        throw apiError(
          response.status,
          body,
          `Targon API request failed with status ${response.status}`,
          options.workloadUID,
          { btauth: signed },
        );
      }
      if (response.status === 204) return undefined as T;
      return (await response.json()) as T;
    } finally {
      clearTimeout(timeout);
      options.signal?.removeEventListener("abort", abort);
    }
  }
}

export function createClient(config: TargonClientConfig): TargonClient {
  return new TargonClient(config);
}
