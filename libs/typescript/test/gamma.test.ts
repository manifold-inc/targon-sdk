import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  AccessTicketError,
  BTAUTH_PROTOCOL,
  BT_HEADER_CRYPTO,
  BT_HEADER_HOTKEY,
  BT_HEADER_NONCE,
  BT_HEADER_RECEIVER,
  BT_HEADER_SIGNATURE,
  BT_HEADER_VERSION,
  BtauthAuthError,
  BtauthConfigError,
  BtauthError,
  DEFAULT_RECEIVER,
  DEFAULT_SERVICE_DOCUMENT_URL,
  GammaClient,
  HotkeyLoadError,
  InsufficientBalanceError,
  PayloadTooLargeError,
  SandboxUnavailableError,
  ServiceDocumentError,
  TargonApiError,
  TargonClient,
  createGammaClient,
  parseGammaBalance,
  parseServiceDocument,
  sha256Hex,
  signBtauthRequest,
  signWebSocketUpgrade,
  type GammaConfig,
} from "../src/index.js";
import { loadHotkeySigner } from "../src/btauth-keys.js";
import {
  header,
  headerNames,
  json,
  mockFetch,
  readFixture,
  signatureOf,
  signedCall,
  verifySr25519,
} from "./helpers.js";

interface ErrorSample {
  status: number;
  body: { error: string; reason?: string };
}

interface Fixtures {
  full: Record<string, unknown>;
  minimal: Record<string, unknown>;
  unknown: Record<string, unknown>;
  relative: Record<string, unknown>;
  otherPublisher: Record<string, unknown>;
  invalidNoPublishers: Record<string, unknown>;
  invalidMissingBtauth: Record<string, unknown>;
  invalidMissingBalance: Record<string, unknown>;
  balance: Record<string, Record<string, unknown>>;
  errors: Record<string, ErrorSample>;
  btauth: {
    vectors: {
      sr25519: {
        payload: string;
        body: string;
        method: string;
        target: string;
        nonce: string;
        sender_ss58: string;
        receiver_ss58: string;
      };
    };
    service: { receiver: string; balance_url: string; document_url: string };
  };
}

const fixtures: Fixtures = {
  full: readFixture("service-document.json"),
  minimal: readFixture("service-document-minimal.json"),
  unknown: readFixture("service-document-unknown-fields.json"),
  relative: readFixture("service-document-relative-urls.json"),
  otherPublisher: readFixture("service-document-other-publisher.json"),
  invalidNoPublishers: readFixture("service-document-invalid-no-publishers.json"),
  invalidMissingBtauth: readFixture("service-document-invalid-missing-btauth.json"),
  invalidMissingBalance: readFixture("service-document-invalid-missing-balance.json"),
  balance: readFixture("balance-samples.json"),
  errors: readFixture("error-samples.json"),
  btauth: readFixture("btauth-v1.json"),
};

const alice = await loadHotkeySigner({ uri: "//Alice" });
const bob = await loadHotkeySigner({ uri: "//Bob" });
const EMPTY_SHA256 =
  "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

function gamma(
  fetch: typeof globalThis.fetch,
  config: Partial<GammaConfig> = {},
): GammaClient {
  return new GammaClient({
    signer: alice,
    fetch,
    ...config,
  });
}

describe("service document parsing and validation", () => {
  it("parses the live Targon document fixture", () => {
    const doc = parseServiceDocument(
      fixtures.full,
      "https://targon.com/bittensor/gamma.json",
    );
    assert.equal(doc.version, 1);
    assert.equal(doc.name, "Targon");
    assert.match(doc.description ?? "", /confidential GPUs/);
    assert.equal(doc.docs, "https://docs.targon.com/guides/how-to-pay#gamma");
    assert.deepEqual(doc.publishers, [
      { netuid: 4, hotkey: fixtures.btauth.service.receiver },
    ]);
    assert.deepEqual(doc.services, [
      {
        type: "openapi",
        endpoint: "https://targon.com/bittensor/openapi.json",
      },
    ]);
    assert.deepEqual(doc.payments, [
      {
        type: "gamma",
        signature: BTAUTH_PROTOCOL,
        balance: fixtures.btauth.service.balance_url,
      },
    ]);
  });

  it("skips unknown fields and unknown service/payment types", () => {
    const doc = parseServiceDocument(fixtures.unknown);
    assert.equal("extra_top_level" in doc, false);
    assert.equal("unknown" in doc, false);
    assert.deepEqual(doc.publishers, [
      { netuid: 4, hotkey: fixtures.btauth.service.receiver },
      { netuid: 999, hotkey: alice.ss58Address },
    ]);
    assert.deepEqual(doc.services, [
      { type: "openapi", endpoint: "https://example.com/openapi.json" },
      {
        type: "http",
        endpoint: "https://example.com/api",
        spec: "https://example.com/http-openapi.json",
      },
    ]);
    assert.equal(doc.services?.some((entry) => entry.type === "grpc"), false);
    assert.deepEqual(doc.payments, [
      {
        type: "gamma",
        signature: BTAUTH_PROTOCOL,
        balance: "https://example.com/balance",
      },
    ]);
    assert.equal(doc.payments?.some((entry) => entry.type === "x402"), false);
    assert.deepEqual(doc.keys, {
      create: { operationId: "createApiKey" },
      list: { operationId: "listApiKeys" },
      revoke: { operationId: "deleteApiKey" },
    });
    assert.equal(doc.pricing, "https://example.com/pricing.json");
    assert.equal(doc.docs, "https://example.com/docs");
  });

  it("resolves relative URLs against the document URL", () => {
    const doc = parseServiceDocument(
      fixtures.relative,
      "https://example.com/services/gamma.json",
    );
    assert.equal(doc.services?.[0]?.endpoint, "https://example.com/services/openapi.json");
    assert.equal(doc.services?.[1]?.endpoint, "https://example.com/api");
    assert.equal(doc.services?.[1]?.spec, "https://example.com/services/spec.json");
    assert.equal(doc.payments?.[0]?.balance, "https://example.com/balance");
    assert.equal(doc.pricing, "https://example.com/services/pricing.json");
    assert.equal(doc.docs, "https://example.com/docs");
  });

  it("rejects non-object documents", () => {
    for (const value of [null, undefined, [], "x", 1]) {
      assert.throws(() => parseServiceDocument(value), ServiceDocumentError);
    }
  });

  it("resolves the default Targon document and validates the default receiver", async () => {
    const fetch = mockFetch(json(fixtures.full));
    const client = gamma(fetch, { receiver: undefined });
    const doc = await client.serviceDocument();
    assert.equal(doc.version, 1);
    assert.equal(fetch.calls.length, 1);
    assert.equal(String(fetch.calls[0]![0]), DEFAULT_SERVICE_DOCUMENT_URL);
    assert.equal(header((fetch.calls[0]![1] as RequestInit).headers, "Authorization"), undefined);
    assert.equal(header((fetch.calls[0]![1] as RequestInit).headers, BT_HEADER_SIGNATURE), undefined);

    const payment = await client.resolveGammaPayment();
    assert.deepEqual(payment, {
      serviceHotkey: DEFAULT_RECEIVER,
      balanceUrl: fixtures.btauth.service.balance_url,
      netuid: 4,
    });

    // Cached unless refresh is requested.
    await client.serviceDocument();
    assert.equal(fetch.calls.length, 1);
  });

  it("rejects a default receiver absent from the document publishers", async () => {
    const fetch = mockFetch(json(fixtures.otherPublisher));
    const client = gamma(fetch, { receiver: undefined });
    await assert.rejects(client.serviceDocument(), /not listed in the service document publishers/);
    assert.equal(fetch.calls.length, 1);
  });

  it("validates the receiver against publishers whenever a document is fetched", async () => {
    // Custom document URL without an explicit receiver uses the pinned Targon
    // default and errors when that receiver is absent from publishers.
    const defaultOnCustom = gamma(
      mockFetch(json(fixtures.otherPublisher)),
      {
        receiver: undefined,
        serviceDocumentUrl: "https://example.com/gamma.json",
      },
    );
    await assert.rejects(
      defaultOnCustom.resolveGammaPayment(),
      /not listed in the service document publishers/,
    );

    const explicit = gamma(
      mockFetch(json(fixtures.otherPublisher)),
      {
        receiver: alice.ss58Address,
        serviceDocumentUrl: "https://example.com/gamma.json",
      },
    );
    assert.deepEqual(await explicit.resolveGammaPayment(), {
      serviceHotkey: alice.ss58Address,
      balanceUrl: "https://example.com/balance",
      netuid: 4,
    });

    const mismatch = gamma(
      mockFetch(json(fixtures.otherPublisher)),
      {
        receiver: DEFAULT_RECEIVER,
        serviceDocumentUrl: "https://example.com/gamma.json",
      },
    );
    await assert.rejects(mismatch.resolveGammaPayment(), /not listed/);

    // A custom receiver on the default document URL still fetches and validates.
    const customReceiverFetch = mockFetch(json(fixtures.full));
    const customReceiver = gamma(customReceiverFetch, {
      receiver: alice.ss58Address,
    });
    await assert.rejects(customReceiver.request("GET", "/me/balance"), /not listed/);
    assert.equal(customReceiverFetch.calls.length, 1);
    assert.equal(String(customReceiverFetch.calls[0]![0]), DEFAULT_SERVICE_DOCUMENT_URL);

    // Per-request receiver overrides are validated the same way.
    const overrideFetch = mockFetch(json(fixtures.full));
    await assert.rejects(
      gamma(overrideFetch).request("GET", "/me/balance", {
        receiver: bob.ss58Address,
      }),
      /not listed/,
    );
    assert.equal(overrideFetch.calls.length, 1);
    assert.equal(String(overrideFetch.calls[0]![0]), DEFAULT_SERVICE_DOCUMENT_URL);

    // A per-request override listed in a custom document succeeds (doc + API).
    const overrideDocFetch = mockFetch(json(fixtures.otherPublisher), json({ ok: true }));
    const overrideDocClient = gamma(overrideDocFetch, {
      serviceDocumentUrl: "https://example.com/gamma.json",
      baseUrl: "https://api.example.test",
    });
    assert.deepEqual(
      await overrideDocClient.request("GET", "/thing", { receiver: alice.ss58Address }),
      { ok: true },
    );
    assert.equal(overrideDocFetch.calls.length, 2);
    assert.equal(String(overrideDocFetch.calls[0]![0]), "https://example.com/gamma.json");
    assert.equal(String(overrideDocFetch.calls[1]![0]), "https://api.example.test/thing");
    assert.equal(
      header((overrideDocFetch.calls[1]![1] as RequestInit).headers, BT_HEADER_RECEIVER),
      alice.ss58Address,
    );
    assert.equal(
      await verifySr25519(
        (await signedCall(overrideDocFetch.calls[1]!)).payload,
        signatureOf(overrideDocFetch.calls[1]!),
        alice.ss58Address,
      ),
      true,
    );

    // The same override works for experimental WebSocket upgrade headers.
    const wsFetch = mockFetch(json(fixtures.otherPublisher));
    const wsClient = gamma(wsFetch, {
      serviceDocumentUrl: "https://example.com/gamma.json",
    });
    const wsHeaders = await wsClient.webSocketHeaders("wss://example.test/ws?x=1", {
      receiver: alice.ss58Address,
      nonceNs: 1752076800000000000n,
    });
    assert.equal(wsHeaders[BT_HEADER_RECEIVER], alice.ss58Address);
    assert.equal(
      await verifySr25519(
        [
          "btauth/1",
          "sr25519",
          "GET",
          "/ws?x=1",
          EMPTY_SHA256,
          "1752076800000000000",
          alice.ss58Address,
          alice.ss58Address,
        ].join("\n"),
        wsHeaders[BT_HEADER_SIGNATURE],
        alice.ss58Address,
      ),
      true,
    );
    assert.equal(wsFetch.calls.length, 1);

    // Signed balance with a per-request receiver resolves the balance URL from
    // the document validated against that receiver.
    const balanceFetch = mockFetch(
      json(fixtures.otherPublisher),
      json(fixtures.balance.full),
    );
    const balanceClient = gamma(balanceFetch, {
      serviceDocumentUrl: "https://example.com/gamma.json",
    });
    assert.deepEqual(
      await balanceClient.balance({ signed: true, receiver: alice.ss58Address }),
      fixtures.balance.full,
    );
    assert.equal(balanceFetch.calls.length, 2);
    assert.equal(String(balanceFetch.calls[0]![0]), "https://example.com/gamma.json");
    const balanceCall = balanceFetch.calls[1]!;
    assert.equal(
      String(balanceCall[0]),
      `https://example.com/balance?hotkey=${alice.ss58Address}`,
    );
    assert.equal(
      header((balanceCall[1] as RequestInit).headers, BT_HEADER_RECEIVER),
      alice.ss58Address,
    );
    assert.equal(
      await verifySr25519(
        (await signedCall(balanceCall)).payload,
        signatureOf(balanceCall),
        alice.ss58Address,
      ),
      true,
    );

    // Unbound per-request receiver (null) sends no receiver header and no fetch.
    const unboundFetch = mockFetch(json({ ok: true }));
    await gamma(unboundFetch).request("GET", "/thing", { receiver: null });
    assert.equal(unboundFetch.calls.length, 1);
    const unboundCall = await signedCall(unboundFetch.calls[0]!);
    assert.equal(header(unboundCall.headers, BT_HEADER_RECEIVER), undefined);
    assert.equal(unboundCall.payload.split("\n")[7], "-");

    // Multi-publisher document: the pinned default matches its netuid 4 entry.
    const multiDefault = gamma(
      mockFetch(json(fixtures.unknown)),
      {
        receiver: undefined,
        serviceDocumentUrl: "https://example.com/gamma.json",
      },
    );
    assert.deepEqual(await multiDefault.resolveGammaPayment(), {
      serviceHotkey: DEFAULT_RECEIVER,
      balanceUrl: "https://example.com/balance",
      netuid: 4,
    });

    // Selecting another publisher requires configuring it explicitly.
    const otherNetuid = gamma(
      mockFetch(json(fixtures.unknown)),
      {
        receiver: undefined,
        netuid: 999,
        serviceDocumentUrl: "https://example.com/gamma.json",
      },
    );
    await assert.rejects(otherNetuid.resolveGammaPayment(), /not listed.*netuid 999/);

    const explicitNetuid = gamma(
      mockFetch(json(fixtures.unknown)),
      {
        receiver: alice.ss58Address,
        netuid: 999,
        serviceDocumentUrl: "https://example.com/gamma.json",
      },
    );
    assert.deepEqual(await explicitNetuid.resolveGammaPayment(), {
      serviceHotkey: alice.ss58Address,
      balanceUrl: "https://example.com/balance",
      netuid: 999,
    });

    const wrongNetuid = gamma(
      mockFetch(json(fixtures.unknown)),
      {
        receiver: alice.ss58Address,
        netuid: 4,
        serviceDocumentUrl: "https://example.com/gamma.json",
      },
    );
    await assert.rejects(wrongNetuid.resolveGammaPayment(), /not listed.*netuid 4/);
  });

  it("rejects invalid gamma documents", async () => {
    // Structural document errors surface at serviceDocument(); unsupported
    // payment signatures surface at resolveGammaPayment().
    for (const [doc, pattern] of [
      [fixtures.invalidNoPublishers, /no publishers/],
      [fixtures.invalidMissingBalance, /balance/],
    ] as [Record<string, unknown>, RegExp][]) {
      const client = gamma(mockFetch(json(doc)), {
        receiver: DEFAULT_RECEIVER,
        serviceDocumentUrl: "https://example.com/gamma.json",
      });
      await assert.rejects(client.serviceDocument(), pattern);
    }
    const cases: [Record<string, unknown>, RegExp][] = [
      [fixtures.invalidNoPublishers, /no publishers/],
      [fixtures.invalidMissingBtauth, /signature|not supported/],
      [fixtures.invalidMissingBalance, /balance/],
    ];
    for (const [doc, pattern] of cases) {
      const client = gamma(mockFetch(json(doc)), {
        receiver: DEFAULT_RECEIVER,
        serviceDocumentUrl: "https://example.com/gamma.json",
      });
      await assert.rejects(client.resolveGammaPayment(), pattern);
    }
  });

  it("surfaces service document HTTP, JSON, and size failures", async () => {
    const serverError = gamma(mockFetch(json({ error: "boom" }, 500)));
    await assert.rejects(
      serverError.serviceDocument(),
      (error: unknown) => error instanceof TargonApiError && error.status === 500,
    );

    const badJson = gamma(
      mockFetch(new Response("not json", { status: 200 })),
    );
    await assert.rejects(badJson.serviceDocument(), ServiceDocumentError);

    const oversized = {
      ok: true,
      arrayBuffer: async () => new ArrayBuffer(8 * 1024 * 1024 + 1),
    } as unknown as Response;
    const tooLarge = gamma(mockFetch(oversized));
    await assert.rejects(tooLarge.serviceDocument(), /8 MiB/);

    const fetch = mockFetch(json(fixtures.full), json(fixtures.minimal));
    const refreshed = gamma(fetch, { receiver: undefined });
    const first = await refreshed.serviceDocument();
    const second = await refreshed.serviceDocument({ refresh: true });
    assert.equal(fetch.calls.length, 2);
    assert.equal(first.name, "Targon");
    assert.equal(second.name, undefined);
    assert.deepEqual(second.publishers, [
      { netuid: 4, hotkey: DEFAULT_RECEIVER },
    ]);
    assert.deepEqual(second.payments, [
      {
        type: "gamma",
        signature: BTAUTH_PROTOCOL,
        balance: "https://api.targon.com/tha/v3/me/balance",
      },
    ]);
  });
});

describe("GammaClient signed requests", () => {
  it("reproduces the golden payload from the wire and verifies the signature", async () => {
    // Custom receiver (fixture //Bob) requires a fetched document listing it.
    const fetch = mockFetch(
      json({
        ...fixtures.full,
        publishers: [{ netuid: 4, hotkey: bob.ss58Address }],
      }),
      json({ ok: true }),
    );
    const client = gamma(fetch, {
      baseUrl: "https://example.test",
      receiver: bob.ss58Address,
      serviceDocumentUrl: "https://example.com/gamma.json",
      nonce: () => 1752076800000000000n,
    });
    const result = await client.request<{ ok: boolean }>("POST", "/generate", {
      query: { stream: "false" },
      rawBody: new TextEncoder().encode('{"prompt": "hello"}'),
      contentType: "application/json",
    });
    assert.deepEqual(result, { ok: true });
    assert.equal(fetch.calls.length, 2);
    assert.equal(String(fetch.calls[0]![0]), "https://example.com/gamma.json");
    const call = fetch.calls[1]!;
    assert.equal(String(call[0]), "https://example.test/generate?stream=false");
    const init = call[1] as RequestInit;
    assert.equal(init.method, "POST");
    assert.equal(init.redirect, "manual");
    assert.equal(header(init.headers, "Authorization"), undefined);
    assert.equal(header(init.headers, "Content-Type"), "application/json");
    assert.equal(header(init.headers, "Accept"), "application/json");
    assert.equal(header(init.headers, BT_HEADER_VERSION), "1");
    assert.equal(header(init.headers, BT_HEADER_HOTKEY), alice.ss58Address);
    assert.equal(header(init.headers, BT_HEADER_RECEIVER), bob.ss58Address);
    assert.equal(header(init.headers, BT_HEADER_NONCE), "1752076800000000000");
    assert.equal(header(init.headers, BT_HEADER_CRYPTO), undefined);

    const rebuilt = await signedCall(call);
    assert.equal(rebuilt.payload, fixtures.btauth.vectors.sr25519.payload);
    assert.equal(
      await verifySr25519(
        rebuilt.payload,
        signatureOf(call),
        fixtures.btauth.vectors.sr25519.sender_ss58,
      ),
      true,
    );
  });

  it("re-signs a retry with a distinct nonce and verifies both signatures", async () => {
    const fetch = mockFetch(
      json({ error: "auth temporarily unavailable", reason: "AUTH_UNAVAILABLE" }, 503),
      json({ ok: true }),
    );
    const client = gamma(fetch, { baseUrl: "https://example.test" });
    await assert.rejects(
      client.request("POST", "/generate", { body: { prompt: "hello" } }),
      SandboxUnavailableError,
    );
    assert.deepEqual(
      await client.request("POST", "/generate", { body: { prompt: "hello" } }),
      { ok: true },
    );
    assert.equal(fetch.calls.length, 2, "no automatic retry");
    const first = await signedCall(fetch.calls[0]!);
    const second = await signedCall(fetch.calls[1]!);
    const firstNonce = header(first.headers, BT_HEADER_NONCE)!;
    const secondNonce = header(second.headers, BT_HEADER_NONCE)!;
    assert.notEqual(firstNonce, secondNonce);
    assert.equal(first.payload.includes(firstNonce), true);
    assert.equal(second.payload.includes(secondNonce), true);
    assert.equal(
      await verifySr25519(first.payload, signatureOf(fetch.calls[0]!), alice.ss58Address),
      true,
    );
    assert.equal(
      await verifySr25519(second.payload, signatureOf(fetch.calls[1]!), alice.ss58Address),
      true,
    );
  });

  it("hashes the exact bytes on the wire for JSON, UTF-8, raw binary, and empty bodies", async () => {
    const fetch = mockFetch(json({ ok: 1 }), json({ ok: 2 }), json({ ok: 3 }), json({ ok: 4 }));
    const client = gamma(fetch, { baseUrl: "https://example.test" });

    await client.request("POST", "/json", { body: { z: 1, a: "hé 🌍" } });
    await client.request("PUT", "/binary", {
      rawBody: new Uint8Array([0, 255, 128, 1]),
    });
    await client.request("GET", "/empty");
    await client.request("PATCH", "/rawtext", {
      rawBody: new TextEncoder().encode('{"manual":  true}'),
      contentType: "application/json",
    });

    const jsonCall = await signedCall(fetch.calls[0]!);
    assert.equal(new TextDecoder().decode(jsonCall.bodyBytes), '{"z":1,"a":"hé 🌍"}');
    assert.equal(
      header(jsonCall.headers, "Content-Type"),
      "application/json",
    );
    const expectedJsonSha = await sha256Hex(jsonCall.bodyBytes);
    assert.ok(jsonCall.payload.includes(expectedJsonSha));
    assert.equal(
      await verifySr25519(jsonCall.payload, signatureOf(fetch.calls[0]!), alice.ss58Address),
      true,
    );

    const binaryCall = await signedCall(fetch.calls[1]!);
    assert.deepEqual(binaryCall.bodyBytes, new Uint8Array([0, 255, 128, 1]));
    assert.equal(header(binaryCall.headers, "Content-Type"), "application/octet-stream");
    assert.ok(binaryCall.payload.includes(await sha256Hex(new Uint8Array([0, 255, 128, 1]))));
    assert.equal(
      await verifySr25519(binaryCall.payload, signatureOf(fetch.calls[1]!), alice.ss58Address),
      true,
    );

    const emptyCall = await signedCall(fetch.calls[2]!);
    assert.equal(emptyCall.bodyBytes.byteLength, 0);
    assert.ok(emptyCall.payload.includes(EMPTY_SHA256));
    assert.equal(
      await verifySr25519(emptyCall.payload, signatureOf(fetch.calls[2]!), alice.ss58Address),
      true,
    );

    const rawTextCall = await signedCall(fetch.calls[3]!);
    assert.equal(header(rawTextCall.headers, "Content-Type"), "application/json");
    assert.equal(new TextDecoder().decode(rawTextCall.bodyBytes), '{"manual":  true}');
    assert.equal(
      await verifySr25519(rawTextCall.payload, signatureOf(fetch.calls[3]!), alice.ss58Address),
      true,
    );
  });

  it("normalizes lowercase methods once for both signing and the wire", async () => {
    const fetch = mockFetch(json({ ok: true }), json({ ok: true }));
    const client = gamma(fetch, { baseUrl: "https://example.test" });
    await client.request("patch", "/generate", { body: { x: 1 } });
    const gammaInit = fetch.calls[0]![1] as RequestInit;
    assert.equal(gammaInit.method, "PATCH");
    const gammaCall = await signedCall(fetch.calls[0]!);
    assert.equal(gammaCall.payload.split("\n")[2], "PATCH");
    assert.equal(
      await verifySr25519(gammaCall.payload, signatureOf(fetch.calls[0]!), alice.ss58Address),
      true,
    );

    const targonFetch = mockFetch(json({ ok: true }));
    const targon = new TargonClient({
      organization: "acme",
      auth: "btauth",
      btauth: { signer: alice, receiver: bob.ss58Address },
      fetch: targonFetch,
    });
    await targon.request("patch", "/tha/v3/orgs/acme/workloads/wrk-1");
    const init = targonFetch.calls[0]![1] as RequestInit;
    assert.equal(init.method, "PATCH");
    const call = await signedCall(targonFetch.calls[0]!);
    assert.equal(call.method, "PATCH");
    assert.equal(call.payload.split("\n")[2], "PATCH");
    assert.equal(
      await verifySr25519(call.payload, signatureOf(targonFetch.calls[0]!), alice.ss58Address),
      true,
    );
  });

  it("signs the wire path plus query, including percent-encoding", async () => {
    const fetch = mockFetch(json({ ok: true }));
    const client = gamma(fetch, { baseUrl: "https://example.test/base" });
    await client.request("GET", "/a%20b", { query: { q: "a b", x: "1&2" } });
    const call = fetch.calls[0]!;
    const url = String(call[0]);
    assert.equal(url, "https://example.test/base/a%20b?q=a+b&x=1%262");
    const rebuilt = await signedCall(call);
    assert.equal(rebuilt.target, "/base/a%20b?q=a+b&x=1%262");
    assert.equal(
      await verifySr25519(rebuilt.payload, signatureOf(call), alice.ss58Address),
      true,
    );
  });

  it("supports unsigned requests and strips caller attempts to override auth headers", async () => {
    const fetch = mockFetch(json({ public: true }), json({ signed: true }));
    const client = gamma(fetch, { baseUrl: "https://example.test" });
    const result = await client.request<{ public: boolean }>("GET", "/public", {
      signed: false,
      headers: { "X-Custom": "1" },
    });
    assert.deepEqual(result, { public: true });
    const unsignedInit = fetch.calls[0]![1] as RequestInit;
    assert.equal(header(unsignedInit.headers, "X-Custom"), "1");
    assert.equal(header(unsignedInit.headers, BT_HEADER_SIGNATURE), undefined);
    assert.equal(header(unsignedInit.headers, "Authorization"), undefined);
    assert.equal(unsignedInit.redirect, undefined);

    await client.request("POST", "/private", {
      body: { ok: true },
      headers: {
        Authorization: "Bearer caller-should-be-stripped",
        "X-Bittensor-Signature": "0xdead",
        "X-Bittensor-Nonce": "1",
        "X-Custom": "keep",
      },
    });
    const signedInit = fetch.calls[1]![1] as RequestInit;
    assert.equal(header(signedInit.headers, "Authorization"), undefined);
    assert.equal(header(signedInit.headers, "X-Custom"), "keep");
    assert.notEqual(header(signedInit.headers, BT_HEADER_SIGNATURE), "0xdead");
    assert.notEqual(header(signedInit.headers, BT_HEADER_NONCE), "1");
    const rebuilt = await signedCall(fetch.calls[1]!);
    assert.equal(
      await verifySr25519(rebuilt.payload, signatureOf(fetch.calls[1]!), alice.ss58Address),
      true,
    );
  });

  it("defaults the receiver to the Targon service hotkey and resolves custom documents", async () => {
    // Default document URL + no explicit receiver trusts the pinned constant
    // without fetching gamma.json.
    const defaultFetch = mockFetch(json({ ok: true }));
    const defaultClient = gamma(defaultFetch, { receiver: undefined });
    await defaultClient.request("GET", "/me/balance");
    assert.equal(header((defaultFetch.calls[0]![1] as RequestInit).headers, BT_HEADER_RECEIVER), DEFAULT_RECEIVER);
    assert.equal(defaultFetch.calls.length, 1);

    // A custom document URL is fetched and the pinned receiver must be listed;
    // mismatch errors before the API request is sent.
    const rejectedFetch = mockFetch(json(fixtures.otherPublisher));
    const rejected = gamma(rejectedFetch, {
      receiver: undefined,
      serviceDocumentUrl: "https://example.com/gamma.json",
      baseUrl: "https://api.example.test",
    });
    await assert.rejects(rejected.request("GET", "/thing"), /not listed/);
    assert.equal(rejectedFetch.calls.length, 1);
    assert.equal(String(rejectedFetch.calls[0]![0]), "https://example.com/gamma.json");

    // An explicit receiver on the custom document validates and is used.
    const customFetch = mockFetch(json(fixtures.otherPublisher), json({ ok: true }));
    const customClient = gamma(customFetch, {
      receiver: alice.ss58Address,
      serviceDocumentUrl: "https://example.com/gamma.json",
      baseUrl: "https://api.example.test",
    });
    assert.deepEqual(await customClient.request("GET", "/thing"), { ok: true });
    assert.equal(customFetch.calls.length, 2);
    assert.equal(String(customFetch.calls[0]![0]), "https://example.com/gamma.json");
    assert.equal(String(customFetch.calls[1]![0]), "https://api.example.test/thing");
    assert.equal(
      header((customFetch.calls[1]![1] as RequestInit).headers, BT_HEADER_RECEIVER),
      alice.ss58Address,
    );
  });

  it("maps 402/401/403/413/503 and redirects without retrying", async () => {
    for (const sample of [
      fixtures.errors["402_insufficient_balance"]!,
      fixtures.errors["402_insufficient_balance_without_reason"]!,
    ]) {
      const fetch = mockFetch(json(sample.body, sample.status));
      const client = gamma(fetch);
      const error = await client.request("POST", "/generate", { body: { x: 1 } }).catch((caught) => caught);
      assert.ok(error instanceof InsufficientBalanceError);
      assert.ok(error instanceof TargonApiError);
      assert.equal(error.status, 402);
      assert.equal(error.message, sample.body.error);
      assert.equal(error.reason, sample.body.reason);
      assert.equal(fetch.calls.length, 1);
    }

    for (const key of [
      "401_missing_api_token",
      "401_invalid_signature_headers",
      "401_stale_signature",
      "401_unauthorized",
    ]) {
      const sample = fixtures.errors[key]!;
      const fetch = mockFetch(json(sample.body, sample.status));
      const client = gamma(fetch);
      const error = await client.request("GET", "/me/balance").catch((caught) => caught);
      assert.ok(error instanceof BtauthAuthError, key);
      assert.equal(error.status, 401);
      assert.equal(error.reason, sample.body.reason);
      assert.equal(error.message, sample.body.error);
      assert.equal(fetch.calls.length, 1);
    }

    const badQuery = fixtures.errors["400_invalid_query_param"]!;
    const badQueryFetch = mockFetch(json(badQuery.body, badQuery.status));
    const badQueryError = await gamma(badQueryFetch)
      .request("GET", "/me/balance")
      .catch((caught) => caught);
    assert.ok(badQueryError instanceof TargonApiError);
    assert.equal(badQueryError instanceof BtauthAuthError, false);
    assert.equal(badQueryError.status, 400);
    assert.equal(badQueryError.reason, "INVALID_QUERY_PARAM");

    const forbiddenFetch = mockFetch(json({ error: "forbidden", reason: "POLICY_REJECTED" }, 403));
    const forbidden = await gamma(forbiddenFetch)
      .request("POST", "/generate")
      .catch((caught) => caught);
    assert.ok(forbidden instanceof TargonApiError);
    assert.equal(forbidden instanceof BtauthAuthError, false);
    assert.equal(forbidden.status, 403);
    assert.equal(forbidden.reason, "POLICY_REJECTED");

    const tooLargeFetch = mockFetch(json({ error: "too large", reason: "REQUEST_BODY_TOO_LARGE" }, 413));
    const tooLarge = await gamma(tooLargeFetch)
      .request("POST", "/generate", { body: { x: 1 } })
      .catch((caught) => caught);
    assert.ok(tooLarge instanceof PayloadTooLargeError);
    assert.equal(tooLarge.status, 413);

    const redirectFetch = mockFetch(new Response(null, { status: 302, headers: { Location: "https://elsewhere.test/" } }));
    const redirect = await gamma(redirectFetch)
      .request("POST", "/generate", { body: { x: 1 } })
      .catch((caught) => caught);
    assert.ok(redirect instanceof TargonApiError);
    assert.equal(redirect.status, 302);
    assert.equal((redirectFetch.calls[0]![1] as RequestInit).redirect, "manual");

    const opaqueFetch = mockFetch({ type: "opaqueredirect", status: 0, ok: false } as unknown as Response);
    const opaque = await gamma(opaqueFetch)
      .request("GET", "/me/balance")
      .catch((caught) => caught);
    assert.ok(opaque instanceof TargonApiError);
    assert.equal(opaque.status, 0);
    assert.equal(opaque.reason, "REDIRECT_NOT_ALLOWED");
  });

  it("rejects signed bodies over 1 MiB before fetch", async () => {
    const fetch = mockFetch();
    const client = gamma(fetch);
    await assert.rejects(
      client.request("POST", "/upload", {
        rawBody: new Uint8Array(1024 * 1024 + 1),
      }),
      PayloadTooLargeError,
    );
    assert.equal(fetch.calls.length, 0);
    // Unsigned requests are not subject to the signed 1 MiB guard.
    const unsignedFetch = mockFetch(json({ ok: true }));
    await gamma(unsignedFetch).request("POST", "/upload", {
      signed: false,
      rawBody: new Uint8Array(1024 * 1024 + 1),
    });
    assert.equal(unsignedFetch.calls.length, 1);
  });
});

describe("GammaClient balance", () => {
  it("passes every balance sample through as decimal strings", async () => {
    const samples: [string, Record<string, unknown>][] = [
      ["full", fixtures.balance.full!],
      ["zeros", fixtures.balance.zeros!],
      ["unknown_hotkey_zeros", fixtures.balance.unknown_hotkey_zeros!],
      ["missing_fields", fixtures.balance.missing_fields!],
      ["only_hotkey", fixtures.balance.only_hotkey!],
      ["empty", fixtures.balance.empty!],
      ["unknown_fields", fixtures.balance.unknown_fields!],
    ];
    for (const [name, sample] of samples) {
      const client = gamma(mockFetch(json(sample)), {
        balanceUrl: "https://api.targon.com/tha/v3/me/balance",
      });
      assert.deepEqual(await client.balance(), sample, name);
    }
    assert.deepEqual(parseGammaBalance(fixtures.balance.full), fixtures.balance.full);
    assert.throws(() => parseGammaBalance({ credited_usd: 5 }), BtauthError);
    assert.throws(() => parseGammaBalance({ used_usd: "abc" }), BtauthError);
    assert.throws(() => parseGammaBalance(null), BtauthError);
  });

  it("queries the signer hotkey by default and preserves existing query params", async () => {
    const fetch = mockFetch(json(fixtures.balance.full));
    const client = gamma(fetch, {
      balanceUrl: "https://api.targon.com/tha/v3/me/balance?org=acme&hotkey=stale",
    });
    const result = await client.balance();
    assert.deepEqual(result, fixtures.balance.full);
    assert.equal(fetch.calls.length, 1);
    const url = new URL(String(fetch.calls[0]![0]));
    assert.equal(url.origin + url.pathname, "https://api.targon.com/tha/v3/me/balance");
    assert.equal(url.searchParams.get("org"), "acme");
    assert.equal(url.searchParams.get("hotkey"), alice.ss58Address);
    const init = fetch.calls[0]![1] as RequestInit;
    assert.equal(init.method, "GET");
    assert.equal(header(init.headers, "Authorization"), undefined);
    assert.equal(header(init.headers, BT_HEADER_SIGNATURE), undefined);

    const explicit = mockFetch(json(fixtures.balance.unknown_hotkey_zeros));
    const explicitClient = gamma(explicit, {
      balanceUrl: "https://api.targon.com/tha/v3/me/balance",
    });
    await explicitClient.balance({ hotkey: bob.ss58Address });
    assert.equal(
      new URL(String(explicit.calls[0]![0])).searchParams.get("hotkey"),
      bob.ss58Address,
    );
  });

  it("signs balance requests when signed: true and rejects mismatched hotkeys", async () => {
    const fetch = mockFetch(json(fixtures.balance.full));
    const client = gamma(fetch, {
      balanceUrl: "https://api.targon.com/tha/v3/me/balance",
    });
    const result = await client.balance({ signed: true });
    assert.deepEqual(result, fixtures.balance.full);
    const call = fetch.calls[0]!;
    const init = call[1] as RequestInit;
    assert.equal(init.redirect, "manual");
    assert.equal(header(init.headers, "Authorization"), undefined);
    assert.equal(header(init.headers, BT_HEADER_RECEIVER), DEFAULT_RECEIVER);
    const rebuilt = await signedCall(call);
    assert.equal(rebuilt.target, `/tha/v3/me/balance?hotkey=${alice.ss58Address}`);
    assert.ok(rebuilt.payload.includes(EMPTY_SHA256));
    assert.equal(
      await verifySr25519(rebuilt.payload, signatureOf(call), alice.ss58Address),
      true,
    );

    const mismatch = mockFetch();
    const mismatchClient = gamma(mismatch, {
      balanceUrl: "https://api.targon.com/tha/v3/me/balance",
    });
    await assert.rejects(
      mismatchClient.balance({ signed: true, hotkey: bob.ss58Address }),
      BtauthConfigError,
    );
    assert.equal(mismatch.calls.length, 0);
  });

  it("does not load lazy key sources for unsigned balance lookups with an explicit hotkey", async () => {
    const fetch = mockFetch(json(fixtures.balance.full));
    const client = new GammaClient({
      keyfile: "/nonexistent/hotkey",
      balanceUrl: "https://api.targon.com/tha/v3/me/balance",
      fetch,
    });
    assert.deepEqual(await client.balance({ hotkey: bob.ss58Address }), fixtures.balance.full);
    assert.equal(fetch.calls.length, 1);
    await assert.rejects(client.balance({ signed: true }), HotkeyLoadError);
  });

  it("resolves the balance URL from the service document when not overridden", async () => {
    const fetch = mockFetch(json(fixtures.full), json(fixtures.balance.full));
    const client = gamma(fetch, { receiver: undefined });
    assert.deepEqual(await client.balance(), fixtures.balance.full);
    assert.equal(fetch.calls.length, 2);
    assert.equal(String(fetch.calls[0]![0]), DEFAULT_SERVICE_DOCUMENT_URL);
    assert.equal(
      String(fetch.calls[1]![0]),
      `https://api.targon.com/tha/v3/me/balance?hotkey=${alice.ss58Address}`,
    );
  });

  it("maps 402 from a signed balance request to InsufficientBalanceError exactly once", async () => {
    const sample = fixtures.errors["402_insufficient_balance"]!;
    const fetch = mockFetch(json(sample.body, sample.status));
    const client = gamma(fetch, {
      balanceUrl: "https://api.targon.com/tha/v3/me/balance",
    });
    const error = await client.balance({ signed: true }).catch((caught) => caught);
    assert.ok(error instanceof InsufficientBalanceError);
    assert.equal(error.status, 402);
    assert.equal(error.reason, "INSUFFICIENT_BALANCE");
    assert.equal(error.message, "insufficient_balance");
    assert.equal(fetch.calls.length, 1);
  });
});

describe("GammaClient configuration", () => {
  it("validates configuration and resolves lazy key sources", () => {
    assert.throws(() => new GammaClient({}), BtauthConfigError);
    assert.throws(
      () => new GammaClient({ uri: "//Alice", mnemonic: "abandon" }),
      BtauthConfigError,
    );
    assert.throws(
      () => new GammaClient({ signer: alice, uri: "//Alice" }),
      BtauthConfigError,
    );
    assert.throws(
      () => new GammaClient({ signer: alice, wallet: "w" }),
      BtauthConfigError,
    );
    assert.throws(
      () => new GammaClient({ signer: alice, hotkey: "h" }),
      BtauthConfigError,
    );
    assert.throws(
      () => new GammaClient({ signer: alice, receiver: "a", serviceHotkey: "b" }),
      BtauthConfigError,
    );
    assert.throws(
      () => new GammaClient({ signer: alice, netuid: -1 }),
      RangeError,
    );
    assert.throws(
      () => new GammaClient({ signer: alice, netuid: 1.5 }),
      RangeError,
    );
    assert.throws(
      () => new GammaClient({ signer: alice, requestTimeoutMs: 0 }),
      RangeError,
    );
    assert.throws(
      () => new GammaClient({ signer: alice, baseUrl: "ftp://example.test" }),
      BtauthConfigError,
    );

    const client = createGammaClient({
      uri: "//Alice",
      organization: "my-org",
      fetch: mockFetch(),
    });
    assert.ok(client instanceof GammaClient);
    assert.throws(() => client.hotkey, BtauthConfigError);
    return client.ready().then(async () => {
      assert.equal(client.hotkey, alice.ss58Address);
      assert.equal(client.scheme, "sr25519");
      assert.equal(await client.resolveOrganization(), "my-org");
      assert.equal(
        await client.orgPath("/workloads"),
        "/tha/v3/orgs/my-org/workloads",
      );

      const defaultOrg = createGammaClient({ uri: "//Alice", fetch: mockFetch() });
      assert.equal(await defaultOrg.resolveOrganization(), alice.ss58Address);
      assert.equal(
        await defaultOrg.orgPath("/workloads"),
        `/tha/v3/orgs/${encodeURIComponent(alice.ss58Address)}/workloads`,
      );
    });
  });
});

describe("TargonClient hotkey mode", () => {
  it("sends no Authorization header and defaults organization to the signer ss58", async () => {
    const fetch = mockFetch(json({ remaining_usd: "3.75" }));
    const client = new TargonClient({
      auth: "btauth",
      btauth: { signer: alice, nonce: () => 1752076800000000000n },
      fetch,
    });
    assert.equal(client.organization, alice.ss58Address);
    const result = await client.request<{ remaining_usd: string }>(
      "GET",
      "/tha/v3/me/balance",
    );
    assert.deepEqual(result, { remaining_usd: "3.75" });
    assert.equal(fetch.calls.length, 1);
    const call = fetch.calls[0]!;
    assert.equal(String(call[0]), "https://api.targon.com/tha/v3/me/balance");
    const init = call[1] as RequestInit;
    assert.equal(init.redirect, "manual");
    assert.equal(header(init.headers, "Authorization"), undefined);
    assert.equal(headerNames(init.headers).includes("Authorization"), false);
    assert.equal(header(init.headers, BT_HEADER_VERSION), "1");
    assert.equal(header(init.headers, BT_HEADER_HOTKEY), alice.ss58Address);
    assert.equal(header(init.headers, BT_HEADER_RECEIVER), DEFAULT_RECEIVER);
    assert.equal(header(init.headers, BT_HEADER_NONCE), "1752076800000000000");
    assert.equal(header(init.headers, BT_HEADER_CRYPTO), undefined);
    const rebuilt = await signedCall(call);
    assert.equal(rebuilt.target, "/tha/v3/me/balance");
    assert.ok(rebuilt.payload.includes(EMPTY_SHA256));
    assert.equal(
      await verifySr25519(rebuilt.payload, signatureOf(call), alice.ss58Address),
      true,
    );
  });

  it("accepts organization overrides and defaults btauth when btauth config is present", async () => {
    const fetch = mockFetch(json({ ok: true }));
    const client = new TargonClient({
      organization: "my-org",
      btauth: { signer: alice, receiver: bob.ss58Address },
      fetch,
    });
    assert.equal(client.organization, "my-org");
    await client.request("GET", "/tha/v3/orgs/my-org/workloads");
    const init = fetch.calls[0]![1] as RequestInit;
    assert.equal(header(init.headers, "Authorization"), undefined);
    assert.equal(header(init.headers, BT_HEADER_RECEIVER), bob.ss58Address);
    assert.equal(String(fetch.calls[0]![0]), "https://api.targon.com/tha/v3/orgs/my-org/workloads");
    assert.equal(
      await verifySr25519(
        (await signedCall(fetch.calls[0]!)).payload,
        signatureOf(fetch.calls[0]!),
        alice.ss58Address,
      ),
      true,
    );
    assert.throws(
      () => new TargonClient({ auth: "btauth", fetch: mockFetch() }),
      BtauthConfigError,
    );
  });

  it("signs the wire URL path+query and hashes the exact serialized body bytes", async () => {
    const fetch = mockFetch(json({ uid: "wrk-1", type: "" }));
    const client = new TargonClient({
      organization: "acme",
      auth: "btauth",
      btauth: { signer: alice, receiver: bob.ss58Address },
      baseUrl: "https://example.test",
      fetch,
    });
    await client.request("POST", "/tha/v3/orgs/acme/workloads/a%20b", {
      query: { q: "a b", x: "1&2" },
      body: { name: "devbox", z: 1, a: "hé" },
    });
    const call = fetch.calls[0]!;
    assert.equal(
      String(call[0]),
      "https://example.test/tha/v3/orgs/acme/workloads/a%20b?q=a+b&x=1%262",
    );
    const init = call[1] as RequestInit;
    assert.equal(header(init.headers, "Content-Type"), "application/json");
    const rebuilt = await signedCall(call);
    assert.equal(rebuilt.target, "/tha/v3/orgs/acme/workloads/a%20b?q=a+b&x=1%262");
    const sentBytes = new TextEncoder().encode(String(init.body));
    assert.deepEqual(rebuilt.bodyBytes, sentBytes);
    assert.ok(rebuilt.payload.includes(await sha256Hex(sentBytes)));
    assert.equal(
      await verifySr25519(rebuilt.payload, signatureOf(call), alice.ss58Address),
      true,
    );

    // Raw bytes go over the wire untouched and are hashed exactly.
    const rawFetch = mockFetch(json({ ok: true }));
    const rawClient = new TargonClient({
      organization: "acme",
      auth: "btauth",
      btauth: { signer: alice, receiver: bob.ss58Address },
      fetch: rawFetch,
    });
    const bytes = new Uint8Array([0, 1, 255, 128]);
    await rawClient.request("PUT", "/tha/v3/orgs/acme/blob", { rawBody: bytes });
    const rawInit = rawFetch.calls[0]![1] as RequestInit;
    assert.equal(rawInit.body, bytes);
    assert.equal(header(rawInit.headers, "Content-Type"), "application/octet-stream");
    const rawRebuilt = await signedCall(rawFetch.calls[0]!);
    assert.deepEqual(rawRebuilt.bodyBytes, bytes);
    assert.ok(rawRebuilt.payload.includes(await sha256Hex(bytes)));
  });

  it("maps 402, 401, 403, 413, 503, and redirects in hotkey mode", async () => {
    const insufficient = fixtures.errors["402_insufficient_balance"]!;
    const fetch402 = mockFetch(json(insufficient.body, 402));
    const client402 = new TargonClient({
      organization: "acme",
      auth: "btauth",
      btauth: { signer: alice, receiver: bob.ss58Address },
      fetch: fetch402,
    });
    const error402 = await client402
      .request("POST", "/tha/v3/orgs/acme/workloads")
      .catch((caught) => caught);
    assert.ok(error402 instanceof InsufficientBalanceError);
    assert.equal(error402.status, 402);
    assert.equal(error402.message, "insufficient_balance");
    assert.equal(error402.reason, "INSUFFICIENT_BALANCE");
    assert.equal(fetch402.calls.length, 1);
    assert.equal((fetch402.calls[0]![1] as RequestInit).redirect, "manual");

    const stale = fixtures.errors["401_stale_signature"]!;
    const fetch401 = mockFetch(json(stale.body, 401));
    const client401 = new TargonClient({
      organization: "acme",
      auth: "btauth",
      btauth: { signer: alice, receiver: bob.ss58Address },
      fetch: fetch401,
    });
    const error401 = await client401
      .request("GET", "/tha/v3/me/balance")
      .catch((caught) => caught);
    assert.ok(error401 instanceof BtauthAuthError);
    assert.equal(error401.status, 401);
    assert.equal(error401.reason, "STALE_SIGNATURE");
    assert.equal(error401.message, stale.body.error);
    assert.equal(fetch401.calls.length, 1);

    const ticketFetch = mockFetch(json({ error: "bad ticket", reason: "ACCESS_TICKET_INVALID" }, 401));
    const ticket = await new TargonClient({
      organization: "acme",
      auth: "btauth",
      btauth: { signer: alice },
      fetch: ticketFetch,
    })
      .request("GET", "/tha/v3/orgs/acme/workloads/wrk-1/desktop")
      .catch((caught) => caught);
    assert.ok(ticket instanceof AccessTicketError);

    const fetch403 = mockFetch(json({ error: "forbidden", reason: "POLICY_REJECTED" }, 403));
    const error403 = await new TargonClient({
      organization: "acme",
      auth: "btauth",
      btauth: { signer: alice },
      fetch: fetch403,
    })
      .request("POST", "/tha/v3/orgs/acme/workloads")
      .catch((caught) => caught);
    assert.ok(error403 instanceof TargonApiError);
    assert.equal(error403 instanceof BtauthAuthError, false);
    assert.equal(error403.status, 403);

    const redirectFetch = mockFetch(new Response(null, { status: 307, headers: { Location: "https://elsewhere.test" } }));
    const redirect = await new TargonClient({
      organization: "acme",
      auth: "btauth",
      btauth: { signer: alice },
      fetch: redirectFetch,
    })
      .request("POST", "/tha/v3/orgs/acme/workloads", { body: { name: "x" } })
      .catch((caught) => caught);
    assert.ok(redirect instanceof TargonApiError);
    assert.equal(redirect.status, 307);

    const opaqueFetch = mockFetch({ type: "opaqueredirect", status: 0, ok: false } as unknown as Response);
    const opaque = await new TargonClient({
      organization: "acme",
      auth: "btauth",
      btauth: { signer: alice },
      fetch: opaqueFetch,
    })
      .request("GET", "/tha/v3/me/balance")
      .catch((caught) => caught);
    assert.ok(opaque instanceof TargonApiError);
    assert.equal(opaque.reason, "REDIRECT_NOT_ALLOWED");

    const tooLarge = await new TargonClient({
      organization: "acme",
      auth: "btauth",
      btauth: { signer: alice },
      fetch: mockFetch(),
    })
      .request("POST", "/tha/v3/orgs/acme/workloads", {
        rawBody: new Uint8Array(1024 * 1024 + 1),
      })
      .catch((caught) => caught);
    assert.ok(tooLarge instanceof PayloadTooLargeError);
  });

  it("keeps apiKey mode backward compatible and supports per-request auth override", async () => {
    const apiKeyFetch = mockFetch(json({ ok: true }));
    const apiKeyClient = new TargonClient({
      organization: "acme",
      apiKey: "pat_secret",
      fetch: apiKeyFetch,
    });
    await apiKeyClient.request("GET", "/tha/v3/orgs/acme/workloads");
    const apiInit = apiKeyFetch.calls[0]![1] as RequestInit;
    assert.equal(header(apiInit.headers, "Authorization"), "Bearer pat_secret");
    assert.equal(header(apiInit.headers, BT_HEADER_SIGNATURE), undefined);
    assert.equal(apiInit.redirect, undefined);

    const dualFetch = mockFetch(json({ one: 1 }), json({ two: 2 }));
    const dual = new TargonClient({
      organization: "acme",
      apiKey: "pat_secret",
      auth: "btauth",
      btauth: { signer: alice, receiver: bob.ss58Address },
      fetch: dualFetch,
    });
    await dual.request("GET", "/tha/v3/orgs/acme/one");
    assert.equal(header((dualFetch.calls[0]![1] as RequestInit).headers, "Authorization"), undefined);
    assert.equal(header((dualFetch.calls[0]![1] as RequestInit).headers, BT_HEADER_SIGNATURE)?.startsWith("0x"), true);
    await dual.request("GET", "/tha/v3/orgs/acme/two", { auth: "apiKey" });
    const secondInit = dualFetch.calls[1]![1] as RequestInit;
    assert.equal(header(secondInit.headers, "Authorization"), "Bearer pat_secret");
    assert.equal(header(secondInit.headers, BT_HEADER_SIGNATURE), undefined);

    // btauth config is preserved even when the default mode is explicit apiKey.
    const apiDefaultFetch = mockFetch(json({ one: 1 }), json({ two: 2 }));
    const apiDefault = new TargonClient({
      organization: "acme",
      apiKey: "pat_secret",
      auth: "apiKey",
      btauth: { signer: alice, receiver: bob.ss58Address },
      fetch: apiDefaultFetch,
    });
    await apiDefault.request("GET", "/tha/v3/orgs/acme/one");
    assert.equal(
      header((apiDefaultFetch.calls[0]![1] as RequestInit).headers, "Authorization"),
      "Bearer pat_secret",
    );
    await apiDefault.request("GET", "/tha/v3/orgs/acme/two", { auth: "btauth" });
    const btauthInit = apiDefaultFetch.calls[1]![1] as RequestInit;
    assert.equal(header(btauthInit.headers, "Authorization"), undefined);
    assert.equal(header(btauthInit.headers, BT_HEADER_SIGNATURE)?.startsWith("0x"), true);
    assert.equal(header(btauthInit.headers, BT_HEADER_RECEIVER), bob.ss58Address);
    assert.equal(
      await verifySr25519(
        (await signedCall(apiDefaultFetch.calls[1]!)).payload,
        signatureOf(apiDefaultFetch.calls[1]!),
        alice.ss58Address,
      ),
      true,
    );

    const noneFetch = mockFetch(json({ ok: true }));
    await new TargonClient({
      organization: "acme",
      auth: "none",
      fetch: noneFetch,
    }).request("GET", "/tha/v3/orgs/acme/workloads");
    const noneInit = noneFetch.calls[0]![1] as RequestInit;
    assert.equal(header(noneInit.headers, "Authorization"), undefined);
    assert.equal(header(noneInit.headers, BT_HEADER_SIGNATURE), undefined);
  });

  it("never sends the Bearer API key to third-party balance hosts or injected origins", async () => {
    const thirdPartyDoc = {
      version: 1,
      publishers: [{ netuid: 4, hotkey: alice.ss58Address }],
      payments: [
        {
          type: "gamma",
          signature: BTAUTH_PROTOCOL,
          balance: "https://balances.thirdparty.test/balance",
        },
      ],
    };
    const fetch = mockFetch(
      json(thirdPartyDoc),
      json(fixtures.balance.full),
      json(fixtures.balance.full),
      json({ ok: true }),
    );
    const client = new TargonClient({
      organization: "acme",
      apiKey: "pat_secret",
      gamma: {
        signer: alice,
        receiver: alice.ss58Address,
        serviceDocumentUrl: "https://docs.thirdparty.test/gamma.json",
      },
      fetch,
    });

    // Third-party document + unsigned balance: no Authorization on either host.
    await client.gamma!.balance({ hotkey: alice.ss58Address });
    assert.equal(String(fetch.calls[0]![0]), "https://docs.thirdparty.test/gamma.json");
    assert.equal(
      String(fetch.calls[1]![0]),
      `https://balances.thirdparty.test/balance?hotkey=${alice.ss58Address}`,
    );
    for (const call of fetch.calls) {
      assert.equal(header((call[1] as RequestInit).headers, "Authorization"), undefined);
    }

    // Signed balance on the third-party host: signature only, still no Bearer.
    await client.gamma!.balance({ signed: true });
    assert.equal(
      String(fetch.calls[2]![0]),
      `https://balances.thirdparty.test/balance?hotkey=${alice.ss58Address}`,
    );
    const signedBalanceInit = fetch.calls[2]![1] as RequestInit;
    assert.equal(header(signedBalanceInit.headers, "Authorization"), undefined);
    assert.equal(header(signedBalanceInit.headers, BT_HEADER_RECEIVER), alice.ss58Address);
    assert.equal(
      header(signedBalanceInit.headers, BT_HEADER_SIGNATURE)?.startsWith("0x"),
      true,
    );

    // The API-key client still sends Bearer on its own configured origin.
    await client.request("GET", "/tha/v3/orgs/acme/workloads");
    assert.equal(String(fetch.calls[3]![0]), "https://api.targon.com/tha/v3/orgs/acme/workloads");
    assert.equal(
      header((fetch.calls[3]![1] as RequestInit).headers, "Authorization"),
      "Bearer pat_secret",
    );

    // Paths cannot escape the configured API origin; nothing is fetched.
    const guardedFetch = mockFetch(json({ ok: true }));
    const guarded = new TargonClient({
      organization: "acme",
      apiKey: "pat_secret",
      fetch: guardedFetch,
    });
    assert.throws(() => guarded.absoluteUrl("https://evil.test/steal"), BtauthConfigError);
    await assert.rejects(
      guarded.request("GET", "https://evil.test/steal"),
      BtauthConfigError,
    );
    assert.equal(guardedFetch.calls.length, 0);
    // Userinfo/protocol-relative-looking paths stay on the API origin.
    assert.equal(
      guarded.absoluteUrl("@evil.test/steal"),
      "https://api.targon.com/@evil.test/steal",
    );
    assert.equal(
      guarded.absoluteUrl("//evil.test/steal"),
      "https://api.targon.com//evil.test/steal",
    );
  });

  it("signs by default when a signer is configured and no API key is set", async () => {
    const fetch = mockFetch(json({ ok: true }));
    const client = new TargonClient({
      btauth: { signer: alice, receiver: bob.ss58Address },
      fetch,
    });
    assert.equal(client.organization, alice.ss58Address);
    await client.request("GET", "/tha/v3/me/balance");
    const init = fetch.calls[0]![1] as RequestInit;
    assert.equal(header(init.headers, "Authorization"), undefined);
    assert.equal(header(init.headers, BT_HEADER_RECEIVER), bob.ss58Address);
    assert.equal(
      await verifySr25519(
        (await signedCall(fetch.calls[0]!)).payload,
        signatureOf(fetch.calls[0]!),
        alice.ss58Address,
      ),
      true,
    );
  });

  it("inherits btauth signer and baseUrl when mounting gamma without overrides", async () => {
    const fetch = mockFetch(json({ ok: true }));
    const client = new TargonClient({
      organization: "acme",
      apiKey: "pat_secret",
      baseUrl: "https://staging.example.test",
      btauth: { signer: alice, receiver: bob.ss58Address },
      gamma: {},
      fetch,
    });
    assert.ok(client.gamma instanceof GammaClient);
    assert.deepEqual(await client.gamma!.request("GET", "/generate"), { ok: true });
    const call = fetch.calls[0]!;
    assert.equal(String(call[0]), "https://staging.example.test/generate");
    const init = call[1] as RequestInit;
    assert.equal(header(init.headers, BT_HEADER_HOTKEY), alice.ss58Address);
    assert.equal(header(init.headers, BT_HEADER_RECEIVER), DEFAULT_RECEIVER);
    assert.equal(
      await verifySr25519(
        (await signedCall(call)).payload,
        signatureOf(call),
        alice.ss58Address,
      ),
      true,
    );
  });

  it("mounts a gamma namespace with its own base URL", async () => {
    const fetch = mockFetch(json({ ok: "gamma" }), json({ ok: "api" }));
    const client = new TargonClient({
      organization: "acme",
      apiKey: "pat_secret",
      fetch,
      gamma: {
        signer: alice,
        baseUrl: "https://gamma.example.test",
      },
    });
    assert.ok(client.gamma instanceof GammaClient);
    assert.deepEqual(await client.gamma!.request("GET", "/generate"), { ok: "gamma" });
    assert.equal(String(fetch.calls[0]![0]), "https://gamma.example.test/generate");
    assert.equal(header((fetch.calls[0]![1] as RequestInit).headers, BT_HEADER_SIGNATURE)?.startsWith("0x"), true);
    assert.equal(header((fetch.calls[0]![1] as RequestInit).headers, BT_HEADER_RECEIVER), DEFAULT_RECEIVER);

    await client.request("GET", "/tha/v3/orgs/acme/workloads");
    assert.equal(header((fetch.calls[1]![1] as RequestInit).headers, "Authorization"), "Bearer pat_secret");
  });

  it("builds signedHeaders and experimental WebSocket upgrade headers without sending", async () => {
    const fetch = mockFetch();
    const client = new TargonClient({
      organization: "acme",
      auth: "btauth",
      btauth: { signer: alice, receiver: bob.ss58Address, nonce: () => 1752076800000000000n },
      fetch,
    });
    const headers = await client.signedHeaders("GET", "/tha/v3/me/balance");
    assert.equal(headers["X-Bittensor-Hotkey"], alice.ss58Address);
    assert.equal(headers["X-Bittensor-Receiver"], bob.ss58Address);
    const payload = [
      "btauth/1",
      "sr25519",
      "GET",
      "/tha/v3/me/balance",
      EMPTY_SHA256,
      "1752076800000000000",
      alice.ss58Address,
      bob.ss58Address,
    ].join("\n");
    assert.equal(
      await verifySr25519(payload, headers[BT_HEADER_SIGNATURE], alice.ss58Address),
      true,
    );

    const wsHeaders = await client.webSocketHeaders(
      "wss://example.test/tha/v3/orgs/acme/terminals/term.1/ws?ticket=one+time%26ticket",
      { nonceNs: 1752076800000000000n },
    );
    assert.equal(wsHeaders[BT_HEADER_RECEIVER], bob.ss58Address);
    const wsPayload = [
      "btauth/1",
      "sr25519",
      "GET",
      "/tha/v3/orgs/acme/terminals/term.1/ws?ticket=one+time%26ticket",
      EMPTY_SHA256,
      "1752076800000000000",
      alice.ss58Address,
      bob.ss58Address,
    ].join("\n");
    assert.equal(
      await verifySr25519(wsPayload, wsHeaders[BT_HEADER_SIGNATURE], alice.ss58Address),
      true,
    );

    const gammaClient = gamma(fetch, {
      receiver: undefined,
      nonce: () => 1752076800000000000n,
      sha256Hex: (data) => {
        assert.equal(data.byteLength, 0);
        return EMPTY_SHA256;
      },
    });
    const gammaWs = await gammaClient.webSocketHeaders(
      "wss://example.test/tha/v3/ws?ticket=t",
    );
    assert.equal(gammaWs[BT_HEADER_RECEIVER], DEFAULT_RECEIVER);
    assert.equal(gammaWs[BT_HEADER_NONCE], "1752076800000000000");
    assert.equal(
      await verifySr25519(
        [
          "btauth/1",
          "sr25519",
          "GET",
          "/tha/v3/ws?ticket=t",
          EMPTY_SHA256,
          "1752076800000000000",
          alice.ss58Address,
          DEFAULT_RECEIVER,
        ].join("\n"),
        gammaWs[BT_HEADER_SIGNATURE],
        alice.ss58Address,
      ),
      true,
    );
    assert.equal(fetch.calls.length, 0, "header helpers never touch the network");

    const standalone = await signWebSocketUpgrade(
      alice,
      "wss://example.test/ws?x=1",
      { receiver: bob.ss58Address, nonceNs: 1752076800000000000n },
    );
    assert.equal(standalone[BT_HEADER_RECEIVER], bob.ss58Address);
    const direct = await signBtauthRequest(alice, {
      method: "GET",
      target: "/ws?x=1",
      receiver: bob.ss58Address,
      nonceNs: 1752076800000000000n,
    });
    assert.equal(standalone[BT_HEADER_SIGNATURE].length, 130);
    assert.equal(direct[BT_HEADER_RECEIVER], bob.ss58Address);
  });
});
