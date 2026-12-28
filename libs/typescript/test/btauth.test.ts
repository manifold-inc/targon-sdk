import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { describe, it } from "node:test";
import {
  BTAUTH_PROTOCOL,
  BTAUTH_VERSION,
  BT_HEADER_CRYPTO,
  BT_HEADER_HOTKEY,
  BT_HEADER_NONCE,
  BT_HEADER_RECEIVER,
  BT_HEADER_SIGNATURE,
  BT_HEADER_VERSION,
  DEFAULT_BALANCE_URL,
  DEFAULT_RECEIVER,
  DEFAULT_SERVICE_DOCUMENT_URL,
  MAX_SIGNED_BODY_BYTES,
  BtauthConfigError,
  BtauthError,
  TargonApiError,
  UnsupportedCryptoTypeError,
  bytesToHex,
  createBtauthFetch,
  formatBtauthPayload,
  formatNonce,
  hexToBytes,
  sha256Hex,
  signBtauthRequest,
  unixNonceNs,
  type BtauthSigner,
} from "../src/index.js";
import { loadHotkeySigner } from "../src/btauth-keys.js";
import {
  header,
  headerNames,
  json,
  mockFetch,
  readFixture,
  signedCall,
  verifySr25519,
} from "./helpers.js";

interface BtauthVector {
  scheme: "sr25519" | "ed25519";
  sender_uri: string;
  sender_ss58: string;
  receiver_ss58: string;
  method: string;
  target: string;
  body: string;
  body_sha256: string;
  nonce: string;
  payload: string;
  signature?: string;
  reference_signatures?: string[];
}

interface BtauthFixture {
  protocol: string;
  version: string;
  headers: Record<string, string>;
  service: { document_url: string; netuid: number; receiver: string; balance_url: string };
  addresses: Record<string, string>;
  keys: Record<
    string,
    { uri: string; ss58: string; public_key_hex: string; seed_hex: string }
  >;
  vectors: { sr25519: BtauthVector; ed25519: BtauthVector };
}

const fixture = readFixture<BtauthFixture>("btauth-v1.json");
const aliceSr = await loadHotkeySigner({ uri: "//Alice" });
const aliceEd = await loadHotkeySigner({ uri: "//Alice", scheme: "ed25519" });
const bobSr = await loadHotkeySigner({ uri: "//Bob" });
const EMPTY_SHA256 =
  "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

describe("btauth/1 protocol", () => {
  it("matches fixture protocol and header constants and Targon defaults", () => {
    assert.equal(BTAUTH_PROTOCOL, fixture.protocol);
    assert.equal(BTAUTH_VERSION, fixture.version);
    assert.equal(BT_HEADER_VERSION, fixture.headers.version);
    assert.equal(BT_HEADER_HOTKEY, fixture.headers.hotkey);
    assert.equal(BT_HEADER_RECEIVER, fixture.headers.receiver);
    assert.equal(BT_HEADER_NONCE, fixture.headers.nonce);
    assert.equal(BT_HEADER_CRYPTO, fixture.headers.crypto);
    assert.equal(BT_HEADER_SIGNATURE, fixture.headers.signature);
    assert.equal(DEFAULT_SERVICE_DOCUMENT_URL, fixture.service.document_url);
    assert.equal(DEFAULT_RECEIVER, fixture.service.receiver);
    assert.equal(DEFAULT_BALANCE_URL, fixture.service.balance_url);
    assert.equal(MAX_SIGNED_BODY_BYTES, 1024 * 1024);
  });

  it("rebuilds both golden payloads byte-for-byte", async () => {
    for (const vector of [fixture.vectors.sr25519, fixture.vectors.ed25519]) {
      const bodyBytes = new TextEncoder().encode(vector.body);
      assert.equal(bodyBytes.byteLength, 19);
      const digest = await sha256Hex(bodyBytes);
      assert.equal(digest, vector.body_sha256);
      assert.equal(
        createHash("sha256").update(bodyBytes).digest("hex"),
        vector.body_sha256,
      );
      const payload = formatBtauthPayload({
        scheme: vector.scheme,
        method: vector.method,
        target: vector.target,
        bodySha256Hex: vector.body_sha256,
        nonceNs: vector.nonce,
        sender: vector.sender_ss58,
        receiver: vector.receiver_ss58,
      });
      assert.equal(new TextDecoder().decode(payload), vector.payload);
      assert.equal(payload.byteLength, new TextEncoder().encode(vector.payload).byteLength);
    }
  });

  it("signs the ed25519 golden vector byte-for-byte with //Alice ed25519", async () => {
    const vector = fixture.vectors.ed25519;
    assert.equal(aliceEd.scheme, "ed25519");
    assert.equal(aliceEd.ss58Address, fixture.keys.alice_ed25519!.ss58);
    const headers = await signBtauthRequest(aliceEd, {
      method: vector.method,
      target: vector.target,
      body: new TextEncoder().encode(vector.body),
      receiver: vector.receiver_ss58,
      nonceNs: vector.nonce,
    });
    assert.equal(headers[BT_HEADER_VERSION], "1");
    assert.equal(headers[BT_HEADER_HOTKEY], vector.sender_ss58);
    assert.equal(headers[BT_HEADER_RECEIVER], vector.receiver_ss58);
    assert.equal(headers[BT_HEADER_NONCE], vector.nonce);
    assert.equal(headers[BT_HEADER_CRYPTO], "ed25519");
    assert.equal(headers[BT_HEADER_SIGNATURE], vector.signature);
    assert.match(headers[BT_HEADER_SIGNATURE], /^0x[0-9a-f]{128}$/);
  });

  it("signs the sr25519 golden payload without X-Bittensor-Crypto and verifies", async () => {
    const vector = fixture.vectors.sr25519;
    assert.equal(aliceSr.scheme, "sr25519");
    assert.equal(aliceSr.ss58Address, fixture.keys.alice_sr25519!.ss58);
    const headers = await signBtauthRequest(aliceSr, {
      method: vector.method,
      target: vector.target,
      body: new TextEncoder().encode(vector.body),
      receiver: vector.receiver_ss58,
      nonceNs: BigInt(vector.nonce),
    });
    assert.equal(headers[BT_HEADER_VERSION], "1");
    assert.equal(headers[BT_HEADER_HOTKEY], vector.sender_ss58);
    assert.equal(headers[BT_HEADER_RECEIVER], vector.receiver_ss58);
    assert.equal(headers[BT_HEADER_NONCE], vector.nonce);
    assert.equal(BT_HEADER_CRYPTO in headers, false);
    assert.equal(headerNames(headers).includes(BT_HEADER_CRYPTO), false);
    assert.match(headers[BT_HEADER_SIGNATURE], /^0x[0-9a-f]{128}$/);
    assert.equal(
      await verifySr25519(vector.payload, headers[BT_HEADER_SIGNATURE], vector.sender_ss58),
      true,
    );
  });

  it("verifies all pinned sr25519 reference signatures under the substrate context", async () => {
    const vector = fixture.vectors.sr25519;
    const signatures = vector.reference_signatures ?? [];
    assert.equal(signatures.length, 3);
    for (const signature of signatures) {
      assert.match(signature, /^0x[0-9a-f]{128}$/);
      assert.equal(
        await verifySr25519(vector.payload, signature, vector.sender_ss58),
        true,
      );
    }
  });

  it("emits '-' on line 8 and omits X-Bittensor-Receiver when unbound", async () => {
    const headers = await signBtauthRequest(aliceSr, {
      method: "get",
      target: "/balance",
      nonceNs: "1752076800000000000",
    });
    assert.equal(BT_HEADER_RECEIVER in headers, false);
    assert.equal(headerNames(headers).includes(BT_HEADER_RECEIVER), false);
    const payload = formatBtauthPayload({
      scheme: "sr25519",
      method: "GET",
      target: "/balance",
      bodySha256Hex: EMPTY_SHA256,
      nonceNs: "1752076800000000000",
      sender: aliceSr.ss58Address,
    });
    const text = new TextDecoder().decode(payload);
    assert.equal(text.split("\n")[1], "sr25519");
    assert.equal(text.split("\n")[2], "GET");
    assert.equal(text.split("\n")[7], "-");
    assert.equal(text.endsWith("\n"), false);
    assert.equal(
      await verifySr25519(text, headers[BT_HEADER_SIGNATURE], aliceSr.ss58Address),
      true,
    );
  });

  it("hashes empty and non-ASCII bodies from exact UTF-8 bytes", async () => {
    assert.equal(await sha256Hex(new Uint8Array(0)), EMPTY_SHA256);
    const text = JSON.stringify({ prompt: "héllo 🌍", z: 1, a: 2 });
    const bytes = new TextEncoder().encode(text);
    assert.equal(
      await sha256Hex(bytes),
      createHash("sha256").update(Buffer.from(bytes)).digest("hex"),
    );
    const headers = await signBtauthRequest(aliceSr, {
      method: "POST",
      target: "/generate",
      body: bytes,
      receiver: bobSr.ss58Address,
      nonceNs: "1752076800000000000",
    });
    const expectedPayload = formatBtauthPayload({
      scheme: "sr25519",
      method: "POST",
      target: "/generate",
      bodySha256Hex: await sha256Hex(bytes),
      nonceNs: "1752076800000000000",
      sender: aliceSr.ss58Address,
      receiver: bobSr.ss58Address,
    });
    assert.equal(
      await verifySr25519(
        expectedPayload,
        headers[BT_HEADER_SIGNATURE],
        aliceSr.ss58Address,
      ),
      true,
    );
  });

  it("uses BigInt/string nonces and produces distinct increasing values", async () => {
    assert.equal(formatNonce(1752076800000000000n), "1752076800000000000");
    assert.equal(formatNonce("1752076800000000000"), "1752076800000000000");
    assert.throws(() => formatNonce(1752076800000000000 as unknown as number), BtauthConfigError);
    assert.throws(() => formatNonce(-1n), BtauthConfigError);
    assert.throws(() => formatNonce("12.5"), BtauthConfigError);

    let previous = -1n;
    for (let index = 0; index < 50; index++) {
      const current = unixNonceNs();
      assert.equal(typeof current, "bigint");
      assert.ok(current > previous, "nonce must be strictly increasing");
      previous = current;
    }

    const first = await signBtauthRequest(aliceSr, {
      method: "POST",
      target: "/generate",
      body: new TextEncoder().encode('{"prompt": "hello"}'),
      receiver: bobSr.ss58Address,
    });
    const second = await signBtauthRequest(aliceSr, {
      method: "POST",
      target: "/generate",
      body: new TextEncoder().encode('{"prompt": "hello"}'),
      receiver: bobSr.ss58Address,
    });
    assert.notEqual(first[BT_HEADER_NONCE], second[BT_HEADER_NONCE]);
    assert.match(first[BT_HEADER_NONCE], /^[0-9]{19}$/);
    assert.ok(BigInt(first[BT_HEADER_NONCE]) < 9007199254740991n * 10_000n);
    assert.equal(
      await verifySr25519(
        formatBtauthPayload({
          scheme: "sr25519",
          method: "POST",
          target: "/generate",
          bodySha256Hex: fixture.vectors.sr25519.body_sha256,
          nonceNs: first[BT_HEADER_NONCE],
          sender: aliceSr.ss58Address,
          receiver: bobSr.ss58Address,
        }),
        first[BT_HEADER_SIGNATURE],
        aliceSr.ss58Address,
      ),
      true,
    );
  });

  it("supports async signers and nonce/hasher injection", async () => {
    let signedPayload: Uint8Array | undefined;
    const asyncSigner: BtauthSigner = {
      ss58Address: aliceSr.ss58Address,
      scheme: "sr25519",
      async sign(payload) {
        signedPayload = payload;
        return aliceSr.sign(payload);
      },
    };
    const headers = await signBtauthRequest(asyncSigner, {
      method: "POST",
      target: "/generate",
      body: new TextEncoder().encode("x"),
      receiver: bobSr.ss58Address,
      nonce: () => 42n,
      sha256Hex: () => "0".repeat(64),
    });
    assert.equal(headers[BT_HEADER_NONCE], "42");
    const expected = formatBtauthPayload({
      scheme: "sr25519",
      method: "POST",
      target: "/generate",
      bodySha256Hex: "0".repeat(64),
      nonceNs: "42",
      sender: aliceSr.ss58Address,
      receiver: bobSr.ss58Address,
    });
    assert.deepEqual(signedPayload, expected);
  });

  it("rejects malformed payloads and unsupported schemes", async () => {
    const base = {
      scheme: "sr25519",
      method: "POST",
      target: "/generate",
      bodySha256Hex: EMPTY_SHA256,
      nonceNs: "1",
      sender: aliceSr.ss58Address,
      receiver: bobSr.ss58Address,
    };
    assert.throws(() => formatBtauthPayload({ ...base, target: "generate" }), BtauthConfigError);
    assert.throws(() => formatBtauthPayload({ ...base, target: "/a b" }), BtauthConfigError);
    assert.throws(() => formatBtauthPayload({ ...base, target: "/a\nb" }), BtauthConfigError);
    assert.throws(() => formatBtauthPayload({ ...base, method: "PO ST" }), BtauthConfigError);
    assert.throws(() => formatBtauthPayload({ ...base, bodySha256Hex: "ABC" }), BtauthConfigError);
    assert.throws(() => formatBtauthPayload({ ...base, sender: "" }), BtauthConfigError);
    assert.throws(
      () => formatBtauthPayload({ ...base, scheme: "hashed" }),
      UnsupportedCryptoTypeError,
    );
    assert.throws(
      () => formatBtauthPayload({ ...base, scheme: "hashed-ed25519" }),
      UnsupportedCryptoTypeError,
    );
    assert.throws(
      () => formatBtauthPayload({ ...base, scheme: "mldsa" }),
      UnsupportedCryptoTypeError,
    );
    const shortSigner: BtauthSigner = {
      ss58Address: aliceSr.ss58Address,
      scheme: "sr25519",
      sign: () => new Uint8Array(32),
    };
    await assert.rejects(
      signBtauthRequest(shortSigner, { method: "GET", target: "/" }),
      BtauthError,
    );
    const huge = new Uint8Array(MAX_SIGNED_BODY_BYTES + 1);
    await assert.rejects(
      signBtauthRequest(aliceSr, { method: "POST", target: "/", body: huge }),
      BtauthConfigError,
    );
    assert.deepEqual(hexToBytes(bytesToHex(new Uint8Array([0, 15, 255]))), new Uint8Array([0, 15, 255]));
  });
});

describe("createBtauthFetch", () => {
  it("signs the wire target and exact body bytes, strips stale Bittensor headers, and keeps Authorization", async () => {
    const baseFetch = mockFetch(json({ ok: true }));
    const signedFetch = createBtauthFetch({
      signer: aliceSr,
      receiver: bobSr.ss58Address,
      fetch: baseFetch,
      nonce: () => 1752076800000000000n,
    });
    const body = JSON.stringify({ prompt: "hé", n: 1 });
    const url = "https://example.test/base/a%20b?q=a+b&x=1%262";
    const response = await signedFetch(url, {
      method: "post",
      body,
      headers: {
        Authorization: "Bearer keep-me",
        "X-Bittensor-Signature": "0xdead",
        "x-bittensor-nonce": "1",
      },
    });
    assert.equal(response.status, 200);
    assert.equal(baseFetch.calls.length, 1);
    const call = baseFetch.calls[0]!;
    assert.equal(String(call[0]), url);
    const init = call[1]!;
    assert.equal(init.method, "POST");
    assert.equal(init.redirect, "manual");
    assert.deepEqual(
      init.body,
      new TextEncoder().encode(body),
      "signed fetch sends the exact buffered body bytes",
    );
    assert.equal(header(init.headers, "Authorization"), "Bearer keep-me");
    assert.equal(header(init.headers, BT_HEADER_VERSION), "1");
    assert.equal(header(init.headers, BT_HEADER_HOTKEY), aliceSr.ss58Address);
    assert.equal(header(init.headers, BT_HEADER_RECEIVER), bobSr.ss58Address);
    assert.equal(header(init.headers, BT_HEADER_NONCE), "1752076800000000000");
    assert.equal(header(init.headers, "x-bittensor-nonce"), "1752076800000000000");
    assert.equal(headerNames(init.headers).filter((name) => name.toLowerCase() === "x-bittensor-nonce").length, 1);
    assert.equal(
      header(init.headers, BT_HEADER_SIGNATURE)?.length,
      130,
    );

    const rebuilt = await signedCall(call);
    assert.equal(rebuilt.target, "/base/a%20b?q=a+b&x=1%262");
    assert.equal(rebuilt.method, "POST");
    assert.equal(
      await sha256Hex(new TextEncoder().encode(body)),
      await sha256Hex(rebuilt.bodyBytes),
    );
    assert.equal(
      await verifySr25519(
        rebuilt.payload,
        header(init.headers, BT_HEADER_SIGNATURE)!,
        aliceSr.ss58Address,
      ),
      true,
    );
  });

  it("signs bodyless GET and HEAD Request inputs without sending a body", async () => {
    const baseFetch = mockFetch(json({ ok: true }), json({ ok: true }));
    const strictFetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const method = String(init?.method ?? "GET").toUpperCase();
      if (
        (method === "GET" || method === "HEAD") &&
        init?.body !== undefined &&
        init?.body !== null
      ) {
        throw new TypeError(`Request with ${method} method cannot have body.`);
      }
      return baseFetch(input, init);
    }) as typeof fetch;
    const signedFetch = createBtauthFetch({
      signer: aliceSr,
      receiver: bobSr.ss58Address,
      fetch: strictFetch,
    });
    await signedFetch(new Request("https://example.test/me/balance"));
    await signedFetch(new Request("https://example.test/me/balance", { method: "HEAD" }));
    assert.equal(baseFetch.calls.length, 2);
    for (const [index, call] of baseFetch.calls.entries()) {
      const init = call[1] as RequestInit;
      const rebuilt = await signedCall(call);
      assert.equal("body" in init, false);
      assert.equal(rebuilt.method, index === 0 ? "GET" : "HEAD");
      assert.equal(rebuilt.target, "/me/balance");
      assert.equal(rebuilt.bodyBytes.byteLength, 0);
      assert.ok(rebuilt.payload.includes(EMPTY_SHA256));
      assert.equal(
        await verifySr25519(
          rebuilt.payload,
          header(init.headers, BT_HEADER_SIGNATURE)!,
          aliceSr.ss58Address,
        ),
        true,
      );
    }
  });

  it("signs Request inputs, preserves metadata and init header overrides, and rejects FormData", async () => {
    const baseFetch = mockFetch(json({ ok: true }), json({ ok: true }));
    const signedFetch = createBtauthFetch({
      signer: aliceSr,
      receiver: bobSr.ss58Address,
      fetch: baseFetch,
    });
    const controller = new AbortController();
    const request = new Request("https://example.test/generate?stream=false", {
      method: "POST",
      body: '{"prompt": "hello"}',
      headers: { "X-From-Request": "yes" },
      signal: controller.signal,
    });
    await signedFetch(request);
    const call = baseFetch.calls[0]!;
    const init = call[1] as RequestInit;
    assert.equal(header(init.headers, "X-From-Request"), "yes");
    assert.equal(header(init.headers, "Content-Type"), "text/plain;charset=UTF-8");
    assert.equal(init.credentials, request.credentials);
    assert.ok(init.signal instanceof AbortSignal);
    assert.equal(init.signal?.aborted, false);
    controller.abort();
    assert.equal(init.signal?.aborted, true);
    const rebuilt = await signedCall(call);
    assert.equal(rebuilt.target, "/generate?stream=false");
    assert.equal(new TextDecoder().decode(rebuilt.bodyBytes), '{"prompt": "hello"}');
    assert.equal(
      await verifySr25519(
        rebuilt.payload,
        header(init.headers, BT_HEADER_SIGNATURE)!,
        aliceSr.ss58Address,
      ),
      true,
    );

    // Init headers override Request headers per the Fetch Request constructor.
    const override = new Request("https://example.test/generate", {
      method: "POST",
      body: "override",
      headers: { "X-From-Request": "yes", "X-Override": "old" },
    });
    await signedFetch(override, {
      headers: { "X-From-Init": "yes", "X-Override": "new" },
    });
    const overrideInit = baseFetch.calls[1]![1] as RequestInit;
    assert.equal(header(overrideInit.headers, "X-From-Init"), "yes");
    assert.equal(header(overrideInit.headers, "X-Override"), "new");
    assert.equal(header(overrideInit.headers, "X-From-Request"), undefined);
    assert.equal(
      await verifySr25519(
        (await signedCall(baseFetch.calls[1]!)).payload,
        header(overrideInit.headers, BT_HEADER_SIGNATURE)!,
        aliceSr.ss58Address,
      ),
      true,
    );

    if (typeof FormData !== "undefined") {
      await assert.rejects(
        signedFetch("https://example.test/upload", {
          method: "POST",
          body: new FormData(),
        }),
        BtauthConfigError,
      );
    }
  });

  it("rejects opaque redirects and uses a fresh nonce per call", async () => {
    const opaque = {
      type: "opaqueredirect",
      status: 0,
      ok: false,
    } as unknown as Response;
    const baseFetch = mockFetch(json({ ok: 1 }), json({ ok: 2 }), opaque);
    const signedFetch = createBtauthFetch({
      signer: aliceSr,
      receiver: bobSr.ss58Address,
      fetch: baseFetch,
    });
    await signedFetch("https://example.test/one");
    await signedFetch("https://example.test/one");
    const first = (baseFetch.calls[0]![1] as RequestInit).headers;
    const second = (baseFetch.calls[1]![1] as RequestInit).headers;
    assert.notEqual(header(first, BT_HEADER_NONCE), header(second, BT_HEADER_NONCE));
    await assert.rejects(
      signedFetch("https://example.test/redirect"),
      (error: unknown) =>
        error instanceof TargonApiError &&
        error.reason === "REDIRECT_NOT_ALLOWED" &&
        error.status === 0,
    );
  });
});
