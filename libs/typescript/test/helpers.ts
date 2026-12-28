import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { cryptoWaitReady, decodeAddress, sr25519Verify } from "@polkadot/util-crypto";
import {
  BT_HEADER_CRYPTO,
  BT_HEADER_HOTKEY,
  BT_HEADER_NONCE,
  BT_HEADER_RECEIVER,
  BT_HEADER_SIGNATURE,
  BT_HEADER_VERSION,
  formatBtauthPayload,
  hexToBytes,
  sha256Hex,
} from "../src/btauth.js";

export const FIXTURE_DIR = fileURLToPath(
  new URL("../../../fixtures/gamma/", import.meta.url),
);

export function readFixture<T = Record<string, unknown>>(name: string): T {
  return JSON.parse(readFileSync(`${FIXTURE_DIR}${name}`, "utf8")) as T;
}

export function json(
  body: unknown,
  status = 200,
  headers: Record<string, string> = {},
): Response {
  return new Response(status === 204 ? null : JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json", ...headers },
  });
}

export type FetchCall = Parameters<typeof globalThis.fetch>;
export type MockFetch = ((...args: FetchCall) => Promise<Response>) & {
  calls: FetchCall[];
};

type Responder = Response | (() => Response | Promise<Response>);

export function mockFetch(...responses: Responder[]): MockFetch {
  let responseIndex = 0;
  const calls: FetchCall[] = [];
  const fetch = (async (...args: FetchCall) => {
    calls.push(args);
    const next = responses[responseIndex++];
    assert.ok(next, `unexpected fetch call ${responseIndex}: ${String(args[0])}`);
    return typeof next === "function" ? await next() : next;
  }) as MockFetch;
  fetch.calls = calls;
  return fetch;
}

export function header(
  headers: HeadersInit | undefined,
  name: string,
): string | undefined {
  if (!headers) return undefined;
  const entries =
    typeof Headers !== "undefined" && headers instanceof Headers
      ? [...headers.entries()]
      : Array.isArray(headers)
        ? (headers as [string, string][])
        : Object.entries(headers as Record<string, string>);
  const found = entries.find(([key]) => key.toLowerCase() === name.toLowerCase());
  return found?.[1];
}

export function headerNames(headers: HeadersInit | undefined): string[] {
  if (!headers) return [];
  if (typeof Headers !== "undefined" && headers instanceof Headers) {
    return [...headers.keys()];
  }
  if (Array.isArray(headers)) return (headers as [string, string][]).map(([k]) => k);
  return Object.keys(headers as Record<string, string>);
}

export async function verifySr25519(
  payload: string | Uint8Array,
  signature: string,
  ss58Address: string,
): Promise<boolean> {
  await cryptoWaitReady();
  const bytes =
    typeof payload === "string" ? new TextEncoder().encode(payload) : payload;
  return sr25519Verify(bytes, hexToBytes(signature), decodeAddress(ss58Address));
}

export interface SignedCall {
  url: URL;
  init: RequestInit;
  method: string;
  target: string;
  bodyBytes: Uint8Array;
  payload: string;
  headers: HeadersInit | undefined;
}

/** Rebuilds the btauth/1 payload from what actually went over the mocked wire. */
export async function signedCall(call: FetchCall): Promise<SignedCall> {
  const url = new URL(String(call[0]));
  const init = (call[1] ?? {}) as RequestInit;
  const method = String(init.method ?? "GET").toUpperCase();
  const target = url.pathname + url.search;
  const body = init.body;
  let bodyBytes: Uint8Array;
  if (body === undefined || body === null) {
    bodyBytes = new Uint8Array(0);
  } else if (typeof body === "string") {
    bodyBytes = new TextEncoder().encode(body);
  } else if (body instanceof Uint8Array) {
    bodyBytes = body;
  } else {
    throw new Error(`unexpected signed request body type: ${typeof body}`);
  }
  const bodySha256Hex = await sha256Hex(bodyBytes);
  const headers = init.headers;
  const sender = header(headers, BT_HEADER_HOTKEY);
  assert.ok(sender, "missing X-Bittensor-Hotkey");
  const receiver = header(headers, BT_HEADER_RECEIVER);
  const nonce = header(headers, BT_HEADER_NONCE);
  assert.ok(nonce, "missing X-Bittensor-Nonce");
  const cryptoHeader = header(headers, BT_HEADER_CRYPTO);
  const payloadBytes = formatBtauthPayload({
    scheme: cryptoHeader ?? "sr25519",
    method,
    target,
    bodySha256Hex,
    nonceNs: nonce,
    sender,
    receiver: receiver ?? null,
  });
  return {
    url,
    init,
    method,
    target,
    bodyBytes,
    payload: new TextDecoder().decode(payloadBytes),
    headers,
  };
}

export function signatureOf(call: FetchCall): string {
  const init = (call[1] ?? {}) as RequestInit;
  const signature = header(init.headers, BT_HEADER_SIGNATURE);
  assert.ok(signature, "missing X-Bittensor-Signature");
  return signature;
}

export function assertVersionHeader(call: FetchCall, version = "1"): void {
  const init = (call[1] ?? {}) as RequestInit;
  assert.equal(header(init.headers, BT_HEADER_VERSION), version);
}
