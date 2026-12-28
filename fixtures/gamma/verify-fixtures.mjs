#!/usr/bin/env node
// Dependency-free sanity check for fixtures/gamma/.
// Verifies golden payloads, body hash, ed25519 signature, ss58 vectors, and
// fixture JSON. sr25519 reference signatures are checked when @scure/sr25519
// is resolvable (each language test suite must verify them regardless).
import { createHash, createPrivateKey, createPublicKey, verify as cryptoVerify } from "node:crypto";
import { readFileSync, readdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const dir = dirname(fileURLToPath(import.meta.url));
const readJson = (name) => JSON.parse(readFileSync(join(dir, name), "utf8"));

function assert(condition, message) {
  if (!condition) throw new Error(`assertion failed: ${message}`);
}

// Values pinned by the normative docs (reports/01-docs-verbatim.md).
const DOC_SHA256 = "341c57448e531310fbbe83f44cea2a5e838bd9e8a6b82b269f01d0dbbc23c3cc";
const DOC_ED_SIGNATURE =
  "0x1a6b631988bf1f7ea093ab9d5acf61f05c316d0b0e428b24b487b75a5f6ee0e1a56a26918fdf871b6cf09437e6588023a4ce423cf622621b2a7feee17612f704";

const fixture = readJson("btauth-v1.json");
assert(fixture.protocol === "btauth/1", "protocol");
assert(fixture.version === "1", "version");

const { sr25519, ed25519 } = fixture.vectors;
const bodyBytes = Buffer.from(ed25519.body, "utf8");
assert(bodyBytes.length === 19, "body length");
assert(createHash("sha256").update(bodyBytes).digest("hex") === DOC_SHA256, "sha256(body)");

function rebuildPayload(v) {
  return [
    fixture.protocol,
    v.scheme,
    v.method,
    v.target,
    v.body_sha256,
    v.nonce,
    v.sender_ss58,
    v.receiver_ss58,
  ].join("\n");
}

for (const [name, v] of Object.entries({ sr25519, ed25519 })) {
  assert(v.body === ed25519.body, `${name} body`);
  assert(createHash("sha256").update(Buffer.from(v.body, "utf8")).digest("hex") === v.body_sha256, `${name} body_sha256`);
  assert(rebuildPayload(v) === v.payload, `${name} payload reconstruction`);
}

assert(sr25519.payload ===
  "btauth/1\nsr25519\nPOST\n/generate?stream=false\n" +
  `${DOC_SHA256}\n1752076800000000000\n` +
  "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY\n" +
  "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty", "sr25519 golden payload");
assert(ed25519.payload ===
  "btauth/1\ned25519\nPOST\n/generate?stream=false\n" +
  `${DOC_SHA256}\n1752076800000000000\n` +
  "5FA9nQDVg267DEd8m1ZypXLBnvN7SFxYwV7ndqSYGiN9TTpu\n" +
  "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty", "ed25519 golden payload");
assert(ed25519.signature === DOC_ED_SIGNATURE, "ed25519 golden signature");

// Independent ed25519 verification: derive the public key from the pinned seed
// and verify the golden signature over the payload bytes.
const edKey = fixture.keys.alice_ed25519;
const edSeed = Buffer.from(edKey.seed_hex, "hex");
assert(edSeed.length === 32, "ed25519 seed length");
const pkcs8 = Buffer.concat([
  Buffer.from("302e020100300506032b657004220420", "hex"),
  edSeed,
]);
const priv = createPrivateKey({ key: pkcs8, format: "der", type: "pkcs8" });
const pub = createPublicKey(priv);
const spki = pub.export({ format: "der", type: "spki" });
const derivedPubHex = spki.subarray(spki.length - 32).toString("hex");
assert(derivedPubHex === edKey.public_key_hex, "ed25519 public key from seed");
assert(
  cryptoVerify(
    null,
    Buffer.from(ed25519.payload, "utf8"),
    pub,
    Buffer.from(ed25519.signature.replace(/^0x/, ""), "hex"),
  ),
  "ed25519 golden signature verifies",
);

// Signature shape checks.
for (const sig of [...sr25519.reference_signatures, ed25519.signature]) {
  assert(/^0x[0-9a-f]{128}$/.test(sig), `signature shape: ${sig}`);
}

// ss58 vectors (prefix 42, blake2b-512 checksum).
const BASE58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
function base58Decode(str) {
  if (str.length === 0) throw new Error("empty");
  let num = 0n;
  for (const ch of str) {
    const idx = BASE58.indexOf(ch);
    if (idx === -1) throw new Error(`invalid base58 character ${ch}`);
    num = num * 58n + BigInt(idx);
  }
  let hex = num === 0n ? "" : num.toString(16);
  if (hex.length % 2) hex = "0" + hex;
  let zeros = 0;
  while (zeros < str.length && str[zeros] === "1") zeros++;
  return Buffer.concat([Buffer.alloc(zeros), hex ? Buffer.from(hex, "hex") : Buffer.alloc(0)]);
}
function decodeSs58(str, expectedPrefix = 42) {
  const raw = base58Decode(str);
  if (raw.length !== 35) throw new Error("invalid decoded address length");
  const prefix = raw[0];
  if (expectedPrefix !== null && prefix !== expectedPrefix) {
    throw new Error(`expected ss58 prefix ${expectedPrefix}, got ${prefix}`);
  }
  const body = raw.subarray(0, 33);
  const checksum = createHash("blake2b512")
    .update(Buffer.concat([Buffer.from("SS58PRE"), body]))
    .digest()
    .subarray(0, 2);
  if (!checksum.equals(raw.subarray(33))) throw new Error("invalid checksum");
  return { prefix, publicKey: raw.subarray(1, 33) };
}
for (const [name, key] of Object.entries(fixture.keys)) {
  const { publicKey } = decodeSs58(key.ss58);
  assert(publicKey.toString("hex") === key.public_key_hex, `ss58 ${name} decodes to public key`);
  assert(Buffer.from(key.seed_hex, "hex").length === 32, `${name} seed length`);
  assert(fixture.addresses[name] === key.ss58, `addresses.${name} matches keys.${name}`);
}
for (const item of fixture.invalid_ss58) {
  let rejected = false;
  try {
    const decoded = decodeSs58(item.value, null);
    rejected = item.reason === "wrong_prefix" && decoded.prefix !== 42;
  } catch {
    rejected = item.reason !== "wrong_prefix";
  }
  assert(rejected, `invalid_ss58 ${item.label} rejected`);
}

// Mnemonic vectors: the derived mini secret must be a 32-byte value.
for (const m of fixture.mnemonic_vectors) {
  assert(Buffer.from(m.mini_secret_hex, "hex").length === 32, `mnemonic ${m.label} mini secret`);
  assert(decodeSs58(m.sr25519_ss58).publicKey.length === 32, `mnemonic ${m.label} sr25519`);
  assert(decodeSs58(m.ed25519_ss58).publicKey.length === 32, `mnemonic ${m.label} ed25519`);
}

// Service document fixtures.
const gammaPayment = (doc) =>
  (doc.payments ?? []).find((p) => p && p.type === "gamma");
function validGammaDocument(doc) {
  if (!Array.isArray(doc.publishers) || doc.publishers.length === 0) return false;
  const payment = gammaPayment(doc);
  return Boolean(
    payment &&
      payment.signature === "btauth/1" &&
      typeof payment.balance === "string" &&
      payment.balance.length > 0,
  );
}
for (const name of [
  "service-document.json",
  "service-document-minimal.json",
  "service-document-unknown-fields.json",
  "service-document-relative-urls.json",
  "service-document-other-publisher.json",
]) {
  assert(validGammaDocument(readJson(name)), `${name} is a valid gamma document`);
}
for (const name of [
  "service-document-invalid-no-publishers.json",
  "service-document-invalid-missing-btauth.json",
  "service-document-invalid-missing-balance.json",
]) {
  assert(!validGammaDocument(readJson(name)), `${name} is invalid`);
}
const unknownDoc = readJson("service-document-unknown-fields.json");
assert(unknownDoc.services.some((s) => s.type === "grpc"), "unknown service type present");
assert(unknownDoc.payments.some((p) => p.type === "x402"), "unknown payment type present");

// Remaining fixture JSON must parse.
for (const name of readdirSync(dir)) {
  if (name.endsWith(".json")) readJson(name);
}

// Optional sr25519 verification when @scure/sr25519 is installed.
let srVerified = 0;
try {
  const sr = await import("@scure/sr25519");
  const message = new TextEncoder().encode(sr25519.payload);
  const publicKey = Buffer.from(fixture.keys.alice_sr25519.public_key_hex, "hex");
  for (const sig of sr25519.reference_signatures) {
    assert(
      sr.verify(message, Buffer.from(sig.replace(/^0x/, ""), "hex"), publicKey),
      `sr25519 reference signature verifies: ${sig}`,
    );
    srVerified++;
  }
} catch (error) {
  if (error?.code !== "ERR_MODULE_NOT_FOUND") throw error;
}

console.log(
  `fixtures/gamma OK: golden payloads, sha256, ed25519 signature, ss58 vectors, service documents` +
    (srVerified ? `, ${srVerified} sr25519 reference signatures` : " (sr25519 check skipped: @scure/sr25519 not installed)"),
);
