import assert from "node:assert/strict";
import { mkdtemp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, it } from "node:test";
import { ed25519PairFromSeed, sr25519PairFromSeed } from "@polkadot/util-crypto";
import {
  BtauthConfigError,
  HotkeyLoadError,
  UnsupportedCryptoTypeError,
  bytesToHex,
  hexToBytes,
  signBtauthRequest,
} from "../src/index.js";
import {
  isValidSs58Address,
  loadHotkeySigner,
} from "../src/btauth-keys.js";
import { readFixture, verifySr25519 } from "./helpers.js";

interface KeyVector {
  uri: string;
  ss58: string;
  public_key_hex: string;
  seed_hex: string;
}

interface MnemonicVector {
  label: string;
  mnemonic: string;
  password: string;
  mini_secret_hex: string;
  sr25519_ss58: string;
  ed25519_ss58: string;
}

interface BtauthFixture {
  addresses: Record<string, string>;
  keys: Record<string, KeyVector>;
  mnemonic_vectors: MnemonicVector[];
  invalid_ss58: { label: string; value: string; reason: string; prefix?: number }[];
  vectors: {
    ed25519: { payload: string; signature: string; body: string; method: string; target: string; nonce: string; receiver_ss58: string };
  };
}

const fixture = readFixture<BtauthFixture>("btauth-v1.json");
const aliceSr = fixture.keys.alice_sr25519!;
const aliceEd = fixture.keys.alice_ed25519!;
const bobSr = fixture.keys.bob_sr25519!;

describe("loadHotkeySigner", () => {
  it("derives dev URIs and raw seeds to the pinned addresses", async () => {
    for (const [name, key] of Object.entries(fixture.keys)) {
      const scheme = name === "alice_ed25519" ? "ed25519" : "sr25519";
      const fromUri = await loadHotkeySigner({ uri: key.uri, scheme });
      assert.equal(fromUri.ss58Address, key.ss58, `${name} uri`);
      assert.equal(fromUri.scheme, scheme);

      const fromSeed = await loadHotkeySigner({
        seed: `0x${key.seed_hex}`,
        scheme,
      });
      assert.equal(fromSeed.ss58Address, key.ss58, `${name} seed`);
      assert.equal(fromSeed.scheme, scheme);

      const fromBytes = await loadHotkeySigner({
        seed: hexToBytes(key.seed_hex),
        scheme,
      });
      assert.equal(fromBytes.ss58Address, key.ss58, `${name} seed bytes`);
    }
    assert.equal(fixture.addresses.alice_sr25519, aliceSr.ss58);
    assert.equal(fixture.addresses.alice_ed25519, aliceEd.ss58);
    assert.equal(fixture.addresses.bob_sr25519, bobSr.ss58);
  });

  it("derives mnemonic vectors (substrate-bip39, with and without password)", async () => {
    for (const vector of fixture.mnemonic_vectors) {
      const sr = await loadHotkeySigner({
        mnemonic: vector.mnemonic,
        password: vector.password || undefined,
        scheme: "sr25519",
      });
      assert.equal(sr.ss58Address, vector.sr25519_ss58, `${vector.label} sr25519`);
      const ed = await loadHotkeySigner({
        mnemonic: vector.mnemonic,
        password: vector.password || undefined,
        scheme: "ed25519",
      });
      assert.equal(ed.ss58Address, vector.ed25519_ss58, `${vector.label} ed25519`);
    }
  });

  it("reproduces the ed25519 golden signature from the pinned seed", async () => {
    const signer = await loadHotkeySigner({
      seed: `0x${aliceEd.seed_hex}`,
      scheme: "ed25519",
    });
    const vector = fixture.vectors.ed25519;
    const headers = await signBtauthRequest(signer, {
      method: vector.method,
      target: vector.target,
      body: new TextEncoder().encode(vector.body),
      receiver: vector.receiver_ss58,
      nonceNs: vector.nonce,
    });
    assert.equal(headers["X-Bittensor-Signature"], vector.signature);
  });

  it("signs with sr25519 seeds and verifies under the substrate context", async () => {
    const signer = await loadHotkeySigner({
      seed: `0x${aliceSr.seed_hex}`,
      scheme: "sr25519",
    });
    const headers = await signBtauthRequest(signer, {
      method: "POST",
      target: "/generate?stream=false",
      body: new TextEncoder().encode('{"prompt": "hello"}'),
      receiver: bobSr.ss58,
      nonceNs: "1752076800000000000",
    });
    const payload = [
      "btauth/1",
      "sr25519",
      "POST",
      "/generate?stream=false",
      "341c57448e531310fbbe83f44cea2a5e838bd9e8a6b82b269f01d0dbbc23c3cc",
      "1752076800000000000",
      aliceSr.ss58,
      bobSr.ss58,
    ].join("\n");
    assert.equal(
      await verifySr25519(payload, headers["X-Bittensor-Signature"], aliceSr.ss58),
      true,
    );
  });

  it("loads keyfile JSON with secretPhrase, secretSeed, privateKey, and signingScheme", async () => {
    const mnemonicVector = fixture.mnemonic_vectors[0]!;
    const fromPhrase = await loadHotkeySigner({
      keyfileJson: {
        ss58Address: mnemonicVector.sr25519_ss58,
        secretPhrase: mnemonicVector.mnemonic,
        cryptoType: 1,
      },
    });
    assert.equal(fromPhrase.ss58Address, mnemonicVector.sr25519_ss58);
    const fromPhraseEd = await loadHotkeySigner({
      keyfileJson: {
        ss58Address: mnemonicVector.ed25519_ss58,
        secretPhrase: mnemonicVector.mnemonic,
        signingScheme: "ed25519",
      },
    });
    assert.equal(fromPhraseEd.ss58Address, mnemonicVector.ed25519_ss58);
    assert.equal(fromPhraseEd.scheme, "ed25519");

    const fromSeed = await loadHotkeySigner({
      keyfileJson: {
        ss58Address: aliceSr.ss58,
        secretSeed: `0x${aliceSr.seed_hex}`,
        cryptoType: "1",
      },
    });
    assert.equal(fromSeed.ss58Address, aliceSr.ss58);

    const srPair = sr25519PairFromSeed(hexToBytes(aliceSr.seed_hex));
    const fromPrivateSr = await loadHotkeySigner({
      keyfileJson: {
        ss58Address: aliceSr.ss58,
        privateKey: `0x${bytesToHex(srPair.secretKey)}`,
        publicKey: `0x${bytesToHex(srPair.publicKey)}`,
        cryptoType: 1,
      },
    });
    assert.equal(fromPrivateSr.ss58Address, aliceSr.ss58);
    const srHeaders = await signBtauthRequest(fromPrivateSr, {
      method: "GET",
      target: "/me/balance",
      receiver: bobSr.ss58,
      nonceNs: "1",
    });
    const srPayload = [
      "btauth/1",
      "sr25519",
      "GET",
      "/me/balance",
      "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
      "1",
      aliceSr.ss58,
      bobSr.ss58,
    ].join("\n");
    assert.equal(
      await verifySr25519(srPayload, srHeaders["X-Bittensor-Signature"], aliceSr.ss58),
      true,
    );

    const edPair = ed25519PairFromSeed(hexToBytes(aliceEd.seed_hex));
    const fromPrivateEd = await loadHotkeySigner({
      keyfileJson: {
        ss58Address: aliceEd.ss58,
        privateKey: `0x${bytesToHex(edPair.secretKey)}`,
        publicKey: `0x${bytesToHex(edPair.publicKey)}`,
        cryptoType: 0,
      },
    });
    assert.equal(fromPrivateEd.ss58Address, aliceEd.ss58);
    assert.equal(fromPrivateEd.scheme, "ed25519");

    const fromSeedOnlyPrivate = await loadHotkeySigner({
      keyfileJson: {
        ss58Address: aliceEd.ss58,
        privateKey: `0x${aliceEd.seed_hex}`,
        cryptoType: 0,
      },
    });
    assert.equal(fromSeedOnlyPrivate.ss58Address, aliceEd.ss58);
  });

  it("loads a hotkey from a btcli wallet directory", async () => {
    const root = await mkdtemp(join(tmpdir(), "targon-wallet-"));
    try {
      const hotkeyDir = join(root, "mywallet", "hotkeys");
      await mkdir(hotkeyDir, { recursive: true });
      await writeFile(
        join(hotkeyDir, "myhotkey"),
        JSON.stringify({
          ss58Address: aliceSr.ss58,
          secretSeed: `0x${aliceSr.seed_hex}`,
          publicKey: `0x${aliceSr.public_key_hex}`,
          cryptoType: 1,
          signingScheme: "sr25519",
        }),
      );
      const signer = await loadHotkeySigner({
        wallet: "mywallet",
        hotkey: "myhotkey",
        walletPath: root,
      });
      assert.equal(signer.ss58Address, aliceSr.ss58);
      assert.equal(signer.scheme, "sr25519");

      const fromFile = await loadHotkeySigner({
        keyfile: join(hotkeyDir, "myhotkey"),
      });
      assert.equal(fromFile.ss58Address, aliceSr.ss58);
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  });

  it("rejects mismatches, missing secrets, encrypted, and malformed keyfiles", async () => {
    await assert.rejects(
      loadHotkeySigner({
        keyfileJson: {
          ss58Address: bobSr.ss58,
          secretSeed: `0x${aliceSr.seed_hex}`,
          cryptoType: 1,
        },
      }),
      HotkeyLoadError,
    );
    await assert.rejects(
      loadHotkeySigner({ keyfileJson: { ss58Address: aliceSr.ss58, cryptoType: 1 } }),
      /no secret phrase/,
    );
    for (const encrypted of ["$NACL...", "$ANSIBLE_VAULT;1.1;AES256", "gAAAAAB..."]) {
      await assert.rejects(
        loadHotkeySigner({ keyfileJson: encrypted }),
        HotkeyLoadError,
      );
    }
    await assert.rejects(
      loadHotkeySigner({ keyfileJson: "{not json" }),
      HotkeyLoadError,
    );
    await assert.rejects(
      loadHotkeySigner({ keyfileJson: { encoding: "none", encoded: "abc" } }),
      HotkeyLoadError,
    );
    await assert.rejects(
      loadHotkeySigner({
        keyfileJson: {
          ss58Address: "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQZ",
          secretSeed: `0x${aliceSr.seed_hex}`,
          cryptoType: 1,
        },
      }),
      HotkeyLoadError,
    );
    await assert.rejects(
      loadHotkeySigner({ keyfile: "/nonexistent/path/hotkey" }),
      HotkeyLoadError,
    );
    await assert.rejects(
      loadHotkeySigner({
        keyfileJson: {
          ss58Address: aliceSr.ss58,
          secretSeed: "0xdeadbeef",
          cryptoType: 1,
        },
      }),
      HotkeyLoadError,
    );
  });

  it("rejects hashed, ecdsa, and post-quantum crypto types", async () => {
    for (const cryptoType of [2, 4, 6, 7, 8, 9, 10, 11, 12, 13]) {
      await assert.rejects(
        loadHotkeySigner({
          keyfileJson: {
            ss58Address: aliceSr.ss58,
            secretSeed: `0x${aliceSr.seed_hex}`,
            cryptoType,
          },
        }),
        UnsupportedCryptoTypeError,
        `cryptoType ${cryptoType}`,
      );
    }
    await assert.rejects(
      loadHotkeySigner({
        keyfileJson: {
          ss58Address: aliceSr.ss58,
          secretSeed: `0x${aliceSr.seed_hex}`,
          signingScheme: "hashed",
        },
      }),
      UnsupportedCryptoTypeError,
    );
    await assert.rejects(
      loadHotkeySigner({
        keyfileJson: {
          ss58Address: aliceSr.ss58,
          secretSeed: `0x${aliceSr.seed_hex}`,
          hashedDescriptor: "0x00",
          cryptoType: 1,
        },
      }),
      UnsupportedCryptoTypeError,
    );
    await assert.rejects(
      loadHotkeySigner({
        keyfileJson: {
          ss58Address: aliceSr.ss58,
          secretSeed: `0x${aliceSr.seed_hex}`,
          cryptoType: 1,
          signingScheme: "ed25519",
        },
      }),
      /conflicting/,
    );
  });

  it("validates key source options", async () => {
    await assert.rejects(loadHotkeySigner({}), BtauthConfigError);
    await assert.rejects(
      loadHotkeySigner({ uri: "//Alice", seed: new Uint8Array(32) }),
      BtauthConfigError,
    );
    await assert.rejects(
      loadHotkeySigner({ wallet: "wallet" }),
      BtauthConfigError,
    );
    await assert.rejects(
      loadHotkeySigner({ hotkey: "hotkey" }),
      BtauthConfigError,
    );
    await assert.rejects(
      loadHotkeySigner({ seed: new Uint8Array(31) }),
      BtauthConfigError,
    );
    await assert.rejects(
      loadHotkeySigner({ uri: "//Alice", scheme: "hashed" as "sr25519" }),
      UnsupportedCryptoTypeError,
    );
    await assert.rejects(
      loadHotkeySigner({ wallet: "../evil", hotkey: "x" }),
      BtauthConfigError,
    );
  });

  it("validates ss58 addresses with prefix 42", async () => {
    for (const key of Object.values(fixture.keys)) {
      assert.equal(await isValidSs58Address(key.ss58), true, key.ss58);
    }
    for (const invalid of fixture.invalid_ss58) {
      assert.equal(
        await isValidSs58Address(invalid.value),
        false,
        `${invalid.label} (${invalid.reason})`,
      );
    }
  });
});

describe("package surface", () => {
  it("stays zero-runtime-dependency with optional lazy @polkadot peers", async () => {
    const pkg = JSON.parse(
      await readFile(
        fileURLToPath(new URL("../package.json", import.meta.url)),
        "utf8",
      ),
    ) as {
      dependencies?: Record<string, string>;
      peerDependencies?: Record<string, string>;
      peerDependenciesMeta?: Record<string, { optional?: boolean }>;
      exports?: Record<string, unknown>;
    };
    assert.equal(pkg.dependencies, undefined);
    assert.equal(pkg.peerDependencies?.["@polkadot/keyring"], "14.0.3");
    assert.equal(pkg.peerDependencies?.["@polkadot/util-crypto"], "14.0.3");
    assert.equal(pkg.peerDependenciesMeta?.["@polkadot/keyring"]?.optional, true);
    assert.equal(pkg.peerDependenciesMeta?.["@polkadot/util-crypto"]?.optional, true);
    assert.ok(pkg.exports?.["./btauth"]);
    assert.ok(pkg.exports?.["./gamma"]);
  });
});
