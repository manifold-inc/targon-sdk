import type * as PolkadotKeyring from "@polkadot/keyring";
import type * as PolkadotUtilCrypto from "@polkadot/util-crypto";
import {
  assertSupportedScheme,
  hexToBytes,
  type BtauthScheme,
  type BtauthSigner,
} from "./btauth.js";
import {
  BtauthConfigError,
  HotkeyLoadError,
  UnsupportedCryptoTypeError,
} from "./errors.js";

export * from "./btauth.js";

export interface BittensorHotkeyKeyfile {
  ss58Address?: string;
  secretPhrase?: string;
  secretSeed?: string;
  privateKey?: string;
  publicKey?: string;
  accountId?: string;
  cryptoType?: number | string;
  accountType?: string;
  signingScheme?: string;
  [key: string]: unknown;
}

export interface LoadHotkeyOptions {
  /** "//Alice", "//Bob", or a full SURI (mnemonic + //hard/soft///password). */
  uri?: string;
  mnemonic?: string;
  /** Optional derivation suffix (e.g. "//0" or "/soft") appended to the mnemonic. */
  path?: string;
  password?: string;
  /** 32-byte seed as Uint8Array or 0x-prefixed hex. */
  seed?: Uint8Array | `0x${string}`;
  /** Default "sr25519". */
  scheme?: BtauthScheme;
  /** Wallet name under walletPath (~/.bittensor/wallets). */
  wallet?: string;
  /** Hotkey name inside the wallet's hotkeys/ directory. */
  hotkey?: string;
  /** Defaults to ~/.bittensor/wallets. */
  walletPath?: string;
  /** Explicit hotkey JSON file path. */
  keyfile?: string;
  /** Pre-parsed hotkey JSON object or JSON string. */
  keyfileJson?: string | Record<string, unknown>;
}

const PEER_INSTALL_HINT =
  "Install the optional peer dependencies: npm install @polkadot/keyring@14.0.3 @polkadot/util-crypto@14.0.3";

// Static imports cannot work here: @polkadot/* are optional peers loaded lazily
// through the ./btauth subpath so the zero-dependency root package stays intact.
async function loadKeyring() {
  try {
    const [keyring, util] = await Promise.all([
      import("@polkadot/keyring"),
      import("@polkadot/util-crypto"),
    ]);
    return { keyring, util };
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new BtauthConfigError(
      `Key loading requires the optional @polkadot peer dependencies (${message}). ${PEER_INSTALL_HINT}`,
    );
  }
}

interface KeyringModules {
  keyring: typeof PolkadotKeyring;
  util: typeof PolkadotUtilCrypto;
}

interface SigningPair {
  readonly address: string;
  sign(data: Uint8Array): Uint8Array;
}

function sourceCount(options: LoadHotkeyOptions): number {
  const sources = [
    options.uri,
    options.mnemonic,
    options.seed,
    options.wallet,
    options.keyfile,
    options.keyfileJson,
  ];
  return sources.filter((value) => value !== undefined && value !== null && value !== "").length;
}

function assertPlainName(value: string, label: string): string {
  if (
    typeof value !== "string" ||
    !value.trim() ||
    value.includes("/") ||
    value.includes("\\") ||
    value === "." ||
    value === ".." ||
    value.includes("..")
  ) {
    throw new BtauthConfigError(`${label} must be a plain non-empty name without path separators`);
  }
  return value;
}

function passwordSuffix(password?: string): string {
  return password ? `///${password}` : "";
}

function assertHexBytes(value: string, label: string): Uint8Array {
  try {
    return hexToBytes(value);
  } catch {
    throw new HotkeyLoadError(`${label} must be a hex string`);
  }
}

function parseKeyfileJsonText(raw: string, label: string): Record<string, unknown> {
  const text = raw.trim();
  if (
    text.startsWith("$NACL") ||
    text.startsWith("$ANSIBLE_VAULT") ||
    text.startsWith("gAAAAA")
  ) {
    throw new HotkeyLoadError(
      `${label} is encrypted; btauth/1 hotkey keyfiles must be plaintext JSON (hotkeys are stored unencrypted by btcli)`,
    );
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new HotkeyLoadError(`${label} is not valid JSON: ${message}`);
  }
  if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
    throw new HotkeyLoadError(`${label} must contain a JSON object`);
  }
  return parsed as Record<string, unknown>;
}

function normalizeKeyfileObject(
  value: Record<string, unknown>,
  label: string,
): BittensorHotkeyKeyfile {
  if (typeof value.encoding === "string" && typeof value.encoded === "string") {
    throw new HotkeyLoadError(
      `${label} looks like a polkadot.js JSON export; pass a bittensor hotkey keyfile or a raw seed instead`,
    );
  }
  if (
    value.hashedDescriptor !== undefined ||
    value.migratedAccountId !== undefined ||
    value.mldsaDescriptor !== undefined ||
    value.cryptoType === 4 ||
    value.cryptoType === "4" ||
    value.cryptoType === 6 ||
    value.cryptoType === "6"
  ) {
    throw new UnsupportedCryptoTypeError(
      `${label} is a hashed or post-quantum hotkey; btauth/1 signing supports only sr25519 and ed25519 keys`,
    );
  }
  return value as BittensorHotkeyKeyfile;
}

function schemeFromKeyfile(
  data: BittensorHotkeyKeyfile,
  fallback: BtauthScheme,
  label: string,
): BtauthScheme {
  let fromType: BtauthScheme | undefined;
  const rawType = data.cryptoType;
  if (rawType !== undefined && rawType !== null && rawType !== "") {
    const numeric =
      typeof rawType === "number"
        ? rawType
        : typeof rawType === "string" && /^[0-9]+$/.test(rawType.trim())
          ? Number(rawType.trim())
          : Number.NaN;
    if (numeric === 0) fromType = "ed25519";
    else if (numeric === 1) fromType = "sr25519";
    else if (Number.isFinite(numeric)) {
      const detail =
        numeric === 2
          ? "ecdsa"
          : numeric === 4 || numeric === 6
            ? "hashed"
            : numeric === 13
              ? "P-384"
              : numeric >= 7 && numeric <= 12
                ? "post-quantum (ML-DSA/Falcon)"
                : `code ${numeric}`;
      throw new UnsupportedCryptoTypeError(
        `${label} uses unsupported hotkey cryptoType ${rawType} (${detail}); btauth/1 signing supports only sr25519 (1) and ed25519 (0)`,
      );
    } else {
      throw new UnsupportedCryptoTypeError(
        `${label} has an unrecognized cryptoType ${JSON.stringify(rawType)}; expected 0 (ed25519) or 1 (sr25519)`,
      );
    }
  }

  let fromScheme: BtauthScheme | undefined;
  if (typeof data.signingScheme === "string" && data.signingScheme.trim()) {
    const scheme = data.signingScheme.trim().toLowerCase();
    if (scheme === "sr25519" || scheme === "ed25519") fromScheme = scheme;
    else assertSupportedScheme(scheme);
  }

  if (fromType && fromScheme && fromType !== fromScheme) {
    throw new HotkeyLoadError(
      `${label} has conflicting cryptoType (${fromType}) and signingScheme (${fromScheme})`,
    );
  }
  return fromType ?? fromScheme ?? fallback;
}

function wrapPair(
  pair: SigningPair,
  scheme: BtauthScheme,
): BtauthSigner {
  return {
    ss58Address: pair.address,
    scheme,
    sign: async (payload: Uint8Array): Promise<Uint8Array> => {
      try {
        const signature = pair.sign(payload);
        return signature instanceof Uint8Array
          ? signature
          : new Uint8Array(signature);
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        throw new HotkeyLoadError(`Failed to sign with hotkey ${pair.address}: ${message}`);
      }
    },
  };
}

function pairFromKeyfile(
  data: BittensorHotkeyKeyfile,
  scheme: BtauthScheme,
  keyring: KeyringModules["keyring"],
  util: KeyringModules["util"],
  label: string,
): SigningPair {
  const keyringInstance = new keyring.Keyring({ type: scheme, ss58Format: 42 });

  const secretPhrase =
    typeof data.secretPhrase === "string" ? data.secretPhrase.trim() : "";
  if (secretPhrase) {
    try {
      return keyringInstance.addFromUri(secretPhrase, {}, scheme);
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      throw new HotkeyLoadError(`${label} secretPhrase could not be derived: ${message}`);
    }
  }

  const secretSeed =
    typeof data.secretSeed === "string" ? data.secretSeed.trim() : "";
  if (secretSeed) {
    const seed = assertHexBytes(secretSeed, `${label} secretSeed`);
    if (seed.length !== 32) {
      throw new HotkeyLoadError(
        `${label} secretSeed must be 32 bytes (got ${seed.length})`,
      );
    }
    return keyringInstance.addFromSeed(seed, {}, scheme);
  }

  const privateKeyText =
    typeof data.privateKey === "string" ? data.privateKey.trim() : "";
  if (privateKeyText) {
    const privateKey = assertHexBytes(privateKeyText, `${label} privateKey`);
    if (scheme === "ed25519" && privateKey.length === 32) {
      return keyringInstance.addFromSeed(privateKey, {}, scheme);
    }
    if (privateKey.length === 64) {
      let publicKey: Uint8Array | undefined;
      const explicitPublic =
        typeof data.publicKey === "string"
          ? data.publicKey
          : typeof data.accountId === "string"
            ? data.accountId
            : undefined;
      if (explicitPublic) {
        publicKey = assertHexBytes(explicitPublic, `${label} publicKey`);
      } else if (typeof data.ss58Address === "string" && data.ss58Address) {
        try {
          publicKey = util.decodeAddress(data.ss58Address, false, 42);
        } catch (error) {
          const message = error instanceof Error ? error.message : String(error);
          throw new HotkeyLoadError(`${label} has an invalid ss58Address: ${message}`);
        }
      }
      if (scheme === "ed25519" && !publicKey && privateKey.length === 64) {
        publicKey = privateKey.subarray(32);
      }
      if (!publicKey || publicKey.length !== 32) {
        throw new HotkeyLoadError(
          `${label} privateKey needs a 32-byte publicKey, accountId, or ss58Address to sign`,
        );
      }
      const secretKey =
        scheme === "ed25519" && privateKey.length === 64
          ? privateKey
          : scheme === "ed25519"
            ? new Uint8Array([...privateKey, ...publicKey])
            : privateKey;
      return keyringInstance.createFromPair(
        { publicKey, secretKey },
        {},
        scheme,
      );
    }
    if (privateKey.length === 32 && scheme === "sr25519") {
      return keyringInstance.addFromSeed(privateKey, {}, scheme);
    }
    throw new HotkeyLoadError(
      `${label} privateKey must be 32 bytes (seed) or 64 bytes (expanded secret key); got ${privateKey.length}`,
    );
  }

  throw new HotkeyLoadError(
    `${label} contains no secret phrase, secretSeed, or privateKey (public-only hotkeys cannot sign)`,
  );
}

function assertAddressMatches(
  derivedAddress: string,
  keyfile: BittensorHotkeyKeyfile,
  util: KeyringModules["util"],
  label: string,
): void {
  const expected = keyfile.ss58Address;
  if (expected === undefined || expected === null || expected === "") return;
  if (typeof expected !== "string") {
    throw new HotkeyLoadError(`${label} ss58Address must be a string`);
  }
  try {
    util.decodeAddress(expected, false, 42);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new HotkeyLoadError(`${label} has an invalid ss58Address: ${message}`);
  }
  if (expected !== derivedAddress) {
    throw new HotkeyLoadError(
      `${label} ss58Address ${expected} does not match the address derived from its secret (${derivedAddress})`,
    );
  }
}

async function readTextFile(path: string, label: string): Promise<string> {
  const fs = await import("node:fs/promises");
  try {
    return await fs.readFile(path, "utf8");
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new HotkeyLoadError(`Unable to read ${label} at ${path}: ${message}`);
  }
}

async function resolveKeyfilePath(options: LoadHotkeyOptions): Promise<string> {
  if (options.keyfile) {
    if (typeof options.keyfile !== "string" || !options.keyfile.trim()) {
      throw new BtauthConfigError("keyfile path must be a non-empty string");
    }
    return options.keyfile;
  }
  const wallet = assertPlainName(options.wallet ?? "", "wallet");
  const hotkey = assertPlainName(options.hotkey ?? "", "hotkey");
  const os = await import("node:os");
  const path = await import("node:path");
  const walletPath = options.walletPath?.trim()
    ? options.walletPath
    : path.join(os.homedir(), ".bittensor", "wallets");
  return path.join(walletPath, wallet, "hotkeys", hotkey);
}

/**
 * Loads a btauth/1 signer from a dev URI, mnemonic, raw seed, btcli wallet
 * keyfile, or explicit keyfile JSON. Supports sr25519 (default) and ed25519;
 * hashed and post-quantum keyfiles are rejected with UnsupportedCryptoTypeError.
 */
export async function loadHotkeySigner(
  options: LoadHotkeyOptions,
): Promise<BtauthSigner> {
  if (typeof options !== "object" || options === null) {
    throw new BtauthConfigError("loadHotkeySigner options are required");
  }
  const sources = sourceCount(options);
  if (sources === 0) {
    throw new BtauthConfigError(
      "a key source is required: uri, mnemonic, seed, wallet+hotkey, keyfile, or keyfileJson",
    );
  }
  if (sources > 1) {
    throw new BtauthConfigError(
      "provide exactly one key source (uri, mnemonic, seed, wallet+hotkey, keyfile, or keyfileJson)",
    );
  }
  if (options.wallet !== undefined && !options.hotkey) {
    throw new BtauthConfigError("hotkey name is required when loading from a wallet");
  }
  if (options.hotkey !== undefined && options.wallet === undefined) {
    throw new BtauthConfigError("wallet name is required when loading by hotkey name");
  }

  const scheme: BtauthScheme = options.scheme ?? "sr25519";
  assertSupportedScheme(scheme);

  const { keyring, util } = await loadKeyring();
  await util.cryptoWaitReady();

  if (options.uri !== undefined) {
    if (typeof options.uri !== "string" || !options.uri.trim()) {
      throw new BtauthConfigError("uri must be a non-empty string");
    }
    const uri = options.uri.trim();
    const suri =
      options.password && !uri.includes("///")
        ? `${uri}${passwordSuffix(options.password)}`
        : uri;
    try {
      const kr = new keyring.Keyring({ type: scheme, ss58Format: 42 });
      const pair = kr.addFromUri(suri, {}, scheme);
      return wrapPair(pair, scheme);
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      throw new HotkeyLoadError(`Unable to derive hotkey from uri ${JSON.stringify(uri)}: ${message}`);
    }
  }

  if (options.mnemonic !== undefined) {
    if (typeof options.mnemonic !== "string" || !options.mnemonic.trim()) {
      throw new BtauthConfigError("mnemonic must be a non-empty string");
    }
    const path = options.path ?? "";
    if (path && !path.startsWith("/")) {
      throw new BtauthConfigError("path must start with '/' (e.g. '//0' or '/soft')");
    }
    const suri = `${options.mnemonic.trim()}${path}${passwordSuffix(options.password)}`;
    try {
      const kr = new keyring.Keyring({ type: scheme, ss58Format: 42 });
      const pair = kr.addFromUri(suri, {}, scheme);
      return wrapPair(pair, scheme);
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      throw new HotkeyLoadError(`Unable to derive hotkey from mnemonic: ${message}`);
    }
  }

  if (options.seed !== undefined) {
    let seed: Uint8Array;
    if (options.seed instanceof Uint8Array) {
      seed = options.seed;
    } else if (typeof options.seed === "string") {
      seed = assertHexBytes(options.seed, "seed");
    } else {
      throw new BtauthConfigError("seed must be a Uint8Array or hex string");
    }
    if (seed.length !== 32) {
      throw new BtauthConfigError(`seed must be 32 bytes (got ${seed.length})`);
    }
    const kr = new keyring.Keyring({ type: scheme, ss58Format: 42 });
    const pair = kr.addFromSeed(seed, {}, scheme);
    return wrapPair(pair, scheme);
  }

  let keyfileObject: BittensorHotkeyKeyfile;
  let label: string;
  if (options.keyfileJson !== undefined) {
    label = "keyfileJson";
    if (typeof options.keyfileJson === "string") {
      keyfileObject = normalizeKeyfileObject(
        parseKeyfileJsonText(options.keyfileJson, label),
        label,
      );
    } else if (
      typeof options.keyfileJson === "object" &&
      options.keyfileJson !== null &&
      !Array.isArray(options.keyfileJson)
    ) {
      keyfileObject = normalizeKeyfileObject(options.keyfileJson, label);
    } else {
      throw new BtauthConfigError(
        "keyfileJson must be a JSON string or object",
      );
    }
  } else {
    const path = await resolveKeyfilePath(options);
    label = `hotkey keyfile ${path}`;
    const text = await readTextFile(path, "hotkey keyfile");
    keyfileObject = normalizeKeyfileObject(
      parseKeyfileJsonText(text, label),
      label,
    );
  }

  const keyfileScheme = schemeFromKeyfile(keyfileObject, scheme, label);
  const pair = pairFromKeyfile(keyfileObject, keyfileScheme, keyring, util, label);
  assertAddressMatches(pair.address, keyfileObject, util, label);
  return wrapPair(pair, keyfileScheme);
}

/** Validates a Bittensor ss58 address (checksum, length, prefix). */
export async function isValidSs58Address(address: string): Promise<boolean> {
  if (typeof address !== "string" || !address) return false;
  const { util } = await loadKeyring();
  try {
    util.decodeAddress(address, false, 42);
    return true;
  } catch {
    return false;
  }
}
