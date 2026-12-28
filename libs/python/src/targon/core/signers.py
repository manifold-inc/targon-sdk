"""Signing hotkeys for ``btauth/1``: injection, keyfiles, native keypairs.

The core protocol layer has no crypto dependency. Native signing and key
loading live behind the optional ``btauth`` extra
(``py-sr25519-bindings``, ``py-ed25519-zebra-bindings`` and
``py-bip39-bindings``); importing this module never imports them.

Only sr25519 (the default, and the only scheme Targon accepts today) and
ed25519 standard keys are supported. Hashed/rotating and post-quantum keys are
rejected with :class:`UnsupportedCryptoTypeError`.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
from pathlib import Path
from typing import Any, Optional, Protocol, Tuple, Union, runtime_checkable

from targon.core.exceptions import (
    ConfigurationError,
    HotkeyLoadError,
    SignerError,
    UnsupportedCryptoTypeError,
)
from targon.core.ss58 import encode_ss58, is_valid_ss58

SCHEME_SR25519 = "sr25519"
SCHEME_ED25519 = "ed25519"
SUPPORTED_SCHEMES = (SCHEME_SR25519, SCHEME_ED25519)

DEV_PHRASE = "bottom drive obey lake curtain smoke basket hold race lonely fit walk"
WALLET_PATH_ENV = "TARGON_WALLET_PATH"
DEFAULT_WALLET_PATH = "~/.bittensor/wallets"

_BTAUTH_EXTRA_HINT = "pip install 'targon-sdk[btauth]'"

_CRYPTO_TYPE_SCHEMES = {0: SCHEME_ED25519, 1: SCHEME_SR25519}
_HASHED_CRYPTO_TYPES = frozenset({4, 6})
_PQ_CRYPTO_TYPES = frozenset({7, 8, 9, 10, 11, 12, 13})
_ECDSA_CRYPTO_TYPE = 2
_NAME_TO_SCHEME = {
    "ed": SCHEME_ED25519,
    "ed25519": SCHEME_ED25519,
    "sr": SCHEME_SR25519,
    "sr25519": SCHEME_SR25519,
}
_ENCRYPTED_PREFIXES = ("$NACL", "$ANSIBLE_VAULT", "gAAAAA")
_JUNCTION_RE = re.compile(r"(//?)([^/]+)")


def require_native_module(module_name: str, package: str) -> Any:
    """Import a native crypto binding or raise an actionable error."""
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise SignerError(
            f"Signing requires the optional dependency {package!r}. Install the "
            f"btauth extra: {_BTAUTH_EXTRA_HINT}."
        ) from exc


@runtime_checkable
class HotkeySigner(Protocol):
    """A hotkey that can sign ``btauth/1`` payload bytes."""

    @property
    def ss58_address(self) -> str: ...

    @property
    def scheme(self) -> str: ...

    def sign(self, payload: bytes) -> bytes: ...


def _require_scheme(scheme: str) -> str:
    if not isinstance(scheme, str):
        raise SignerError("scheme must be a string")
    normalized = scheme.strip().lower()
    if normalized not in SUPPORTED_SCHEMES:
        if normalized in ("hashed", "hashed-ed25519"):
            raise UnsupportedCryptoTypeError(
                f"btauth/1 signing with hashed scheme {scheme!r} is not supported; "
                "only sr25519 and ed25519 keys are supported"
            )
        raise UnsupportedCryptoTypeError(
            f"unsupported signing scheme {scheme!r}; expected sr25519 or ed25519"
        )
    return normalized


def _parse_hex_bytes(value: Any, *, field: str) -> bytes:
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    if not isinstance(value, str):
        raise SignerError(f"{field} must be bytes or a hex string")
    text = value.strip()
    if text.startswith("0x") or text.startswith("0X"):
        text = text[2:]
    try:
        return bytes.fromhex(text)
    except ValueError as exc:
        raise SignerError(f"{field} is not valid hex") from exc


def _compact_encode_length(length: int) -> bytes:
    if length < 64:
        return bytes([length << 2])
    if length < 16384:
        return (length << 2 | 1).to_bytes(2, "little")
    if length < (1 << 30):
        return (length << 2 | 2).to_bytes(4, "little")
    raise SignerError("derivation junction is too long")


def _junction_chain_code(code: str) -> bytes:
    """SCALE-encoded chain code for one SURI junction (Substrate rules)."""
    if re.fullmatch(r"\d+", code):
        return int(code).to_bytes(32, "little")
    raw = code.encode("utf-8")
    if len(raw) > 32:
        return hashlib.blake2b(raw, digest_size=32).digest()
    data = _compact_encode_length(len(raw)) + raw
    return data.ljust(32, b"\x00")


def _extract_suri(uri: str) -> Tuple[str, str, str]:
    """Split a substrate SURI into (phrase/seed, derive path, password)."""
    if not isinstance(uri, str) or not uri.strip():
        raise SignerError("uri must be a non-empty string")
    normalized = uri.strip()
    if "///" in normalized:
        head, _, password = normalized.partition("///")
    elif normalized.startswith("/"):
        head, password = normalized, ""
    else:
        head, password = normalized, ""
    if head.startswith("//"):
        head = f"{DEV_PHRASE}{head}"
    elif head.startswith("/"):
        raise SignerError(
            "SURI must start with a mnemonic, a 0x seed, or a //hard junction"
        )
    slash = head.find("/")
    if slash == -1:
        phrase, path = head, ""
    else:
        phrase, path = head[:slash].strip(), head[slash:]
    if not phrase:
        raise SignerError("SURI is missing a phrase or seed")
    return phrase, path, password


def _derive_uri_sr25519(uri: str) -> Tuple[bytes, bytes]:
    sr = require_native_module("sr25519", "py-sr25519-bindings")
    phrase, path, password = _extract_suri(uri)
    if phrase.startswith("0x") or phrase.startswith("0X"):
        seed = _parse_hex_bytes(phrase, field="uri seed")
        if len(seed) != 32:
            raise SignerError("uri seed must be 32 bytes")
    else:
        bip39 = require_native_module("bip39", "py-bip39-bindings")
        try:
            seed = bytes(bip39.bip39_to_mini_secret(phrase, password))
        except ValueError as exc:
            raise SignerError("invalid mnemonic phrase in uri") from exc
    try:
        public_key, secret_key = sr.pair_from_seed(seed)
    except ValueError as exc:
        raise SignerError("could not derive a keypair from the uri seed") from exc
    for prefix, code in _JUNCTION_RE.findall(path):
        chain_code = _junction_chain_code(code)
        extended = (chain_code, public_key, secret_key)
        try:
            if prefix == "//":
                derived = sr.hard_derive_keypair(extended, b"")
            else:
                derived = sr.derive_keypair(extended, b"")
        except ValueError as exc:
            raise SignerError(f"could not derive junction {prefix}{code}") from exc
        _, public_key, secret_key = derived
    return bytes(public_key), bytes(secret_key)


class KeypairSigner:
    """An in-memory sr25519 or ed25519 hotkey backed by native bindings."""

    __slots__ = ("_scheme", "_public_key", "_secret")

    def __init__(self, scheme: str, public_key: bytes, secret: bytes) -> None:
        self._scheme = _require_scheme(scheme)
        if len(public_key) != 32:
            raise SignerError("public key must be 32 bytes")
        self._public_key = bytes(public_key)
        self._secret = bytes(secret)

    def __repr__(self) -> str:
        return (
            f"KeypairSigner(scheme={self._scheme!r}, "
            f"ss58_address={self.ss58_address!r})"
        )

    @property
    def ss58_address(self) -> str:
        return encode_ss58(self._public_key)

    @property
    def public_key(self) -> bytes:
        return self._public_key

    @property
    def scheme(self) -> str:
        return self._scheme

    def sign(self, payload: bytes) -> bytes:
        if not isinstance(payload, (bytes, bytearray)):
            raise SignerError("payload must be bytes")
        data = bytes(payload)
        if self._scheme == SCHEME_SR25519:
            sr = require_native_module("sr25519", "py-sr25519-bindings")
            try:
                return bytes(sr.sign((self._public_key, self._secret), data))
            except ValueError as exc:
                raise SignerError("sr25519 signing failed") from exc
        ed = require_native_module("ed25519_zebra", "py-ed25519-zebra-bindings")
        try:
            return bytes(ed.ed_sign(self._secret, data))
        except ValueError as exc:
            raise SignerError("ed25519 signing failed") from exc

    @classmethod
    def from_seed(
        cls, seed: Union[bytes, bytearray, str], scheme: str = SCHEME_SR25519
    ) -> "KeypairSigner":
        normalized = _require_scheme(scheme)
        raw = _parse_hex_bytes(seed, field="seed")
        if len(raw) != 32:
            raise SignerError(f"seed must be 32 bytes, got {len(raw)}")
        if normalized == SCHEME_SR25519:
            sr = require_native_module("sr25519", "py-sr25519-bindings")
            try:
                public_key, secret = sr.pair_from_seed(raw)
            except ValueError as exc:
                raise SignerError(
                    "could not derive an sr25519 pair from the seed"
                ) from exc
            return cls(normalized, bytes(public_key), bytes(secret))
        ed = require_native_module("ed25519_zebra", "py-ed25519-zebra-bindings")
        try:
            secret, public_key = ed.ed_from_seed(raw)
        except ValueError as exc:
            raise SignerError("could not derive an ed25519 pair from the seed") from exc
        return cls(normalized, bytes(public_key), bytes(secret))

    @classmethod
    def from_mnemonic(
        cls,
        mnemonic: str,
        scheme: str = SCHEME_SR25519,
        passphrase: str = "",
    ) -> "KeypairSigner":
        normalized = _require_scheme(scheme)
        if not isinstance(mnemonic, str) or not mnemonic.strip():
            raise SignerError("mnemonic must be a non-empty BIP-39 phrase")
        bip39 = require_native_module("bip39", "py-bip39-bindings")
        try:
            seed = bytes(bip39.bip39_to_mini_secret(mnemonic.strip(), passphrase or ""))
        except ValueError as exc:
            raise SignerError("invalid BIP-39 mnemonic or passphrase") from exc
        return cls.from_seed(seed, scheme=normalized)

    @classmethod
    def from_uri(cls, uri: str, scheme: str = SCHEME_SR25519) -> "KeypairSigner":
        normalized = _require_scheme(scheme)
        if normalized == SCHEME_ED25519:
            raise SignerError(
                "ed25519 SURI derivation is not supported; derive the 32-byte "
                "ed25519 seed with your wallet tooling and pass it as seed= or "
                "use a keyfile"
            )
        public_key, secret = _derive_uri_sr25519(uri)
        return cls(normalized, public_key, secret)

    @classmethod
    def _from_private_key(cls, private_key: bytes, scheme: str) -> "KeypairSigner":
        normalized = _require_scheme(scheme)
        if normalized == SCHEME_SR25519:
            sr = require_native_module("sr25519", "py-sr25519-bindings")
            if len(private_key) == 32:
                return cls.from_seed(private_key, scheme=normalized)
            if len(private_key) == 64:
                try:
                    public_key = bytes(sr.public_from_secret_key(private_key))
                except ValueError as exc:
                    raise SignerError("invalid sr25519 private key") from exc
                return cls(normalized, public_key, private_key)
            raise SignerError(
                f"sr25519 privateKey must be 32 or 64 bytes, got {len(private_key)}"
            )
        ed = require_native_module("ed25519_zebra", "py-ed25519-zebra-bindings")
        if len(private_key) == 64:
            seed, recorded_public = private_key[:32], private_key[32:]
            try:
                secret, public_key = ed.ed_from_seed(seed)
            except ValueError as exc:
                raise SignerError("invalid ed25519 private key") from exc
            if bytes(public_key) != recorded_public:
                raise HotkeyLoadError(
                    "ed25519 privateKey public half does not match its seed"
                )
            return cls(normalized, bytes(public_key), bytes(secret))
        if len(private_key) == 32:
            return cls.from_seed(private_key, scheme=normalized)
        raise SignerError(
            f"ed25519 privateKey must be 32 or 64 bytes, got {len(private_key)}"
        )


def _scheme_from_crypto_type(crypto_type: int) -> str:
    if crypto_type in _CRYPTO_TYPE_SCHEMES:
        return _CRYPTO_TYPE_SCHEMES[crypto_type]
    if crypto_type in _HASHED_CRYPTO_TYPES:
        raise UnsupportedCryptoTypeError(
            "hashed (rotating) keys are not supported for btauth/1 signing; "
            "use a standard sr25519 or ed25519 hotkey"
        )
    if crypto_type == _ECDSA_CRYPTO_TYPE:
        raise UnsupportedCryptoTypeError("ECDSA keys are not supported for btauth/1")
    if crypto_type in _PQ_CRYPTO_TYPES:
        raise UnsupportedCryptoTypeError(
            "post-quantum keys (ML-DSA/Falcon) are not supported for btauth/1"
        )
    raise UnsupportedCryptoTypeError(f"unsupported cryptoType {crypto_type!r}")


def _scheme_from_name(name: str) -> str:
    normalized = name.strip().lower()
    if normalized in _NAME_TO_SCHEME:
        return _NAME_TO_SCHEME[normalized]
    if normalized in ("hashed", "hashed-ed25519", "hashed-sr25519"):
        raise UnsupportedCryptoTypeError(
            f"hashed keys ({name!r}) are not supported for btauth/1 signing"
        )
    if normalized == "ecdsa":
        raise UnsupportedCryptoTypeError("ECDSA keys are not supported for btauth/1")
    raise UnsupportedCryptoTypeError(
        f"post-quantum or unknown signing scheme {name!r} is not supported for btauth/1"
    )


def _resolve_keyfile_scheme(data: dict) -> str:
    raw_type = data.get("cryptoType", data.get("crypto_type"))
    if raw_type is not None:
        if isinstance(raw_type, bool):
            raise HotkeyLoadError("invalid cryptoType value in keyfile")
        if isinstance(raw_type, str) and raw_type.strip().isdigit():
            raw_type = int(raw_type.strip())
        if isinstance(raw_type, int):
            return _scheme_from_crypto_type(raw_type)
        raise HotkeyLoadError(f"invalid cryptoType {raw_type!r} in keyfile")
    signing_scheme = data.get("signingScheme")
    if isinstance(signing_scheme, str) and signing_scheme.strip():
        return _scheme_from_name(signing_scheme)
    account_type = data.get("accountType")
    if isinstance(account_type, str) and account_type.strip().lower() == "hashed":
        raise UnsupportedCryptoTypeError(
            "hashed (rotating) keys are not supported for btauth/1 signing"
        )
    return SCHEME_SR25519


def _signer_from_keyfile_data(data: Any) -> KeypairSigner:
    if not isinstance(data, dict):
        raise HotkeyLoadError("keyfile JSON must be an object")
    scheme = _resolve_keyfile_scheme(data)
    recorded_address = data.get("ss58Address")
    if recorded_address is not None and not isinstance(recorded_address, str):
        raise HotkeyLoadError("keyfile ss58Address must be a string")

    signer: Optional[KeypairSigner] = None
    errors = []
    secret_seed = data.get("secretSeed")
    if isinstance(secret_seed, str) and secret_seed.strip():
        try:
            signer = KeypairSigner.from_seed(secret_seed, scheme=scheme)
        except SignerError as exc:
            errors.append(str(exc))
    secret_phrase = data.get("secretPhrase")
    if signer is None and isinstance(secret_phrase, str) and secret_phrase.strip():
        try:
            signer = KeypairSigner.from_mnemonic(secret_phrase, scheme=scheme)
        except SignerError as exc:
            errors.append(str(exc))
    private_key = data.get("privateKey")
    if signer is None and isinstance(private_key, str) and private_key.strip():
        try:
            raw = _parse_hex_bytes(private_key, field="privateKey")
            signer = KeypairSigner._from_private_key(raw, scheme)
        except SignerError as exc:
            errors.append(str(exc))
    if signer is None:
        if errors:
            raise HotkeyLoadError("; ".join(errors))
        raise HotkeyLoadError(
            "keyfile has no secretPhrase, secretSeed or privateKey; a "
            "public-only keyfile cannot sign requests"
        )
    if recorded_address and recorded_address.strip():
        if not is_valid_ss58(recorded_address.strip()):
            raise HotkeyLoadError(
                f"keyfile ss58Address {recorded_address!r} is not a valid "
                "Bittensor ss58 address"
            )
        if recorded_address.strip() != signer.ss58_address:
            raise HotkeyLoadError(
                "derived ss58 address does not match the keyfile ss58Address"
            )
    return signer


def load_keyfile(path: Union[str, Path]) -> KeypairSigner:
    """Load a wallet hotkey JSON keyfile (plaintext only)."""
    file_path = Path(path).expanduser()
    try:
        text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise HotkeyLoadError(f"could not read keyfile {file_path}") from exc
    stripped = text.lstrip()
    if any(stripped.startswith(prefix) for prefix in _ENCRYPTED_PREFIXES):
        raise HotkeyLoadError(
            f"keyfile {file_path} is encrypted; encrypted hotkey files are not "
            "supported, export a plaintext hotkey keyfile"
        )
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise HotkeyLoadError(f"keyfile {file_path} is not valid JSON") from exc
    return _signer_from_keyfile_data(data)


def load_wallet_signer(
    wallet_name: str,
    hotkey_name: Optional[str] = None,
    wallet_path: Optional[str] = None,
) -> KeypairSigner:
    """Load ``<wallet_path>/<wallet_name>/hotkeys/<hotkey_name>``."""
    if not isinstance(wallet_name, str) or not wallet_name.strip():
        raise ConfigurationError(
            "wallet_name must be a non-empty string", config_key="wallet_name"
        )
    name = (
        hotkey_name.strip()
        if isinstance(hotkey_name, str) and hotkey_name.strip()
        else "default"
    )
    env_path = os.environ.get(WALLET_PATH_ENV)
    root = Path(
        wallet_path
        or (env_path.strip() if env_path and env_path.strip() else None)
        or DEFAULT_WALLET_PATH
    ).expanduser()
    path = root / wallet_name.strip() / "hotkeys" / name
    return load_keyfile(path)


class _CallableSigner:
    """Adapter for duck-typed signers (e.g. ``bittensor`` keypairs)."""

    __slots__ = ("_obj", "_ss58_address", "_scheme")

    def __init__(self, obj: Any, ss58_address: str, scheme: str) -> None:
        self._obj = obj
        self._ss58_address = ss58_address
        self._scheme = scheme

    @property
    def ss58_address(self) -> str:
        return self._ss58_address

    @property
    def scheme(self) -> str:
        return self._scheme

    def sign(self, payload: bytes) -> bytes:
        signature = self._obj.sign(bytes(payload))
        if not isinstance(signature, (bytes, bytearray)):
            raise SignerError(
                f"signer.sign() must return bytes, got {type(signature).__name__}"
            )
        return bytes(signature)


def resolve_signer(obj: Any) -> HotkeySigner:
    """Adapt a signer object (``HotkeySigner``, bittensor Keypair/Wallet)."""
    if obj is None:
        raise ConfigurationError("signer is required", config_key="signer")
    if isinstance(obj, KeypairSigner):
        return obj
    if hasattr(obj, "hotkey") and not hasattr(obj, "sign"):
        inner = getattr(obj, "hotkey")
        if inner is not None and inner is not obj:
            return resolve_signer(inner)
    scheme = getattr(obj, "scheme", None)
    crypto_type = getattr(obj, "crypto_type", None)
    if scheme is None and crypto_type is not None:
        if isinstance(crypto_type, bool) or not isinstance(crypto_type, int):
            raise UnsupportedCryptoTypeError(
                f"unsupported signer crypto_type {crypto_type!r}"
            )
        scheme = _scheme_from_crypto_type(crypto_type)
    if isinstance(scheme, str):
        scheme = _require_scheme(scheme)
    else:
        scheme = None
    address = getattr(obj, "ss58_address", None)
    if not isinstance(address, str) or not address.strip():
        raise ConfigurationError(
            "signer must expose ss58_address (a Bittensor ss58 address)",
            config_key="signer",
        )
    address = address.strip()
    if not is_valid_ss58(address):
        raise ConfigurationError(
            f"signer ss58_address {address!r} is not a valid Bittensor ss58 address",
            config_key="signer",
        )
    if scheme is None:
        raise SignerError("signer must expose scheme or crypto_type")
    if not callable(getattr(obj, "sign", None)):
        raise SignerError("signer must expose a sign(payload) method")
    return _CallableSigner(obj, address, scheme)


def load_signer(
    *,
    signer: Optional[Any] = None,
    wallet: Optional[Any] = None,
    wallet_name: Optional[str] = None,
    hotkey_name: Optional[str] = None,
    mnemonic: Optional[str] = None,
    mnemonic_passphrase: str = "",
    uri: Optional[str] = None,
    seed: Optional[Union[bytes, bytearray, str]] = None,
    scheme: str = SCHEME_SR25519,
    hotkey: Optional[str] = None,
    wallet_path: Optional[str] = None,
) -> Optional[HotkeySigner]:
    """Resolve exactly one signing key source into a signer.

    Sources: ``signer``, ``wallet``, ``wallet_name`` (+ ``hotkey_name``),
    ``uri``, ``mnemonic`` or ``seed``. Passing more than one key source is a
    configuration error. ``hotkey`` is an optional ss58 identity that must
    match the resolved signer.
    """
    sources = [
        ("signer", signer),
        ("wallet", wallet),
        ("wallet_name", wallet_name),
        ("uri", uri),
        ("mnemonic", mnemonic),
        ("seed", seed),
    ]
    provided = [name for name, value in sources if value is not None]
    if len(provided) > 1:
        raise ConfigurationError(
            "Provide only one signing key source; got " + ", ".join(provided),
            config_key=provided[1],
        )
    resolved_hotkey: Optional[str] = None
    if hotkey is not None:
        if not isinstance(hotkey, str) or not is_valid_ss58(hotkey.strip()):
            raise ConfigurationError(
                f"hotkey {hotkey!r} is not a valid Bittensor ss58 address",
                config_key="hotkey",
            )
        resolved_hotkey = hotkey.strip()

    resolved: Optional[HotkeySigner] = None
    if not provided:
        return None
    source_name = provided[0]
    if source_name == "signer":
        resolved = resolve_signer(signer)
    elif source_name == "wallet":
        resolved = resolve_signer(wallet)
    elif source_name == "wallet_name":
        resolved = load_wallet_signer(
            wallet_name, hotkey_name=hotkey_name, wallet_path=wallet_path
        )
    elif source_name == "uri":
        resolved = KeypairSigner.from_uri(uri, scheme=scheme)  # type: ignore[arg-type]
    elif source_name == "mnemonic":
        resolved = KeypairSigner.from_mnemonic(
            mnemonic,  # type: ignore[arg-type]
            scheme=scheme,
            passphrase=mnemonic_passphrase,
        )
    elif source_name == "seed":
        resolved = KeypairSigner.from_seed(
            seed,  # type: ignore[arg-type]
            scheme=scheme,
        )

    if resolved is None:  # pragma: no cover - defensive
        return None
    if resolved_hotkey is not None and resolved.ss58_address != resolved_hotkey:
        raise ConfigurationError(
            "hotkey does not match the signing key's derived ss58 address "
            f"({resolved.ss58_address})",
            config_key="hotkey",
        )
    return resolved


__all__ = [
    "SCHEME_SR25519",
    "SCHEME_ED25519",
    "SUPPORTED_SCHEMES",
    "DEV_PHRASE",
    "DEFAULT_WALLET_PATH",
    "WALLET_PATH_ENV",
    "HotkeySigner",
    "KeypairSigner",
    "resolve_signer",
    "load_signer",
    "load_keyfile",
    "load_wallet_signer",
    "require_native_module",
]
