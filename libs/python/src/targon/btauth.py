"""Hotkey-signed HTTP requests: the ``btauth/1`` protocol.

The signed payload is eight UTF-8 lines joined by ``\\n`` with no trailing
newline::

    btauth/1
    <scheme: sr25519 | ed25519 | hashed | hashed-ed25519>
    <HTTP method, uppercase>
    <request target: path plus ?query, exactly as sent>
    <sha256 of the raw body bytes, lowercase hex>
    <nonce: unix nanoseconds, decimal>
    <sender hotkey ss58>
    <receiver hotkey ss58, or "-" if unbound>

sr25519 signatures use the Substrate signing context (``b"substrate"``);
ed25519 is plain RFC 8032. Never sign a ``<Bytes>``-wrapped payload.
"""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

from requests.auth import AuthBase

from targon.core.exceptions import SignerError, TargonError
from targon.core.signers import require_native_module
from targon.core.ss58 import decode_ss58

PROTOCOL = "btauth/1"
VERSION = "1"

HEADER_VERSION = "X-Bittensor-Version"
HEADER_HOTKEY = "X-Bittensor-Hotkey"
HEADER_RECEIVER = "X-Bittensor-Receiver"
HEADER_NONCE = "X-Bittensor-Nonce"
HEADER_CRYPTO = "X-Bittensor-Crypto"
HEADER_SIGNATURE = "X-Bittensor-Signature"

HEADER_NAMES = (
    HEADER_VERSION,
    HEADER_HOTKEY,
    HEADER_RECEIVER,
    HEADER_NONCE,
    HEADER_CRYPTO,
    HEADER_SIGNATURE,
)

SCHEMES = ("sr25519", "ed25519", "hashed", "hashed-ed25519")
CLASSICAL_SCHEMES = ("sr25519", "ed25519")

DEFAULT_MAX_AGE = 10.0
DEFAULT_ALLOWED_SKEW = 2.0

_DEFAULT_SCHEME = "sr25519"
_NO_RECEIVER = "-"
_SIGNATURE_LEN = 64

_nonce_lock = threading.Lock()
_last_nonce_ns = 0


def unix_nonce_ns() -> int:
    """Current unix time in nanoseconds, strictly increasing per process."""
    global _last_nonce_ns
    now = time.time_ns()
    with _nonce_lock:
        nonce = now if now > _last_nonce_ns else _last_nonce_ns + 1
        _last_nonce_ns = nonce
        return nonce


def _as_body_bytes(body: Any) -> bytes:
    if body is None:
        return b""
    if isinstance(body, (bytes, bytearray)):
        return bytes(body)
    if isinstance(body, str):
        return body.encode("utf-8")
    raise SignerError(
        "btauth/1 signing requires an in-memory bytes or str body; "
        f"got {type(body).__name__}"
    )


def build_payload(
    *,
    scheme: str,
    method: str,
    path: str,
    body: bytes,
    nonce_ns: int,
    sender_ss58: str,
    receiver_ss58: Optional[str],
) -> bytes:
    """Return the exact bytes signed by ``btauth/1``."""
    if scheme not in SCHEMES:
        raise SignerError(
            f"unsupported btauth/1 scheme {scheme!r}; expected one of {SCHEMES}"
        )
    if not isinstance(method, str) or not method.strip():
        raise SignerError("method must be a non-empty string")
    if not isinstance(path, str) or not path:
        raise SignerError("path must be the request target (path plus query)")
    if not isinstance(sender_ss58, str) or not sender_ss58:
        raise SignerError("sender_ss58 must be a non-empty ss58 string")
    if receiver_ss58 is not None and not isinstance(receiver_ss58, str):
        raise SignerError("receiver_ss58 must be an ss58 string or None")
    raw_body = _as_body_bytes(body)
    body_hash = hashlib.sha256(raw_body).hexdigest()
    lines = (
        PROTOCOL,
        scheme,
        method.upper(),
        path,
        body_hash,
        str(int(nonce_ns)),
        sender_ss58,
        receiver_ss58 if receiver_ss58 else _NO_RECEIVER,
    )
    return "\n".join(lines).encode("utf-8")


def sign_request(
    signer: Any,
    *,
    method: str,
    path: str,
    body: bytes = b"",
    receiver_ss58: Optional[str] = None,
    nonce_ns: Optional[int] = None,
) -> Dict[str, str]:
    """Sign one request and return the ``X-Bittensor-*`` headers."""
    scheme = getattr(signer, "scheme", None)
    address = getattr(signer, "ss58_address", None)
    if not isinstance(scheme, str) or not isinstance(address, str):
        raise SignerError("signer must expose ss58_address and scheme")
    if scheme not in CLASSICAL_SCHEMES:
        raise SignerError(
            f"cannot sign btauth/1 requests with scheme {scheme!r}; only "
            "sr25519 and ed25519 are supported"
        )
    sign = getattr(signer, "sign", None)
    if not callable(sign):
        raise SignerError("signer must expose a sign(payload) method")
    nonce = unix_nonce_ns() if nonce_ns is None else int(nonce_ns)
    payload = build_payload(
        scheme=scheme,
        method=method,
        path=path,
        body=_as_body_bytes(body),
        nonce_ns=nonce,
        sender_ss58=address,
        receiver_ss58=receiver_ss58,
    )
    signature = sign(payload)
    if not isinstance(signature, (bytes, bytearray)):
        raise SignerError(
            f"signer.sign() must return bytes, got {type(signature).__name__}"
        )
    signature_bytes = bytes(signature)
    if len(signature_bytes) != _SIGNATURE_LEN:
        raise SignerError(
            f"signer.sign() returned {len(signature_bytes)} bytes; expected "
            f"{_SIGNATURE_LEN}"
        )
    headers: Dict[str, str] = {
        HEADER_VERSION: VERSION,
        HEADER_HOTKEY: address,
        HEADER_NONCE: str(nonce),
        HEADER_SIGNATURE: "0x" + signature_bytes.hex(),
    }
    if scheme != _DEFAULT_SCHEME:
        headers[HEADER_CRYPTO] = scheme
    if receiver_ss58 is not None:
        headers[HEADER_RECEIVER] = receiver_ss58
    return headers


class BittensorAuth(AuthBase):
    """``requests`` auth adapter that signs each prepared request.

    Attach only to a session whose adapter has ``max_retries=0`` and send with
    ``allow_redirects=False``: transport-level resends reuse the same signed
    headers and are rejected as replays. Application-level retries must call
    :func:`sign_request` again with a fresh nonce.
    """

    def __init__(
        self,
        signer: Any,
        receiver_ss58: Optional[str] = None,
        nonce_ns: Optional[int] = None,
    ) -> None:
        self.signer = signer
        self.receiver_ss58 = receiver_ss58
        self.nonce_ns = nonce_ns

    def __call__(self, request: Any) -> Any:
        body = getattr(request, "body", None)
        if body is None:
            raw = b""
        elif isinstance(body, (bytes, bytearray)):
            raw = bytes(body)
        elif isinstance(body, str):
            raw = body.encode("utf-8")
        else:
            raise SignerError(
                "signed requests require an in-memory bytes or str body; "
                f"got {type(body).__name__}"
            )
        headers = sign_request(
            self.signer,
            method=request.method,
            path=request.path_url,
            body=raw,
            receiver_ss58=self.receiver_ss58,
            nonce_ns=self.nonce_ns,
        )
        request.headers.update(headers)
        return request


class AuthVerificationError(TargonError):
    """A signed request failed ``btauth/1`` verification."""


class MalformedAuth(AuthVerificationError):
    """A required header is missing or unparseable."""


class WrongReceiver(AuthVerificationError):
    """The request was signed for a different (or no) receiving hotkey."""


class UnsupportedAuthScheme(AuthVerificationError):
    """The declared signature scheme is not supported by this implementation."""


class StaleRequest(AuthVerificationError):
    """The nonce is outside the freshness window."""


class BadSignature(AuthVerificationError):
    """The signature does not verify against the claimed hotkey."""


@dataclass(frozen=True)
class VerifiedRequest:
    """The authenticated sender of a verified request."""

    hotkey_ss58: str
    nonce_ns: int
    scheme: str


def verify_signature(
    scheme: str,
    message: bytes,
    signature: bytes,
    ss58_address: str,
) -> bool:
    """Verify a raw sr25519 or ed25519 signature for a Bittensor ss58 address."""
    public_key = decode_ss58(ss58_address)
    if not isinstance(signature, (bytes, bytearray)):
        return False
    sig = bytes(signature)
    payload = bytes(message)
    if scheme == "ed25519":
        ed = require_native_module("ed25519_zebra", "py-ed25519-zebra-bindings")
        if len(sig) != 64:
            return False
        try:
            return bool(ed.ed_verify(sig, payload, public_key))
        except ValueError:
            return False
    if scheme == "sr25519":
        sr = require_native_module("sr25519", "py-sr25519-bindings")
        if len(sig) != 64:
            return False
        try:
            return bool(sr.verify(sig, payload, public_key))
        except ValueError:
            return False
    raise SignerError(
        f"cannot verify btauth/1 signatures with scheme {scheme!r}; only "
        "sr25519 and ed25519 are supported"
    )


def verify_request(
    headers: Mapping[str, str],
    body: bytes,
    *,
    method: str,
    path: str,
    self_hotkey_ss58: str,
    expected_scheme: Optional[str] = None,
    max_age: float = DEFAULT_MAX_AGE,
    allowed_skew: float = DEFAULT_ALLOWED_SKEW,
    require_receiver: bool = True,
    now_ns: Optional[int] = None,
) -> VerifiedRequest:
    """Verify a ``btauth/1`` request as a service would.

    Checks in order: header shape, receiver binding, freshness, signature under
    the expected (or declared) scheme. Client-side helper; replay protection is
    the server's responsibility.
    """
    lowered = {str(key).lower(): value for key, value in headers.items()}
    version = lowered.get(HEADER_VERSION.lower())
    if version != VERSION:
        raise MalformedAuth(
            f"missing or unsupported {HEADER_VERSION} (expected {VERSION!r})"
        )
    sender = lowered.get(HEADER_HOTKEY.lower())
    if not sender:
        raise MalformedAuth(f"missing {HEADER_HOTKEY}")
    raw_nonce = lowered.get(HEADER_NONCE.lower())
    if raw_nonce is None:
        raise MalformedAuth(f"missing {HEADER_NONCE}")
    try:
        nonce = int(raw_nonce)
    except (TypeError, ValueError):
        raise MalformedAuth(f"{HEADER_NONCE} is not a decimal integer") from None
    declared = lowered.get(HEADER_CRYPTO.lower(), _DEFAULT_SCHEME)
    if declared not in CLASSICAL_SCHEMES:
        if declared in SCHEMES:
            raise UnsupportedAuthScheme(
                f"btauth/1 verification with scheme {declared!r} is not supported; "
                "only sr25519 and ed25519 are supported"
            )
        raise MalformedAuth(f"unsupported {HEADER_CRYPTO} value {declared!r}")
    if expected_scheme is not None and declared != expected_scheme:
        raise BadSignature(
            "declared signature scheme does not match the expected sender scheme"
        )
    raw_signature = lowered.get(HEADER_SIGNATURE.lower())
    if raw_signature is None:
        raise MalformedAuth(f"missing {HEADER_SIGNATURE}")
    hex_signature = (
        raw_signature[2:] if raw_signature.startswith("0x") else raw_signature
    )
    try:
        signature = bytes.fromhex(hex_signature)
    except ValueError:
        raise MalformedAuth(f"{HEADER_SIGNATURE} is not hex") from None

    receiver = lowered.get(HEADER_RECEIVER.lower())
    if require_receiver and not receiver:
        raise WrongReceiver(
            f"missing {HEADER_RECEIVER}: this server requires receiver-bound requests"
        )
    if receiver and receiver != self_hotkey_ss58:
        raise WrongReceiver("request was signed for a different receiving hotkey")

    now = time.time_ns() if now_ns is None else int(now_ns)
    if nonce < now - int(max_age * 1e9):
        raise StaleRequest(f"nonce is older than the {max_age:g}s freshness window")
    if nonce > now + int(allowed_skew * 1e9):
        raise StaleRequest(f"nonce is more than {allowed_skew:g}s in the future")

    payload = build_payload(
        scheme=declared,
        method=method,
        path=path,
        body=_as_body_bytes(body),
        nonce_ns=nonce,
        sender_ss58=sender,
        receiver_ss58=receiver,
    )
    try:
        valid = verify_signature(declared, payload, signature, sender)
    except ValueError:
        raise MalformedAuth("invalid hotkey address or signature encoding") from None
    if not valid:
        raise BadSignature("signature does not verify against the claimed hotkey")
    return VerifiedRequest(hotkey_ss58=sender, nonce_ns=nonce, scheme=declared)


__all__ = [
    "PROTOCOL",
    "VERSION",
    "HEADER_VERSION",
    "HEADER_HOTKEY",
    "HEADER_RECEIVER",
    "HEADER_NONCE",
    "HEADER_CRYPTO",
    "HEADER_SIGNATURE",
    "HEADER_NAMES",
    "SCHEMES",
    "CLASSICAL_SCHEMES",
    "DEFAULT_MAX_AGE",
    "DEFAULT_ALLOWED_SKEW",
    "unix_nonce_ns",
    "build_payload",
    "sign_request",
    "BittensorAuth",
    "AuthVerificationError",
    "MalformedAuth",
    "WrongReceiver",
    "UnsupportedAuthScheme",
    "StaleRequest",
    "BadSignature",
    "VerifiedRequest",
    "verify_signature",
    "verify_request",
]
