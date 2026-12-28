"""Minimal ss58 (Bittensor, prefix 42) encode/decode helpers."""

from __future__ import annotations

import hashlib

SS58_PREFIX = 42
KEY_LEN = 32
CHECKSUM_LEN = 2

_SS58_PRE = b"SS58PRE"
_ALPHABET = b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_INDEX = {char: index for index, char in enumerate(_ALPHABET)}


class Ss58Error(ValueError):
    """Raised when an ss58 address is malformed or not a Bittensor address."""


def _b58encode(data: bytes) -> str:
    number = int.from_bytes(data, "big")
    encoded = bytearray()
    while number:
        number, remainder = divmod(number, 58)
        encoded.append(_ALPHABET[remainder])
    padding = len(data) - len(data.lstrip(b"\x00"))
    return ("1" * padding) + bytes(reversed(encoded)).decode("ascii")


def _b58decode(value: str) -> bytes:
    if not isinstance(value, str) or not value:
        raise Ss58Error("ss58 address must be a non-empty string")
    number = 0
    for char in value:
        index = _INDEX.get(ord(char))
        if index is None:
            raise Ss58Error(f"{value!r} is not a valid ss58 address")
        number = number * 58 + index
    body = number.to_bytes((number.bit_length() + 7) // 8, "big") if number else b""
    padding = len(value) - len(value.lstrip("1"))
    return (b"\x00" * padding) + body


def _checksum(data: bytes) -> bytes:
    return hashlib.blake2b(_SS58_PRE + data, digest_size=64).digest()[:CHECKSUM_LEN]


def encode_ss58(public_key: bytes, prefix: int = SS58_PREFIX) -> str:
    """Encode a 32-byte public key as an ss58 address (Bittensor prefix 42)."""
    if not isinstance(public_key, (bytes, bytearray)) or len(public_key) != KEY_LEN:
        raise Ss58Error("ss58 public key must be 32 bytes")
    if prefix != SS58_PREFIX:
        raise Ss58Error(
            f"unsupported ss58 prefix {prefix}; Bittensor uses {SS58_PREFIX}"
        )
    data = bytes([prefix]) + bytes(public_key)
    return _b58encode(data + _checksum(data))


def decode_ss58(address: str) -> bytes:
    """Decode a Bittensor ss58 address into its 32-byte public key."""
    raw = _b58decode(address)
    if not raw:
        raise Ss58Error(f"{address!r} is not a valid ss58 address")
    first = raw[0]
    if first >= 64 or first != SS58_PREFIX:
        raise Ss58Error(f"{address!r} is not a Bittensor address (ss58 prefix 42)")
    if len(raw) != 1 + KEY_LEN + CHECKSUM_LEN:
        raise Ss58Error(f"{address!r} does not encode a 32-byte public key")
    body, expected = raw[: 1 + KEY_LEN], raw[1 + KEY_LEN :]
    if _checksum(body) != expected:
        raise Ss58Error(f"{address!r} has an invalid ss58 checksum")
    return body[1:]


def is_valid_ss58(address: object) -> bool:
    """True when ``address`` is a valid Bittensor (prefix 42) ss58 address."""
    try:
        decode_ss58(address)  # type: ignore[arg-type]
    except Ss58Error:
        return False
    return True
