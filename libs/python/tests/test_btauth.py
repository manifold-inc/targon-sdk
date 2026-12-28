import hashlib
from types import SimpleNamespace

import pytest
import requests
from gamma_helpers import load_fixture

from targon import (
    BittensorAuth,
    SignerError,
    build_payload,
    sign_request,
    verify_signature,
)
from targon.btauth import (
    HEADER_CRYPTO,
    HEADER_NAMES,
    AuthVerificationError,
    BadSignature,
    MalformedAuth,
    StaleRequest,
    UnsupportedAuthScheme,
    WrongReceiver,
    unix_nonce_ns,
    verify_request,
)
from targon.core.signers import KeypairSigner
from targon.core.ss58 import Ss58Error, decode_ss58, encode_ss58, is_valid_ss58

FIXTURE = load_fixture("btauth-v1.json")


def _key(name):
    return FIXTURE["keys"][name]


def _signer(name):
    key = _key(name)
    scheme = "ed25519" if "ed25519" in name else "sr25519"
    return KeypairSigner.from_seed(key["seed_hex"], scheme=scheme)


def test_protocol_constants_and_header_names_match_fixture():
    headers = FIXTURE["headers"]
    assert set(HEADER_NAMES) == set(headers.values())
    assert HEADER_CRYPTO in HEADER_NAMES

    for uri_name, key_name in (("alice_sr25519", "alice_sr25519"),):
        signer = KeypairSigner.from_uri(_key(key_name)["uri"])
        assert signer.ss58_address == _key(uri_name)["ss58"]


@pytest.mark.parametrize("scheme", ["sr25519", "ed25519"])
def test_golden_payloads_rebuild_from_fields(scheme):
    vector = FIXTURE["vectors"][scheme]
    body = vector["body"].encode("utf-8")
    assert hashlib.sha256(body).hexdigest() == vector["body_sha256"]
    assert vector["method"] == vector["method"].upper()
    payload = build_payload(
        scheme=vector["scheme"],
        method=vector["method"],
        path=vector["target"],
        body=body,
        nonce_ns=int(vector["nonce"]),
        sender_ss58=vector["sender_ss58"],
        receiver_ss58=vector["receiver_ss58"],
    )
    assert payload == vector["payload"].encode("utf-8")
    assert b"<Bytes>" not in payload
    assert payload.count(b"\n") == 7


def test_ed25519_golden_signature_byte_for_byte():
    vector = FIXTURE["vectors"]["ed25519"]
    signer = _signer("alice_ed25519")
    assert signer.ss58_address == vector["sender_ss58"]
    headers = sign_request(
        signer,
        method=vector["method"],
        path=vector["target"],
        body=vector["body"].encode("utf-8"),
        receiver_ss58=vector["receiver_ss58"],
        nonce_ns=int(vector["nonce"]),
    )
    assert headers == {
        "X-Bittensor-Version": "1",
        "X-Bittensor-Hotkey": vector["sender_ss58"],
        "X-Bittensor-Receiver": vector["receiver_ss58"],
        "X-Bittensor-Nonce": vector["nonce"],
        "X-Bittensor-Crypto": "ed25519",
        "X-Bittensor-Signature": vector["signature"],
    }


def test_sr25519_reference_signatures_verify_and_bad_sig_fails():
    vector = FIXTURE["vectors"]["sr25519"]
    payload = vector["payload"].encode("utf-8")
    address = _key("alice_sr25519")["ss58"]
    for reference in vector["reference_signatures"]:
        signature = bytes.fromhex(reference[2:])
        assert verify_signature("sr25519", payload, signature, address) is True
        tampered = signature[:-1] + bytes([signature[-1] ^ 0x01])
        assert verify_signature("sr25519", payload, tampered, address) is False
    assert verify_signature("sr25519", payload, b"short", address) is False


def test_sr25519_sign_omits_crypto_header_and_verifies():
    vector = FIXTURE["vectors"]["sr25519"]
    signer = KeypairSigner.from_uri("//Alice")
    headers = sign_request(
        signer,
        method=vector["method"],
        path=vector["target"],
        body=vector["body"].encode("utf-8"),
        receiver_ss58=vector["receiver_ss58"],
        nonce_ns=int(vector["nonce"]),
    )
    assert "X-Bittensor-Crypto" not in headers
    assert headers["X-Bittensor-Signature"].startswith("0x")
    verified = verify_request(
        headers,
        vector["body"].encode("utf-8"),
        method=vector["method"],
        path=vector["target"],
        self_hotkey_ss58=vector["receiver_ss58"],
        now_ns=int(vector["nonce"]) + 1,
    )
    assert verified.hotkey_ss58 == vector["sender_ss58"]
    assert verified.nonce_ns == int(vector["nonce"])
    assert verified.scheme == "sr25519"


def test_ed25519_verify_request_roundtrip_and_unbound_receiver():
    vector = FIXTURE["vectors"]["ed25519"]
    signer = _signer("alice_ed25519")
    headers = sign_request(
        signer,
        method=vector["method"],
        path=vector["target"],
        body=vector["body"].encode("utf-8"),
        nonce_ns=int(vector["nonce"]),
    )
    assert "X-Bittensor-Receiver" not in headers
    with pytest.raises(WrongReceiver):
        verify_request(
            headers,
            vector["body"].encode("utf-8"),
            method=vector["method"],
            path=vector["target"],
            self_hotkey_ss58=vector["receiver_ss58"],
            now_ns=int(vector["nonce"]) + 1,
        )
    verified = verify_request(
        headers,
        vector["body"].encode("utf-8"),
        method=vector["method"],
        path=vector["target"],
        self_hotkey_ss58=vector["receiver_ss58"],
        require_receiver=False,
        now_ns=int(vector["nonce"]) + 1,
    )
    assert verified.scheme == "ed25519"


def test_verify_request_rejects_malformed_receiver_stale_and_bad_signature():
    vector = FIXTURE["vectors"]["ed25519"]
    signer = _signer("alice_ed25519")
    body = vector["body"].encode("utf-8")
    nonce = int(vector["nonce"])
    headers = sign_request(
        signer,
        method=vector["method"],
        path=vector["target"],
        body=body,
        receiver_ss58=vector["receiver_ss58"],
        nonce_ns=nonce,
    )
    kwargs = dict(
        method=vector["method"],
        path=vector["target"],
        self_hotkey_ss58=vector["receiver_ss58"],
        now_ns=nonce + 1,
    )
    verify_request(headers, body, **kwargs)

    for missing in (
        "X-Bittensor-Version",
        "X-Bittensor-Hotkey",
        "X-Bittensor-Nonce",
        "X-Bittensor-Signature",
    ):
        broken = dict(headers)
        broken.pop(missing)
        with pytest.raises(MalformedAuth):
            verify_request(broken, body, **kwargs)

    with pytest.raises(MalformedAuth):
        verify_request({**headers, "X-Bittensor-Nonce": "not-a-number"}, body, **kwargs)
    with pytest.raises(MalformedAuth):
        verify_request({**headers, "X-Bittensor-Signature": "0xzz"}, body, **kwargs)
    with pytest.raises(WrongReceiver):
        verify_request(
            {**headers, "X-Bittensor-Receiver": _key("alice_sr25519")["ss58"]},
            body,
            **kwargs,
        )
    with pytest.raises(StaleRequest):
        verify_request(headers, body, **{**kwargs, "now_ns": nonce + 60_000_000_000})
    with pytest.raises(StaleRequest):
        verify_request(headers, body, **{**kwargs, "now_ns": nonce - 60_000_000_000})
    with pytest.raises(BadSignature):
        bad = headers["X-Bittensor-Signature"][:-2] + "00"
        verify_request({**headers, "X-Bittensor-Signature": bad}, body, **kwargs)
    with pytest.raises(BadSignature):
        verify_request(
            headers,
            body,
            **{**kwargs, "method": "GET"},
        )
    with pytest.raises(BadSignature):
        verify_request(
            headers,
            body,
            **{**kwargs, "expected_scheme": "sr25519"},
        )
    with pytest.raises(MalformedAuth):
        verify_request(
            {**headers, "X-Bittensor-Crypto": "ed448"},
            body,
            **kwargs,
        )
    with pytest.raises(UnsupportedAuthScheme) as exc:
        verify_request(
            {**headers, "X-Bittensor-Crypto": "hashed"},
            body,
            **kwargs,
        )
    assert isinstance(exc.value, AuthVerificationError)


def test_sign_request_rejects_non_classical_scheme_and_bad_signer():
    fake = SimpleNamespace(
        scheme="hashed",
        ss58_address=_key("alice_sr25519")["ss58"],
        sign=lambda payload: b"\x00" * 64,
    )
    with pytest.raises(SignerError):
        sign_request(fake, method="GET", path="/x", body=b"")
    with pytest.raises(SignerError):
        sign_request(
            SimpleNamespace(sign=lambda payload: b"\x00" * 64),
            method="GET",
            path="/x",
            body=b"",
        )
    with pytest.raises(SignerError):
        build_payload(
            scheme="ecdsa",
            method="GET",
            path="/x",
            body=b"",
            nonce_ns=1,
            sender_ss58=_key("alice_sr25519")["ss58"],
            receiver_ss58=None,
        )


def test_bittensor_auth_adapter_signs_prepared_request():
    signer = _signer("alice_ed25519")
    vector = FIXTURE["vectors"]["ed25519"]
    request = requests.Request(
        "POST",
        "https://api.test" + vector["target"],
        data=vector["body"].encode("utf-8"),
    )
    prepared = requests.Session().prepare_request(request)
    prepared = BittensorAuth(
        signer,
        receiver_ss58=vector["receiver_ss58"],
        nonce_ns=int(vector["nonce"]),
    )(prepared)
    assert prepared.headers["X-Bittensor-Signature"] == vector["signature"]
    assert prepared.headers["X-Bittensor-Crypto"] == "ed25519"
    assert prepared.headers["X-Bittensor-Hotkey"] == vector["sender_ss58"]


def test_unix_nonce_ns_is_strictly_increasing():
    values = [unix_nonce_ns() for _ in range(100)]
    assert all(right > left for left, right in zip(values, values[1:]))
    assert all(isinstance(value, int) for value in values)


def test_ss58_roundtrip_and_invalid_fixture_cases():
    for key in FIXTURE["keys"].values():
        public_key = bytes.fromhex(key["public_key_hex"])
        address = encode_ss58(public_key)
        assert address == key["ss58"]
        assert decode_ss58(address) == public_key
        assert is_valid_ss58(address) is True

    for case in FIXTURE["invalid_ss58"]:
        with pytest.raises(Ss58Error):
            decode_ss58(case["value"])
        assert is_valid_ss58(case["value"]) is False

    with pytest.raises(Ss58Error):
        encode_ss58(b"\x00" * 31)
