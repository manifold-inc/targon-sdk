import io
from unittest.mock import Mock, patch

import pytest
import requests
from gamma_helpers import RawResponse, isolate_targon_config, load_fixture

from targon import (
    DEFAULT_SERVICE_HOTKEY,
    BittensorAuthError,
    Client,
    ConfigurationError,
    InsufficientBalanceError,
    TargonAPIError,
    ValidationError,
    verify_request,
)
from targon.core import objects as objects_module
from targon.core.objects import BaseHTTPClient

BTAUTH = load_fixture("btauth-v1.json")
ALICE = BTAUTH["keys"]["alice_sr25519"]["ss58"]
ALICE_SEED = BTAUTH["keys"]["alice_sr25519"]["seed_hex"]
BOB = BTAUTH["keys"]["bob_sr25519"]["ss58"]


@pytest.fixture(autouse=True)
def _isolated_config(monkeypatch, tmp_path):
    isolate_targon_config(monkeypatch, tmp_path)


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch):
    monkeypatch.setattr(objects_module, "_signed_backoff", lambda attempt: None)


def _signed_client(**kwargs):
    kwargs.setdefault("seed", ALICE_SEED)
    kwargs.setdefault("base_url", "https://api.test")
    kwargs.setdefault("max_retries", 2)
    kwargs.setdefault("sign_requests", True)
    return Client(**kwargs)


def _verify_prepared(prepared, receiver=DEFAULT_SERVICE_HOTKEY):
    assert "Authorization" not in prepared.headers
    assert prepared.headers["X-Bittensor-Hotkey"] == ALICE
    assert prepared.headers["X-Bittensor-Version"] == "1"
    assert prepared.headers["X-Bittensor-Receiver"] == receiver
    verify_request(
        prepared.headers,
        prepared.body or b"",
        method=prepared.method,
        path=prepared.path_url,
        self_hotkey_ss58=receiver,
        now_ns=int(prepared.headers["X-Bittensor-Nonce"]) + 1,
    )


def test_request_signed_get_signs_wire_target_and_omits_authorization():
    client = _signed_client()
    try:
        client.signed_session.send = Mock(return_value=RawResponse(200, {"ok": True}))
        result = client.request_signed("GET", f"/tha/v3/me/balance?hotkey={ALICE}")
        assert result == {"ok": True}
        assert client.signed_session.send.call_count == 1
        prepared = client.signed_session.send.call_args.args[0]
        assert prepared.url == f"https://api.test/tha/v3/me/balance?hotkey={ALICE}"
        _verify_prepared(prepared)
        assert client.signed_session.send.call_args.kwargs["allow_redirects"] is False
    finally:
        client.close()


def test_request_signed_post_body_hash_and_query_params():
    client = _signed_client()
    try:
        client.signed_session.send = Mock(
            return_value=RawResponse(200, {"completion": "hi"})
        )
        result = client.request_signed(
            "POST",
            "/generate",
            json={"prompt": "hello"},
            params={"stream": "false"},
        )
        assert result == {"completion": "hi"}
        prepared = client.signed_session.send.call_args.args[0]
        assert prepared.url == "https://api.test/generate?stream=false"
        assert prepared.body == b'{"prompt": "hello"}'
        _verify_prepared(prepared)
    finally:
        client.close()


def test_request_signed_percent_encoding_utf8_body_and_empty_body():
    import hashlib

    client = _signed_client()
    try:
        client.signed_session.send = Mock(return_value=RawResponse(200, {"ok": True}))
        body = {"prompt": "héllo", "b": 2, "a": 1}
        client.request_signed(
            "POST",
            "/generate",
            params={"q": "a b&c+d", "x": "1"},
            json=body,
        )
        prepared = client.signed_session.send.call_args.args[0]
        assert prepared.url == "https://api.test/generate?q=a+b%26c%2Bd&x=1"
        assert prepared.body == (b'{"prompt": "h\\u00e9llo", "b": 2, "a": 1}')
        _verify_prepared(prepared)
        expected_payload = (
            b"btauth/1\nsr25519\nPOST\n/generate?q=a+b%26c%2Bd&x=1\n"
            + hashlib.sha256(prepared.body).hexdigest().encode()
            + b"\n"
            + prepared.headers["X-Bittensor-Nonce"].encode()
            + b"\n"
            + prepared.headers["X-Bittensor-Hotkey"].encode()
            + b"\n"
            + prepared.headers["X-Bittensor-Receiver"].encode()
        )
        from targon.btauth import verify_signature

        signature = bytes.fromhex(prepared.headers["X-Bittensor-Signature"][2:])
        assert verify_signature("sr25519", expected_payload, signature, ALICE)

        client.signed_session.send = Mock(return_value=RawResponse(200, {}))
        client.request_signed("GET", "/empty")
        empty = client.signed_session.send.call_args.args[0]
        assert empty.body is None
        _verify_prepared(empty)
    finally:
        client.close()


def test_request_signed_strips_caller_authorization_header():
    client = _signed_client(api_key="pat_test")
    try:
        client.signed_session.send = Mock(return_value=RawResponse(200, {"ok": True}))
        client.request_signed(
            "GET",
            "/x",
            headers={"Authorization": "Bearer pat_test", "X-Bittensor-Hotkey": "evil"},
        )
        prepared = client.signed_session.send.call_args.args[0]
        assert "Authorization" not in prepared.headers
        assert prepared.headers["X-Bittensor-Hotkey"] == ALICE
        _verify_prepared(prepared)
        assert "Authorization" in client.session.headers
    finally:
        client.close()


def test_request_signed_rejects_streams_and_dual_bodies():
    client = _signed_client()
    try:
        client.signed_session.send = Mock()
        with pytest.raises(ValidationError, match="bytes or str"):
            client.request_signed("POST", "/x", data=io.BytesIO(b"stream"))
        with pytest.raises(ValidationError, match="either json or data"):
            client.request_signed("POST", "/x", json={}, data=b"raw")
        from targon.core.objects import BaseHTTPClient

        with pytest.raises(ValidationError, match="Unsupported arguments"):
            BaseHTTPClient(client)._request(
                "POST", "/x", signed=True, files={"f": b"x"}
            )
        client.signed_session.send.assert_not_called()
    finally:
        client.close()


def test_signed_headers_helper_and_receiver_validation():
    from targon import ServiceDocumentError

    document = load_fixture("service-document.json")
    document["publishers"] = [{"netuid": 4, "hotkey": BOB}]
    client = _signed_client(service_hotkey=BOB)
    try:
        client.signed_session.request = Mock(return_value=RawResponse(200, document))
        headers = client.signed_headers("POST", "/generate?stream=false", body=b"x")
        assert headers["X-Bittensor-Receiver"] == BOB
        assert client.signed_session.request.call_count == 1
        verify_request(
            headers,
            b"x",
            method="POST",
            path="/generate?stream=false",
            self_hotkey_ss58=BOB,
            now_ns=int(headers["X-Bittensor-Nonce"]) + 1,
        )
        with pytest.raises(ServiceDocumentError):
            client.signed_headers("GET", "/x", receiver_ss58=ALICE)
        with pytest.raises(ConfigurationError):
            client.signed_headers("GET", "/x", receiver_ss58="bad")
    finally:
        client.close()

    no_signer = Client(api_key="pat_test", base_url="https://api.test")
    try:
        with pytest.raises(ConfigurationError, match="signing hotkey"):
            no_signer.signed_headers("GET", "/x")
    finally:
        no_signer.close()


def test_402_raises_insufficient_balance_and_is_never_retried():
    errors = load_fixture("error-samples.json")
    for key in (
        "402_insufficient_balance",
        "402_insufficient_balance_without_reason",
    ):
        sample = errors[key]
        client = _signed_client()
        try:
            client.signed_session.send = Mock(
                side_effect=[RawResponse(sample["status"], sample["body"])]
            )
            with pytest.raises(InsufficientBalanceError) as exc:
                client.request_signed("POST", "/generate", json={"prompt": "hello"})
            assert exc.value.status_code == 402
            assert exc.value.code == "insufficient_balance"
            assert exc.value.reason == sample["body"].get("reason")
            assert client.signed_session.send.call_count == 1
        finally:
            client.close()


@pytest.mark.parametrize(
    "key", ["401_invalid_signature_headers", "401_stale_signature"]
)
def test_401_preserves_reason_and_is_never_retried(key):
    sample = load_fixture("error-samples.json")[key]
    client = _signed_client()
    try:
        client.signed_session.send = Mock(
            side_effect=[RawResponse(sample["status"], sample["body"])]
        )
        with pytest.raises(BittensorAuthError) as exc:
            client.request_signed("GET", "/x")
        assert exc.value.reason == sample["body"]["reason"]
        assert client.signed_session.send.call_count == 1
    finally:
        client.close()


def test_403_is_not_retried():
    client = _signed_client()
    try:
        client.signed_session.send = Mock(
            side_effect=[
                RawResponse(
                    403,
                    {
                        "error": "Forbidden",
                        "reason": "INSUFFICIENT_PERMISSIONS",
                    },
                )
            ]
        )
        with pytest.raises(TargonAPIError) as exc:
            client.request_signed("GET", "/x")
        assert exc.value.status_code == 403
        assert client.signed_session.send.call_count == 1
    finally:
        client.close()


def test_idempotent_get_retries_with_fresh_nonce():
    client = _signed_client(max_retries=2)
    try:
        client.signed_session.send = Mock(
            side_effect=[
                RawResponse(500, {"error": "boom"}),
                RawResponse(502, {"error": "bad gateway"}),
                RawResponse(200, {"ok": True}),
            ]
        )
        assert client.request_signed("GET", "/x") == {"ok": True}
        assert client.signed_session.send.call_count == 3
        nonces = [
            int(call.args[0].headers["X-Bittensor-Nonce"])
            for call in client.signed_session.send.call_args_list
        ]
        assert len(set(nonces)) == 3
        assert nonces == sorted(nonces)
        for call in client.signed_session.send.call_args_list:
            _verify_prepared(call.args[0])
    finally:
        client.close()


def test_retries_exhausted_raises_last_error():
    client = _signed_client(max_retries=1)
    try:
        client.signed_session.send = Mock(
            side_effect=[
                RawResponse(500, {"error": "boom"}),
                RawResponse(500, {"error": "still boom"}),
            ]
        )
        with pytest.raises(TargonAPIError) as exc:
            client.request_signed("GET", "/x")
        assert exc.value.status_code == 500
        assert client.signed_session.send.call_count == 2
    finally:
        client.close()


def test_connection_errors_retry_only_idempotent_methods():
    client = _signed_client(max_retries=2)
    try:
        client.signed_session.send = Mock(
            side_effect=[requests.ConnectionError("reset"), RawResponse(200, {"ok": 1})]
        )
        assert client.request_signed("GET", "/x") == {"ok": 1}
        assert client.signed_session.send.call_count == 2

        client.signed_session.send = Mock(
            side_effect=[requests.Timeout("slow"), RawResponse(200, {"ok": 2})]
        )
        assert client.request_signed("GET", "/x") == {"ok": 2}
        assert client.signed_session.send.call_count == 2

        client.signed_session.send = Mock(
            side_effect=[requests.ConnectionError("reset"), RawResponse(200, {"ok": 3})]
        )
        with pytest.raises(requests.ConnectionError):
            client.request_signed("POST", "/generate", json={})
        assert client.signed_session.send.call_count == 1

        client.signed_session.send = Mock(
            side_effect=[requests.ConnectionError("reset"), RawResponse(200, {"ok": 4})]
        )
        assert client.request_signed("POST", "/generate", json={}, retry=True) == {
            "ok": 4
        }
        assert client.signed_session.send.call_count == 2
        nonces = [
            call.args[0].headers["X-Bittensor-Nonce"]
            for call in client.signed_session.send.call_args_list
        ]
        assert len(set(nonces)) == 2
    finally:
        client.close()


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
def test_signed_non_idempotent_methods_not_retried_by_default(method):
    client = _signed_client(max_retries=3)
    try:
        client.signed_session.send = Mock(
            side_effect=[
                RawResponse(500, {"error": "boom"}),
                RawResponse(200, {"ok": 1}),
            ]
        )
        with pytest.raises(TargonAPIError):
            client.request_signed(method, "/x", json={})
        assert client.signed_session.send.call_count == 1

        client.signed_session.send = Mock(
            side_effect=[
                RawResponse(500, {"error": "boom"}),
                RawResponse(200, {"ok": 2}),
            ]
        )
        assert client.request_signed(method, "/x", json={}, retry=True) == {"ok": 2}
        assert client.signed_session.send.call_count == 2
    finally:
        client.close()


def test_redirects_are_never_followed_or_retried():
    client = _signed_client()
    try:
        client.signed_session.send = Mock(
            side_effect=[RawResponse(302, headers={"Location": "https://evil.test/x"})]
        )
        with pytest.raises(TargonAPIError) as exc:
            client.request_signed("GET", "/x")
        assert exc.value.status_code == 302
        assert exc.value.reason == "REDIRECT_NOT_ALLOWED"
        assert client.signed_session.send.call_count == 1
        assert client.signed_session.send.call_args.kwargs["allow_redirects"] is False
    finally:
        client.close()


def test_hotkey_mode_sends_no_authorization_and_defaults_org_to_hotkey():
    client = Client(
        seed=ALICE_SEED,
        base_url="https://api.test",
        max_retries=0,
        sign_requests=True,
    )
    try:
        assert client.config.org == ALICE
        assert client.config.api_key is None
        assert "Authorization" not in client.config.headers
        assert "Authorization" not in client.session.headers
        assert "Authorization" not in client.signed_session.headers
        assert "Authorization" not in client.sandbox_no_retry_session.headers

        client.signed_session.send = Mock(return_value=RawResponse(200, {"ok": True}))
        client.request_signed("GET", "/x")
        _verify_prepared(client.signed_session.send.call_args.args[0])

        scoped = client.for_org("other")
        assert scoped.config.org == "other"
        assert scoped.signed_session is client.signed_session
        assert scoped.session is client.session
        assert scoped.sandbox_no_retry_session is client.sandbox_no_retry_session
    finally:
        client.close()


def test_signed_requests_apply_proxy_and_ca_env(monkeypatch, tmp_path):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.test:8080")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    ca_bundle = tmp_path / "ca.pem"
    ca_bundle.write_text("ca", encoding="utf-8")
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(ca_bundle))
    client = _signed_client()
    try:
        client.signed_session.send = Mock(return_value=RawResponse(200, {"ok": True}))
        client.request_signed("GET", "/x")
        kwargs = client.signed_session.send.call_args.kwargs
        assert kwargs["proxies"].get("https") == "http://proxy.test:8080"
        assert kwargs["verify"] == str(ca_bundle)
        assert kwargs["allow_redirects"] is False
    finally:
        client.close()


def test_hotkey_only_client_signs_by_default():
    client = Client(seed=ALICE_SEED, base_url="https://api.test")
    try:
        assert client.config.sign_requests is True
        client.session.request = Mock()
        client.signed_session.send = Mock(return_value=RawResponse(200, {"ok": True}))
        assert BaseHTTPClient(client)._request("GET", "/x") == {"ok": True}
        client.session.request.assert_not_called()
        prepared = client.signed_session.send.call_args.args[0]
        _verify_prepared(prepared)
    finally:
        client.close()

    disabled = Client(seed=ALICE_SEED, base_url="https://api.test", sign_requests=False)
    try:
        assert disabled.config.sign_requests is False
    finally:
        disabled.close()


def test_unsigned_calls_use_existing_session_and_signed_flag_switches():
    client = _signed_client(sign_requests=False)
    try:
        client.session.request = Mock(return_value=RawResponse(200, {"unsigned": True}))
        client.signed_session.send = Mock(
            return_value=RawResponse(200, {"signed": True})
        )
        from targon.core.objects import BaseHTTPClient

        base = BaseHTTPClient(client)
        assert base._request("GET", "/x") == {"unsigned": True}
        assert client.session.request.call_args.args == ("GET", "https://api.test/x")
        assert base._request("GET", "/x", signed=True) == {"signed": True}
        assert client.signed_session.send.call_count == 1
    finally:
        client.close()


def test_from_env_hotkey_mode_without_api_key(monkeypatch):
    monkeypatch.setenv("TARGON_HOTKEY", ALICE)
    client = Client.from_env(base_url="https://api.test")
    try:
        assert client.config.api_key is None
        assert client.config.hotkey == ALICE
        assert client.config.signer is None
        assert "Authorization" not in client.config.headers
    finally:
        client.close()

    monkeypatch.delenv("TARGON_HOTKEY")
    with pytest.raises(ConfigurationError, match="API key is required"):
        Client.from_env()


def test_from_env_accepts_signer_sources(monkeypatch):
    client = Client.from_env(seed=ALICE_SEED, base_url="https://api.test")
    try:
        assert client.config.signer.ss58_address == ALICE
        assert client.config.hotkey == ALICE
    finally:
        client.close()

    monkeypatch.setenv("TARGON_SERVICE_HOTKEY", BOB)
    monkeypatch.setenv("TARGON_BALANCE_URL", "https://api.test/balance")
    client = Client.from_env(seed=ALICE_SEED, base_url="https://api.test")
    try:
        assert client.config.service_hotkey == BOB
        assert client.config.balance_url == "https://api.test/balance"
    finally:
        client.close()


def test_websocket_signed_upgrade_headers_experimental():
    client = _signed_client(sign_requests=False)
    try:
        client.signed_session.send = Mock(
            return_value=RawResponse(
                200, {"ticket": "sat_once", "expires_at": "2026-10-07T12:00:00Z"}
            )
        )
        websocket = Mock()
        websocket.recv.return_value = b"hello"
        with patch("websockets.sync.client.connect", return_value=websocket) as connect:
            connection = client.sandboxes.terminals.connect(
                "wrk-1", "term-1", signed=True
            )
            connection.send(b"input")
            assert connection.recv() == b"hello"
        assert client.signed_session.send.call_count == 1
        ticket_request = client.signed_session.send.call_args.args[0]
        assert ticket_request.method == "POST"
        assert ticket_request.url.endswith(
            f"/tha/v3/orgs/{ALICE}/workloads/wrk-1/access-tickets"
        )
        assert "Authorization" not in ticket_request.headers
        assert ticket_request.headers["X-Bittensor-Hotkey"] == ALICE
        assert ticket_request.headers["X-Bittensor-Receiver"] == DEFAULT_SERVICE_HOTKEY
        verify_request(
            ticket_request.headers,
            ticket_request.body or b"",
            method="POST",
            path=ticket_request.path_url,
            self_hotkey_ss58=DEFAULT_SERVICE_HOTKEY,
            now_ns=int(ticket_request.headers["X-Bittensor-Nonce"]) + 1,
        )
        ws_url = connect.call_args.args[0]
        assert ws_url == (
            f"wss://api.test/tha/v3/orgs/{ALICE}/workloads/wrk-1/"
            "terminals/term-1/ws?ticket=sat_once"
        )
        headers = connect.call_args.kwargs["additional_headers"]
        assert "Authorization" not in headers
        assert headers["X-Bittensor-Hotkey"] == ALICE
        assert headers["X-Bittensor-Receiver"] == DEFAULT_SERVICE_HOTKEY
        verify_request(
            headers,
            b"",
            method="GET",
            path=(
                f"/tha/v3/orgs/{ALICE}/workloads/wrk-1/terminals/term-1/ws"
                "?ticket=sat_once"
            ),
            self_hotkey_ss58=DEFAULT_SERVICE_HOTKEY,
            now_ns=int(headers["X-Bittensor-Nonce"]) + 1,
        )
    finally:
        client.close()


def test_websocket_signed_rejected_with_bearer_and_requires_signer():
    client = _signed_client(sign_requests=False)
    try:
        with pytest.raises(ValidationError, match="cannot be used together"):
            client.sandboxes.terminals.connect(
                "wrk-1", "term-1", ticket="t", use_bearer=True, signed=True
            )
    finally:
        client.close()

    no_signer = Client(api_key="pat_test", org="acme", base_url="https://api.test")
    try:
        no_signer.sandbox_no_retry_session.request = Mock()
        no_signer.signed_session.send = Mock()
        with pytest.raises(ConfigurationError, match="signing hotkey"):
            no_signer.sandboxes.terminals.connect("wrk-1", "term-1", signed=True)
        no_signer.sandbox_no_retry_session.request.assert_not_called()
        no_signer.signed_session.send.assert_not_called()
    finally:
        no_signer.close()
