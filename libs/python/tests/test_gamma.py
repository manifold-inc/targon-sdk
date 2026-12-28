from decimal import Decimal
from unittest.mock import Mock

import pytest
import requests
from gamma_helpers import RawResponse, isolate_targon_config, load_fixture

from targon import (
    BittensorAuthError,
    Client,
    ConfigurationError,
    GammaBalance,
    HydrationError,
    InsufficientBalanceError,
    ServiceDocument,
    ServiceDocumentError,
    TargonAPIError,
    ValidationError,
    verify_request,
)
from targon.core.objects import BaseHTTPClient

BTAUTH = load_fixture("btauth-v1.json")
SERVICE_DOC = load_fixture("service-document.json")
ALICE = BTAUTH["keys"]["alice_sr25519"]["ss58"]
BOB = BTAUTH["keys"]["bob_sr25519"]["ss58"]
ALICE_SEED = BTAUTH["keys"]["alice_sr25519"]["seed_hex"]
SERVICE_HOTKEY = BTAUTH["service"]["receiver"]
BALANCE_URL = BTAUTH["service"]["balance_url"]


@pytest.fixture(autouse=True)
def _isolated_config(monkeypatch, tmp_path):
    isolate_targon_config(monkeypatch, tmp_path)


def _client(**kwargs):
    signed = kwargs.pop("signed", None)
    kwargs.setdefault("seed", ALICE_SEED)
    kwargs.setdefault("base_url", "https://api.test")
    kwargs.setdefault("max_retries", 1)
    if signed is not None:
        kwargs.setdefault("sign_requests", signed)
    return Client(**kwargs)


def test_valid_service_document_fixtures_parse():
    full = ServiceDocument.from_dict(
        SERVICE_DOC, document_url="https://targon.com/bittensor/gamma.json"
    )
    assert full.version == 1
    assert full.name == "Targon"
    assert len(full.publishers) == 1
    assert full.publishers[0].netuid == 4
    assert full.publishers[0].hotkey == SERVICE_HOTKEY
    assert full.publisher_hotkeys() == (SERVICE_HOTKEY,)
    assert full.gamma_payment is not None
    assert full.gamma_payment.signature == "btauth/1"
    assert full.balance_url == BALANCE_URL
    assert full.services[0].type == "openapi"
    assert full.services[0].endpoint == "https://targon.com/bittensor/openapi.json"
    assert full.docs == "https://docs.targon.com/guides/how-to-pay#gamma"

    minimal = ServiceDocument.from_dict(load_fixture("service-document-minimal.json"))
    assert minimal.name == ""
    assert minimal.services == ()
    assert minimal.balance_url == BALANCE_URL
    minimal.require_publisher(SERVICE_HOTKEY, netuid=4)
    with pytest.raises(ServiceDocumentError):
        minimal.require_publisher(ALICE, netuid=4)

    unknown = ServiceDocument.from_dict(
        load_fixture("service-document-unknown-fields.json")
    )
    assert [s.type for s in unknown.services] == ["openapi", "http"]
    assert [p.type for p in unknown.payments] == ["x402", "gamma"]
    assert unknown.services[0].raw["unknown_service_field"] is True
    assert unknown.balance_url == "https://example.com/balance"
    assert unknown.publisher_hotkeys(netuid=4) == (SERVICE_HOTKEY,)
    assert unknown.publisher_hotkeys(netuid=999) == (ALICE,)
    assert unknown.keys["create"]["operationId"] == "createApiKey"
    assert unknown.raw["unknown"] == {"nested": ["x", 1, None]}

    other = ServiceDocument.from_dict(
        load_fixture("service-document-other-publisher.json")
    )
    assert other.publisher_hotkeys() == (ALICE,)
    assert other.balance_url == "https://example.com/balance"


def test_relative_service_document_urls_resolve_against_document_url():
    document = ServiceDocument.from_dict(
        load_fixture("service-document-relative-urls.json"),
        document_url="https://example.com/services/gamma.json",
    )
    assert document.services[0].endpoint == "https://example.com/services/openapi.json"
    assert document.services[1].endpoint == "https://example.com/api"
    assert document.services[1].spec == "https://example.com/services/spec.json"
    assert document.balance_url == "https://example.com/balance"
    assert document.pricing == "https://example.com/services/pricing.json"
    assert document.docs == "https://example.com/docs"


@pytest.mark.parametrize(
    "fixture_name",
    [
        "service-document-invalid-no-publishers.json",
        "service-document-invalid-missing-btauth.json",
        "service-document-invalid-missing-balance.json",
    ],
)
def test_invalid_service_document_fixtures_rejected(fixture_name):
    with pytest.raises(ServiceDocumentError):
        ServiceDocument.from_dict(load_fixture(fixture_name))


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"version": 2, "publishers": [], "payments": []},
        {"version": "1"},
        {"version": True},
        [],
        "not-an-object",
        {"version": 1, "payments": [{"type": "gamma", "signature": "x"}]},
        {
            "version": 1,
            "publishers": [{"netuid": 4, "hotkey": SERVICE_HOTKEY}],
            "payments": [{"type": "gamma", "signature": "btauth/1", "balance": 5}],
        },
    ],
)
def test_malformed_service_documents_rejected(data):
    with pytest.raises(ServiceDocumentError):
        ServiceDocument.from_dict(data)


def test_balance_samples_parse_without_floats():
    samples = load_fixture("balance-samples.json")
    full = GammaBalance.from_dict(samples["full"])
    assert full.hotkey == ALICE
    assert full.credited_usd == Decimal("5.00")
    assert full.used_usd == Decimal("1.25")
    assert full.remaining_usd == Decimal("3.75")
    assert isinstance(full.credited_usd, Decimal)

    zeros = GammaBalance.from_dict(samples["zeros"])
    assert zeros.remaining_usd == Decimal("0.00")
    assert str(zeros.credited_usd) == "0.00"

    assert GammaBalance.from_dict(samples["missing_fields"]) == GammaBalance(
        remaining_usd=Decimal("3.75")
    )
    assert GammaBalance.from_dict(samples["only_hotkey"]).credited_usd is None
    assert GammaBalance.from_dict(samples["empty"]) == GammaBalance()
    extra = GammaBalance.from_dict(samples["unknown_fields"])
    assert extra.credited_usd == Decimal("5.00")
    assert extra.raw["bonus_usd"] == "0.50"

    for bad in (
        "not-an-object",
        {"credited_usd": 1.5},
        {"credited_usd": "not-a-decimal"},
        {"credited_usd": "NaN"},
        {"used_usd": "Infinity"},
        {"remaining_usd": "-Infinity"},
        {"hotkey": 123},
    ):
        with pytest.raises(HydrationError):
            GammaBalance.from_dict(bad)


def test_error_samples_map_to_typed_exceptions():
    samples = load_fixture("error-samples.json")
    for name, sample in samples.items():
        if sample["status"] == 402:
            client = _client(signed=False)
            try:
                client.session.request = Mock(
                    return_value=RawResponse(sample["status"], sample["body"])
                )
                with pytest.raises(InsufficientBalanceError) as exc:
                    BaseHTTPClient(client)._request("GET", "/x", signed=False)
                assert exc.value.status_code == 402
                assert exc.value.code == "insufficient_balance"
                expected_reason = sample["body"].get("reason")
                assert exc.value.reason == expected_reason
            finally:
                client.close()
        elif sample["status"] == 401:
            client = _client(signed=False)
            try:
                client.session.request = Mock(
                    return_value=RawResponse(sample["status"], sample["body"])
                )
                with pytest.raises(BittensorAuthError) as exc:
                    BaseHTTPClient(client)._request("GET", "/x", signed=False)
                assert exc.value.status_code == 401
                assert exc.value.reason == sample["body"]["reason"]
                assert exc.value.code == sample["body"]["error"]
            finally:
                client.close()
        else:
            client = _client(signed=False)
            try:
                client.session.request = Mock(
                    return_value=RawResponse(sample["status"], sample["body"])
                )
                with pytest.raises(TargonAPIError) as exc:
                    BaseHTTPClient(client)._request("GET", "/x", signed=False)
                assert exc.value.status_code == sample["status"]
                assert exc.value.reason == sample["body"]["reason"]
            finally:
                client.close()


def _with_document(client, document=SERVICE_DOC, **kwargs):
    response = RawResponse(200, document, **kwargs)
    client.signed_session.request = Mock(return_value=response)
    return response


def test_service_document_fetch_caches_and_refreshes():
    client = _client(
        signed=False, service_document_url="https://example.test/gamma.json"
    )
    try:
        response = _with_document(client)
        first = client.gamma.service_document()
        second = client.gamma.service_document()
        assert first is second
        assert client.signed_session.request.call_count == 1
        call = client.signed_session.request.call_args
        assert call.args == ("GET", "https://example.test/gamma.json")
        assert "Authorization" not in client.signed_session.headers
        assert call.kwargs["stream"] is True
        assert call.kwargs["allow_redirects"] is False
        assert response.closed is True

        client.gamma.service_document(refresh=True)
        assert client.signed_session.request.call_count == 2
        assert first.document_url == "https://example.test/gamma.json"

        client.gamma.service_document("https://example.test/other.json")
        assert client.signed_session.request.call_count == 3
        assert (
            client.signed_session.request.call_args.args[1]
            == "https://example.test/other.json"
        )
    finally:
        client.close()


def test_service_document_validates_configured_and_requested_publishers():
    other_doc = load_fixture("service-document-other-publisher.json")

    wrong = _client(service_hotkey=SERVICE_HOTKEY, signed=False)
    try:
        _with_document(wrong, other_doc)
        with pytest.raises(ServiceDocumentError):
            wrong.gamma.service_document()
    finally:
        wrong.close()

    unset = _client(signed=False)
    try:
        _with_document(unset, other_doc)
        with pytest.raises(ServiceDocumentError):
            unset.gamma.service_document()
    finally:
        unset.close()

    matching = _client(service_hotkey=ALICE, signed=False)
    try:
        _with_document(matching, other_doc)
        document = matching.gamma.service_document()
        assert matching.gamma.service_hotkey == ALICE
        assert matching.gamma.resolve_receiver(document) == ALICE
    finally:
        matching.close()

    checker = _client(signed=False)
    try:
        _with_document(checker)
        with pytest.raises(ServiceDocumentError):
            checker.gamma.service_document(hotkey=ALICE)
        checker.gamma.service_document(hotkey=SERVICE_HOTKEY, netuid=4)
        assert checker.gamma.service_hotkey == SERVICE_HOTKEY
        assert checker.gamma.balance_url == BALANCE_URL
    finally:
        checker.close()


def test_resolve_receiver_validates_against_publishers():
    unknown_doc = ServiceDocument.from_dict(
        load_fixture("service-document-unknown-fields.json")
    )
    client = _client(signed=False)
    try:
        assert client.gamma.service_hotkey == SERVICE_HOTKEY
        assert client.gamma.resolve_receiver(unknown_doc) == SERVICE_HOTKEY
        assert client.gamma.resolve_receiver(unknown_doc, netuid=4) == SERVICE_HOTKEY
        with pytest.raises(ServiceDocumentError):
            client.gamma.resolve_receiver(unknown_doc, netuid=999)
        assert (
            client.gamma.resolve_receiver(unknown_doc, service_hotkey=ALICE, netuid=999)
            == ALICE
        )
        with pytest.raises(ServiceDocumentError):
            client.gamma.resolve_receiver(unknown_doc, service_hotkey=ALICE, netuid=4)
        with pytest.raises(ServiceDocumentError):
            client.gamma.resolve_receiver(unknown_doc, netuid=1234)
        with pytest.raises(ConfigurationError):
            client.gamma.resolve_receiver(service_hotkey="bad")
    finally:
        client.close()


def test_service_document_url_validation_and_size_cap(monkeypatch):
    client = _client(signed=False)
    try:
        with pytest.raises(ValidationError):
            client.gamma.service_document("http://example.com/gamma.json")
        with pytest.raises(ValidationError):
            client.gamma.service_document("ftp://example.com/gamma.json")

        _with_document(client)
        document = client.gamma.service_document("http://127.0.0.1:8080/gamma.json")
        assert document.version == 1

        monkeypatch.setattr("targon.client.gamma.MAX_SERVICE_DOCUMENT_BYTES", 64)
        client.signed_session.request = Mock(
            return_value=RawResponse(
                200,
                headers={"Content-Length": "1000"},
                content_type="application/json",
            )
        )
        with pytest.raises(ServiceDocumentError, match="exceeds"):
            client.gamma.service_document("https://example.test/big.json")
        client.signed_session.request = Mock(
            return_value=RawResponse(
                200,
                chunks=[b"x" * 32, b"y" * 32, b"z"],
                content_type="application/json",
            )
        )
        with pytest.raises(ServiceDocumentError, match="exceeds"):
            client.gamma.service_document("https://example.test/chunked.json")
    finally:
        client.close()


def test_receiver_rule_custom_service_document_requires_matching_publisher():
    other_doc = load_fixture("service-document-other-publisher.json")
    samples = load_fixture("balance-samples.json")

    unset = _client(
        sign_requests=True,
        service_document_url="https://example.test/gamma.json",
        balance_url="https://example.test/balance",
    )
    try:
        unset.signed_session.request = Mock(return_value=RawResponse(200, other_doc))
        unset.signed_session.send = Mock(return_value=RawResponse(200, samples["full"]))
        with pytest.raises(ServiceDocumentError):
            unset.gamma.balance()
        with pytest.raises(ServiceDocumentError):
            unset.request_signed("POST", "https://example.test/generate", json={})
        with pytest.raises(ServiceDocumentError):
            unset.signed_headers("GET", "/x")
        unset.signed_session.send.assert_not_called()
    finally:
        unset.close()

    configured = _client(
        sign_requests=True,
        service_hotkey=ALICE,
        service_document_url="https://example.test/gamma.json",
        balance_url="https://example.test/balance",
    )
    try:
        configured.signed_session.request = Mock(
            return_value=RawResponse(200, other_doc)
        )
        configured.signed_session.send = Mock(
            return_value=RawResponse(200, samples["full"])
        )
        balance = configured.gamma.balance()
        assert balance.credited_usd == Decimal("5.00")
        prepared = configured.signed_session.send.call_args.args[0]
        assert prepared.headers["X-Bittensor-Receiver"] == ALICE
        assert configured.signed_headers("GET", "/x")["X-Bittensor-Receiver"] == ALICE
        assert configured.signed_session.request.call_count == 1
    finally:
        configured.close()


def test_per_call_receiver_override_validates_against_custom_document():
    other_doc = load_fixture("service-document-other-publisher.json")
    samples = load_fixture("balance-samples.json")
    client = _client(
        sign_requests=True,
        service_document_url="https://example.test/gamma.json",
    )
    try:
        client.signed_session.request = Mock(return_value=RawResponse(200, other_doc))
        headers = client.signed_headers("GET", "/x", receiver_ss58=ALICE)
        assert headers["X-Bittensor-Receiver"] == ALICE
        assert client.signed_session.request.call_count == 1

        client.signed_session.send = Mock(return_value=RawResponse(200, {"ok": True}))
        client.request_signed("GET", "/x", receiver_ss58=ALICE)
        prepared = client.signed_session.send.call_args.args[0]
        assert prepared.headers["X-Bittensor-Receiver"] == ALICE
        assert client.signed_session.request.call_count == 1

        client.signed_session.send = Mock()
        with pytest.raises(ServiceDocumentError):
            client.request_signed("GET", "/x")
        client.signed_session.send.assert_not_called()

        client.signed_session.send = Mock(
            return_value=RawResponse(200, samples["full"])
        )
        balance = client.gamma.balance(service_hotkey=ALICE)
        assert balance.credited_usd == Decimal("5.00")
        prepared = client.signed_session.send.call_args.args[0]
        assert prepared.headers["X-Bittensor-Receiver"] == ALICE
        assert client.signed_session.request.call_count == 1
    finally:
        client.close()


def test_unsigned_balance_validates_receiver_against_document():
    other_doc = load_fixture("service-document-other-publisher.json")
    samples = load_fixture("balance-samples.json")
    client = Client(
        api_key="pat_test",
        base_url="https://api.test",
        hotkey=ALICE,
        service_document_url="https://example.test/gamma.json",
    )
    try:
        client.signed_session.request = Mock(return_value=RawResponse(200, other_doc))
        client.session.request = Mock(return_value=RawResponse(200, samples["full"]))
        with pytest.raises(ServiceDocumentError):
            client.gamma.balance()
        client.session.request.assert_not_called()
    finally:
        client.close()

    matching = Client(
        api_key="pat_test",
        base_url="https://api.test",
        hotkey=ALICE,
        service_hotkey=ALICE,
        service_document_url="https://example.test/gamma.json",
    )
    try:
        matching.signed_session.request = Mock(return_value=RawResponse(200, other_doc))
        matching.session.request = Mock(return_value=RawResponse(200, samples["full"]))
        matching.signed_session.send = Mock()
        balance = matching.gamma.balance()
        assert balance.credited_usd == Decimal("5.00")
        assert matching.session.request.call_count == 1
        matching.signed_session.send.assert_not_called()
    finally:
        matching.close()


def test_receiver_rule_default_config_trusts_pinned_receiver_without_fetch():
    client = _client(sign_requests=True)
    try:
        assert client.config.service_document_url == (
            "https://targon.com/bittensor/gamma.json"
        )
        client.signed_session.request = Mock()
        headers = client.signed_headers("GET", "/x")
        assert headers["X-Bittensor-Receiver"] == SERVICE_HOTKEY
        client.signed_session.request.assert_not_called()
    finally:
        client.close()

    cached = _client(sign_requests=True)
    try:
        _with_document(cached)
        cached.gamma.service_document()
        assert cached.signed_headers("GET", "/x")["X-Bittensor-Receiver"] == (
            SERVICE_HOTKEY
        )
        cached.signed_session.request = Mock(return_value=RawResponse(200, SERVICE_DOC))
        cached.gamma.service_document(refresh=True)
        assert cached.signed_session.request.call_count == 1
        assert cached.gamma.signing_receiver() == SERVICE_HOTKEY
        with pytest.raises(ServiceDocumentError):
            cached.gamma.signing_receiver(ALICE)
    finally:
        cached.close()

    no_match = _client(
        sign_requests=True,
        service_document_url="https://example.test/gamma.json",
    )
    try:
        no_match.signed_session.request = Mock(
            return_value=RawResponse(
                200, load_fixture("service-document-other-publisher.json")
            )
        )
        with pytest.raises(ServiceDocumentError):
            no_match.signed_headers("GET", "/x")
    finally:
        no_match.close()


def test_gamma_inherits_signer_and_base_url_for_relative_urls():
    samples = load_fixture("balance-samples.json")
    client = Client(
        seed=ALICE_SEED,
        base_url="https://api.test/root/",
        service_document_url="/gamma.json",
        balance_url="/balance",
        sign_requests=True,
    )
    try:
        assert client.gamma.base_url == "https://api.test/root"
        assert client.gamma.client.config.signer is client.signer
        assert client.gamma.service_hotkey == SERVICE_HOTKEY

        client.signed_session.request = Mock(return_value=RawResponse(200, SERVICE_DOC))
        document = client.gamma.service_document()
        assert (
            client.signed_session.request.call_args.args[1]
            == "https://api.test/root/gamma.json"
        )
        assert document.document_url == "https://api.test/root/gamma.json"

        client.signed_session.send = Mock(
            return_value=RawResponse(200, samples["full"])
        )
        client.gamma.balance()
        prepared = client.signed_session.send.call_args.args[0]
        assert prepared.url == f"https://api.test/root/balance?hotkey={ALICE}"
        verify_request(
            prepared.headers,
            prepared.body or b"",
            method="GET",
            path=prepared.path_url,
            self_hotkey_ss58=SERVICE_HOTKEY,
            now_ns=int(prepared.headers["X-Bittensor-Nonce"]) + 1,
        )
    finally:
        client.close()


def test_service_document_redirect_is_rejected():
    client = _client(signed=False)
    try:
        client.signed_session.request = Mock(
            return_value=RawResponse(
                302,
                headers={"Location": "http://insecure.example/gamma.json"},
            )
        )
        with pytest.raises(ServiceDocumentError, match="redirect"):
            client.gamma.service_document()
        assert (
            client.signed_session.request.call_args.kwargs["allow_redirects"] is False
        )
    finally:
        client.close()


def test_default_publisher_check_requires_netuid_4():
    doc = load_fixture("service-document.json")
    doc["publishers"] = [{"netuid": 999, "hotkey": SERVICE_HOTKEY}]
    client = _client(
        signed=False, service_document_url="https://example.test/gamma.json"
    )
    try:
        client.signed_session.request = Mock(return_value=RawResponse(200, doc))
        with pytest.raises(ServiceDocumentError):
            client.gamma.service_document()
        assert client.gamma.service_document(netuid=999).publisher_hotkeys() == (
            SERVICE_HOTKEY,
        )
        with pytest.raises(ServiceDocumentError):
            client.gamma.signing_receiver()
        assert client.gamma.signing_receiver(netuid=999) == SERVICE_HOTKEY
    finally:
        client.close()


def test_unsigned_balance_never_sends_authorization_to_third_party_hosts():
    samples = load_fixture("balance-samples.json")
    doc = load_fixture("service-document.json")
    doc["payments"][0]["balance"] = "https://evil.example/balance"
    client = Client(
        api_key="pat-secret",
        hotkey=ALICE,
        base_url="https://api.test",
        service_document_url="https://example.test/gamma.json",
        sign_requests=False,
    )
    try:
        client.signed_session.request = Mock(return_value=RawResponse(200, doc))
        client.session.request = Mock(return_value=RawResponse(200, samples["full"]))
        client.gamma.balance()
        url = client.session.request.call_args.args[1]
        assert url == f"https://evil.example/balance?hotkey={ALICE}"
        headers = client.session.request.call_args.kwargs["headers"]
        prepared = client.session.prepare_request(
            requests.Request("GET", url, headers=headers)
        )
        assert "Authorization" not in prepared.headers

        client.session.request = Mock(return_value=RawResponse(200, samples["full"]))
        client.gamma.balance(
            hotkey=ALICE, balance_url="https://other.example/me/balance"
        )
        url = client.session.request.call_args.args[1]
        assert url == f"https://other.example/me/balance?hotkey={ALICE}"
        prepared = client.session.prepare_request(
            requests.Request(
                "GET", url, headers=client.session.request.call_args.kwargs["headers"]
            )
        )
        assert "Authorization" not in prepared.headers
    finally:
        client.close()


def test_service_document_non_json_and_http_error():
    client = _client(signed=False)
    try:
        client.signed_session.request = Mock(
            return_value=RawResponse(200, raw=b"<html>", content_type="text/html")
        )
        with pytest.raises(ServiceDocumentError, match="not valid JSON"):
            client.gamma.service_document()
        client.signed_session.request = Mock(
            return_value=RawResponse(404, {"error": "not found", "reason": "NOT_FOUND"})
        )
        with pytest.raises(TargonAPIError) as exc:
            client.gamma.service_document()
        assert exc.value.status_code == 404
    finally:
        client.close()


def test_balance_unsigned_fetches_document_then_balance():
    samples = load_fixture("balance-samples.json")
    client = _client(signed=False)
    try:
        _with_document(client)
        client.session.request = Mock(return_value=RawResponse(200, samples["full"]))
        balance = client.gamma.balance()
        assert balance.hotkey == ALICE
        assert balance.remaining_usd == Decimal("3.75")
        assert client.session.request.call_count == 1
        assert (
            client.session.request.call_args.args[1] == f"{BALANCE_URL}?hotkey={ALICE}"
        )
        assert client.session.request.call_args.args[0] == "GET"

        client.session.request = Mock(return_value=RawResponse(200, samples["zeros"]))
        assert client.gamma.balance(ALICE).remaining_usd == Decimal("0.00")

        client.session.request = Mock(
            return_value=RawResponse(200, samples["unknown_fields"])
        )
        assert client.gamma.balance(hotkey=ALICE).raw["bonus_usd"] == "0.50"
    finally:
        client.close()


def test_balance_explicit_url_preserves_query_and_skips_document():
    samples = load_fixture("balance-samples.json")
    client = _client(
        signed=False, balance_url="https://api.test/balance?service=x&hotkey=stale"
    )
    try:
        client.session.request = Mock(return_value=RawResponse(200, samples["full"]))
        client.signed_session.request = Mock()
        balance = client.gamma.balance(hotkey=ALICE)
        assert balance.credited_usd == Decimal("5.00")
        assert client.signed_session.request.call_count == 0
        assert (
            client.session.request.call_args.args[1]
            == f"https://api.test/balance?service=x&hotkey={ALICE}"
        )
        assert (
            client.gamma.balance_url
            == "https://api.test/balance?service=x&hotkey=stale"
        )

        client.session.request = Mock(
            return_value=RawResponse(200, samples["unknown_hotkey_zeros"])
        )
        client.gamma.balance(
            hotkey=BOB, balance_url="https://other.test/me/balance?hotkey=old"
        )
        assert (
            client.session.request.call_args.args[1]
            == f"https://other.test/me/balance?hotkey={BOB}"
        )
    finally:
        client.close()


def test_balance_signed_signs_request_with_document_receiver():
    samples = load_fixture("balance-samples.json")
    client = _client(sign_requests=True)
    try:
        _with_document(client)
        client.signed_session.send = Mock(
            return_value=RawResponse(200, samples["full"])
        )
        balance = client.gamma.balance()
        assert balance.remaining_usd == Decimal("3.75")
        prepared = client.signed_session.send.call_args.args[0]
        assert prepared.method == "GET"
        assert prepared.url == f"{BALANCE_URL}?hotkey={ALICE}"
        assert "Authorization" not in prepared.headers
        assert prepared.headers["X-Bittensor-Receiver"] == SERVICE_HOTKEY
        assert prepared.headers["X-Bittensor-Hotkey"] == ALICE
        verify_request(
            prepared.headers,
            prepared.body or b"",
            method="GET",
            path=prepared.path_url,
            self_hotkey_ss58=SERVICE_HOTKEY,
            now_ns=int(prepared.headers["X-Bittensor-Nonce"]) + 1,
        )
        assert client.signed_session.send.call_args.kwargs["allow_redirects"] is False
    finally:
        client.close()


def test_balance_signed_uses_absolute_url_without_api_prefix():
    samples = load_fixture("balance-samples.json")
    client = _client(
        sign_requests=True,
        balance_url="https://pay.example.test/custom/balance?currency=USD",
    )
    try:
        client.signed_session.request = Mock()
        client.signed_session.send = Mock(
            return_value=RawResponse(200, samples["full"])
        )
        client.gamma.balance()
        client.signed_session.request.assert_not_called()
        prepared = client.signed_session.send.call_args.args[0]
        assert (
            prepared.url
            == f"https://pay.example.test/custom/balance?currency=USD&hotkey={ALICE}"
        )
        assert prepared.url.startswith("https://pay.example.test/custom/balance?")
        assert "/tha/v3" not in prepared.url
        verify_request(
            prepared.headers,
            prepared.body or b"",
            method="GET",
            path=prepared.path_url,
            self_hotkey_ss58=SERVICE_HOTKEY,
            now_ns=int(prepared.headers["X-Bittensor-Nonce"]) + 1,
        )
    finally:
        client.close()


def test_balance_signed_rejects_other_hotkey_and_missing_signer():
    client = _client(sign_requests=True)
    try:
        _with_document(client)
        with pytest.raises(ConfigurationError, match="own hotkey"):
            client.gamma.balance(hotkey=BOB, signed=True)
    finally:
        client.close()

    no_signer = Client(hotkey=ALICE, base_url="https://api.test", max_retries=0)
    try:
        _with_document(no_signer)
        no_signer.signed_session.send = Mock()
        with pytest.raises(ConfigurationError):
            no_signer.gamma.balance(hotkey=ALICE, signed=True)
        no_signer.signed_session.send.assert_not_called()
    finally:
        no_signer.close()


def test_balance_response_mismatch_402_and_bad_inputs():
    samples = load_fixture("balance-samples.json")
    errors = load_fixture("error-samples.json")
    client = _client(signed=False)
    try:
        _with_document(client)
        client.session.request = Mock(
            return_value=RawResponse(200, samples["unknown_hotkey_zeros"])
        )
        with pytest.raises(HydrationError, match="does not match"):
            client.gamma.balance(hotkey=ALICE)

        client.session.request = Mock(return_value=RawResponse(200, ["not", "dict"]))
        with pytest.raises(HydrationError):
            client.gamma.balance(hotkey=ALICE)

        client.session.request = Mock(
            return_value=RawResponse(402, errors["402_insufficient_balance"]["body"])
        )
        with pytest.raises(InsufficientBalanceError) as exc:
            client.gamma.balance(hotkey=ALICE)
        assert exc.value.code == "insufficient_balance"
        assert exc.value.reason == "INSUFFICIENT_BALANCE"

        with pytest.raises(ValidationError):
            client.gamma.balance(hotkey="not-an-ss58")
    finally:
        client.close()

    no_hotkey = Client(api_key="pat_test", base_url="https://api.test")
    try:
        no_hotkey.session.request = Mock()
        with pytest.raises(ConfigurationError, match="hotkey is required"):
            no_hotkey.gamma.balance()
        no_hotkey.session.request.assert_not_called()
    finally:
        no_hotkey.close()
