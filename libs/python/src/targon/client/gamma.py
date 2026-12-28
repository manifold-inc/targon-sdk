"""Gamma payments over HTTP: service documents, balances and 402 mapping."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping, Optional, Tuple
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

from targon.client.constants import (
    DEFAULT_SERVICE_DOCUMENT_URL,
    DEFAULT_SERVICE_HOTKEY,
    DEFAULT_SERVICE_NETUID,
    MAX_SERVICE_DOCUMENT_BYTES,
)
from targon.core.exceptions import (
    ConfigurationError,
    HydrationError,
    ServiceDocumentError,
    ValidationError,
)
from targon.core.objects import BaseHTTPClient
from targon.core.ss58 import is_valid_ss58

KNOWN_SERVICE_TYPES = ("openapi", "http", "mcp")
KNOWN_PAYMENT_TYPES = ("gamma", "x402")
BTAUTH_SIGNATURE = "btauth/1"

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def validate_service_url(url: str, *, field_name: str = "url") -> str:
    """Require https for remote hosts; http is allowed only for loopback."""
    if not isinstance(url, str) or not url.strip():
        raise ValidationError(f"{field_name} must be a non-empty URL", field=field_name)
    parsed = urlsplit(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValidationError(
            f"{field_name} must be an absolute http(s) URL", field=field_name, value=url
        )
    if parsed.scheme == "http" and parsed.hostname not in _LOOPBACK_HOSTS:
        raise ValidationError(
            f"{field_name} must use https (http is allowed only for loopback "
            "dev hosts)",
            field=field_name,
            value=url,
        )
    return url.strip()


def _resolve_url(value: Any, base_url: str) -> Optional[str]:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if base_url:
        text = urljoin(base_url, text)
    return text


def _optional_str(value: Any) -> Optional[str]:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _decode_decimal(value: Any, field_name: str) -> Optional[Decimal]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise HydrationError(
            f"balance field {field_name!r} must be a decimal string",
            object_type="GammaBalance",
        )
    try:
        parsed = Decimal(value.strip())
    except InvalidOperation as exc:
        raise HydrationError(
            f"balance field {field_name!r} is not a decimal string",
            object_type="GammaBalance",
        ) from exc
    if not parsed.is_finite():
        raise HydrationError(
            f"balance field {field_name!r} must be a finite decimal string",
            object_type="GammaBalance",
        )
    return parsed


@dataclass(frozen=True)
class ServicePublisher:
    netuid: int
    hotkey: str

    @classmethod
    def from_dict(cls, data: Any) -> Optional["ServicePublisher"]:
        if not isinstance(data, dict):
            return None
        netuid = data.get("netuid")
        hotkey = data.get("hotkey")
        if isinstance(netuid, bool) or not isinstance(netuid, int):
            return None
        if not isinstance(hotkey, str) or not is_valid_ss58(hotkey.strip()):
            return None
        return cls(netuid=netuid, hotkey=hotkey.strip())


@dataclass(frozen=True)
class ServiceEntry:
    type: str
    endpoint: Optional[str] = None
    spec: Optional[str] = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def from_dict(
        cls, data: Any, *, document_url: str = ""
    ) -> Optional["ServiceEntry"]:
        if not isinstance(data, dict):
            return None
        service_type = data.get("type")
        if not isinstance(service_type, str) or service_type not in KNOWN_SERVICE_TYPES:
            return None
        return cls(
            type=service_type,
            endpoint=_resolve_url(data.get("endpoint"), document_url),
            spec=_resolve_url(data.get("spec"), document_url),
            raw=dict(data),
        )


@dataclass(frozen=True)
class PaymentMethod:
    type: str
    signature: Optional[str] = None
    balance: Optional[str] = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def from_dict(
        cls, data: Any, *, document_url: str = ""
    ) -> Optional["PaymentMethod"]:
        if not isinstance(data, dict):
            return None
        payment_type = data.get("type")
        if not isinstance(payment_type, str) or payment_type not in KNOWN_PAYMENT_TYPES:
            return None
        return cls(
            type=payment_type,
            signature=_optional_str(data.get("signature")),
            balance=_resolve_url(data.get("balance"), document_url),
            raw=dict(data),
        )


@dataclass(frozen=True)
class ServiceDocument:
    version: int
    name: str = ""
    description: str = ""
    publishers: Tuple[ServicePublisher, ...] = ()
    services: Tuple[ServiceEntry, ...] = ()
    payments: Tuple[PaymentMethod, ...] = ()
    pricing: Optional[str] = None
    docs: Optional[str] = None
    keys: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)
    document_url: str = ""
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def from_dict(cls, data: Any, *, document_url: str = "") -> "ServiceDocument":
        if not isinstance(data, Mapping):
            raise ServiceDocumentError("service document must be a JSON object")
        version = data.get("version")
        if isinstance(version, bool) or not isinstance(version, int):
            raise ServiceDocumentError("service document version must be an integer")
        if version != 1:
            raise ServiceDocumentError(
                f"unsupported service document version {version}; expected 1"
            )
        name = data.get("name")
        description = data.get("description")
        publishers = tuple(
            publisher
            for publisher in (
                ServicePublisher.from_dict(item)
                for item in _as_list(data.get("publishers"))
            )
            if publisher is not None
        )
        services = tuple(
            entry
            for entry in (
                ServiceEntry.from_dict(item, document_url=document_url)
                for item in _as_list(data.get("services"))
            )
            if entry is not None
        )
        payments = tuple(
            payment
            for payment in (
                PaymentMethod.from_dict(item, document_url=document_url)
                for item in _as_list(data.get("payments"))
            )
            if payment is not None
        )
        keys = data.get("keys")
        document = cls(
            version=version,
            name=name if isinstance(name, str) else "",
            description=description if isinstance(description, str) else "",
            publishers=publishers,
            services=services,
            payments=payments,
            pricing=_resolve_url(data.get("pricing"), document_url),
            docs=_resolve_url(data.get("docs"), document_url),
            keys=dict(keys) if isinstance(keys, dict) else {},
            document_url=document_url,
            raw=dict(data),
        )
        document._validate()
        return document

    def _validate(self) -> None:
        gamma_payments = [p for p in self.payments if p.type == "gamma"]
        for payment in gamma_payments:
            if payment.signature != BTAUTH_SIGNATURE:
                raise ServiceDocumentError(
                    "gamma payment must declare signature "
                    f"{BTAUTH_SIGNATURE!r} (got {payment.signature!r})"
                )
            if not payment.balance:
                raise ServiceDocumentError("gamma payment is missing its balance URL")
        if gamma_payments and not self.publishers:
            raise ServiceDocumentError(
                "service document with a gamma payment must list publishers"
            )

    @property
    def gamma_payment(self) -> Optional[PaymentMethod]:
        for payment in self.payments:
            if (
                payment.type == "gamma"
                and payment.signature == BTAUTH_SIGNATURE
                and payment.balance
            ):
                return payment
        return None

    @property
    def balance_url(self) -> Optional[str]:
        payment = self.gamma_payment
        return payment.balance if payment else None

    def publisher_hotkeys(self, *, netuid: Optional[int] = None) -> Tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                publisher.hotkey
                for publisher in self.publishers
                if netuid is None or publisher.netuid == netuid
            )
        )

    def require_publisher(self, hotkey: str, *, netuid: Optional[int] = None) -> None:
        if not isinstance(hotkey, str) or not hotkey.strip():
            raise ServiceDocumentError("publisher hotkey must be a non-empty string")
        hotkeys = self.publisher_hotkeys(netuid=netuid)
        if hotkey.strip() not in hotkeys:
            suffix = f" on netuid {netuid}" if netuid is not None else ""
            raise ServiceDocumentError(
                f"hotkey {hotkey!r} is not listed in the service document "
                f"publishers{suffix}"
            )


def _as_list(value: Any) -> Tuple[Any, ...]:
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return ()


@dataclass(frozen=True)
class GammaBalance:
    hotkey: Optional[str] = None
    credited_usd: Optional[Decimal] = None
    used_usd: Optional[Decimal] = None
    remaining_usd: Optional[Decimal] = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def from_dict(cls, data: Any) -> "GammaBalance":
        if not isinstance(data, Mapping):
            raise HydrationError(
                "balance response must be a JSON object", object_type="GammaBalance"
            )
        hotkey = data.get("hotkey")
        if hotkey is not None and not isinstance(hotkey, str):
            raise HydrationError(
                "balance field 'hotkey' must be a string", object_type="GammaBalance"
            )
        return cls(
            hotkey=hotkey,
            credited_usd=_decode_decimal(data.get("credited_usd"), "credited_usd"),
            used_usd=_decode_decimal(data.get("used_usd"), "used_usd"),
            remaining_usd=_decode_decimal(data.get("remaining_usd"), "remaining_usd"),
            raw=dict(data),
        )


def _with_hotkey_query(url: str, hotkey: str) -> str:
    parts = urlsplit(url)
    pairs = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if key != "hotkey"
    ]
    pairs.append(("hotkey", hotkey))
    return urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(pairs), parts.fragment)
    )


def _read_capped_response(res: Any, limit: int) -> bytes:
    content_length = res.headers.get("Content-Length")
    if isinstance(content_length, str) and content_length.strip().isdigit():
        if int(content_length.strip()) > limit:
            raise ServiceDocumentError(
                f"service document exceeds the {limit} byte limit"
            )
    chunks = []
    total = 0
    iter_content = getattr(res, "iter_content", None)
    if callable(iter_content):
        for chunk in iter_content(chunk_size=65536):
            if not chunk:
                continue
            total += len(chunk)
            if total > limit:
                raise ServiceDocumentError(
                    f"service document exceeds the {limit} byte limit"
                )
            chunks.append(chunk)
        return b"".join(chunks)
    content = getattr(res, "content", None)
    if isinstance(content, (bytes, bytearray)):
        raw = bytes(content)
    else:
        text = getattr(res, "text", "") or ""
        raw = text.encode("utf-8")
    if len(raw) > limit:
        raise ServiceDocumentError(f"service document exceeds the {limit} byte limit")
    return raw


class GammaClient(BaseHTTPClient):
    """Gamma payment helpers: service document discovery and hotkey balance."""

    def __init__(self, client: Any) -> None:
        super().__init__(client)
        self._document: Optional[ServiceDocument] = None
        self._document_url: Optional[str] = None

    @property
    def service_hotkey(self) -> str:
        """The receiver hotkey: configured service hotkey or Targon's pinned default."""
        return self.client.config.service_hotkey or DEFAULT_SERVICE_HOTKEY

    @property
    def balance_url(self) -> Optional[str]:
        if self.client.config.balance_url:
            return self.client.config.balance_url
        if self._document is not None:
            return self._document.balance_url
        return None

    def _absolute_url(self, url: str) -> str:
        """Resolve a relative document/balance URL against the client base URL."""
        if urlsplit(url).scheme or url.startswith("//"):
            return url
        return f"{self.base_url}/{url.lstrip('/')}"

    def _document_for(
        self, url: Optional[str] = None, *, refresh: bool = False
    ) -> ServiceDocument:
        """Load and cache the service document without validating a receiver."""
        document_url = self._absolute_url(
            url or self.client.config.service_document_url
        )
        validate_service_url(document_url, field_name="service_document_url")
        if (
            not refresh
            and self._document is not None
            and self._document_url == document_url
        ):
            return self._document
        document = self._fetch_document(document_url)
        self._document = document
        self._document_url = document_url
        return document

    @staticmethod
    def _publisher_netuid(hotkey: str, netuid: Optional[int]) -> Optional[int]:
        """Default Targon's pinned publisher to SN4 unless netuid is explicit."""
        if netuid is not None:
            return netuid
        if hotkey == DEFAULT_SERVICE_HOTKEY:
            return DEFAULT_SERVICE_NETUID
        return None

    def service_document(
        self,
        url: Optional[str] = None,
        *,
        netuid: Optional[int] = None,
        hotkey: Optional[str] = None,
        refresh: bool = False,
    ) -> ServiceDocument:
        """Fetch, validate and cache the service document.

        The document is public and fetched without credentials. Whenever a
        document is fetched the effective receiver (configured ``service_hotkey``
        or Targon's pinned default ``5ERJ…rsJ8``) must appear in ``publishers``
        (matching ``netuid`` when given), and a requested ``hotkey`` must too.
        A URL document is not bound to a hotkey by itself; on-chain
        verification of the published URL stays in ``btcli``.
        """
        document = self._document_for(url, refresh=refresh)
        if hotkey is not None:
            document.require_publisher(
                hotkey, netuid=self._publisher_netuid(hotkey, netuid)
            )
        effective = self.service_hotkey
        document.require_publisher(
            effective, netuid=self._publisher_netuid(effective, netuid)
        )
        return document

    def _fetch_document(self, document_url: str) -> ServiceDocument:
        res = self.client.signed_session.request(
            "GET",
            document_url,
            timeout=self.client.config.timeout,
            verify=self.client.config.verify_ssl,
            stream=True,
            allow_redirects=False,
        )
        try:
            if 300 <= res.status_code < 400:
                raise ServiceDocumentError(
                    "service document redirect is not allowed "
                    f"(HTTP {res.status_code})"
                )
            if res.status_code >= 400:
                return self._handle_response(res)
            raw = _read_capped_response(res, MAX_SERVICE_DOCUMENT_BYTES)
        finally:
            close = getattr(res, "close", None)
            if callable(close):
                close()
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ServiceDocumentError("service document is not valid JSON") from exc
        return ServiceDocument.from_dict(data, document_url=document_url)

    def signing_receiver(
        self,
        receiver_ss58: Optional[str] = None,
        *,
        netuid: Optional[int] = None,
    ) -> str:
        """Resolve and validate the receiver hotkey for a request.

        Targon's pinned ``5ERJ…rsJ8`` is trusted without fetching a document
        when the client uses the default service-document URL and no custom
        receiver is configured. When a document has been fetched or a custom
        document URL or receiver is configured, the receiver must appear in
        the document's ``publishers`` (matching ``netuid`` when given) or
        ``ServiceDocumentError`` is raised.
        """
        config = self.client.config
        explicit = receiver_ss58 if receiver_ss58 is not None else config.service_hotkey
        if explicit is not None:
            if not isinstance(explicit, str) or not is_valid_ss58(explicit.strip()):
                raise ConfigurationError(
                    f"receiver {explicit!r} is not a valid Bittensor ss58 address",
                    config_key="service_hotkey",
                )
            receiver = explicit.strip()
        else:
            receiver = DEFAULT_SERVICE_HOTKEY
        custom_document_url = (
            config.service_document_url != DEFAULT_SERVICE_DOCUMENT_URL
        )
        needs_document = (
            self._document is not None
            or custom_document_url
            or config.service_hotkey is not None
            or (explicit is not None and receiver != DEFAULT_SERVICE_HOTKEY)
        )
        if needs_document:
            document = self._document_for()
            document.require_publisher(
                receiver, netuid=self._publisher_netuid(receiver, netuid)
            )
        return receiver

    def resolve_receiver(
        self,
        document: Optional[ServiceDocument] = None,
        *,
        service_hotkey: Optional[str] = None,
        netuid: Optional[int] = None,
    ) -> str:
        """Resolve the btauth/1 receiver and validate it against publishers.

        The receiver is the configured ``service_hotkey`` (or the explicit
        argument), otherwise Targon's pinned ``5ERJ…rsJ8``. When a document is
        supplied the receiver must appear in its ``publishers`` (matching
        ``netuid`` when given), otherwise ``ServiceDocumentError`` is raised.
        Without a document, ``signing_receiver`` applies the fetch/validation
        rules for the client configuration.
        """
        if document is None:
            return self.signing_receiver(service_hotkey, netuid=netuid)
        explicit = service_hotkey or self.client.config.service_hotkey
        if explicit is not None:
            if not isinstance(explicit, str) or not is_valid_ss58(explicit.strip()):
                raise ConfigurationError(
                    f"service_hotkey {explicit!r} is not a valid Bittensor "
                    "ss58 address",
                    config_key="service_hotkey",
                )
            receiver = explicit.strip()
        else:
            receiver = DEFAULT_SERVICE_HOTKEY
        document.require_publisher(
            receiver, netuid=self._publisher_netuid(receiver, netuid)
        )
        return receiver

    def balance(
        self,
        hotkey: Optional[str] = None,
        *,
        signed: Optional[bool] = None,
        service_hotkey: Optional[str] = None,
        balance_url: Optional[str] = None,
    ) -> GammaBalance:
        """Read a hotkey's gamma balance from the service's balance URL."""
        config = self.client.config
        signer = config.signer
        resolved_hotkey = (
            hotkey
            or config.hotkey
            or (signer.ss58_address if signer is not None else None)
        )
        if resolved_hotkey is None:
            raise ConfigurationError(
                "hotkey is required to read a balance; pass hotkey= or configure "
                "a signing key",
                config_key="hotkey",
            )
        if not is_valid_ss58(resolved_hotkey):
            raise ValidationError(
                f"hotkey {resolved_hotkey!r} is not a valid Bittensor ss58 address",
                field="hotkey",
                value=resolved_hotkey,
            )
        resolved_hotkey = resolved_hotkey.strip()

        document: Optional[ServiceDocument] = None
        url = balance_url or config.balance_url
        if url is None:
            document = self._document_for()
            url = document.balance_url
        if not url:
            raise ServiceDocumentError("service document has no gamma balance URL")
        url = self._absolute_url(url)
        validate_service_url(url, field_name="balance_url")
        url = _with_hotkey_query(url, resolved_hotkey)

        receiver = self.signing_receiver(service_hotkey)
        use_signed = config.sign_requests if signed is None else bool(signed)
        if use_signed:
            if signer is None:
                raise ConfigurationError(
                    "A signing hotkey is required for a signed balance request.",
                    config_key="signer",
                )
            if signer.ss58_address != resolved_hotkey:
                raise ConfigurationError(
                    "A signed balance request must query the signer's own "
                    f"hotkey ({signer.ss58_address})",
                    config_key="hotkey",
                )

        if use_signed:
            data = self._request(
                "GET",
                url,
                signed=True,
                receiver=receiver,
            )
        else:
            # Balance reads are public: never send the Targon bearer token to
            # a host named by a service document or balance_url override.
            data = self._request(
                "GET",
                url,
                signed=False,
                headers={"Authorization": None},
            )
        balance = GammaBalance.from_dict(data)
        if balance.hotkey is not None and balance.hotkey.strip() != resolved_hotkey:
            raise HydrationError(
                "balance response hotkey does not match the requested hotkey",
                object_type="GammaBalance",
            )
        return balance


__all__ = [
    "KNOWN_SERVICE_TYPES",
    "KNOWN_PAYMENT_TYPES",
    "BTAUTH_SIGNATURE",
    "validate_service_url",
    "ServicePublisher",
    "ServiceEntry",
    "PaymentMethod",
    "ServiceDocument",
    "GammaBalance",
    "GammaClient",
]
