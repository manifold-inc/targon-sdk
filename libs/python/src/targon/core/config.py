from typing import Any, Dict, Optional, Union

from targon.client.constants import (
    DEFAULT_BASE_URL,
    DEFAULT_SERVICE_DOCUMENT_URL,
)
from targon.core.auth import (
    get_api_key,
    get_balance_url,
    get_hotkey,
    get_org,
    get_profile,
    get_service_document_url,
    get_service_hotkey,
)
from targon.core.exceptions import ConfigurationError
from targon.core.signers import HotkeySigner, load_signer
from targon.core.ss58 import is_valid_ss58
from targon.version import __version__


def _resolve_ss58(
    value: Optional[str], *, config_key: str, label: str
) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(
            f"{label} must be a non-empty ss58 string", config_key=config_key
        )
    stripped = value.strip()
    if not is_valid_ss58(stripped):
        raise ConfigurationError(
            f"{label} {value!r} is not a valid Bittensor ss58 address",
            config_key=config_key,
        )
    return stripped


class Config:
    api_key: Optional[str]
    org: Optional[str]
    profile: str
    base_url: str
    timeout: int
    max_retries: int
    verify_ssl: bool
    version: str
    user_agent: str
    headers: Dict[str, str]
    signer: Optional[HotkeySigner]
    hotkey: Optional[str]
    service_hotkey: Optional[str]
    service_document_url: str
    balance_url: Optional[str]
    sign_requests: bool
    network: Optional[str]

    def __init__(
        self,
        api_key: Optional[str] = None,
        org: Optional[str] = None,
        profile: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: int = 30,
        max_retries: int = 3,
        verify_ssl: bool = True,
        user_agent: Optional[str] = None,
        *,
        signer: Optional[Any] = None,
        wallet: Optional[Any] = None,
        wallet_name: Optional[str] = None,
        hotkey_name: Optional[str] = None,
        mnemonic: Optional[str] = None,
        mnemonic_passphrase: str = "",
        uri: Optional[str] = None,
        seed: Optional[Union[bytes, bytearray, str]] = None,
        scheme: str = "sr25519",
        hotkey: Optional[str] = None,
        service_hotkey: Optional[str] = None,
        receiver: Optional[str] = None,
        service_document_url: Optional[str] = None,
        balance_url: Optional[str] = None,
        sign_requests: Optional[bool] = None,
        network: Optional[str] = None,
        wallet_path: Optional[str] = None,
    ) -> None:
        resolved_profile = get_profile(profile)
        resolved_signer = load_signer(
            signer=signer,
            wallet=wallet,
            wallet_name=wallet_name,
            hotkey_name=hotkey_name,
            mnemonic=mnemonic,
            mnemonic_passphrase=mnemonic_passphrase,
            uri=uri,
            seed=seed,
            scheme=scheme,
            wallet_path=wallet_path,
        )
        resolved_hotkey = _resolve_ss58(
            hotkey if hotkey is not None else get_hotkey(),
            config_key="hotkey",
            label="hotkey",
        )
        if resolved_signer is not None:
            signer_address = resolved_signer.ss58_address
            if resolved_hotkey is not None and resolved_hotkey != signer_address:
                raise ConfigurationError(
                    "hotkey does not match the signing key's derived ss58 "
                    f"address ({signer_address})",
                    config_key="hotkey",
                )
            if resolved_hotkey is None:
                resolved_hotkey = signer_address

        resolved_key = (
            api_key.strip()
            if isinstance(api_key, str) and api_key.strip()
            else get_api_key(resolved_profile)
        )
        if (
            not resolved_key
            or not isinstance(resolved_key, str)
            or not resolved_key.strip()
        ):
            resolved_key = None
        if resolved_key is None and resolved_signer is None and resolved_hotkey is None:
            raise ConfigurationError(
                "API key is required. Provide it via the 'api_key' parameter or "
                "set the TARGON_API_KEY environment variable.",
                config_key="api_key",
            )

        # Hotkey-only clients (signer or hotkey configured, no API key) sign
        # requests by default. When both an API key and a signer/hotkey are
        # configured, preserve explicit selection via sign_requests.
        if sign_requests is None:
            resolved_sign_requests = (
                resolved_signer is not None or resolved_hotkey is not None
            ) and resolved_key is None
        else:
            resolved_sign_requests = bool(sign_requests)

        if not base_url or not isinstance(base_url, str) or not base_url.strip():
            raise ConfigurationError(
                "base_url must be a non-empty string", config_key="base_url"
            )

        if timeout <= 0:
            raise ConfigurationError(
                "timeout must be greater than 0", config_key="timeout"
            )

        if max_retries < 0:
            raise ConfigurationError(
                "max_retries must be non-negative", config_key="max_retries"
            )

        if service_hotkey is not None and receiver is not None:
            left = _resolve_ss58(
                service_hotkey, config_key="service_hotkey", label="service_hotkey"
            )
            right = _resolve_ss58(receiver, config_key="receiver", label="receiver")
            if left != right:
                raise ConfigurationError(
                    "service_hotkey and receiver must agree when both are provided",
                    config_key="service_hotkey",
                )
        raw_service_hotkey = (
            service_hotkey
            if service_hotkey is not None
            else (receiver if receiver is not None else get_service_hotkey())
        )
        resolved_service_hotkey = _resolve_ss58(
            raw_service_hotkey,
            config_key="service_hotkey",
            label="service_hotkey",
        )

        raw_document_url = (
            service_document_url
            if service_document_url is not None
            else get_service_document_url()
        )
        if raw_document_url is None:
            resolved_document_url = DEFAULT_SERVICE_DOCUMENT_URL
        elif not isinstance(raw_document_url, str) or not raw_document_url.strip():
            raise ConfigurationError(
                "service_document_url must be a non-empty URL string",
                config_key="service_document_url",
            )
        else:
            resolved_document_url = raw_document_url.strip()

        raw_balance_url = balance_url if balance_url is not None else get_balance_url()
        if raw_balance_url is not None and (
            not isinstance(raw_balance_url, str) or not raw_balance_url.strip()
        ):
            raise ConfigurationError(
                "balance_url must be a non-empty URL string",
                config_key="balance_url",
            )
        resolved_balance_url = (
            raw_balance_url.strip() if isinstance(raw_balance_url, str) else None
        )

        resolved_org = get_org(org, resolved_profile)
        # Hotkey-only clients default their org slug to the signer ss58 as-is
        # (matching the CLI). Pending backend confirmation of slug casing.
        if resolved_org is None and resolved_signer is not None:
            if resolved_sign_requests or resolved_key is None:
                resolved_org = resolved_signer.ss58_address

        self.api_key = resolved_key.strip() if resolved_key else None
        self.profile = resolved_profile
        self.org = resolved_org
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.verify_ssl = verify_ssl
        self.version = __version__
        self.user_agent = (
            user_agent.strip() if user_agent else f"targon-sdk-python/{__version__}"
        )
        self.signer = resolved_signer
        self.hotkey = resolved_hotkey
        self.service_hotkey = resolved_service_hotkey
        self.service_document_url = resolved_document_url
        self.balance_url = resolved_balance_url
        self.sign_requests = resolved_sign_requests
        self.network = network

        self.headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": self.user_agent,
        }
        if self.api_key:
            self.headers["Authorization"] = f"Bearer {self.api_key}"

    def clone(self, **overrides: Any) -> "Config":
        """Copy this config with selected public attributes replaced."""
        fields: Dict[str, Any] = {
            "api_key": self.api_key,
            "org": self.org,
            "profile": self.profile,
            "base_url": self.base_url,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
            "verify_ssl": self.verify_ssl,
            "user_agent": self.user_agent,
            "signer": self.signer,
            "hotkey": self.hotkey,
            "service_hotkey": self.service_hotkey,
            "service_document_url": self.service_document_url,
            "balance_url": self.balance_url,
            "sign_requests": self.sign_requests,
            "network": self.network,
        }
        fields.update(overrides)
        return Config(**fields)

    def require_org(self) -> str:
        if self.org:
            return self.org
        raise ConfigurationError(
            "organization is required. Pass org='your-org' to Client(), set "
            "TARGON_ORG, or select one with `targon org use <slug>`.",
            config_key="org",
        )
