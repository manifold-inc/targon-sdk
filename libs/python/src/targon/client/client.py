from typing import Any, Dict, Optional, Union

import requests
from requests.adapters import HTTPAdapter, Retry

from targon.btauth import sign_request
from targon.client.bare_metal import BareMetalClient
from targon.client.constants import (
    DEFAULT_BASE_URL,
    DEFAULT_SERVICE_HOTKEY,
)
from targon.client.inventory import InventoryClient
from targon.client.projects import ProjectClient
from targon.client.sandbox import SandboxesClient
from targon.client.ssh_key import SshKeyClient
from targon.client.vm import VMClient
from targon.client.workload import WorkloadClient
from targon.core.auth import get_api_key
from targon.core.config import Config
from targon.core.exceptions import ConfigurationError
from targon.core.ss58 import is_valid_ss58


def _no_auth_headers(config: Config) -> Dict[str, str]:
    return {
        key: value
        for key, value in config.headers.items()
        if key.lower() != "authorization"
    }


class Client:
    """Targon SDK Client.

    Handles authentication and configuration, and exposes the various service
    clients lazily.

    Authentication is either a bearer ``api_key`` (existing default) or a
    Bittensor hotkey signer (``signer``, ``wallet``, ``wallet_name`` +
    ``hotkey_name``, ``uri``, ``mnemonic`` or ``seed``) for ``btauth/1``
    signed requests. Set ``sign_requests=True`` (or pass ``signed=True`` per
    call) to sign requests with the hotkey; signed requests omit the
    ``Authorization`` header and never use the retrying session.

    Attributes:
        config (Config): Configuration including API key, timeout, retries, etc.
    """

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
        sign_requests: bool = False,
        network: Optional[str] = None,
        wallet_path: Optional[str] = None,
    ) -> None:
        self.config = Config(
            api_key=api_key,
            org=org,
            profile=profile,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
            verify_ssl=verify_ssl,
            user_agent=user_agent,
            signer=signer,
            wallet=wallet,
            wallet_name=wallet_name,
            hotkey_name=hotkey_name,
            mnemonic=mnemonic,
            mnemonic_passphrase=mnemonic_passphrase,
            uri=uri,
            seed=seed,
            scheme=scheme,
            hotkey=hotkey,
            service_hotkey=service_hotkey,
            receiver=receiver,
            service_document_url=service_document_url,
            balance_url=balance_url,
            sign_requests=sign_requests,
            network=network,
            wallet_path=wallet_path,
        )
        self.session = self._init_session()
        self.sandbox_no_retry_session = self._init_no_retry_session(
            headers=self.config.headers
        )
        # Signed requests must never be resent by the transport layer (urllib3
        # would reuse the same signature/nonce and the server rejects replays).
        self.signed_session = self._init_no_retry_session(
            headers=_no_auth_headers(self.config)
        )
        self._owns_session = True
        self._init_lazy_clients()

    def _init_lazy_clients(self) -> None:
        self._inventory: Optional[InventoryClient] = None
        self._workload: Optional[WorkloadClient] = None
        self._ssh_key: Optional[SshKeyClient] = None
        self._project: Optional[ProjectClient] = None
        self._sandboxes: Optional[SandboxesClient] = None
        self._vms: Optional[VMClient] = None
        self._bare_metal: Optional[BareMetalClient] = None
        self._orgs: Optional[Any] = None
        self._members: Optional[Any] = None
        self._api_tokens: Optional[Any] = None
        self._service_tokens: Optional[Any] = None
        self._wallet: Optional[Any] = None
        self._credits: Optional[Any] = None
        self._gamma: Optional[Any] = None

    def _init_session(self) -> requests.Session:
        session = requests.Session()
        session.headers.update(self.config.headers)

        retries = Retry(
            total=self.config.max_retries,
            backoff_factor=0.5,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        )

        adapter = HTTPAdapter(max_retries=retries, pool_connections=10, pool_maxsize=20)
        session.mount("http://", adapter)
        session.mount("https://", adapter)

        session.verify = self.config.verify_ssl

        return session

    def _init_no_retry_session(self, headers: Dict[str, str]) -> requests.Session:
        session = requests.Session()
        session.headers.update(headers)
        adapter = HTTPAdapter(max_retries=0, pool_connections=10, pool_maxsize=20)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        session.verify = self.config.verify_ssl
        return session

    def _init_sandbox_no_retry_session(self) -> requests.Session:
        """Build the transport used only for non-idempotent sandbox calls."""
        return self._init_no_retry_session(self.config.headers)

    @property
    def signer(self) -> Optional[Any]:
        return self.config.signer

    @property
    def inventory(self) -> InventoryClient:
        if self._inventory is None:
            self._inventory = InventoryClient(self)
        return self._inventory

    @property
    def workload(self) -> WorkloadClient:
        if self._workload is None:
            self._workload = WorkloadClient(self)
        return self._workload

    @property
    def ssh_key(self) -> SshKeyClient:
        if self._ssh_key is None:
            self._ssh_key = SshKeyClient(self)
        return self._ssh_key

    @property
    def org(self) -> Optional[str]:
        return self.config.org

    @property
    def project(self) -> ProjectClient:
        if self._project is None:
            self._project = ProjectClient(self)
        return self._project

    @property
    def sandboxes(self) -> SandboxesClient:
        if self._sandboxes is None:
            self._sandboxes = SandboxesClient(self)
        return self._sandboxes

    @property
    def vms(self) -> VMClient:
        if self._vms is None:
            self._vms = VMClient(self)
        return self._vms

    @property
    def bare_metal(self) -> BareMetalClient:
        if self._bare_metal is None:
            self._bare_metal = BareMetalClient(self)
        return self._bare_metal

    @property
    def orgs(self) -> Any:
        if self._orgs is None:
            from targon.client.org import OrgClient

            self._orgs = OrgClient(self)
        return self._orgs

    @property
    def members(self) -> Any:
        if self._members is None:
            from targon.client.member import MemberClient

            self._members = MemberClient(self)
        return self._members

    @property
    def api_tokens(self) -> Any:
        if self._api_tokens is None:
            from targon.client.token import ApiTokenClient

            self._api_tokens = ApiTokenClient(self)
        return self._api_tokens

    @property
    def service_tokens(self) -> Any:
        if self._service_tokens is None:
            from targon.client.token import ServiceTokenClient

            self._service_tokens = ServiceTokenClient(self)
        return self._service_tokens

    @property
    def wallet(self) -> Any:
        if self._wallet is None:
            from targon.client.org import WalletClient

            self._wallet = WalletClient(self)
        return self._wallet

    @property
    def credits(self) -> Any:
        if self._credits is None:
            from targon.client.org import CreditsClient

            self._credits = CreditsClient(self)
        return self._credits

    @property
    def gamma(self) -> Any:
        if self._gamma is None:
            from targon.client.gamma import GammaClient

            self._gamma = GammaClient(self)
        return self._gamma

    def signed_headers(
        self,
        method: str,
        path: str,
        *,
        body: Union[bytes, bytearray, str] = b"",
        receiver_ss58: Optional[str] = None,
        nonce_ns: Optional[int] = None,
    ) -> Dict[str, str]:
        """Build ``btauth/1`` headers for a request target and raw body.

        ``path`` must be the exact request target (path plus query, as sent).
        The receiver defaults to the configured service hotkey, then to
        Targon's default service hotkey.
        """
        if self.config.signer is None:
            raise ConfigurationError(
                "A signing hotkey is required to build signed headers. Pass "
                "signer=, wallet=, wallet_name=, uri=, mnemonic= or seed= to Client().",
                config_key="signer",
            )
        resolved_receiver = (
            receiver_ss58 or self.config.service_hotkey or DEFAULT_SERVICE_HOTKEY
        )
        if not is_valid_ss58(resolved_receiver):
            raise ConfigurationError(
                f"receiver {resolved_receiver!r} is not a valid Bittensor ss58 address",
                config_key="service_hotkey",
            )
        return sign_request(
            self.config.signer,
            method=method,
            path=path,
            body=body,
            receiver_ss58=resolved_receiver,
            nonce_ns=nonce_ns,
        )

    def request_signed(
        self,
        method: str,
        path_or_url: str,
        *,
        json: Any = None,
        data: Optional[Union[bytes, str]] = None,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        receiver_ss58: Optional[str] = None,
        nonce_ns: Optional[int] = None,
        retry: Optional[bool] = None,
        timeout: Optional[int] = None,
    ) -> Any:
        """Send one ``btauth/1``-signed request and return the parsed body.

        ``path_or_url`` may be a path relative to ``base_url`` or an absolute
        URL. Retries re-sign with a fresh nonce and are limited to idempotent
        methods unless ``retry=True``; 401/402/403 are never retried.
        """
        from targon.core.objects import BaseHTTPClient

        return BaseHTTPClient(self)._request(
            method,
            path_or_url,
            signed=True,
            receiver=receiver_ss58,
            nonce_ns=nonce_ns,
            retry=retry,
            json=json,
            data=data,
            params=params,
            headers=headers,
            timeout=timeout,
        )

    @classmethod
    def from_env(
        cls,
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
        sign_requests: bool = False,
        network: Optional[str] = None,
        wallet_path: Optional[str] = None,
    ) -> "Client":
        api_key = get_api_key(profile)
        signer_sources = (
            signer,
            wallet,
            wallet_name,
            uri,
            mnemonic,
            seed,
        )
        if (
            not api_key
            and all(source is None for source in signer_sources)
            and hotkey is None
        ):
            from targon.core.auth import get_hotkey

            if get_hotkey() is None:
                raise ConfigurationError(
                    "API key is required. Set TARGON_API_KEY or authenticate the "
                    "selected profile with `targon login`.",
                    config_key="api_key",
                )

        return cls(
            api_key=api_key,
            org=org,
            profile=profile,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
            verify_ssl=verify_ssl,
            user_agent=user_agent,
            signer=signer,
            wallet=wallet,
            wallet_name=wallet_name,
            hotkey_name=hotkey_name,
            mnemonic=mnemonic,
            mnemonic_passphrase=mnemonic_passphrase,
            uri=uri,
            seed=seed,
            scheme=scheme,
            hotkey=hotkey,
            service_hotkey=service_hotkey,
            receiver=receiver,
            service_document_url=service_document_url,
            balance_url=balance_url,
            sign_requests=sign_requests,
            network=network,
            wallet_path=wallet_path,
        )

    def require_org(self) -> str:
        return self.config.require_org()

    def for_org(self, slug: str) -> "Client":
        if not isinstance(slug, str) or not slug.strip():
            raise ConfigurationError(
                "Organization slug must be a non-empty string.",
                config_key="org",
            )

        scoped = object.__new__(type(self))
        scoped.config = self.config.clone(org=slug)
        scoped.session = self.session
        scoped.sandbox_no_retry_session = self.sandbox_no_retry_session
        scoped.signed_session = self.signed_session
        scoped._owns_session = False
        scoped._init_lazy_clients()
        return scoped

    def close(self) -> None:
        if self._owns_session:
            self.session.close()
            self.sandbox_no_retry_session.close()
            self.signed_session.close()

    def __enter__(self) -> "Client":
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
