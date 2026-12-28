import json
import time
from typing import TYPE_CHECKING, Any, Optional

import requests

from targon.btauth import HEADER_NAMES, sign_request
from targon.core.exceptions import (
    ConfigurationError,
    ValidationError,
    api_error,
)

if TYPE_CHECKING:
    from targon.client.client import Client

IDEMPOTENT_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
RETRYABLE_SIGNED_STATUSES = frozenset({429, 500, 502, 503, 504})


def _is_absolute_url(value: str) -> bool:
    return value.startswith("http://") or value.startswith("https://")


def _signed_backoff(attempt: int) -> None:
    # Mirror urllib3's Retry backoff: no delay before the first retry.
    if attempt > 1:
        time.sleep(min(0.5 * (2 ** (attempt - 2)), 4.0))


class BaseHTTPClient:
    """Synchronous base client wrapping a shared ``requests.Session``."""

    def __init__(self, client: "Client") -> None:
        self.client = client
        self.session = client.session
        self.base_url = client.config.base_url.rstrip("/")

    @classmethod
    def from_env(cls) -> "BaseHTTPClient":
        from targon.client.client import Client

        client = Client.from_env()
        return cls(client)

    def _request(
        self,
        method: str,
        path: str,
        *,
        signed: Optional[bool] = None,
        receiver: Optional[str] = None,
        nonce_ns: Optional[int] = None,
        retry: Optional[bool] = None,
        **kwargs: Any,
    ):
        workload_uid = kwargs.pop("_workload_uid", None)
        if signed is None:
            signed = self.client.config.sign_requests
        url = path if _is_absolute_url(path) else f"{self.base_url}{path}"
        if signed:
            return self._request_signed(
                method,
                url,
                receiver=receiver,
                nonce_ns=nonce_ns,
                retry=retry,
                workload_uid=workload_uid,
                **kwargs,
            )
        kwargs.setdefault("timeout", self.client.config.timeout)
        kwargs.setdefault("verify", self.client.config.verify_ssl)
        session = (
            self.session if retry is not False else self.client.sandbox_no_retry_session
        )
        res = session.request(method, url, **kwargs)
        return self._handle_response(res, workload_uid=workload_uid)

    def _request_signed(
        self,
        method: str,
        url: str,
        *,
        receiver: Optional[str] = None,
        nonce_ns: Optional[int] = None,
        retry: Optional[bool] = None,
        workload_uid: Any = None,
        **kwargs: Any,
    ):
        config = self.client.config
        signer = config.signer
        if signer is None:
            raise ConfigurationError(
                "A signing hotkey is required for signed requests. Pass signer=, "
                "wallet=, wallet_name=, uri=, mnemonic= or seed= to Client().",
                config_key="signer",
            )
        timeout = kwargs.pop("timeout", None) or config.timeout
        verify = kwargs.pop("verify", config.verify_ssl)
        headers = kwargs.pop("headers", None)
        params = kwargs.pop("params", None)
        json_body = kwargs.pop("json", None)
        data = kwargs.pop("data", None)
        if kwargs:
            unsupported = ", ".join(sorted(kwargs))
            raise ValidationError(
                f"Unsupported arguments for a signed request: {unsupported}"
            )
        if data is not None and not isinstance(data, (bytes, bytearray, str)):
            raise ValidationError(
                "Signed requests require an in-memory bytes or str body; "
                "streams, files and multipart bodies cannot be signed"
            )
        if isinstance(data, str):
            data = data.encode("utf-8")
        if json_body is not None and data is not None:
            raise ValidationError("Pass either json or data, not both")

        resolved_receiver = self.client.gamma.signing_receiver(receiver_ss58=receiver)
        method_upper = method.upper()
        retry_allowed = (
            method_upper in IDEMPOTENT_METHODS if retry is None else bool(retry)
        )
        max_attempts = (config.max_retries + 1) if retry_allowed else 1

        attempt = 0
        while True:
            attempt += 1
            request = requests.Request(
                method_upper,
                url,
                headers=dict(headers) if headers else None,
                params=params,
                json=json_body,
                data=data,
            )
            prepared = self.client.signed_session.prepare_request(request)
            prepared.headers.pop("Authorization", None)
            for header in HEADER_NAMES:
                prepared.headers.pop(header, None)
            body = prepared.body
            if body is None:
                raw_body = b""
            elif isinstance(body, (bytes, bytearray)):
                raw_body = bytes(body)
            elif isinstance(body, str):
                raw_body = body.encode("utf-8")
            else:
                raise ValidationError(
                    "Signed requests require an in-memory bytes or str body; "
                    f"got {type(body).__name__}"
                )
            auth_headers = sign_request(
                signer,
                method=prepared.method,
                path=prepared.path_url,
                body=raw_body,
                receiver_ss58=resolved_receiver,
                nonce_ns=nonce_ns if attempt == 1 else None,
            )
            prepared.headers.update(auth_headers)
            session = self.client.signed_session
            # Session.send() skips merge_environment_settings(), unlike
            # Session.request(); apply proxy/CA environment settings explicitly.
            settings = session.merge_environment_settings(
                prepared.url, {}, None, verify, None
            )
            try:
                res = session.send(
                    prepared,
                    timeout=timeout,
                    verify=settings["verify"],
                    proxies=settings["proxies"],
                    cert=settings["cert"],
                    allow_redirects=False,
                )
            except (requests.Timeout, requests.ConnectionError):
                if retry_allowed and attempt < max_attempts:
                    _signed_backoff(attempt)
                    continue
                raise
            if 300 <= res.status_code < 400:
                raise api_error(
                    res.status_code,
                    "Redirects are not followed for signed requests",
                    reason="REDIRECT_NOT_ALLOWED",
                    request_id=res.headers.get("X-Request-ID"),
                )
            if res.status_code in RETRYABLE_SIGNED_STATUSES and attempt < max_attempts:
                _signed_backoff(attempt)
                continue
            return self._handle_response(res, workload_uid=workload_uid)

    def _get(self, path: str, **kwargs: Any):
        return self._request("GET", path, **kwargs)

    def _post(self, path: str, **kwargs: Any):
        return self._request("POST", path, **kwargs)

    def _put(self, path: str, **kwargs: Any):
        return self._request("PUT", path, **kwargs)

    def _patch(self, path: str, **kwargs: Any):
        return self._request("PATCH", path, **kwargs)

    def _delete(self, path: str, **kwargs: Any):
        return self._request("DELETE", path, **kwargs)

    def _handle_response(self, res: requests.Response, *, workload_uid: Any = None):
        if res.status_code >= 400:
            text = res.text
            message = text
            reason = None
            code = None
            try:
                body = json.loads(text)
                if isinstance(body, dict):
                    message = body.get("error", text)
                    reason = body.get("reason")
                    if isinstance(message, str):
                        code = message
            except (json.JSONDecodeError, ValueError):
                pass
            raise api_error(
                res.status_code,
                message,
                reason=reason,
                workload_uid=workload_uid,
                request_id=res.headers.get("X-Request-ID"),
                code=code,
            )

        content_type = res.headers.get("Content-Type", "")
        if "application/json" in content_type:
            try:
                return res.json()
            except (ValueError, json.JSONDecodeError):
                return res.text
        return res.text
