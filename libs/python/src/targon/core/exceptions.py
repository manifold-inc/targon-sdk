from typing import Any, Dict, Optional


class TargonError(Exception):
    __slots__ = ("message", "details", "cause")

    def __init__(
        self,
        message: str,
        details: Optional[Dict[str, Any]] = None,
        cause: Optional[Exception] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}
        self.cause = cause
        if cause:
            self.__cause__ = cause

    def __str__(self) -> str:
        if self.details:
            details_str = ", ".join(f"{k}={v}" for k, v in self.details.items())
            return f"{self.message} ({details_str})"
        return self.message

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.message!r}, details={self.details!r})"


class APIError(TargonError):
    __slots__ = ("status_code", "response", "request_id")

    def __init__(
        self,
        status_code: int,
        message: str,
        response: Optional[Any] = None,
        request_id: Optional[str] = None,
        cause: Optional[Exception] = None,
    ) -> None:
        details: Dict[str, Any] = {"status_code": status_code}
        if request_id:
            details["request_id"] = request_id

        super().__init__(message, details, cause)
        self.status_code = status_code
        self.response = response
        self.request_id = request_id

    @property
    def reason(self) -> Optional[str]:
        if isinstance(self.response, dict):
            return self.response.get("reason")
        return None

    @property
    def is_client_error(self) -> bool:
        return 400 <= self.status_code < 500

    @property
    def is_server_error(self) -> bool:
        return 500 <= self.status_code < 600

    @property
    def is_retryable(self) -> bool:
        return self.is_server_error or self.status_code == 429

    @property
    def is_rate_limit(self) -> bool:
        return self.status_code == 429

    @property
    def is_not_found(self) -> bool:
        return self.status_code == 404

    @property
    def is_unauthorized(self) -> bool:
        return self.status_code == 401

    @property
    def is_forbidden(self) -> bool:
        return self.status_code == 403


class TargonAPIError(APIError):
    """Structured API error preserving the backend reason code."""

    __slots__ = ("workload_uid", "code")

    def __init__(
        self,
        status_code: int,
        message: str,
        reason: Optional[str] = None,
        workload_uid: Optional[str] = None,
        request_id: Optional[str] = None,
        cause: Optional[Exception] = None,
        code: Optional[str] = None,
    ) -> None:
        response = {"reason": reason} if reason else None
        super().__init__(status_code, message, response, request_id, cause)
        self.workload_uid = workload_uid
        self.code = code
        if workload_uid:
            self.details["workload_uid"] = workload_uid


class SandboxUnavailableError(TargonAPIError):
    __slots__ = ()


class SandboxStateError(TargonAPIError):
    __slots__ = ()


class SandboxTemplateError(TargonAPIError):
    __slots__ = ()


class TerminalLimitError(TargonAPIError):
    __slots__ = ()


class AccessTicketError(TargonAPIError):
    __slots__ = ()


class PayloadTooLargeError(TargonAPIError):
    __slots__ = ()


class GatewayError(TargonAPIError):
    __slots__ = ()


class InsufficientBalanceError(TargonAPIError):
    """HTTP 402 from a gamma-paid service (``{"error": "insufficient_balance"}``)."""

    __slots__ = ()


class BittensorAuthError(TargonAPIError):
    """HTTP 401 from a btauth/1 or bearer-authenticated endpoint.

    The backend ``reason`` (for example ``INVALID_SIGNATURE_HEADERS``,
    ``STALE_SIGNATURE`` or ``UNAUTHORIZED``) is preserved on the exception.
    """

    __slots__ = ()


def api_error(
    status_code: int,
    message: str,
    *,
    reason: Optional[str] = None,
    workload_uid: Optional[str] = None,
    request_id: Optional[str] = None,
    code: Optional[str] = None,
) -> APIError:
    """Create the most specific public exception for an API error envelope."""
    reason_code = reason or ""
    exception_type = TargonAPIError
    if status_code == 402:
        exception_type = InsufficientBalanceError
    elif status_code == 401:
        exception_type = BittensorAuthError
    elif status_code == 413 or reason_code == "WORKLOAD_SANDBOX_PAYLOAD_TOO_LARGE":
        exception_type = PayloadTooLargeError
    elif status_code == 429 or reason_code == "WORKLOAD_SANDBOX_SESSION_LIMIT":
        exception_type = TerminalLimitError
    elif reason_code.startswith("WORKLOAD_ACCESS_TICKET_"):
        exception_type = AccessTicketError
    elif status_code == 502:
        exception_type = GatewayError
    elif status_code == 503 or reason_code in {
        "WORKLOAD_SANDBOX_UNAVAILABLE",
        "WORKLOAD_SANDBOX_NO_CAPACITY",
        "WORKLOAD_SANDBOX_NO_HOST_PORTS",
    }:
        exception_type = SandboxUnavailableError
    elif "TEMPLATE" in reason_code or reason_code.startswith("SANDBOX_TEMPLATE_"):
        exception_type = SandboxTemplateError
    elif reason_code in {
        "WORKLOAD_SANDBOX_INVALID_STATE",
        "WORKLOAD_SANDBOX_NOT_DEPLOYED",
        "WORKLOAD_SANDBOX_NOT_RUNNING",
        "WORKLOAD_SANDBOX_PARENT_NOT_DEPLOYED",
        "WORKLOAD_SANDBOX_PARENT_INVALID_STATE",
        "WORKLOAD_SANDBOX_CREATE_CONFLICT",
    }:
        exception_type = SandboxStateError
    if exception_type is InsufficientBalanceError and code is None:
        code = "insufficient_balance"
    return exception_type(
        status_code,
        message,
        reason=reason,
        workload_uid=workload_uid,
        request_id=request_id,
        code=code,
    )


class ValidationError(TargonError):
    __slots__ = ("field", "value")

    def __init__(
        self,
        message: str,
        field: Optional[str] = None,
        value: Optional[Any] = None,
    ) -> None:
        details: Dict[str, Any] = {}
        if field:
            details["field"] = field
        if value is not None:
            details["value"] = repr(value)

        super().__init__(message, details)
        self.field = field
        self.value = value


class HydrationError(TargonError):
    __slots__ = ("object_type",)

    def __init__(
        self,
        message: str,
        object_type: Optional[str] = None,
    ) -> None:
        details: Dict[str, Any] = {}
        if object_type:
            details["object_type"] = object_type

        super().__init__(message, details)
        self.object_type = object_type


class SignerError(TargonError):
    """A signing hotkey could not be loaded or used."""


class HotkeyLoadError(SignerError):
    """A wallet/keyfile could not be read or failed its ss58 address check."""


class UnsupportedCryptoTypeError(SignerError):
    """The key uses a scheme this SDK does not support for btauth/1 signing."""


class ServiceDocumentError(TargonError):
    """A service document is malformed or unusable for gamma payments."""


class ConfigurationError(TargonError):
    __slots__ = ("config_key",)

    def __init__(
        self,
        message: str,
        config_key: Optional[str] = None,
    ) -> None:
        details: Dict[str, Any] = {}
        if config_key:
            details["config_key"] = config_key

        super().__init__(message, details)
        self.config_key = config_key


class ResourceNotFoundError(APIError):
    __slots__ = ("resource_type", "resource_id")

    def __init__(
        self,
        resource_type: str,
        resource_id: Optional[str] = None,
        message: Optional[str] = None,
    ) -> None:
        if message is None:
            message = (
                f"{resource_type} '{resource_id}' not found"
                if resource_id
                else f"{resource_type} not found"
            )

        super().__init__(404, message)
        self.resource_type = resource_type
        self.resource_id = resource_id


class RateLimitError(APIError):
    __slots__ = ("retry_after",)

    def __init__(
        self,
        message: str,
        retry_after: Optional[int] = None,
    ) -> None:
        super().__init__(429, message)
        self.retry_after = retry_after
        if retry_after:
            self.details["retry_after"] = retry_after


class AuthenticationError(APIError):
    __slots__ = ()

    def __init__(self, message: Optional[str] = None) -> None:
        if message is None:
            message = (
                "Authentication failed. Check your API key is valid. "
                "Set TARGON_API_KEY environment variable or pass api_key to Client()."
            )
        super().__init__(401, message)


class AuthorizationError(APIError):
    __slots__ = ("resource",)

    def __init__(
        self,
        message: Optional[str] = None,
        resource: Optional[str] = None,
    ) -> None:
        if message is None:
            message = (
                f"Permission denied for resource: {resource}"
                if resource
                else "Permission denied"
            )
        super().__init__(403, message)
        self.resource = resource


class TimeoutError(TargonError):
    __slots__ = ("timeout",)

    def __init__(
        self,
        message: str,
        timeout: Optional[float] = None,
    ) -> None:
        details: Dict[str, Any] = {}
        if timeout:
            details["timeout"] = timeout

        super().__init__(message, details)
        self.timeout = timeout

    @property
    def is_retryable(self) -> bool:
        return True


class NetworkError(TargonError):
    __slots__ = ()

    def __init__(
        self,
        message: str,
        cause: Optional[Exception] = None,
    ) -> None:
        super().__init__(message, cause=cause)

    @property
    def is_retryable(self) -> bool:
        return True


__all__ = [
    "TargonError",
    "APIError",
    "TargonAPIError",
    "SandboxUnavailableError",
    "SandboxStateError",
    "SandboxTemplateError",
    "TerminalLimitError",
    "AccessTicketError",
    "PayloadTooLargeError",
    "GatewayError",
    "InsufficientBalanceError",
    "BittensorAuthError",
    "SignerError",
    "HotkeyLoadError",
    "UnsupportedCryptoTypeError",
    "ServiceDocumentError",
    "api_error",
    "ValidationError",
    "HydrationError",
    "ConfigurationError",
    "ResourceNotFoundError",
    "RateLimitError",
    "AuthenticationError",
    "AuthorizationError",
    "TimeoutError",
    "NetworkError",
]
