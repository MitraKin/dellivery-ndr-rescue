"""Error types raised by the TMS client."""

# The code of a 4xx reply that carries no TMS error code, so it may not be from the TMS itself.
UNKNOWN_CODE = "UNKNOWN"


class TmsError(Exception):
    """Base class for TMS errors."""


class TmsUnavailable(TmsError):
    """The TMS could not give a definite answer, so the result is unknown."""


class TmsAuthError(TmsError):
    """The TMS refused the key (401)."""


class TmsRejected(TmsError):
    """The TMS refused the request with a 4xx status (except 429)."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
