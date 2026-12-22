"""In-memory fake TMS for tests."""

from enum import Enum, auto

import httpx

from app.clock import Clock


class Fault(Enum):
    """Ways the fake TMS can misbehave on purpose."""

    LOST_RESPONSE = auto()
    ERROR_AFTER = auto()
    BAD_JSON = auto()
    ERROR_BEFORE = auto()
    CONNECT_ERROR = auto()
    RATE_LIMITED = auto()
    SLOW = auto()


class FakeTms:
    """In-memory copy of the TMS sandbox behaviour, served through an httpx mock transport."""

    def __init__(self, clock: Clock, rate_limit: int = 30, window_seconds: int = 60) -> None:
        self._clock = clock
        self._rate_limit = rate_limit
        self._window_seconds = window_seconds
        self.api_key = "tms-test-key-00000000"
        self.extra_keys: set[str] = set()
        self.unserviceable: set[str] = set()
        self.shipments: dict[str, dict] = {}
        self.requests: list[httpx.Request] = []

    def transport(self) -> httpx.BaseTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        raise NotImplementedError

    def add_ndr(self, **changes: object) -> dict:
        raise NotImplementedError

    def bookings(self, awb: str) -> list[str]:
        raise NotImplementedError

    def fail_next(self, fault: Fault, times: int = 1, retry_after: int | None = 2) -> None:
        raise NotImplementedError

    def fail_randomly(self, rate: float, seed: int) -> None:
        raise NotImplementedError

    def fail_path(self, prefix: str, fault: Fault) -> None:
        raise NotImplementedError

    def fail_after(self, count: int, fault: Fault) -> None:
        raise NotImplementedError

    def clear_faults(self) -> None:
        raise NotImplementedError

    def override_next_reply(self, changes: dict) -> None:
        raise NotImplementedError

    def break_event(self, ndr_id: str, field: str) -> None:
        raise NotImplementedError
