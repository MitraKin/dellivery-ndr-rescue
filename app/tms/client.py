"""HTTP client for the TMS, with retries and a rate limiter."""

import random
from collections.abc import Callable
from datetime import date, datetime

import httpx

from app.clock import Clock
from app.tms.limiter import RateLimiter
from app.tms.schemas import NdrEvent, NdrPage, PincodeInfo, Shipment


class TmsClient:
    """Talks to the TMS for one API key. The only code that makes TMS requests."""

    def __init__(
        self,
        *,
        account_id: int,
        api_key: str,
        base_url: str,
        limiter: RateLimiter,
        clock: Clock,
        transport: httpx.BaseTransport | None = None,
        timeout_seconds: float = 10,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        self._account_id = account_id
        self._api_key = api_key
        self._base_url = base_url
        self._limiter = limiter
        self._clock = clock
        self._transport = transport
        self._timeout_seconds = timeout_seconds
        self._jitter = jitter

    def list_ndrs(self, *, status: str = "open", page: int = 1, deadline: datetime | None = None) -> NdrPage:
        raise NotImplementedError

    def get_ndr(self, awb: str, *, deadline: datetime | None = None) -> NdrEvent | None:
        raise NotImplementedError

    def get_shipment(self, awb: str, *, deadline: datetime | None = None) -> Shipment:
        raise NotImplementedError

    def check_pincode(self, pincode: str, *, deadline: datetime | None = None) -> PincodeInfo:
        raise NotImplementedError

    def reattempt(
        self, awb: str, date: date, slot: str, *, idempotency_key: str, deadline: datetime | None = None
    ) -> Shipment:
        raise NotImplementedError

    def update_address(
        self,
        awb: str,
        *,
        line1: str,
        landmark: str,
        city: str,
        pincode: str,
        idempotency_key: str,
        deadline: datetime | None = None,
    ) -> Shipment:
        raise NotImplementedError

    def switch_to_prepaid(self, awb: str, *, idempotency_key: str, deadline: datetime | None = None) -> Shipment:
        raise NotImplementedError

    def confirm_rto(self, awb: str, reason: str, *, idempotency_key: str, deadline: datetime | None = None) -> Shipment:
        raise NotImplementedError

    def opt_out(self, awb: str, *, idempotency_key: str, deadline: datetime | None = None) -> Shipment:
        raise NotImplementedError
