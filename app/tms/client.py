"""HTTP client for the TMS, with retries and a rate limiter.

Every request to the TMS goes through `TmsClient._send`, so the retry rules live in one place.
"""

import contextlib
import functools
import logging
import random
import re
from collections.abc import Callable
from datetime import date, datetime, timedelta
from urllib.parse import quote

import httpx
from pydantic import ValidationError

from app.clock import Clock
from app.tms.errors import UNKNOWN_CODE, TmsAuthError, TmsRejected, TmsUnavailable
from app.tms.limiter import Priority, RateLimiter
from app.tms.schemas import NdrEvent, NdrPage, PincodeInfo, Shipment

_log = logging.getLogger(__name__)

MAX_TRIES = 8
BACKOFF_SECONDS = (0.5, 1, 2, 4, 8)
JITTER_SHARE = 0.25
DEFAULT_RETRY_AFTER_SECONDS = 5
PAGE_SIZE = 50
IDEMPOTENCY_HEADER = "Idempotency-Key"
PINCODE_PATTERN = re.compile(r"[0-9]{6}")
WHOLE_SECONDS_PATTERN = re.compile(r"[0-9]+")


class _Retry(Exception):
    """One try failed in a way that is worth repeating. Never leaves this module."""

    def __init__(self, reason: str, *, block_seconds: int | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.block_seconds = block_seconds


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

    def __repr__(self) -> str:
        return f"TmsClient(account_id={self._account_id})"

    def list_ndrs(self, *, status: str = "open", page: int = 1, deadline: datetime | None = None) -> NdrPage:
        params: dict[str, str | int] = {"status": status, "page": page, "per_page": PAGE_SIZE}
        result = self._send(
            "GET", "/v1/ndr", priority=Priority.POLL, deadline=deadline, parse=_parse_page, params=params
        )
        if result.skipped:
            _log.warning("Skipped %d broken NDR events on page %d", result.skipped, page)
        return result

    def get_ndr(self, awb: str, *, deadline: datetime | None = None) -> NdrEvent | None:
        return self._send(
            "GET",
            "/v1/ndr",
            priority=Priority.LOOKUP,
            deadline=deadline,
            parse=functools.partial(_parse_one_ndr, awb),
            params={"awb": awb},
        )

    def get_shipment(self, awb: str, *, deadline: datetime | None = None) -> Shipment:
        return self._send(
            "GET", _shipment_path(awb), priority=Priority.LOOKUP, deadline=deadline, parse=_parse_shipment
        )

    def check_pincode(self, pincode: str, *, deadline: datetime | None = None) -> PincodeInfo:
        if PINCODE_PATTERN.fullmatch(pincode) is None:
            return PincodeInfo(pincode=pincode, valid=False, serviceable=False)
        return self._send(
            "GET", f"/v1/pincodes/{pincode}", priority=Priority.LOOKUP, deadline=deadline, parse=_parse_pincode
        )

    def reattempt(
        self, awb: str, date: date, slot: str, *, idempotency_key: str, deadline: datetime | None = None
    ) -> Shipment:
        body = {"date": date.isoformat(), "slot": slot}
        return self._write(awb, "reattempt", body, idempotency_key=idempotency_key, deadline=deadline)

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
        body = {"line1": line1, "landmark": landmark, "city": city, "pincode": pincode}
        return self._write(awb, "address", body, idempotency_key=idempotency_key, deadline=deadline)

    def switch_to_prepaid(self, awb: str, *, idempotency_key: str, deadline: datetime | None = None) -> Shipment:
        return self._write(awb, "payment-mode", {"mode": "prepaid"}, idempotency_key=idempotency_key, deadline=deadline)

    def confirm_rto(self, awb: str, reason: str, *, idempotency_key: str, deadline: datetime | None = None) -> Shipment:
        return self._write(awb, "rto", {"reason": reason}, idempotency_key=idempotency_key, deadline=deadline)

    def opt_out(self, awb: str, *, idempotency_key: str, deadline: datetime | None = None) -> Shipment:
        return self._write(awb, "opt-out", {}, idempotency_key=idempotency_key, deadline=deadline)

    def _write(
        self,
        awb: str,
        action: str,
        body: dict[str, object],
        *,
        idempotency_key: str,
        deadline: datetime | None,
    ) -> Shipment:
        """Every write goes through here, so none can be sent without a key."""
        if not idempotency_key:
            raise ValueError("Every TMS write needs an Idempotency-Key")
        return self._send(
            "POST",
            f"{_shipment_path(awb)}/{action}",
            priority=Priority.WRITE,
            deadline=deadline,
            parse=_parse_shipment,
            body=body,
            idempotency_key=idempotency_key,
        )

    def _send[T](
        self,
        method: str,
        path: str,
        *,
        priority: Priority,
        deadline: datetime | None,
        parse: Callable[[object], T],
        params: dict[str, str | int] | None = None,
        body: dict[str, object] | None = None,
        idempotency_key: str | None = None,
    ) -> T:
        """Send a request and retry it. Headers and body are built once, so a retry repeats them exactly."""
        url = self._base_url.rstrip("/") + path
        headers = {"Authorization": f"Bearer {self._api_key}"}
        if idempotency_key is not None:
            headers[IDEMPOTENCY_HEADER] = idempotency_key
        tries = 0
        while True:
            tries += 1
            self._limiter.acquire(self._account_id, priority, deadline)
            try:
                return self._attempt(method, url, params=params, body=body, headers=headers, parse=parse)
            except _Retry as retry:
                _log.warning("TMS %s try %d failed: %s", method, tries, retry.reason)
                self._pause(tries, retry, deadline)

    def _attempt[T](
        self,
        method: str,
        url: str,
        *,
        params: dict[str, str | int] | None,
        body: dict[str, object] | None,
        headers: dict[str, str],
        parse: Callable[[object], T],
    ) -> T:
        """One try. Returns the parsed reply, or raises _Retry, TmsAuthError or TmsRejected."""
        try:
            with httpx.Client(transport=self._transport, timeout=self._timeout_seconds) as http:
                response = http.request(method, url, params=params, json=body, headers=headers)
        except httpx.RequestError as error:
            raise _Retry(f"network error ({type(error).__name__})") from error
        return _read_reply(response, parse)

    def _pause(self, tries: int, retry: _Retry, deadline: datetime | None) -> None:
        """Wait before the next try. Raises TmsUnavailable when no tries or no time are left."""
        if deadline is None and tries >= MAX_TRIES:
            raise TmsUnavailable(f"The TMS did not answer after {tries} tries. The result is unknown")
        if retry.block_seconds is not None:
            self._limiter.block(self._account_id, seconds=retry.block_seconds)
            return
        wait = self._backoff_seconds(tries)
        if deadline is not None and self._clock.now() + timedelta(seconds=wait) > deadline:
            raise TmsUnavailable("The TMS did not answer before the deadline. The result is unknown")
        self._clock.sleep(wait)

    def _backoff_seconds(self, tries: int) -> float:
        base = BACKOFF_SECONDS[min(tries - 1, len(BACKOFF_SECONDS) - 1)]
        return base * (1 + JITTER_SHARE * self._jitter())


def _shipment_path(awb: str) -> str:
    return f"/v1/shipments/{quote(awb, safe='')}"


def _read_reply[T](response: httpx.Response, parse: Callable[[object], T]) -> T:
    """Turn one HTTP reply into a result, or into the right error."""
    status = response.status_code
    if status == 401:
        raise TmsAuthError("The TMS refused the API key")
    if status == 429:
        raise _Retry("rate limited", block_seconds=_retry_after_seconds(response))
    if status >= 500:
        raise _Retry(f"server error {status}")
    if status >= 400:
        raise _rejection(response)
    try:
        return parse(response.json())
    except ValueError:
        # A reply we cannot read is treated like a lost reply, so the same request is sent again.
        # "from None" keeps Pydantic's message, which can hold customer data, out of the traceback.
        raise _Retry("reply was not valid") from None


def _retry_after_seconds(response: httpx.Response) -> int:
    raw = response.headers.get("Retry-After", "")
    if WHOLE_SECONDS_PATTERN.fullmatch(raw) is None or int(raw) == 0:
        return DEFAULT_RETRY_AFTER_SECONDS
    return int(raw)


def _rejection(response: httpx.Response) -> TmsRejected:
    code, message = UNKNOWN_CODE, "The TMS refused the request"
    with contextlib.suppress(ValueError, KeyError, TypeError):
        error = response.json()["error"]
        code, message = str(error["code"]), str(error["message"])
    return TmsRejected(response.status_code, code, message)


def _as_dict(body: object) -> dict[str, object]:
    return body if isinstance(body, dict) else {}


def _data_items(body: object) -> list[object]:
    data = _as_dict(body).get("data")
    if not isinstance(data, list):
        raise ValueError("The reply has no data list")
    return data


def _valid_events(items: list[object]) -> tuple[list[NdrEvent], int]:
    """Keep the events that parse. Count the rest, so one broken event does not stop the page."""
    events: list[NdrEvent] = []
    skipped = 0
    for item in items:
        try:
            events.append(NdrEvent.model_validate(item))
        except ValidationError:
            skipped += 1
    return events, skipped


def _parse_page(body: object) -> NdrPage:
    events, skipped = _valid_events(_data_items(body))
    return NdrPage.model_validate({**_as_dict(body), "data": events, "skipped": skipped})


def _parse_one_ndr(awb: str, body: object) -> NdrEvent | None:
    """An empty list, or a first event for another shipment, means there is no such NDR.

    A blank awb makes the TMS return the first page of all open NDRs, so the awb must match exactly.
    """
    items = _data_items(body)
    if not items:
        return None
    if _as_dict(items[0]).get("awb") != awb:
        return None
    return NdrEvent.model_validate(items[0])


def _parse_shipment(body: object) -> Shipment:
    return Shipment.model_validate(body)


def _parse_pincode(body: object) -> PincodeInfo:
    return PincodeInfo.model_validate(body)
