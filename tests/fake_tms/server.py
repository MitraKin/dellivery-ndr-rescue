"""In-memory fake TMS for tests.

It copies the sandbox behaviour in plan.md section 5 and can fail on demand. Every request
is recorded, so tests can check what was sent, with which key, and when.
"""

import copy
import json
import math
import random
import re
import threading
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from enum import Enum, StrEnum, auto

import httpx

from app.clock import IST, Clock


class Fault(Enum):
    """Ways the fake TMS can misbehave on purpose."""

    LOST_RESPONSE = auto()
    ERROR_AFTER = auto()
    BAD_JSON = auto()
    ERROR_BEFORE = auto()
    CONNECT_ERROR = auto()
    RATE_LIMITED = auto()
    SLOW = auto()


class Status(StrEnum):
    """NDR states the TMS reports. Only NDR is still open."""

    NDR = "NDR"
    REATTEMPT_SCHEDULED = "REATTEMPT_SCHEDULED"
    RTO_CONFIRMED = "RTO_CONFIRMED"


class Slot(StrEnum):
    """The three delivery slots."""

    MORNING = "morning"
    AFTERNOON = "afternoon"
    EVENING = "evening"


@dataclass
class RequestRecord:
    """One request the fake TMS received. key is the Idempotency-Key header, or None.

    status is None when no reply was sent.
    """

    method: str
    path: str
    key: str | None
    body: object
    status: int | None
    at: datetime


DEFAULT_ADDRESS: dict[str, object] = {
    "line1": "Flat 4, Sample Lane",
    "landmark": None,
    "city": "Chennai",
    "pincode": "600001",
}
IDEMPOTENCY_HEADER = "Idempotency-Key"
PAGE_SIZE = 50
BOOKING_DAYS_AHEAD = 3
SUNDAY = 6
MIN_LINE1_LENGTH = 5
DEFAULT_RETRY_AFTER = 2
SLOW_SECONDS = 5
LOST_RESPONSE_SECONDS = 10
NO_REPLY = 0
PRE_FAULTS = frozenset({Fault.ERROR_BEFORE, Fault.CONNECT_ERROR, Fault.RATE_LIMITED})
RANDOM_FAULTS = tuple(fault for fault in Fault if fault is not Fault.SLOW)
REPLY_FIELDS = ("awb", "status", "next_attempt", "address", "payment_mode", "payment_link", "opted_out")
EVENT_FIELDS = (
    "ndr_id",
    "awb",
    "brand",
    "reason_code",
    "courier_remark",
    "attempt_no",
    "attempted_at",
    "payment_mode",
    "cod_amount",
    "customer",
    "address",
)
WRITE_PATH = re.compile(r"/v1/shipments/([^/]+)/(reattempt|address|payment-mode|rto|opt-out)")
SHIPMENT_PATH = re.compile(r"/v1/shipments/([^/]+)")
PINCODE_PATH = re.compile(r"/v1/pincodes/([^/]+)")
DIGITS = re.compile(r"[0-9]+")
PINCODE = re.compile(r"[0-9]{6}")
NOT_JSON = b"<html>Bad gateway</html>"


@dataclass(frozen=True)
class _Answer:
    """What the fake TMS does with one request. status is NO_REPLY when nothing is sent back."""

    status: int
    payload: dict[str, object] = field(default_factory=dict)
    headers: dict[str, str] = field(default_factory=dict)
    fault: Fault | None = None
    wait: float = 0.0


def _error(status: int, code: str, message: str) -> _Answer:
    return _Answer(status, {"error": {"code": code, "message": message}})


def _as_dict(value: object) -> dict[str, object]:
    return value if isinstance(value, dict) else {}


def _bearer_key(request: httpx.Request) -> str | None:
    header = request.headers.get("Authorization", "")
    prefix = "Bearer "
    return header[len(prefix) :] if header.startswith(prefix) else None


def _json_body(request: httpx.Request) -> object:
    if not request.content:
        return None
    try:
        return json.loads(request.content)
    except ValueError:
        # JSONDecodeError and UnicodeDecodeError are both ValueErrors. Bad bodies are kept as None.
        return None


def _slot(raw: object) -> Slot | None:
    try:
        return Slot(raw)
    except ValueError:
        return None


def _booking_day(raw: object, today: date) -> date | None:
    """A date from today to three days ahead, in India, that is not a Sunday."""
    if not isinstance(raw, str):
        return None
    try:
        day = date.fromisoformat(raw)
    except ValueError:
        return None
    if today <= day <= today + timedelta(days=BOOKING_DAYS_AHEAD) and day.weekday() != SUNDAY:
        return day
    return None


def _number(raw: str | None, default: int) -> int:
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value >= 1 else default


def _before_fault(fault: Fault, retry_after: int | str | None) -> _Answer:
    """Faults that stop the request before anything is saved."""
    if fault is Fault.CONNECT_ERROR:
        return _Answer(NO_REPLY, fault=fault)
    if fault is Fault.RATE_LIMITED:
        headers = {} if retry_after is None else {"Retry-After": str(retry_after)}
        return replace(_error(429, "RATE_LIMITED", "Too many requests"), headers=headers)
    return _error(500, "INTERNAL", "The TMS failed")


def _after_fault(fault: Fault | None, answer: _Answer) -> _Answer:
    """Faults that run after the request is handled, so a write is saved even when the reply is lost."""
    if fault is None:
        return answer
    if fault is Fault.SLOW:
        return replace(answer, wait=SLOW_SECONDS)
    if fault is Fault.LOST_RESPONSE:
        return _Answer(NO_REPLY, fault=fault, wait=LOST_RESPONSE_SECONDS)
    if fault is Fault.ERROR_AFTER:
        return _error(500, "INTERNAL", "The TMS failed")
    return _Answer(200, fault=fault)


def _to_response(request: httpx.Request, answer: _Answer) -> httpx.Response:
    if answer.fault is Fault.CONNECT_ERROR:
        raise httpx.ConnectError("The fake TMS refused the connection", request=request)
    if answer.fault is Fault.LOST_RESPONSE:
        raise httpx.ReadTimeout("The fake TMS lost the response", request=request)
    if answer.fault is Fault.BAD_JSON:
        return httpx.Response(200, content=NOT_JSON, headers={"Content-Type": "text/html"})
    return httpx.Response(answer.status, json=answer.payload, headers=answer.headers)


class FakeTms:
    """In-memory copy of the TMS sandbox, served through an httpx mock transport.

    One lock guards all state. The clock moves only after the lock is released.
    """

    def __init__(self, clock: Clock, rate_limit: int = 30, window_seconds: int = 60) -> None:
        self._clock = clock
        self._rate_limit = rate_limit
        self._window = timedelta(seconds=window_seconds)
        self._lock = threading.Lock()
        self.api_key = "tms-test-key-00000000"
        self.extra_keys: set[str] = set()
        self.unserviceable: set[str] = set()
        self.shipments: dict[str, dict[str, object]] = {}
        self.requests: list[RequestRecord] = []
        self._order: list[str] = []
        self._broken: dict[str, set[str]] = {}
        self._replies: dict[str, dict[str, object]] = {}
        self._bookings: dict[str, list[str]] = {}
        self._override: dict[str, object] | None = None
        self._stamps: dict[str, deque[datetime]] = {}
        self._seen = 0
        self._next_faults: deque[tuple[Fault, int | str | None]] = deque()
        self._path_faults: list[tuple[str, Fault]] = []
        self._after_rule: tuple[int, Fault] | None = None
        self._random_rule: tuple[float, random.Random] | None = None

    def transport(self) -> httpx.BaseTransport:
        return httpx.MockTransport(self._handle)

    def add_ndr(self, **changes: object) -> dict[str, object]:
        """Adds one NDR and returns a copy of its list entry.

        customer_name and preferred_language are stored inside customer.
        """
        with self._lock:
            number = len(self._order) + 1
            event: dict[str, object] = {
                "awb": f"AWB{number:08d}",
                "ndr_id": f"ndr-{number:06d}",
                "brand": "Test Brand",
                "reason_code": "CUSTOMER_UNAVAILABLE",
                "courier_remark": "Customer not available",
                "attempt_no": 1,
                "attempted_at": self._clock.now().isoformat(),
                "cod_amount": 499,
                "customer": {
                    "name": f"Test Customer {number}",
                    "phone": f"+9100000{number:05d}",
                    "preferred_language": "en",
                },
                "address": dict(DEFAULT_ADDRESS),
                "status": Status.NDR,
                "next_attempt": None,
                "payment_mode": "COD",
                "payment_link": None,
                "opted_out": False,
            }
            _apply_changes(event, changes)
            awb = str(event["awb"])
            self.shipments[awb] = event
            self._order.append(awb)
            return self._event(awb)

    def bookings(self, awb: str) -> list[str]:
        with self._lock:
            return list(self._bookings.get(awb, []))

    def fail_next(self, fault: Fault, times: int = 1, retry_after: int | str | None = DEFAULT_RETRY_AFTER) -> None:
        with self._lock:
            self._next_faults.extend((fault, retry_after) for _ in range(times))

    def fail_randomly(self, rate: float, seed: int) -> None:
        with self._lock:
            self._random_rule = (rate, random.Random(seed))

    def fail_path(self, prefix: str, fault: Fault) -> None:
        with self._lock:
            self._path_faults.append((prefix, fault))

    def fail_after(self, count: int, fault: Fault) -> None:
        """Every request after the next `count` requests fails with this fault."""
        with self._lock:
            self._after_rule = (self._seen + count, fault)

    def clear_faults(self) -> None:
        with self._lock:
            self._next_faults.clear()
            self._path_faults.clear()
            self._after_rule = None
            self._random_rule = None

    def override_next_reply(self, changes: dict[str, object]) -> None:
        """Changes the reply of the next successful write only. The saved shipment is not changed."""
        with self._lock:
            self._override = dict(changes)

    def break_event(self, ndr_id: str, field_name: str) -> None:
        """Removes a field from the NDR's list entry. The shipment itself is not changed."""
        with self._lock:
            if not any(shipment["ndr_id"] == ndr_id for shipment in self.shipments.values()):
                raise KeyError(ndr_id)
            self._broken.setdefault(ndr_id, set()).add(field_name)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        arrived = self._clock.now()
        record = RequestRecord(
            method=request.method,
            path=request.url.path,
            key=request.headers.get(IDEMPOTENCY_HEADER) or None,
            body=_json_body(request),
            status=None,
            at=arrived,
        )
        with self._lock:
            self.requests.append(record)
            self._seen += 1
            answer = self._decide(request, _bearer_key(request), record)
            record.status = None if answer.status == NO_REPLY else answer.status
        if answer.wait:
            self._clock.sleep(answer.wait)
        return _to_response(request, answer)

    def _decide(self, request: httpx.Request, bearer: str | None, record: RequestRecord) -> _Answer:
        """Key, then rate limit, then fault, then the request itself. Called with the lock held."""
        if bearer is None or not self._accepts(bearer):
            return _error(401, "UNAUTHORIZED", "Missing or unknown key")
        retry_after = self._rate_wait(bearer, record.at)
        if retry_after is not None:
            return replace(_error(429, "RATE_LIMITED", "Too many requests"), headers={"Retry-After": str(retry_after)})
        picked = self._pick_fault(request.url.path)
        if picked is not None and picked[0] in PRE_FAULTS:
            return _before_fault(*picked)
        fault = picked[0] if picked is not None else None
        return _after_fault(fault, self._route(request, record.body, record.at))

    def _accepts(self, key: str) -> bool:
        return key == self.api_key or key in self.extra_keys

    def _rate_wait(self, key: str, now: datetime) -> int | None:
        """Returns None if the request may go ahead, else the whole seconds to wait."""
        stamps = self._stamps.setdefault(key, deque())
        while stamps and now - stamps[0] >= self._window:
            stamps.popleft()
        if len(stamps) < self._rate_limit:
            stamps.append(now)
            return None
        return max(1, math.ceil((stamps[0] + self._window - now).total_seconds()))

    def _pick_fault(self, path: str) -> tuple[Fault, int | str | None] | None:
        if self._next_faults:
            return self._next_faults.popleft()
        for prefix, fault in self._path_faults:
            if path.startswith(prefix):
                return fault, DEFAULT_RETRY_AFTER
        if self._after_rule is not None and self._seen > self._after_rule[0]:
            return self._after_rule[1], DEFAULT_RETRY_AFTER
        if self._random_rule is not None:
            rate, rng = self._random_rule
            if rng.random() < rate:
                return rng.choice(RANDOM_FAULTS), DEFAULT_RETRY_AFTER
        return None

    def _route(self, request: httpx.Request, body: object, now: datetime) -> _Answer:
        if request.method == "GET":
            return self._read(request.url.path, request.url.params)
        if request.method == "POST":
            return self._write(request, body, now)
        return _error(404, "NOT_FOUND", "No such route")

    def _read(self, path: str, params: httpx.QueryParams) -> _Answer:
        if path == "/v1/ndr":
            return self._list_ndrs(params)
        shipment = SHIPMENT_PATH.fullmatch(path)
        if shipment is not None:
            stored = self.shipments.get(shipment.group(1))
            if stored is None:
                return _error(404, "NOT_FOUND", "Unknown shipment")
            return _Answer(200, copy.deepcopy(stored))
        pincode = PINCODE_PATH.fullmatch(path)
        if pincode is not None:
            return self._check_pincode(pincode.group(1))
        return _error(404, "NOT_FOUND", "No such route")

    def _list_ndrs(self, params: httpx.QueryParams) -> _Answer:
        status = params.get("status")
        if status not in (None, "open", "closed"):
            return _error(422, "BAD_STATUS", "Status must be open or closed")
        awbs = self._matching(status, params.get("awb"))
        page = _number(params.get("page"), 1)
        per_page = min(_number(params.get("per_page"), PAGE_SIZE), PAGE_SIZE)
        start = (page - 1) * per_page
        end = start + per_page
        data = [self._event(awb) for awb in awbs[start:end]]
        next_page = page + 1 if end < len(awbs) else None
        return _Answer(
            200, {"data": data, "page": page, "per_page": per_page, "total": len(awbs), "next_page": next_page}
        )

    def _matching(self, status: str | None, awb: str | None) -> list[str]:
        awbs = [item for item in self._order if awb is None or item == awb]
        if status == "open":
            return [item for item in awbs if self.shipments[item]["status"] == Status.NDR]
        if status == "closed":
            return [item for item in awbs if self.shipments[item]["status"] != Status.NDR]
        return awbs

    def _event(self, awb: str) -> dict[str, object]:
        """The NDR as the TMS lists it: only EVENT_FIELDS, minus any field a test broke.

        The list shows status as open or closed. Only an NDR still waiting for action is open.
        """
        shipment = self.shipments[awb]
        broken = self._broken.get(str(shipment["ndr_id"]), set())
        event = {
            name: copy.deepcopy(shipment[name]) for name in EVENT_FIELDS if name in shipment and name not in broken
        }
        if "status" not in broken:
            event["status"] = "open" if shipment["status"] == Status.NDR else "closed"
        return event

    def _check_pincode(self, pincode: str) -> _Answer:
        if DIGITS.fullmatch(pincode) is None:
            return _error(404, "NOT_FOUND", "Pincode must be digits")
        valid = PINCODE.fullmatch(pincode) is not None
        serviceable = valid and pincode not in self.unserviceable
        return _Answer(200, {"pincode": pincode, "valid": valid, "serviceable": serviceable})

    def _write(self, request: httpx.Request, body: object, now: datetime) -> _Answer:
        match = WRITE_PATH.fullmatch(request.url.path)
        if match is None:
            return _error(404, "NOT_FOUND", "No such route")
        awb, action = match.group(1), match.group(2)
        idem = request.headers.get(IDEMPOTENCY_HEADER) or None
        if idem is not None and idem in self._replies:
            return _Answer(200, copy.deepcopy(self._replies[idem]))
        shipment = self.shipments.get(awb)
        if shipment is None:
            return _error(404, "NOT_FOUND", "Unknown shipment")
        if shipment["opted_out"] is True and action != "opt-out":
            return _error(409, "OPTED_OUT", "The customer opted out")
        answer = self._act(action, awb, _as_dict(body), now)
        if answer.status == 200 and idem is not None:
            self._replies[idem] = copy.deepcopy(answer.payload)
        return self._with_override(answer)

    def _act(self, action: str, awb: str, body: dict[str, object], now: datetime) -> _Answer:
        if action == "reattempt":
            return self._book(awb, body, now)
        if action == "address":
            return self._change_address(awb, body)
        if action == "payment-mode":
            return self._switch_prepaid(awb, body)
        if action == "rto":
            return self._confirm_rto(awb)
        return self._opt_out(awb)

    def _book(self, awb: str, body: dict[str, object], now: datetime) -> _Answer:
        day = _booking_day(body.get("date"), now.astimezone(IST).date())
        if day is None:
            return _error(422, "BAD_DATE", "Pick a day from today to 3 days ahead, not a Sunday")
        slot = _slot(body.get("slot"))
        if slot is None:
            return _error(422, "BAD_SLOT", "Slot must be morning, afternoon or evening")
        shipment = self.shipments[awb]
        shipment["next_attempt"] = {"date": day.isoformat(), "slot": slot.value}
        shipment["status"] = Status.REATTEMPT_SCHEDULED
        self._bookings.setdefault(awb, []).append(f"{day.isoformat()} {slot.value}")
        return self._success(awb)

    def _change_address(self, awb: str, body: dict[str, object]) -> _Answer:
        refusal = self._address_refusal(body)
        if refusal is not None:
            return refusal
        self.shipments[awb]["address"] = {
            "line1": body["line1"],
            "landmark": body.get("landmark"),
            "city": body["city"],
            "pincode": body["pincode"],
        }
        return self._success(awb)

    def _address_refusal(self, body: dict[str, object]) -> _Answer | None:
        line1, city, pincode = body.get("line1"), body.get("city"), body.get("pincode")
        if not (isinstance(line1, str) and len(line1.strip()) >= MIN_LINE1_LENGTH):
            return _error(422, "BAD_ADDRESS", "The street address is missing or too short")
        if not (isinstance(city, str) and city.strip()):
            return _error(422, "BAD_ADDRESS", "The city is missing")
        if not (isinstance(pincode, str) and PINCODE.fullmatch(pincode)):
            return _error(422, "BAD_PINCODE", "The pincode must be 6 digits")
        if pincode in self.unserviceable:
            return _error(422, "NOT_SERVICEABLE", "We do not deliver to this pincode")
        return None

    def _switch_prepaid(self, awb: str, body: dict[str, object]) -> _Answer:
        if body.get("mode") != "prepaid":
            return _error(422, "BAD_PAYMENT_MODE", "Mode must be prepaid")
        shipment = self.shipments[awb]
        shipment["payment_mode"] = "PREPAID_PENDING"
        shipment["payment_link"] = f"https://pay.test/{awb}"
        return self._success(awb)

    def _confirm_rto(self, awb: str) -> _Answer:
        self.shipments[awb]["status"] = Status.RTO_CONFIRMED
        return self._success(awb)

    def _opt_out(self, awb: str) -> _Answer:
        self.shipments[awb]["opted_out"] = True
        return self._success(awb)

    def _success(self, awb: str) -> _Answer:
        shipment = self.shipments[awb]
        return _Answer(200, {name: copy.deepcopy(shipment.get(name)) for name in REPLY_FIELDS})

    def _with_override(self, answer: _Answer) -> _Answer:
        if answer.status != 200 or self._override is None:
            return answer
        changed = {**answer.payload, **self._override}
        self._override = None
        return replace(answer, payload=changed)


def _apply_changes(event: dict[str, object], changes: dict[str, object]) -> None:
    if "customer" in changes:
        event["customer"] = changes.pop("customer")
    customer = dict(_as_dict(event["customer"]))
    if "customer_name" in changes:
        customer["name"] = changes.pop("customer_name")
    if "preferred_language" in changes:
        customer["preferred_language"] = changes.pop("preferred_language")
    event["customer"] = customer
    event.update(changes)
