"""Day 1 test cases: fake TMS, TMS client, rate limiter, write queue, NDR intake and endpoints.

These tests define what Day 1 must do. The interfaces they use are described in plan.md.
Time is simulated, so waiting and retrying take no real time. Nothing here calls the real TMS.
"""

import contextlib
import logging
import os
import random
import threading
import traceback
import uuid
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, make_url, select
from sqlalchemy.exc import IntegrityError

from app.clock import IST
from app.config import Settings
from app.db.models import Base, Ndr, TimelineEvent, TmsAccount, TmsWrite
from app.db.session import make_engine, make_session_factory
from app.main import create_app
from app.security import SecretBox
from app.tms.accounts import get_or_create_account
from app.tms.client import TmsClient
from app.tms.errors import TmsAuthError, TmsRejected, TmsUnavailable
from app.tms.intake import NdrIntake
from app.tms.limiter import Priority, RateLimiter
from app.tms.writes import AlreadyBooked, WriteAction, WriteBlocked, WriteQueue, WriteSource, WriteStatus
from tests.fake_tms.server import FakeTms, Fault

BASE_URL = "https://tms.test"
START = datetime(2026, 12, 22, 12, 0, tzinfo=IST)  # a Tuesday, midday in India
TOMORROW = {"date": "2026-12-23", "slot": "evening"}
LATER = {"date": "2026-12-24", "slot": "morning"}
ADDRESS = {
    "line1": "B-17, Green Park Extension",
    "landmark": "SBI ATM",
    "city": "Mumbai",
    "pincode": "400021",
}
LANDED_BUT_UNCLEAR = [Fault.LOST_RESPONSE, Fault.ERROR_AFTER, Fault.BAD_JSON]
NEVER_LANDED = [Fault.ERROR_BEFORE, Fault.CONNECT_ERROR, Fault.RATE_LIMITED]


class FakeClock:
    """A clock that moves only when something sleeps on it."""

    def __init__(self, start=START):
        self._now = start.astimezone(UTC)
        self._lock = threading.Lock()

    def now(self):
        with self._lock:
            return self._now

    def sleep(self, seconds):
        assert seconds >= 0, "cannot sleep for a negative time"
        with self._lock:
            self._now += timedelta(seconds=seconds)


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def tms(clock):
    return FakeTms(clock)


def empty_engine(tmp_path):
    """SQLite by default. Set TEST_DATABASE_URL to run the same tests on PostgreSQL."""
    url = os.environ.get("TEST_DATABASE_URL") or f"sqlite:///{tmp_path / 'test.db'}"
    if "test" not in (make_url(url).database or ""):
        pytest.exit("The tests delete every table. The database name must contain 'test'.")
    engine = make_engine(url)
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    return engine


@pytest.fixture
def sessions(tmp_path):
    engine = empty_engine(tmp_path)
    yield make_session_factory(engine)
    engine.dispose()


@pytest.fixture
def env(tms, sessions, clock):
    """Everything wired together the way the app does it, with the fake TMS behind it."""
    box = SecretBox("test-app-secret")
    limiter = RateLimiter(sessions, clock, limit=30, window_seconds=60, poll_limit=20)

    def client_for(account_id):
        with sessions() as s:
            key = box.decrypt(s.get(TmsAccount, account_id).encrypted_key)
        return TmsClient(
            account_id=account_id,
            api_key=key,
            base_url=BASE_URL,
            limiter=limiter,
            clock=clock,
            transport=tms.transport(),
            timeout_seconds=10,
            jitter=lambda: 0.0,
        )

    with sessions.begin() as s:
        account_id = get_or_create_account(s, box, tms.api_key, BASE_URL).id
    return SimpleNamespace(
        box=box,
        limiter=limiter,
        client_for=client_for,
        client=client_for(account_id),
        account_id=account_id,
        queue=WriteQueue(sessions, client_for, clock, budget_seconds=45, desk_alert_seconds=900),
        intake=NdrIntake(sessions, client_for, clock),
        sessions=sessions,
        clock=clock,
        tms=tms,
    )


@pytest.fixture
def ndr(env):
    """One NDR that exists in the fake TMS and in our database."""
    event = env.tms.add_ndr()
    assert env.intake.ingest_awb(env.account_id, event["awb"]) is True
    env.tms.requests.clear()
    with env.sessions() as s:
        row = s.scalars(select(Ndr).where(Ndr.awb == event["awb"])).one()
        return SimpleNamespace(id=row.id, awb=row.awb)


def key():
    return str(uuid.uuid4())


def get_write(env, write_id):
    with env.sessions() as s:
        return s.get(TmsWrite, write_id)


def count(env, model, *where):
    with env.sessions() as s:
        return s.scalar(select(func.count()).select_from(model).where(*where))


def timeline(env, ndr_id):
    with env.sessions() as s:
        rows = s.scalars(select(TimelineEvent).where(TimelineEvent.ndr_pk == ndr_id).order_by(TimelineEvent.id))
        return [row.event for row in rows]


def posts(env):
    return [r for r in env.tms.requests if r.method == "POST"]


def client_answered_by(env, handler):
    """A client whose requests go to handler, for replies the fake TMS cannot give."""
    return TmsClient(
        account_id=env.account_id,
        api_key=env.tms.api_key,
        base_url=BASE_URL,
        limiter=env.limiter,
        clock=env.clock,
        transport=httpx.MockTransport(handler),
        timeout_seconds=10,
        jitter=lambda: 0.0,
    )


# ---------------------------------------------------------------------------
# 1. The fake TMS behaves like the real sandbox
# ---------------------------------------------------------------------------


class TestFakeTms:
    """Each rule here was seen on the real sandbox on 22 Dec 2026."""

    @pytest.fixture
    def http(self, tms):
        headers = {"Authorization": f"Bearer {tms.api_key}"}
        return httpx.Client(base_url=BASE_URL, transport=tms.transport(), headers=headers)

    def book(self, http, awb, body=TOMORROW, idem=None):
        headers = {"Idempotency-Key": idem} if idem else {}
        return http.post(f"/v1/shipments/{awb}/reattempt", json=body, headers=headers)

    def test_wrong_key_is_refused(self, tms):
        client = httpx.Client(base_url=BASE_URL, transport=tms.transport())
        response = client.get("/v1/ndr", headers={"Authorization": "Bearer nope"})
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "UNAUTHORIZED"

    def test_pages_hold_50_and_end_with_null(self, http, tms):
        for _ in range(120):
            tms.add_ndr()
        pages = [http.get("/v1/ndr", params={"status": "open", "page": p, "per_page": 200}).json() for p in (1, 2, 3)]
        assert [len(p["data"]) for p in pages] == [50, 50, 20]
        assert [p["next_page"] for p in pages] == [2, 3, None]
        assert pages[0]["total"] == 120

    def test_new_ndrs_appear_at_the_end(self, http, tms):
        for _ in range(50):
            tms.add_ndr()
        newest = tms.add_ndr()
        assert http.get("/v1/ndr", params={"status": "open", "page": 2}).json()["data"][0]["awb"] == newest["awb"]

    def test_booking_closes_the_ndr(self, http, tms):
        awb = tms.add_ndr()["awb"]
        self.book(http, awb, idem=key())
        assert http.get("/v1/ndr", params={"status": "open"}).json()["total"] == 0
        assert http.get("/v1/ndr", params={"status": "closed"}).json()["total"] == 1

    def test_address_and_prepaid_leave_the_ndr_open(self, http, tms):
        a, b = tms.add_ndr()["awb"], tms.add_ndr()["awb"]
        http.post(f"/v1/shipments/{a}/address", json=ADDRESS)
        reply = http.post(f"/v1/shipments/{b}/payment-mode", json={"mode": "prepaid"}).json()
        assert reply["payment_mode"] == "PREPAID_PENDING"
        assert reply["payment_link"]
        assert reply["next_attempt"] is None
        assert http.get("/v1/ndr", params={"status": "open"}).json()["total"] == 2

    def test_same_key_repeats_the_first_reply(self, http, tms):
        awb, k = tms.add_ndr()["awb"], key()
        self.book(http, awb, idem=k)
        assert self.book(http, awb, LATER, k).json()["next_attempt"] == TOMORROW
        assert len(tms.bookings(awb)) == 1

    def test_same_key_on_another_shipment_answers_about_the_first(self, http, tms):
        a, b, k = tms.add_ndr()["awb"], tms.add_ndr()["awb"], key()
        self.book(http, a, idem=k)
        reply = self.book(http, b, idem=k)
        assert reply.status_code == 200
        assert reply.json()["awb"] == a
        assert tms.bookings(b) == []

    def test_old_key_replays_the_old_reply_after_a_newer_booking(self, http, tms):
        awb, k = tms.add_ndr()["awb"], key()
        self.book(http, awb, idem=k)
        self.book(http, awb, LATER, key())
        assert self.book(http, awb, idem=k).json()["next_attempt"] == TOMORROW
        assert tms.shipments[awb]["next_attempt"] == LATER

    def test_refused_write_does_not_use_up_the_key(self, http, tms):
        awb, k = tms.add_ndr()["awb"], key()
        assert self.book(http, awb, {"date": "2026-12-31", "slot": "morning"}, k).status_code == 422
        assert self.book(http, awb, idem=k).status_code == 200
        assert len(tms.bookings(awb)) == 1

    def test_no_key_twice_books_twice(self, http, tms):
        awb = tms.add_ndr()["awb"]
        self.book(http, awb)
        self.book(http, awb)
        assert len(tms.bookings(awb)) == 2

    def test_booking_is_accepted_after_a_return(self, http, tms):
        awb = tms.add_ndr()["awb"]
        assert http.post(f"/v1/shipments/{awb}/rto", json={"reason": "x"}).json()["status"] == "RTO_CONFIRMED"
        assert self.book(http, awb).status_code == 200

    @pytest.mark.parametrize(
        ("action", "body"),
        [
            ("reattempt", TOMORROW),
            ("address", ADDRESS),
            ("payment-mode", {"mode": "prepaid"}),
            ("rto", {"reason": "x"}),
        ],
    )
    def test_writes_after_opt_out_are_refused(self, http, tms, action, body):
        awb = tms.add_ndr()["awb"]
        http.post(f"/v1/shipments/{awb}/opt-out", json={})
        reply = http.post(f"/v1/shipments/{awb}/{action}", json=body)
        assert (reply.status_code, reply.json()["error"]["code"]) == (409, "OPTED_OUT")

    @pytest.mark.parametrize(
        ("body", "code"),
        [
            ({"date": "2026-12-21", "slot": "morning"}, "BAD_DATE"),
            ({"date": "2026-12-26", "slot": "morning"}, "BAD_DATE"),
            ({"slot": "morning"}, "BAD_DATE"),
            ({"date": "2026-12-23", "slot": "night"}, "BAD_SLOT"),
        ],
    )
    def test_bad_bookings_are_refused(self, http, tms, body, code):
        reply = self.book(http, tms.add_ndr()["awb"], body)
        assert (reply.status_code, reply.json()["error"]["code"]) == (422, code)

    def test_sunday_is_refused(self, http, tms, clock):
        clock.sleep(3 * 86400)  # Friday 25 Dec; Sunday is 2 days ahead
        assert self.book(http, tms.add_ndr()["awb"], {"date": "2026-12-27", "slot": "morning"}).status_code == 422

    @pytest.mark.parametrize(
        ("change", "code"),
        [
            ({"pincode": "194101"}, "NOT_SERVICEABLE"),
            ({"pincode": "40002"}, "BAD_PINCODE"),
            ({"line1": "X 1"}, "BAD_ADDRESS"),
        ],
    )
    def test_bad_addresses_are_refused(self, http, tms, change, code):
        tms.unserviceable.add("194101")
        reply = http.post(f"/v1/shipments/{tms.add_ndr()['awb']}/address", json=ADDRESS | change)
        assert (reply.status_code, reply.json()["error"]["code"]) == (422, code)

    def test_too_many_requests_gives_429_with_a_wait(self, http):
        codes = [http.get("/v1/ndr").status_code for _ in range(31)]
        assert codes == [200] * 30 + [429]
        assert int(http.get("/v1/ndr").headers["Retry-After"]) > 0

    @pytest.mark.parametrize("fault", LANDED_BUT_UNCLEAR)
    def test_unclear_faults_still_save_the_booking(self, http, tms, fault):
        awb = tms.add_ndr()["awb"]
        tms.fail_next(fault)
        with contextlib.suppress(httpx.TransportError):
            self.book(http, awb, idem=key())
        assert len(tms.bookings(awb)) == 1

    @pytest.mark.parametrize("fault", NEVER_LANDED)
    def test_other_faults_do_not_save_the_booking(self, http, tms, fault):
        awb = tms.add_ndr()["awb"]
        tms.fail_next(fault)
        with contextlib.suppress(httpx.TransportError):
            self.book(http, awb, idem=key())
        assert tms.bookings(awb) == []


# ---------------------------------------------------------------------------
# 2. TMS client
# ---------------------------------------------------------------------------


class TestClientReads:
    def test_reads_one_ndr(self, env):
        event = env.tms.add_ndr(reason_code="ADDRESS_ISSUE")
        found = env.client.get_ndr(event["awb"])
        assert (found.awb, found.reason_code, found.customer.phone) == (
            event["awb"],
            "ADDRESS_ISSUE",
            event["customer"]["phone"],
        )

    def test_unknown_ndr_is_none(self, env):
        assert env.client.get_ndr("NOPE") is None

    @pytest.mark.parametrize("awb", ["", "NOPE"])
    def test_an_ndr_for_another_shipment_is_never_returned(self, env, awb):
        """The real TMS answers a blank shipment number with the first page of all open NDRs."""
        page = {"data": [env.tms.add_ndr(), env.tms.add_ndr()], "total": 2, "next_page": None}
        client = client_answered_by(env, lambda request: httpx.Response(200, json=page))
        assert client.get_ndr(awb) is None

    def test_missing_language_is_allowed(self, env):
        event = env.tms.add_ndr(preferred_language=None)
        assert env.client.get_ndr(event["awb"]).customer.preferred_language is None

    def test_reads_a_page(self, env):
        for _ in range(60):
            env.tms.add_ndr()
        page = env.client.list_ndrs(status="open", page=2)
        assert (len(page.data), page.total, page.next_page) == (10, 60, None)

    def test_a_time_without_a_time_zone_does_not_stop_the_page(self, env):
        env.tms.add_ndr(attempted_at="2026-12-22T10:00:00")
        good = env.tms.add_ndr(attempted_at="2026-12-22T10:00:00.123Z")
        page = env.client.list_ndrs()
        assert ([event.awb for event in page.data], page.skipped) == ([good["awb"]], 1)

    def test_reads_a_shipment(self, env, ndr):
        shipment = env.client.get_shipment(ndr.awb)
        assert (shipment.status, shipment.next_attempt, shipment.opted_out) == ("NDR", None, False)

    def test_unknown_shipment_is_rejected_without_retry(self, env):
        with pytest.raises(TmsRejected) as error:
            env.client.get_shipment("NOPE")
        assert (error.value.status, error.value.code) == (404, "NOT_FOUND")
        assert len(env.tms.requests) == 1

    @pytest.mark.parametrize(("pincode", "deliverable"), [("400021", True), ("194101", False), ("40002", False)])
    def test_pincode_check(self, env, pincode, deliverable):
        env.tms.unserviceable.add("194101")
        info = env.client.check_pincode(pincode)
        assert (info.valid and info.serviceable) is deliverable

    @pytest.mark.parametrize("pincode", ["abcdef", "", "40 0021", "../ndr", "४०००२१", "4000211"])
    def test_malformed_pincode_never_reaches_the_tms(self, env, pincode):
        info = env.client.check_pincode(pincode)
        assert (info.valid, info.serviceable) == (False, False)
        assert env.tms.requests == []


class TestClientRetries:
    @pytest.mark.parametrize("fault", LANDED_BUT_UNCLEAR + NEVER_LANDED)
    def test_read_recovers_from_a_fault(self, env, ndr, fault):
        env.tms.fail_next(fault, times=2)
        assert env.client.get_shipment(ndr.awb).awb == ndr.awb
        assert len(env.tms.requests) == 3

    def test_waits_grow_between_retries(self, env, ndr):
        env.tms.fail_next(Fault.ERROR_BEFORE, times=4)
        env.client.get_shipment(ndr.awb)
        times = [r.at for r in env.tms.requests]
        gaps = [(b - a).total_seconds() for a, b in zip(times, times[1:], strict=False)]
        assert gaps == sorted(gaps)
        assert gaps[0] > 0
        assert gaps[-1] > gaps[0]

    def test_gives_up_on_a_dead_tms(self, env, ndr):
        env.tms.fail_next(Fault.ERROR_BEFORE, times=1000)
        deadline = env.clock.now() + timedelta(seconds=45)
        with pytest.raises(TmsUnavailable):
            env.client.get_shipment(ndr.awb, deadline=deadline)
        assert env.clock.now() <= deadline + timedelta(seconds=10)

    def test_gives_up_without_a_deadline_too(self, env, ndr):
        env.tms.fail_next(Fault.ERROR_BEFORE, times=1000)
        with pytest.raises(TmsUnavailable):
            env.client.get_shipment(ndr.awb)
        assert len(env.tms.requests) <= 10

    def test_429_waits_as_long_as_told(self, env, ndr):
        env.tms.fail_next(Fault.RATE_LIMITED, retry_after=17)
        before = env.clock.now()
        env.client.get_shipment(ndr.awb)
        assert (env.clock.now() - before).total_seconds() >= 17

    @pytest.mark.parametrize("header", [None, "soon", "-5"])
    def test_429_with_a_bad_wait_time_still_recovers(self, env, ndr, header):
        env.tms.fail_next(Fault.RATE_LIMITED, retry_after=header)
        before = env.clock.now()
        assert env.client.get_shipment(ndr.awb).awb == ndr.awb
        assert env.clock.now() > before

    def test_wrong_key_is_not_retried(self, env, clock):
        client = TmsClient(
            account_id=env.account_id,
            api_key="wrong",
            base_url=BASE_URL,
            limiter=env.limiter,
            clock=clock,
            transport=env.tms.transport(),
            timeout_seconds=10,
            jitter=lambda: 0.0,
        )
        with pytest.raises(TmsAuthError):
            client.get_shipment("ANY")
        assert len(env.tms.requests) == 1

    def test_a_broken_reply_does_not_show_customer_details(self, env):
        """A logged error prints its whole trace, so the trace must be clean too."""
        event = env.tms.add_ndr(customer={"phone": "+910000098765"})  # no name, so the reply is not valid
        with pytest.raises(TmsUnavailable) as error:
            env.client.get_ndr(event["awb"])
        assert "98765" not in "".join(traceback.format_exception(error.value))

    def test_refusal_carries_the_code_and_is_not_retried(self, env, ndr):
        with pytest.raises(TmsRejected) as error:
            env.client.reattempt(ndr.awb, date(2026, 12, 31), "morning", idempotency_key=key())
        assert (error.value.status, error.value.code) == (422, "BAD_DATE")
        assert len(posts(env)) == 1


class TestClientWrites:
    @pytest.mark.parametrize("fault", LANDED_BUT_UNCLEAR + NEVER_LANDED)
    def test_retry_uses_the_same_key_and_body(self, env, ndr, fault):
        k = key()
        env.tms.fail_next(fault, times=3)
        reply = env.client.reattempt(ndr.awb, date(2026, 12, 23), "evening", idempotency_key=k)
        assert reply.next_attempt.slot == "evening"
        assert {r.key for r in posts(env)} == {k}
        assert len({str(r.body) for r in posts(env)}) == 1
        assert len(env.tms.bookings(ndr.awb)) == 1

    def test_a_reply_that_cannot_be_decoded_is_retried_with_the_same_key(self, env, ndr):
        fake = env.tms.transport()

        def damage_the_first_reply(request):
            response = fake.handle_request(request)
            if len(posts(env)) > 1:
                return response
            return httpx.Response(200, headers={"Content-Encoding": "gzip"}, stream=httpx.ByteStream(b"not gzip"))

        client = client_answered_by(env, damage_the_first_reply)
        k = key()
        reply = client.reattempt(ndr.awb, date(2026, 12, 23), "evening", idempotency_key=k)
        assert reply.next_attempt.slot == "evening"
        assert [r.key for r in posts(env)] == [k, k]
        assert len(env.tms.bookings(ndr.awb)) == 1

    @pytest.mark.parametrize("bad_key", ["", None])
    def test_write_without_a_key_is_impossible(self, env, ndr, bad_key):
        with pytest.raises((TypeError, ValueError)):
            env.client.reattempt(ndr.awb, date(2026, 12, 23), "evening", idempotency_key=bad_key)
        assert posts(env) == []

    def test_every_kind_of_write(self, env):
        awbs = [env.tms.add_ndr()["awb"] for _ in range(4)]
        assert env.client.update_address(awbs[0], **ADDRESS, idempotency_key=key()).address.landmark == "SBI ATM"
        assert env.client.switch_to_prepaid(awbs[1], idempotency_key=key()).payment_link
        assert env.client.confirm_rto(awbs[2], "Not ordered", idempotency_key=key()).status == "RTO_CONFIRMED"
        assert env.client.opt_out(awbs[3], idempotency_key=key()).opted_out is True


# ---------------------------------------------------------------------------
# 3. Rate limiter
# ---------------------------------------------------------------------------


class TestRateLimiter:
    def test_never_sends_more_than_30_in_any_minute(self, env, ndr):
        for _ in range(95):
            env.client.get_shipment(ndr.awb)
        times = [r.at for r in env.tms.requests]
        assert all(times[i + 30] - times[i] >= timedelta(seconds=60) for i in range(len(times) - 30))
        assert all(r.status != 429 for r in env.tms.requests)

    def test_quick_requests_do_not_wait_when_under_the_limit(self, env):
        before = env.clock.now()
        for _ in range(30):
            env.limiter.acquire(env.account_id, Priority.WRITE)
        assert env.clock.now() == before

    def test_polling_leaves_room_for_customer_writes(self, env):
        for _ in range(20):
            env.limiter.acquire(env.account_id, Priority.POLL)
        before = env.clock.now()
        with pytest.raises(TmsUnavailable):  # a 21st poll has to wait, even though 10 places are free
            env.limiter.acquire(env.account_id, Priority.POLL, deadline=before + timedelta(seconds=30))
        for _ in range(10):
            env.limiter.acquire(env.account_id, Priority.WRITE)
        assert env.clock.now() == before

    def test_loading_ndrs_uses_the_polling_share(self, env):
        for _ in range(1500):
            env.tms.add_ndr()
        for _ in range(4):
            env.intake.sync(env.account_id)
        times = [r.at for r in env.tms.requests]
        assert len(times) > 21
        assert all(times[i + 20] - times[i] >= timedelta(seconds=60) for i in range(len(times) - 20))

    def test_keys_have_separate_limits(self, env):
        with env.sessions.begin() as s:
            other = get_or_create_account(s, env.box, "another-key", BASE_URL).id
        for _ in range(30):
            env.limiter.acquire(env.account_id, Priority.WRITE)
        before = env.clock.now()
        env.limiter.acquire(other, Priority.WRITE)
        assert env.clock.now() == before

    def test_limit_survives_a_restart(self, env):
        for _ in range(30):
            env.limiter.acquire(env.account_id, Priority.WRITE)
        before = env.clock.now()
        RateLimiter(env.sessions, env.clock, limit=30, window_seconds=60, poll_limit=20).acquire(
            env.account_id, Priority.WRITE
        )
        assert env.clock.now() > before

    def test_a_429_makes_everyone_on_that_key_wait(self, env):
        env.limiter.block(env.account_id, seconds=25)
        before = env.clock.now()
        env.limiter.acquire(env.account_id, Priority.WRITE)
        assert (env.clock.now() - before).total_seconds() >= 25

    def test_does_not_wait_past_the_deadline(self, env):
        env.limiter.block(env.account_id, seconds=300)
        before = env.clock.now()
        with pytest.raises(TmsUnavailable):
            env.limiter.acquire(env.account_id, Priority.WRITE, deadline=before + timedelta(seconds=45))
        assert (env.clock.now() - before).total_seconds() <= 45

    def test_many_threads_stay_within_the_limit(self, env):
        granted, errors = [], []

        def work():
            try:
                for _ in range(5):
                    env.limiter.acquire(env.account_id, Priority.WRITE, deadline=START + timedelta(seconds=30))
                    granted.append(1)
            except TmsUnavailable:
                pass
            except Exception as error:  # noqa: BLE001
                errors.append(error)

        threads = [threading.Thread(target=work) for _ in range(8)]
        [t.start() for t in threads]
        [t.join(timeout=60) for t in threads]
        assert errors == []
        assert len(granted) == 30


# ---------------------------------------------------------------------------
# 4. Write queue
# ---------------------------------------------------------------------------


class TestWriteQueueBasics:
    def test_booking_is_sent_and_confirmed(self, env, ndr):
        write_id = env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW)
        assert env.queue.process(write_id) is WriteStatus.CONFIRMED
        assert env.tms.shipments[ndr.awb]["next_attempt"] == TOMORROW

    def test_write_is_saved_before_anything_is_sent(self, env, ndr):
        write = get_write(env, env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW))
        assert write.status == WriteStatus.PENDING
        assert write.idempotency_key
        assert posts(env) == []

    def test_the_saved_key_is_the_one_sent(self, env, ndr):
        write_id = env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW)
        env.queue.process(write_id)
        assert posts(env)[0].key == get_write(env, write_id).idempotency_key

    @pytest.mark.parametrize(
        ("action", "payload", "field", "expected"),
        [
            (WriteAction.ADDRESS, ADDRESS, "address", ADDRESS),
            (WriteAction.PREPAID, {}, "payment_mode", "PREPAID_PENDING"),
            (WriteAction.RTO, {"reason": "Not ordered"}, "status", "RTO_CONFIRMED"),
            (WriteAction.OPT_OUT, {}, "opted_out", True),
        ],
    )
    def test_other_actions(self, env, ndr, action, payload, field, expected):
        assert env.queue.process(env.queue.enqueue(ndr.id, action, payload)) is WriteStatus.CONFIRMED
        assert env.tms.shipments[ndr.awb][field] == expected

    def test_finished_write_is_never_sent_again(self, env, ndr):
        write_id = env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW)
        env.queue.process(write_id)
        sent = len(env.tms.requests)
        assert env.queue.process(write_id) is WriteStatus.CONFIRMED
        assert len(env.tms.requests) == sent

    @pytest.mark.parametrize(
        ("action", "payload"),
        [
            (WriteAction.REATTEMPT, {"date": "2026-12-23", "slot": "night"}),
            (WriteAction.REATTEMPT, {"slot": "evening"}),
            (WriteAction.ADDRESS, ADDRESS | {"pincode": "40002"}),
            (WriteAction.ADDRESS, ADDRESS | {"line1": ""}),
        ],
    )
    def test_bad_details_are_refused_before_saving(self, env, ndr, action, payload):
        with pytest.raises(ValueError):
            env.queue.enqueue(ndr.id, action, payload)
        assert count(env, TmsWrite) == 0

    @pytest.mark.parametrize(
        "payload",
        [
            {"line1": "Flat 42"},  # fields missing
            ADDRESS | {"line1": ["Flat 42"]},  # wrong type
        ],
    )
    def test_bad_details_do_not_show_the_address(self, env, ndr, payload):
        with pytest.raises(ValueError) as error:
            env.queue.enqueue(ndr.id, WriteAction.ADDRESS, payload)
        assert "Flat 42" not in "".join(traceback.format_exception(error.value))

    def test_each_write_has_its_own_key(self, env):
        ids = []
        for _ in range(5):
            env.intake.ingest_awb(env.account_id, env.tms.add_ndr()["awb"])
        with env.sessions() as s:
            pks = list(s.scalars(select(Ndr.id)))
        ids = [env.queue.enqueue(pk, WriteAction.REATTEMPT, TOMORROW) for pk in pks]
        assert len({get_write(env, i).idempotency_key for i in ids}) == 5


class TestNoDoubleBooking:
    def test_saying_yes_twice_books_once(self, env, ndr):
        first = env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW)
        assert env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW) == first
        env.queue.process(first)
        assert env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW) == first
        env.queue.process(first)
        assert len(env.tms.bookings(ndr.awb)) == 1

    def test_a_second_slot_is_refused(self, env, ndr):
        env.queue.process(env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW))
        with pytest.raises(AlreadyBooked):
            env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, LATER)
        assert env.tms.bookings(ndr.awb) == ["2026-12-23 evening"]

    def test_a_second_slot_is_refused_while_the_first_is_unsent(self, env, ndr):
        env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW)
        with pytest.raises(AlreadyBooked):
            env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, LATER)

    def test_the_desk_may_change_a_booking(self, env, ndr):
        env.queue.process(env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW))
        write_id = env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, LATER, source=WriteSource.DESK)
        assert env.queue.process(write_id) is WriteStatus.CONFIRMED
        assert env.tms.shipments[ndr.awb]["next_attempt"] == LATER

    def test_a_refused_booking_can_be_replaced(self, env, ndr):
        bad = env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, {"date": "2026-12-31", "slot": "evening"})
        assert env.queue.process(bad) is WriteStatus.REJECTED
        assert get_write(env, bad).error_code == "BAD_DATE"
        good = env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW)
        assert env.queue.process(good) is WriteStatus.CONFIRMED

    def test_two_threads_cannot_both_save_a_booking(self, env, ndr):
        barrier, results = threading.Barrier(4), []

        def work(slot):
            barrier.wait()
            try:
                results.append(env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, {"date": "2026-12-23", "slot": slot}))
            except AlreadyBooked:
                results.append("refused")

        threads = [threading.Thread(target=work, args=(s,)) for s in ("morning", "evening") * 2]
        [t.start() for t in threads]
        [t.join(timeout=30) for t in threads]
        assert len(results) == 4, "a thread crashed instead of getting a clear answer"
        assert count(env, TmsWrite, TmsWrite.ndr_pk == ndr.id) == 1

    def test_two_workers_on_one_write_book_once(self, env, ndr):
        write_id = env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW)
        barrier, errors = threading.Barrier(3), []

        def work():
            barrier.wait()
            try:
                env.queue.process(write_id)
            except Exception as error:  # noqa: BLE001
                errors.append(error)

        threads = [threading.Thread(target=work) for _ in range(3)]
        [t.start() for t in threads]
        [t.join(timeout=30) for t in threads]
        assert errors == []
        assert len(posts(env)) == 1
        assert get_write(env, write_id).status == WriteStatus.CONFIRMED

    def test_a_second_worker_leaves_a_write_alone_while_it_is_being_sent(self, env, ndr, monkeypatch):
        write_id = env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW)
        real, calls = TmsClient.reattempt, []

        def send(self, *args, **kwargs):
            calls.append(1)
            if len(calls) == 1:  # a second worker arrives in the middle of the first send
                assert env.queue.process(write_id) is not WriteStatus.CONFIRMED
                env.queue.process_due()
            return real(self, *args, **kwargs)

        monkeypatch.setattr(TmsClient, "reattempt", send)
        assert env.queue.process(write_id) is WriteStatus.CONFIRMED
        assert len(calls) == 1

    def test_the_database_itself_blocks_a_second_booking(self, env, ndr):
        first = get_write(env, env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW))
        copy = {c.name: getattr(first, c.name) for c in TmsWrite.__table__.columns if c.name != "id"}
        with pytest.raises(IntegrityError), env.sessions.begin() as s:
            s.add(TmsWrite(**copy | {"idempotency_key": key()}))


class TestWriteQueueUnderFailure:
    @pytest.mark.parametrize("fault", LANDED_BUT_UNCLEAR + NEVER_LANDED)
    @pytest.mark.parametrize("times", [1, 3])
    def test_one_booking_whatever_goes_wrong(self, env, ndr, fault, times):
        env.tms.fail_next(fault, times=times)
        write_id = env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW)
        assert env.queue.process(write_id) is WriteStatus.CONFIRMED
        assert len(env.tms.bookings(ndr.awb)) == 1

    def test_slow_replies_still_finish(self, env, ndr):
        env.tms.fail_next(Fault.SLOW, times=2)
        assert env.queue.process(env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW)) is WriteStatus.CONFIRMED

    def test_stops_after_45_seconds_and_never_claims_success(self, env, ndr):
        env.tms.fail_next(Fault.ERROR_BEFORE, times=1000)
        write_id = env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW)
        before = env.clock.now()
        assert env.queue.process(write_id) in (WriteStatus.PENDING, WriteStatus.SENT)
        assert (env.clock.now() - before).total_seconds() <= 55
        assert "WRITE_CONFIRMED" not in timeline(env, ndr.id)

    @pytest.mark.parametrize("fault", [Fault.ERROR_BEFORE, Fault.LOST_RESPONSE])
    def test_scheduled_work_finishes_it_later_with_the_same_key(self, env, ndr, fault):
        env.tms.fail_next(fault, times=1000)
        write_id = env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW)
        env.queue.process(write_id)
        env.tms.clear_faults()
        env.clock.sleep(300)
        assert env.queue.process_due() == 1
        assert get_write(env, write_id).status == WriteStatus.CONFIRMED
        assert len({r.key for r in posts(env)}) == 1
        assert len(env.tms.bookings(ndr.awb)) == 1

    def test_a_crash_after_sending_is_recovered(self, env, ndr, monkeypatch):
        write_id = env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW)

        class PowerCut(BaseException):
            pass

        real = TmsClient.reattempt

        def send_then_die(self, *args, **kwargs):
            real(self, *args, **kwargs)
            raise PowerCut

        monkeypatch.setattr(TmsClient, "reattempt", send_then_die)
        with pytest.raises(PowerCut):
            env.queue.process(write_id)
        monkeypatch.undo()
        assert get_write(env, write_id).status != WriteStatus.CONFIRMED
        env.clock.sleep(300)
        restarted = WriteQueue(env.sessions, env.client_for, env.clock, budget_seconds=45, desk_alert_seconds=900)
        restarted.process_due()
        assert get_write(env, write_id).status == WriteStatus.CONFIRMED
        assert len(env.tms.bookings(ndr.awb)) == 1

    def test_the_desk_is_alerted_once_after_a_long_failure(self, env, ndr):
        env.tms.fail_next(Fault.ERROR_BEFORE, times=100_000)
        write_id = env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW)
        env.queue.process(write_id)
        assert "WRITE_NEEDS_DESK" not in timeline(env, ndr.id)
        for _ in range(6):
            env.clock.sleep(300)
            env.queue.process_due()
        assert timeline(env, ndr.id).count("WRITE_NEEDS_DESK") == 1
        assert get_write(env, write_id).status != WriteStatus.CONFIRMED

    def test_a_bad_api_key_alerts_the_desk_and_keeps_the_write(self, env, ndr):
        write_id = env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW)
        env.tms.api_key = "rotated"
        assert env.queue.process(write_id) not in (WriteStatus.CONFIRMED, WriteStatus.REJECTED)
        assert "WRITE_NEEDS_DESK" in timeline(env, ndr.id)

    @pytest.mark.parametrize(
        ("reply", "name"),
        [
            ({"awb": "SOMEONE-ELSE"}, "other shipment"),
            ({"next_attempt": LATER}, "other slot"),
            ({"next_attempt": None}, "no slot"),
            ({"status": "NDR"}, "not scheduled"),
        ],
        ids=lambda v: v if isinstance(v, str) else "",
    )
    def test_a_reply_that_does_not_match_is_never_trusted(self, env, ndr, reply, name):
        env.tms.override_next_reply(reply)
        write_id = env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW)
        assert env.queue.process(write_id) is WriteStatus.NEEDS_DESK
        assert "WRITE_CONFIRMED" not in timeline(env, ndr.id)
        with pytest.raises(AlreadyBooked):  # the first one may have landed, so no second try
            env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, LATER)

    def test_an_address_reply_that_does_not_match_is_never_trusted(self, env, ndr):
        env.tms.override_next_reply({"address": ADDRESS | {"pincode": "110016"}})
        assert env.queue.process(env.queue.enqueue(ndr.id, WriteAction.ADDRESS, ADDRESS)) is WriteStatus.NEEDS_DESK

    def test_a_slot_that_expired_while_waiting_is_refused_not_confirmed(self, env, ndr):
        env.tms.fail_next(Fault.ERROR_BEFORE, times=1000)
        write_id = env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW)
        env.queue.process(write_id)
        env.tms.clear_faults()
        env.clock.sleep(3 * 86400)
        env.queue.process_due()
        write = get_write(env, write_id)
        assert (write.status, write.error_code) == (WriteStatus.REJECTED, "BAD_DATE")

    def test_a_block_page_after_a_lost_reply_never_books_twice(self, env, ndr):
        """A 4xx page from a proxy is not a TMS refusal, and the first try may have been saved."""
        fake, tries = env.tms.transport(), []

        def block_the_second_try(request):
            tries.append(request)
            if len(tries) == 2:
                return httpx.Response(403, html="<html>Request blocked</html>")
            return fake.handle_request(request)

        client = client_answered_by(env, block_the_second_try)
        queue = WriteQueue(env.sessions, lambda account_id: client, env.clock)
        env.tms.fail_next(Fault.LOST_RESPONSE)
        write_id = queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW)
        assert queue.process(write_id) is not WriteStatus.REJECTED
        with pytest.raises(AlreadyBooked):
            queue.enqueue(ndr.id, WriteAction.REATTEMPT, LATER)
        env.clock.sleep(300)
        queue.process_due()
        assert get_write(env, write_id).status == WriteStatus.CONFIRMED
        assert len(env.tms.bookings(ndr.awb)) == 1

    def test_one_broken_account_does_not_stop_the_others(self, env, ndr):
        env.tms.extra_keys.add("second-key")
        with env.sessions.begin() as s:
            broken = get_or_create_account(s, env.box, "second-key", BASE_URL).id
        env.intake.ingest_awb(broken, env.tms.add_ndr()["awb"])
        with env.sessions.begin() as s:
            s.get(TmsAccount, broken).encrypted_key = "cannot be decrypted"
            broken_ndr = s.scalars(select(Ndr.id).where(Ndr.account_id == broken)).one()
        stuck = env.queue.enqueue(broken_ndr, WriteAction.REATTEMPT, TOMORROW)
        good = env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW)
        assert env.queue.process_due() == 1
        assert get_write(env, good).status == WriteStatus.CONFIRMED
        assert get_write(env, stuck).status == WriteStatus.SENT
        assert "WRITE_NEEDS_DESK" in timeline(env, broken_ndr)

    @pytest.mark.parametrize("seed", range(4))
    def test_100_bookings_with_random_failures(self, env, seed):
        """The main promise of Day 1: nothing booked twice, nothing lost."""
        awbs = [env.tms.add_ndr()["awb"] for _ in range(100)]
        for _ in range(20):
            if env.intake.sync(env.account_id).created == 0:
                break
        with env.sessions() as s:
            rows = {n.awb: n.id for n in s.scalars(select(Ndr))}
        assert set(rows) == set(awbs)
        env.tms.fail_randomly(rate=0.4, seed=seed)
        slots = {awb: random.Random(awb).choice(["morning", "afternoon", "evening"]) for awb in awbs}
        ids = {
            a: env.queue.enqueue(rows[a], WriteAction.REATTEMPT, {"date": "2026-12-23", "slot": slots[a]}) for a in awbs
        }
        for write_id in ids.values():
            env.queue.process(write_id)
        for _ in range(20):
            env.clock.sleep(120)
            env.queue.process_due()
        assert {a: env.tms.bookings(a) for a in awbs} == {a: [f"2026-12-23 {slots[a]}"] for a in awbs}
        assert all(get_write(env, i).status == WriteStatus.CONFIRMED for i in ids.values())


class TestWriteOrderAndBlocks:
    def test_address_then_slot_are_sent_in_order(self, env, ndr):
        env.queue.enqueue(ndr.id, WriteAction.ADDRESS, ADDRESS)
        slot = env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW)
        assert env.queue.process(slot) is WriteStatus.CONFIRMED
        assert [r.path.rsplit("/", 1)[1] for r in posts(env)] == ["address", "reattempt"]

    def test_a_later_write_waits_for_a_stuck_one(self, env, ndr):
        env.tms.fail_next(Fault.ERROR_BEFORE, times=1000)
        env.queue.enqueue(ndr.id, WriteAction.ADDRESS, ADDRESS)
        env.queue.process(env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW))
        assert {r.path.rsplit("/", 1)[1] for r in posts(env)} == {"address"}

    def test_a_refused_address_does_not_block_the_slot(self, env, ndr):
        env.tms.unserviceable.add("400021")
        address = env.queue.enqueue(ndr.id, WriteAction.ADDRESS, ADDRESS)
        slot = env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW)
        assert env.queue.process(slot) is WriteStatus.CONFIRMED
        assert get_write(env, address).error_code == "NOT_SERVICEABLE"

    def test_the_address_can_be_corrected_again(self, env, ndr):
        other = ADDRESS | {"line1": "Plot 9, Lane 4, Shivaji Colony"}
        for payload in (ADDRESS, other, ADDRESS):
            env.queue.process(env.queue.enqueue(ndr.id, WriteAction.ADDRESS, payload))
        assert len(posts(env)) == 3
        assert env.tms.shipments[ndr.awb]["address"] == ADDRESS

    @pytest.mark.parametrize("sent", [True, False])
    @pytest.mark.parametrize(
        ("action", "payload"),
        [(WriteAction.REATTEMPT, TOMORROW), (WriteAction.ADDRESS, ADDRESS), (WriteAction.PREPAID, {})],
    )
    def test_nothing_is_allowed_after_a_return(self, env, ndr, action, payload, sent):
        rto = env.queue.enqueue(ndr.id, WriteAction.RTO, {"reason": "Not ordered"})
        if sent:
            env.queue.process(rto)
        with pytest.raises(WriteBlocked):
            env.queue.enqueue(ndr.id, action, payload)

    @pytest.mark.parametrize("source", list(WriteSource))
    @pytest.mark.parametrize(
        ("action", "payload"),
        [
            (WriteAction.REATTEMPT, TOMORROW),
            (WriteAction.ADDRESS, ADDRESS),
            (WriteAction.PREPAID, {}),
            (WriteAction.RTO, {"reason": "x"}),
        ],
    )
    def test_nothing_is_allowed_after_stop(self, env, ndr, action, payload, source):
        env.queue.enqueue(ndr.id, WriteAction.OPT_OUT, {})
        with pytest.raises(WriteBlocked):
            env.queue.enqueue(ndr.id, action, payload, source=source)

    def test_opt_out_is_allowed_after_a_return(self, env, ndr):
        env.queue.process(env.queue.enqueue(ndr.id, WriteAction.RTO, {"reason": "Not ordered"}))
        assert env.queue.process(env.queue.enqueue(ndr.id, WriteAction.OPT_OUT, {})) is WriteStatus.CONFIRMED

    def test_stop_is_sent_after_a_booking_already_under_way(self, env, ndr):
        env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW)
        env.queue.process(env.queue.enqueue(ndr.id, WriteAction.OPT_OUT, {}))
        shipment = env.tms.shipments[ndr.awb]
        assert (shipment["next_attempt"], shipment["opted_out"]) == (TOMORROW, True)

    def test_saying_stop_twice_opts_out_once(self, env, ndr):
        first = env.queue.enqueue(ndr.id, WriteAction.OPT_OUT, {})
        assert env.queue.enqueue(ndr.id, WriteAction.OPT_OUT, {}) == first

    def test_one_stuck_shipment_does_not_stop_the_others(self, env, ndr):
        env.intake.ingest_awb(env.account_id, env.tms.add_ndr()["awb"])
        with env.sessions() as s:
            other = s.scalars(select(Ndr.id).where(Ndr.id != ndr.id)).one()
        env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW)
        second = env.queue.enqueue(other, WriteAction.REATTEMPT, TOMORROW)
        env.tms.fail_path(f"/v1/shipments/{ndr.awb}/", Fault.ERROR_BEFORE)
        env.clock.sleep(60)
        env.queue.process_due()
        assert get_write(env, second).status == WriteStatus.CONFIRMED


# ---------------------------------------------------------------------------
# 5. NDR intake
# ---------------------------------------------------------------------------


class TestIntake:
    def sync_all(self, env, limit=20):
        total = 0
        for _ in range(limit):
            result = env.intake.sync(env.account_id)
            total += result.created
            if result.created == 0 and result.complete:
                return total
        pytest.fail("sync never settled")

    def test_loads_every_page_once(self, env):
        for _ in range(230):
            env.tms.add_ndr()
        assert self.sync_all(env) == 230
        assert count(env, Ndr) == 230

    def test_saves_the_details(self, env):
        event = env.tms.add_ndr(brand="Plum", reason_code="COD_NOT_READY", preferred_language="ta")
        env.intake.sync(env.account_id)
        with env.sessions() as s:
            row = s.scalars(select(Ndr)).one()
        assert (row.awb, row.ndr_id, row.brand, row.reason_code) == (
            event["awb"],
            event["ndr_id"],
            "Plum",
            "COD_NOT_READY",
        )
        assert (row.preferred_language, row.customer_phone, row.pincode) == (
            "ta",
            event["customer"]["phone"],
            event["address"]["pincode"],
        )

    def test_loading_again_changes_nothing(self, env):
        for _ in range(60):
            env.tms.add_ndr()
        self.sync_all(env)
        self.sync_all(env)
        assert count(env, Ndr) == 60
        assert count(env, TimelineEvent, TimelineEvent.event == "NDR_RECEIVED") == 60

    def test_a_new_ndr_is_found_with_few_requests(self, env):
        for _ in range(500):
            env.tms.add_ndr()
        self.sync_all(env)
        env.tms.requests.clear()
        awb = env.tms.add_ndr()["awb"]
        assert env.intake.sync(env.account_id).created == 1
        assert count(env, Ndr, Ndr.awb == awb) == 1
        assert len(env.tms.requests) <= 3

    def test_new_ndrs_are_found_before_the_first_load_finishes(self, env):
        for _ in range(1500):
            env.tms.add_ndr()
        env.intake.sync(env.account_id)
        newest = env.tms.add_ndr()["awb"]
        env.intake.sync(env.account_id)
        assert count(env, Ndr) < 1501
        assert count(env, Ndr, Ndr.awb == newest) == 1

    def test_more_than_one_page_of_new_ndrs(self, env):
        for _ in range(60):
            env.tms.add_ndr()
        self.sync_all(env)
        for _ in range(130):
            env.tms.add_ndr()
        assert self.sync_all(env) == 130

    def test_survives_a_flaky_tms(self, env):
        for _ in range(180):
            env.tms.add_ndr()
        env.tms.fail_randomly(rate=0.3, seed=7)
        assert self.sync_all(env) == 180

    def test_keeps_what_it_read_when_the_tms_dies(self, env):
        for _ in range(300):
            env.tms.add_ndr()
        env.tms.fail_after(3, Fault.ERROR_BEFORE)
        result = env.intake.sync(env.account_id)
        assert result.complete is False
        assert 0 < count(env, Ndr) < 300
        env.tms.clear_faults()
        self.sync_all(env)
        assert count(env, Ndr) == 300

    def test_failed_runs_do_not_move_the_full_load_backwards(self, env):
        for _ in range(300):
            env.tms.add_ndr()
        with env.sessions.begin() as s:
            s.get(TmsAccount, env.account_id).full_sync_page = 3
        for _ in range(3):
            env.clock.sleep(120)
            env.tms.clear_faults()
            env.tms.fail_after(2, Fault.ERROR_BEFORE)  # pages 1 and 6 load, then page 3 fails
            assert env.intake.sync(env.account_id).complete is False
        with env.sessions() as s:
            assert s.get(TmsAccount, env.account_id).full_sync_page == 3

    def test_a_wrong_next_page_does_not_skip_pages(self, env):
        """Following next_page blindly could skip pages, or go round in a loop."""
        for _ in range(200):
            env.tms.add_ndr()
        fake = env.tms.transport()

        def always_point_to_page_4(request):
            page = fake.handle_request(request).json()
            return httpx.Response(200, json=page | {"next_page": page["next_page"] and 4})

        client = client_answered_by(env, always_point_to_page_4)
        assert NdrIntake(env.sessions, lambda account_id: client, env.clock).sync(env.account_id).created == 200

    @pytest.mark.parametrize("missing", ["customer", "awb", "reason_code"])
    def test_one_broken_event_does_not_stop_the_rest(self, env, missing):
        events = [env.tms.add_ndr() for _ in range(3)]
        env.tms.break_event(events[1]["ndr_id"], missing)
        result = env.intake.sync(env.account_id)
        assert (result.created, result.skipped) == (2, 1)

    def test_an_unknown_reason_is_still_saved(self, env):
        env.tms.add_ndr(reason_code="SOMETHING_NEW")
        assert env.intake.sync(env.account_id).created == 1

    def test_an_empty_tms_is_fine(self, env):
        result = env.intake.sync(env.account_id)
        assert (result.created, result.complete) == (0, True)

    def test_the_same_shipment_under_two_keys_stays_separate(self, env):
        event = env.tms.add_ndr()
        env.intake.ingest_awb(env.account_id, event["awb"])
        env.tms.extra_keys.add("second-key")
        with env.sessions.begin() as s:
            other = get_or_create_account(s, env.box, "second-key", BASE_URL).id
        env.intake.ingest_awb(other, event["awb"])
        assert count(env, Ndr, Ndr.awb == event["awb"]) == 2

    def test_unknown_shipment_is_not_saved(self, env):
        assert env.intake.ingest_awb(env.account_id, "NOPE") is False
        assert count(env, Ndr) == 0

    def test_loading_one_shipment_twice_saves_it_once(self, env):
        awb = env.tms.add_ndr()["awb"]
        assert env.intake.ingest_awb(env.account_id, awb) is True
        assert env.intake.ingest_awb(env.account_id, awb) is False
        assert count(env, Ndr) == 1

    def test_webhook_and_polling_at_the_same_time(self, env):
        awb = env.tms.add_ndr()["awb"]
        barrier, errors = threading.Barrier(4), []

        def work(task):
            barrier.wait()
            try:
                task()
            except Exception as error:  # noqa: BLE001
                errors.append(error)

        tasks = [lambda: env.intake.ingest_awb(env.account_id, awb), lambda: env.intake.sync(env.account_id)] * 2
        threads = [threading.Thread(target=work, args=(t,)) for t in tasks]
        [t.start() for t in threads]
        [t.join(timeout=30) for t in threads]
        assert errors == []
        assert count(env, Ndr) == 1
        assert count(env, TimelineEvent, TimelineEvent.event == "NDR_RECEIVED") == 1


# ---------------------------------------------------------------------------
# 6. Timeline
# ---------------------------------------------------------------------------


class TestTimeline:
    def test_tells_the_full_story_of_a_booking(self, env, ndr):
        env.queue.process(env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW))
        assert timeline(env, ndr.id) == ["NDR_RECEIVED", "WRITE_REQUESTED", "WRITE_SENT", "WRITE_CONFIRMED"]

    def test_shows_a_refusal(self, env, ndr):
        env.queue.process(env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, {"date": "2026-12-31", "slot": "evening"}))
        assert timeline(env, ndr.id)[-1] == "WRITE_REJECTED"
        with env.sessions() as s:
            last = s.scalars(select(TimelineEvent).order_by(TimelineEvent.id.desc())).first()
        assert "BAD_DATE" in last.detail

    def test_shows_a_delay(self, env, ndr):
        env.tms.fail_next(Fault.ERROR_BEFORE, times=1000)
        env.queue.process(env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW))
        assert timeline(env, ndr.id)[-1] == "WRITE_DELAYED"

    def test_says_who_made_the_change_and_when(self, env, ndr):
        env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW, source=WriteSource.DESK)
        with env.sessions() as s:
            event = s.scalars(select(TimelineEvent).where(TimelineEvent.event == "WRITE_REQUESTED")).one()
        assert event.actor == "desk"
        assert "2026-12-23" in event.detail
        assert event.at is not None

    def test_a_repeated_yes_adds_nothing(self, env, ndr):
        env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW)
        before = timeline(env, ndr.id)
        env.queue.enqueue(ndr.id, WriteAction.REATTEMPT, TOMORROW)
        assert timeline(env, ndr.id) == before


# ---------------------------------------------------------------------------
# 7. Endpoints
# ---------------------------------------------------------------------------


@pytest.fixture
def web(tms, tmp_path, clock):
    engine = empty_engine(tmp_path)
    settings = Settings(
        _env_file=None,
        tms_base_url=BASE_URL,
        tms_api_key=tms.api_key,
        database_url=engine.url.render_as_string(hide_password=False),
        app_secret="test-app-secret",
        cron_secret="test-cron-secret",
        webhook_secret="test-webhook-secret",
    )
    app = create_app(settings, transport=tms.transport(), clock=clock)
    with TestClient(app) as client:
        yield SimpleNamespace(http=client, tms=tms, clock=clock, sessions=make_session_factory(engine))
    engine.dispose()


WEBHOOK = "/api/webhooks/tms/test-webhook-secret"
CRON = {"Authorization": "Bearer test-cron-secret"}


class TestEndpoints:
    @pytest.mark.parametrize("wrap", [lambda e: e, lambda e: {"event": "ndr.created", "data": e}, lambda e: {"ndr": e}])
    def test_webhook_loads_the_ndr(self, web, wrap):
        event = web.tms.add_ndr()
        assert web.http.post(WEBHOOK, json=wrap(event)).status_code == 202
        assert count(web, Ndr, Ndr.awb == event["awb"]) == 1

    def test_webhook_data_is_not_trusted(self, web):
        event = web.tms.add_ndr(brand="Plum")
        web.http.post(WEBHOOK, json=event | {"brand": "Fake"})
        with web.sessions() as s:
            assert s.scalars(select(Ndr)).one().brand == "Plum"

    def test_repeated_webhook_is_harmless(self, web):
        event = web.tms.add_ndr()
        assert [web.http.post(WEBHOOK, json=event).status_code for _ in range(3)] == [202] * 3
        assert count(web, Ndr) == 1

    def test_webhook_for_an_unknown_shipment_is_ignored(self, web):
        assert web.http.post(WEBHOOK, json={"awb": "NOPE"}).status_code == 202
        assert count(web, Ndr) == 0

    def test_webhook_answers_even_when_the_tms_is_down(self, web):
        event = web.tms.add_ndr()
        web.tms.fail_next(Fault.ERROR_BEFORE, times=1000)
        assert web.http.post(WEBHOOK, json=event).status_code == 202

    @pytest.mark.parametrize("body", [b"", b"not json", b"[]", b"{}", b'{"awb": 5}', b'{"data": null}'])
    def test_webhook_refuses_a_bad_body(self, web, body):
        assert web.http.post(WEBHOOK, content=body).status_code == 400
        assert web.tms.requests == []

    @pytest.mark.parametrize(
        "body",
        [b"[" * 100_000, b'{"awb": "\\ud800"}', b'{"awb": "' + b"A" * 101 + b'"}'],
        ids=["nested too deeply", "invalid character", "too long"],
    )
    def test_webhook_refuses_a_malformed_body(self, web, body):
        assert web.http.post(WEBHOOK, content=body).status_code == 400
        assert web.tms.requests == []

    def test_the_request_log_is_off_because_the_path_holds_the_secret(self, web):
        """uvicorn logs every request path at INFO."""
        logger = logging.getLogger("uvicorn.access")
        logger.setLevel(logging.INFO)
        create_app(web.http.app.state.settings)
        assert not logger.isEnabledFor(logging.INFO)

    def test_webhook_needs_the_right_secret(self, web):
        event = web.tms.add_ndr()
        assert web.http.post("/api/webhooks/tms/wrong", json=event).status_code == 404
        assert web.tms.requests == []

    def test_scheduled_work_loads_new_ndrs(self, web):
        for _ in range(3):
            web.tms.add_ndr()
        reply = web.http.post("/api/cron/tick", headers=CRON)
        assert reply.status_code == 200
        assert reply.json()["ndrs_created"] == 3

    def test_scheduled_work_finishes_waiting_writes(self, web):
        web.tms.add_ndr()
        web.http.post("/api/cron/tick", headers=CRON)
        queue = web.http.app.state.write_queue
        with web.sessions() as s:
            ndr_id = s.scalars(select(Ndr.id)).one()
        write_id = queue.enqueue(ndr_id, WriteAction.REATTEMPT, TOMORROW)
        assert web.http.post("/api/cron/tick", headers=CRON).json()["writes_finished"] == 1
        with web.sessions() as s:
            assert s.get(TmsWrite, write_id).status == WriteStatus.CONFIRMED

    def test_writes_are_finished_even_when_loading_fails(self, web):
        event = web.tms.add_ndr()
        web.http.post(WEBHOOK, json=event)
        with web.sessions() as s:
            ndr_id = s.scalars(select(Ndr.id)).one()
        web.http.app.state.write_queue.enqueue(ndr_id, WriteAction.REATTEMPT, TOMORROW)
        web.tms.fail_path("/v1/ndr", Fault.ERROR_BEFORE)
        assert web.http.post("/api/cron/tick", headers=CRON).status_code == 200
        assert len(web.tms.bookings(event["awb"])) == 1

    @pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": "test-cron-secret"}])
    def test_scheduled_work_needs_the_secret(self, web, headers):
        assert web.http.post("/api/cron/tick", headers=headers).status_code == 401
        assert web.tms.requests == []


# ---------------------------------------------------------------------------
# 8. Secrets and personal data
# ---------------------------------------------------------------------------


class TestSafety:
    def test_tms_keys_are_encrypted_in_the_database(self, env):
        with env.sessions() as s:
            row = s.get(TmsAccount, env.account_id)
        stored = " ".join(str(getattr(row, c.name)) for c in TmsAccount.__table__.columns)
        assert env.tms.api_key not in stored
        assert env.box.decrypt(row.encrypted_key) == env.tms.api_key

    def test_the_same_key_gives_the_same_account(self, env):
        with env.sessions.begin() as s:
            again = get_or_create_account(s, env.box, env.tms.api_key, BASE_URL).id
            other = get_or_create_account(s, env.box, "another-key", BASE_URL).id
        assert again == env.account_id
        assert other != env.account_id

    def test_two_first_requests_share_one_account(self, env):
        class SlowBox(SecretBox):
            """Another request saves the same new key while this one is still encrypting it."""

            def encrypt(self, text):
                with env.sessions.begin() as s:
                    get_or_create_account(s, env.box, text, BASE_URL)
                return super().encrypt(text)

        with env.sessions.begin() as s:
            account = get_or_create_account(s, SlowBox("test-app-secret"), "new-key", BASE_URL)
            assert env.box.decrypt(account.encrypted_key) == "new-key"
        assert count(env, TmsAccount, TmsAccount.key_fingerprint == env.box.fingerprint("new-key")) == 1

    def test_a_different_app_secret_cannot_read_the_key(self, env):
        token = env.box.encrypt("secret")
        assert SecretBox("test-app-secret").decrypt(token) == "secret"
        with pytest.raises(ValueError):
            SecretBox("something-else").decrypt(token)

    def test_logs_hold_no_keys_or_personal_data(self, env, caplog):
        caplog.set_level(logging.DEBUG)
        event = env.tms.add_ndr(customer_name="Zubeida Quadros")
        env.intake.ingest_awb(env.account_id, event["awb"])
        with env.sessions() as s:
            ndr_id = s.scalars(select(Ndr.id)).one()
        env.tms.fail_next(Fault.ERROR_BEFORE, times=2)
        env.queue.process(env.queue.enqueue(ndr_id, WriteAction.ADDRESS, ADDRESS))
        env.tms.fail_next(Fault.LOST_RESPONSE, times=1000)
        env.queue.process(env.queue.enqueue(ndr_id, WriteAction.REATTEMPT, TOMORROW))
        env.tms.break_event(env.tms.add_ndr(customer_name="Zubeida Quadros")["ndr_id"], "awb")
        env.tms.clear_faults()
        env.intake.sync(env.account_id)
        secrets = [env.tms.api_key, "Zubeida", event["customer"]["phone"], event["address"]["line1"], ADDRESS["line1"]]
        assert caplog.text, "failures should be logged"
        assert [x for x in secrets if x in caplog.text] == []

    def test_database_errors_do_not_show_personal_data(self, env, ndr):
        with env.sessions() as s:
            row = s.get(Ndr, ndr.id)
        copy = {c.name: getattr(row, c.name) for c in Ndr.__table__.columns if c.name != "id"}
        with pytest.raises(IntegrityError) as error, env.sessions.begin() as s:
            s.add(Ndr(**copy))
        assert row.customer_phone not in str(error.value)

    def test_errors_and_objects_do_not_show_the_key(self, env):
        env.tms.fail_next(Fault.CONNECT_ERROR, times=1000)
        with pytest.raises(TmsUnavailable) as error:
            env.client.get_shipment("ANY")
        assert env.tms.api_key not in str(error.value) + repr(error.value) + repr(env.client)

    def test_settings_do_not_show_secrets(self):
        settings = Settings(
            _env_file=None,
            tms_base_url=BASE_URL,
            tms_api_key="key-123",
            database_url="sqlite://",
            app_secret="app-123",
            cron_secret="cron-123",
            webhook_secret="hook-123",
        )
        assert not any(x in repr(settings) for x in ("key-123", "app-123", "cron-123", "hook-123"))

    def test_missing_settings_stop_the_app(self, monkeypatch):
        for name in ("TMS_API_KEY", "APP_SECRET", "CRON_SECRET", "WEBHOOK_SECRET", "DATABASE_URL"):
            monkeypatch.delenv(name, raising=False)
        with pytest.raises(ValueError):
            Settings(_env_file=None)

    @pytest.mark.parametrize("missing", ["tms_api_key", "database_url", "app_secret", "cron_secret", "webhook_secret"])
    def test_a_missing_setting_does_not_show_the_others(self, monkeypatch, missing):
        names = ["tms_api_key", "database_url", "app_secret", "cron_secret", "webhook_secret"]
        for name in names:
            monkeypatch.delenv(name.upper(), raising=False)
        values = {name: f"start{i}-{uuid.uuid4()}-end{i}" for i, name in enumerate(names) if name != missing}
        with pytest.raises(ValueError) as error:
            Settings(_env_file=None, **values)
        shown = "".join(traceback.format_exception(error.value))
        assert missing in shown
        # A long message is cut in the middle, so look for either end of each value.
        assert not any(v[:6] in shown or v[-4:] in shown for v in values.values())

    @pytest.mark.parametrize("name", ["tms_api_key", "database_url", "app_secret", "cron_secret", "webhook_secret"])
    def test_a_blank_setting_stops_the_app(self, name):
        values = {
            "tms_api_key": "key-123",
            "database_url": "sqlite://",
            "app_secret": "app-123",
            "cron_secret": "cron-123",
            "webhook_secret": "hook-123",
        }
        Settings(_env_file=None, **values)
        with pytest.raises(ValueError):
            Settings(_env_file=None, **values | {name: ""})
