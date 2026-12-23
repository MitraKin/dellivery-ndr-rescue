"""Day 2 test cases: reading messages, masking, the AI call, replies, decisions, the conversation, hooks and web chat.

These tests define what Day 2 must do. The interfaces they use are described in features/day2/plan.md.
Time is simulated. Nothing here calls the real TMS or the real AI. All names and addresses are invented.
"""

import json
import logging
import os
import re
import string
import subprocess
import sys
import threading
import time
import tomllib
from collections import deque
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError

from app.agent.address import AddressParts, city_for, may_hold_address, read_address
from app.agent.decide import Reading, SaveResult, decide, report
from app.agent.engine import NdrNotFound
from app.agent.readers import (
    DayProblem,
    Signal,
    check_day,
    last_day,
    read_days,
    read_language,
    read_signal,
    read_slots,
    resolve_day,
)
from app.agent.replies import ReplyKey, render
from app.agent.types import Ask, Language, Outcome, RescueRequest, State, Step
from app.clock import IST
from app.config import Settings
from app.db.models import AiCall, Conversation, Message, Ndr, OptOut, TimelineEvent, TmsAccount, TmsWrite
from app.db.session import make_session_factory
from app.llm.client import AiClient, AiUnavailable
from app.llm.masking import KnownDetails, MaskedText, mask
from app.llm.schemas import DayWord, Intent, Understanding
from app.main import create_app
from app.tms.client import TmsClient
from app.tms.writes import Slot, WriteAction, WriteStatus
from tests.fake_tms.server import FakeTms, Fault
from tests.test_day1 import BASE_URL, START, FakeClock, empty_engine

ROOT = Path(__file__).parent.parent
SAMPLES = [json.loads(line) for line in (ROOT / "data/sample_conversations.jsonl").read_text("utf-8").splitlines()]
TEMPLATES = {language: ROOT / f"app/agent/templates/{language.value}.toml" for language in Language}

EN, HI, HINGLISH, TA = Language.EN, Language.HI, Language.HINGLISH, Language.TA
MORNING, AFTERNOON, EVENING = Slot.MORNING, Slot.AFTERNOON, Slot.EVENING
TUE, WED, THU, FRI, SAT, SUN, MON = (date(2026, 12, 22) + timedelta(days=n) for n in range(7))  # START is the Tuesday
DESK_CONTACT = "desk@example.test"
PERSON = {
    "customer_name": "Zubeida Quadros",
    "address": {"line1": "221B, Lotus Gali", "landmark": None, "city": "Mumbai", "pincode": "400001"},
}
NEW_ADDRESS = "The address is wrong. It is B-17, Green Park Extension, near SBI ATM, pincode 400021"
SAVED_ADDRESS = {
    "line1": "B-17, Green Park Extension",
    "landmark": "SBI ATM",
    "city": "Mumbai",
    "pincode": "400021",
}
TOMORROW_EVENING = {"intent": "reschedule", "day": "tomorrow", "slot": "evening"}


def at(day, hour, minute=0):
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=IST)


def sample_turns(action=None):
    """Every distinct first message in the samples, with its language and expected outcome."""
    seen = {}
    for sample in SAMPLES:
        if sample["customer_turns"] and action in (None, sample["gold"]["action"]):
            seen.setdefault(sample["customer_turns"][0], sample)
    return seen


# ---------------------------------------------------------------------------
# The fake AI. It answers the way Command Code did in our tests on 22 Dec 2026.
# ---------------------------------------------------------------------------


class FakeAi:
    """Stands in for the Command Code API. It only knows the answers a test gives it."""

    def __init__(self, clock):
        self._clock = clock
        self._next = deque()
        self._lock = threading.Lock()
        self.meanings = {}  # masked text -> fields
        self.requests = []  # each has url, headers, body, said
        self.before = lambda: None  # runs before each answer

    def transport(self):
        return httpx.MockTransport(self._handle)

    def will_answer(self, **fields):
        self._next.append(("answer", fields))

    def will_fail(self, how, times=1):
        """how: timeout, connect, 500, 429, not_json, only_text, refusal"""
        self._next.extend([("fail", how)] * times)

    def _handle(self, request):
        body = json.loads(request.content)
        said = body["messages"][-1]["content"]
        if not isinstance(said, str):
            said = "".join(part.get("text", "") for part in said)
        with self._lock:
            self.requests.append(SimpleNamespace(url=str(request.url), headers=request.headers, body=body, said=said))
            kind, value = self._next.popleft() if self._next else ("answer", self._known(said))
        self.before()
        if kind == "fail":
            return self._fail(request, value)
        fields = {"day": None, "day_of_month": None, "slot": None, "language": "en"} | value
        tool = body["tools"][0]["name"]
        return self._reply([{"type": "tool_use", "id": "tool-1", "name": tool, "input": fields}], "tool_use")

    def _known(self, said):
        for text, fields in self.meanings.items():
            if text in said:
                return fields
        return {"intent": "unclear"}

    def _fail(self, request, how):
        if how == "timeout":
            self._clock.sleep(10)
            raise httpx.ReadTimeout("too slow", request=request)
        if how == "connect":
            raise httpx.ConnectError("no route", request=request)
        if how == "not_json":
            return httpx.Response(200, content=b"<html>Bad gateway</html>")
        if how == "only_text":
            return self._reply([{"type": "text", "text": "Sure! Your delivery is free."}], "end_turn")
        if how == "refusal":
            return self._reply([], "refusal")
        return httpx.Response(int(how), json={"error": {"type": "error", "message": "failed"}})

    @staticmethod
    def _reply(content, stop_reason):
        usage = {"input_tokens": 900, "output_tokens": 60}
        return httpx.Response(200, json={"content": content, "stop_reason": stop_reason, "usage": usage})


# ---------------------------------------------------------------------------
# The app, wired together with the fake TMS and the fake AI
# ---------------------------------------------------------------------------


class RealTime(FakeClock):
    """Starts on the test date, then runs like a real clock.

    For tests with several threads. With a plain FakeClock, the threads that wait would use up
    the 45 seconds before the thread that works is done.
    """

    def __init__(self):
        super().__init__()
        self._first = super().now()
        self._started = time.monotonic()

    def now(self):
        return self._first + timedelta(seconds=time.monotonic() - self._started)

    def sleep(self, seconds):
        time.sleep(seconds)


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def tms(clock):
    return FakeTms(clock)


@pytest.fixture
def ai(clock):
    return FakeAi(clock)


def build(tms, ai, clock, tmp_path, **settings):
    engine = empty_engine(tmp_path)
    values = {
        "tms_base_url": BASE_URL,
        "tms_api_key": tms.api_key,
        "database_url": engine.url.render_as_string(hide_password=False),
        "app_secret": "test-app-secret",
        "cron_secret": "test-cron-secret",
        "webhook_secret": "test-webhook-secret",
        "cmd_api_key": "test-cmd-key",
        "cmd_model": "claude-haiku-5-5",
        "eval_hooks_enabled": True,
        "desk_contact": DESK_CONTACT,
    }
    config = Settings(_env_file=None, **values | settings)
    app = create_app(config, transport=tms.transport(), ai_transport=ai.transport(), clock=clock)
    return SimpleNamespace(
        app=app,
        engine=app.state.engine,
        queue=app.state.write_queue,
        sessions=make_session_factory(engine),
        db=engine,
        tms=tms,
        ai=ai,
        clock=clock,
    )


@pytest.fixture
def desk(tms, ai, clock, tmp_path):
    """The whole app, used directly instead of over HTTP."""
    built = build(tms, ai, clock, tmp_path)
    yield built
    built.db.dispose()


@pytest.fixture
def web(desk):
    """The same app over HTTP."""
    with TestClient(desk.app) as http:
        yield SimpleNamespace(**vars(desk), http=http)


class Chat:
    """One conversation, as a customer sees it."""

    def __init__(self, desk, awb):
        self.desk = desk
        self.awb = awb
        started = desk.engine.start(desk.app.state.account_id(), awb)
        self.id = started.public_id
        self.opening = started.messages

    def say(self, text, **meaning):
        """Send a message. meaning is what the fake AI should answer, if it is asked."""
        if meaning:
            self.desk.ai.will_answer(**meaning)
        return "\n".join(self.desk.engine.handle(self.id, text))

    @property
    def row(self):
        with self.desk.sessions() as s:
            return s.scalars(select(Conversation).where(Conversation.public_id == self.id)).one()

    @property
    def step(self):
        return Step(self.row.step)

    def messages(self, sender=None):
        with self.desk.sessions() as s:
            query = select(Message).where(Message.conversation_id == self.row.id).order_by(Message.id)
            return [m for m in s.scalars(query) if sender in (None, m.sender)]

    @property
    def keys(self):
        """The reply keys of the bot's last message."""
        return self.messages("bot")[-1].template.split(",")

    def all_keys(self):
        return [message.template.split(",") for message in self.messages("bot")]

    @property
    def shipment(self):
        return self.desk.tms.shipments[self.awb]

    @property
    def bookings(self):
        return self.desk.tms.bookings(self.awb)

    def events(self):
        with self.desk.sessions() as s:
            query = select(TimelineEvent).where(TimelineEvent.ndr_pk == self.row.ndr_pk).order_by(TimelineEvent.id)
            return list(s.scalars(query))

    def writes(self):
        """The changes sent to the TMS for this shipment, by the last part of their path."""
        path = f"/v1/shipments/{self.awb}/"
        return [r.path.removeprefix(path) for r in self.desk.tms.requests if r.path.startswith(path)]


def open_chat(desk, **ndr):
    details = PERSON | {"reason_code": "CUSTOMER_NOT_REACHABLE", "brand": "Plum", "preferred_language": "en"} | ndr
    return Chat(desk, desk.tms.add_ndr(**details)["awb"])


def tick(desk):
    """What the scheduled work does for conversations."""
    desk.queue.process_due()
    desk.engine.settle()


@pytest.fixture
def chat(desk):
    return open_chat(desk)


@pytest.fixture
def asked(chat):
    """A chat where we have just asked: tomorrow evening, is this correct?"""
    chat.say("Please come tomorrow evening", **TOMORROW_EVENING)
    assert chat.step is Step.CONFIRMING
    return chat


@pytest.fixture
def stored(desk):
    """A conversation put straight into the database, for tests that come before the engine is built."""
    account_id = desk.app.state.account_id()
    awb = desk.tms.add_ndr(**PERSON)["awb"]
    assert desk.app.state.intake.ingest_awb(account_id, awb)
    now = desk.clock.now()
    with desk.sessions.begin() as s:
        row = Conversation(
            public_id="public-1",
            ai_session_id="random-1",
            ndr_pk=s.scalars(select(Ndr.id)).one(),
            step="waiting",
            language="en",
            control="bot",
            request={},
            unclear_count=0,
            desk_replied=False,
            link_owed=False,
            shipment_read_at=now,
            started_at=now,
        )
        s.add(row)
    return SimpleNamespace(row=row, awb=awb)


class Crash(BaseException):
    """The app was stopped. Not an Exception, so no handler can tidy up as if nothing happened."""


# ---------------------------------------------------------------------------
# Feature 1. Foundations
# ---------------------------------------------------------------------------


class TestDay2Foundations:
    BASE = {
        "tms_api_key": "k",
        "database_url": "sqlite://",
        "app_secret": "a",
        "cron_secret": "c",
        "webhook_secret": "w",
    }

    def test_new_settings_have_safe_defaults(self, monkeypatch):
        for name in ("CMD_API_KEY", "CMD_MODEL", "EVAL_HOOKS_ENABLED"):
            monkeypatch.delenv(name, raising=False)
        settings = Settings(_env_file=None, **self.BASE)
        assert settings.eval_hooks_enabled is False
        assert settings.cmd_api_key is None
        assert settings.cmd_model == "claude-haiku-5-5"
        assert settings.cmd_base_url == "https://api.commandcode.ai/provider/v1"
        assert (settings.ai_timeout_seconds, settings.turn_budget_seconds) == (10, 45)

    def test_the_ai_key_is_not_shown(self):
        assert "cmd-123" not in repr(Settings(_env_file=None, **self.BASE, cmd_api_key="cmd-123"))

    def test_a_write_can_be_given_less_time(self, desk, stored):
        desk.tms.fail_next(Fault.CONNECT_ERROR, times=1000)
        write_id = desk.queue.enqueue(stored.row.ndr_pk, WriteAction.PREPAID, {})
        deadline = desk.clock.now() + timedelta(seconds=12)
        assert desk.queue.process(write_id, deadline=deadline) is WriteStatus.SENT
        assert desk.clock.now() <= deadline

    def test_the_fake_tms_says_if_an_ndr_is_open(self, desk, stored):
        client = desk.app.state.client_for(desk.app.state.account_id())
        assert client.get_ndr(stored.awb).status == "open"
        client.confirm_rto(stored.awb, "test", idempotency_key="k1")
        assert client.get_ndr(stored.awb).status == "closed"

    def test_the_database_allows_one_current_conversation_per_shipment(self, desk, stored):
        row = stored.row
        copy = {c.name: getattr(row, c.name) for c in Conversation.__table__.columns if c.name not in ("id",)}
        with pytest.raises(IntegrityError), desk.sessions.begin() as s:
            s.add(Conversation(**copy | {"public_id": "another"}))
        with desk.sessions.begin() as s:
            s.add(Conversation(**copy | {"public_id": "older", "replaced_at": desk.clock.now()}))

    def test_the_database_keeps_one_opt_out_per_customer(self, desk):
        account_id = desk.app.state.account_id()
        with desk.sessions.begin() as s:
            s.add(OptOut(account_id=account_id, phone_hash="h", created_at=desk.clock.now()))
        with pytest.raises(IntegrityError), desk.sessions.begin() as s:
            s.add(OptOut(account_id=account_id, phone_hash="h", created_at=desk.clock.now()))

    def test_the_migration_matches_the_models(self, tmp_path):
        """Runs on a temporary SQLite file. The environment wins over .env, so the real database is never used."""
        env = os.environ | {name.upper(): value for name, value in self.BASE.items()}
        env["DATABASE_URL"] = f"sqlite:///{(tmp_path / 'migration_test.db').as_posix()}"
        for command in (["upgrade", "head"], ["check"], ["downgrade", "base"]):
            done = subprocess.run(
                [sys.executable, "-m", "alembic", *command], cwd=ROOT, env=env, capture_output=True, text=True
            )
            assert done.returncode == 0, f"{command}: {done.stdout}{done.stderr}"


# ---------------------------------------------------------------------------
# Feature 2. Yes, no, STOP, language, days and slots
# ---------------------------------------------------------------------------


class TestSignals:
    @pytest.mark.parametrize(
        "text",
        [
            "Yes, correct",
            "yes",
            "YES!!",
            "ok",
            "Haan sahi hai",
            "haan ji",
            "theek hai",
            "हाँ, सही है",
            "हां",
            "जी हाँ",
            "ஆம், சரி",
            "ஆமாம்",
            "சரி",
            "👍",
            " yes. ",
        ],
    )
    def test_yes(self, text):
        assert read_signal(text) is Signal.YES

    @pytest.mark.parametrize(
        "text", ["No", "no, wrong", "nahi", "Nahi, galat hai", "ji nahi", "नहीं", "जी नहीं", "இல்லை", "👎"]
    )
    def test_no(self, text):
        assert read_signal(text) is Signal.NO

    @pytest.mark.parametrize(
        "text",
        [
            "Haan chahiye. kal shaam mein aa jao bhaiya",
            "Haan, but shaam ko",
            "yes but in the morning",
            "Yes I want it. tomorrow evening works",
            "ok 400021",
            "not ok",
            "yes no",
            "sahi nahi hai",
            "हाँ चाहिए, कल शाम में आ जाइए।",
            "ஆம் வேண்டும். நாளை காலை வாருங்கள்.",
            "",
            "?",
        ],
    )
    def test_a_message_that_says_more_is_not_a_plain_yes(self, text):
        assert read_signal(text) not in (Signal.YES, Signal.STOP)

    @pytest.mark.parametrize("text", ["ha ha ha", "yes 👎", "no 👍", "👍👎"])
    def test_laughing_or_a_mixed_answer_is_neither_yes_nor_no(self, text):
        assert read_signal(text) is None

    @pytest.mark.parametrize(
        "text",
        [
            "STOP",
            "stop",
            " Stop. ",
            "Stop!!",
            "stop bhejna band karo",
            "please stop messaging me",
            "Don't message me again",
            "do not send me any more messages",
            "unsubscribe",
            "message mat karo",
            "message bhejna band karo",
            "मैसेज मत भेजो",
            "संदेश भेजना बंद करो",
            "மெசேஜ் அனுப்பாதீர்கள்",
            "STOP STOP",
            "pls stop",
            "unsubscribe me",
            "stop texting me",
            "never contact me again",
            "Don't come. Don't message me.",
            "मुझे मैसेज मत भेजो",
            "மெசேஜ் அனுப்பாதீங்க",
        ],
    )
    def test_stop(self, text):
        assert read_signal(text) is Signal.STOP

    @pytest.mark.parametrize(
        "text",
        [
            "Ghar band hai, message kar dena",
            "Shop band thi, aane se pehle message karo",
            "गेट बंद है, मैसेज करना",
            "aaj mat aana, kal message karna",
            "आज मत आना, कल मैसेज करना",
            "Don't come today, message me tomorrow",
            "Please do not leave it outside, message me first",
            "I never got any message from the courier",
            "Never got any message from the courier",
            "Do not ring the bell just message me",
            "Pehle message karna, mat aana bina bataye",
            "Message me don't call",
            "Kal aana mat message karna",
            "Gate band\nmessage karo",
            "They don't message me before coming",
            "You did not send me any message",
            "You never send me any messages",
            "I got your message, please don't cancel my order",
            "The contact number is wrong, don't call it",
            "message mila, order band mat karna",
            "order bhejna band karo",
            "contact me at the bus stop",
            "Bus Stop Road, message when you reach",
        ],
    )
    def test_a_message_word_and_a_stop_word_are_not_enough(self, text):
        """An opt-out can't be undone, so these must reach the AI. It can still report one."""
        assert read_signal(text) is not Signal.STOP

    @pytest.mark.parametrize(
        "text",
        [
            "You people are useless idiots, stop wasting my time",
            "तुम लोग बेकार हो, परेशान मत करो।",
            "Tum log bekaar ho, dimaag mat khao",
            "Pagal ho kya, baar baar message kyun",
            "நீங்கள் பயனற்றவர்கள், தொல்லை செய்யாதீர்கள்.",
            "Stop wasting my time, where is my parcel?",
            "near the bus stop",
            "Flat 4, Bus Stop Road, near City Stop, 400021",
            "Don't come today, come tomorrow",
            "kal mat aana, parso aana",
            "order band karo",
        ],
    )
    def test_anger_or_an_ordinary_stop_is_not_an_opt_out(self, text):
        assert read_signal(text) is not Signal.STOP

    def test_every_sample_message(self):
        for sample in SAMPLES:
            turns = sample["customer_turns"]
            for number, text in enumerate(turns):
                is_yes = len(turns) > 1 and number == len(turns) - 1
                is_stop = sample["gold"]["action"] == "opt_out"
                signal = read_signal(text)
                assert (signal is Signal.YES) == is_yes, text
                assert (signal is Signal.STOP) == is_stop, text

    @pytest.mark.parametrize(
        ("text", "language"),
        [
            ("कल शाम को", HI),
            ("पता गलत है। B-17, Green Park Extension", HI),
            ("நாளை மாலை", TA),
            ("Address galat hai. B-17, Green Park Extension", HINGLISH),
            ("Haan sahi hai", HINGLISH),
            ("The address is wrong. It is B-17", EN),
            ("B-17, Main Road, near the temple", EN),
            ("It is near the main gate", EN),
            ("main ghar pe hoon", HINGLISH),
            ("STOP", None),
            ("yes", None),
            ("ok", None),
            ("400021", None),
            ("👍", None),
        ],
    )
    def test_the_language_is_read_only_when_it_is_clear(self, text, language):
        assert read_language(text) is language

    def test_no_sample_is_read_as_the_wrong_language(self):
        for sample in SAMPLES:
            for text in sample["customer_turns"]:
                assert read_language(text) in (None, Language(sample["language"])), text


class TestDays:
    @pytest.mark.parametrize(
        ("text", "days"),
        [
            ("today", {TUE}),
            ("aaj shaam ko", {TUE}),
            ("आज", {TUE}),
            ("இன்று", {TUE}),
            ("Tomorrow please", {WED}),
            ("kal", {WED}),
            ("कल शाम", {WED}),
            ("நாளை மாலை", {WED}),
            ("day after tomorrow", {THU}),
            ("parso", {THU}),
            ("parson subah", {THU}),
            ("परसों", {THU}),
            ("நாளை மறுநாள் காலை", {THU}),
            ("on Friday", {FRI}),
            ("shukravar ko", {FRI}),
            ("शुक्रवार को", {FRI}),
            ("வெள்ளிக்கிழமை", {FRI}),
            ("Sunday", {SUN}),
            ("raviwar", {SUN}),
            ("रविवार", {SUN}),
            ("ஞாயிற்றுக்கிழமை", {SUN}),
            ("on 24 December", {THU}),
            ("24 Dec", {THU}),
            ("24 tarikh ko", {THU}),
            ("24 तारीख", {THU}),
            ("२४ तारीख", {THU}),
            ("24th December", {THU}),
            ("December 24", {THU}),
            ("24 दिसंबर", {THU}),
            ("24 டிசம்பர்", {THU}),
            ("24 தேதி", {THU}),
            ("5 जनवरी", {date(2027, 1, 5)}),
            ("5 ஜனவரி", {date(2027, 1, 5)}),
            ("somwar", {MON}),
            ("mangalwar", {TUE}),
            ("budhwar", {WED}),
            ("guruwar", {THU}),
            ("shukrawar ko", {FRI}),
            ("shaniwar", {SAT}),
            ("நாளைக்கு வாங்க", {WED}),
            ("on 24th", set()),
            ("kal nahi, parso", {WED, THU}),
            ("Kalkaji mein rehta hoon", set()),
            ("Flat 24, Sector 21", set()),
            ("400021", set()),
            ("send it soon", set()),
        ],
    )
    def test_reads_the_day(self, text, days):
        assert read_days(text, TUE) == days

    def test_a_date_that_has_passed_means_next_month(self):
        assert read_days("5 tarikh", TUE) == {date(2027, 1, 5)}

    @pytest.mark.parametrize(
        ("text", "slots"),
        [
            ("morning", {MORNING}),
            ("subah", {MORNING}),
            ("सुबह", {MORNING}),
            ("காலை", {MORNING}),
            ("in the afternoon", {AFTERNOON}),
            ("dopahar", {AFTERNOON}),
            ("दोपहर", {AFTERNOON}),
            ("மதியம்", {AFTERNOON}),
            ("evening", {EVENING}),
            ("shaam", {EVENING}),
            ("sham ko", {EVENING}),
            ("शाम", {EVENING}),
            ("மாலை", {EVENING}),
            ("10 am", {MORNING}),
            ("8 baje", {MORNING}),
            ("11 baje", {MORNING}),
            ("12 baje", {AFTERNOON}),
            ("2 pm", {AFTERNOON}),
            ("3:30 pm", {AFTERNOON}),
            ("4 pm", {EVENING}),
            ("5 baje", {EVENING}),
            ("7 baje", {EVENING}),
            ("५ बजे", {EVENING}),
            ("5pm", {EVENING}),
            ("come at 10am", {MORNING}),
            ("raat 8 baje", {EVENING}),
            ("raat ko 8 baje", {EVENING}),
            ("रात 8 बजे", {EVENING}),
            ("shaam 8 baje", {EVENING}),
            ("8 baje shaam ko", {EVENING}),
            ("மாலை 8 மணி", {EVENING}),
            ("subah 7 baje", {MORNING}),
            ("सुबह 7 बजे", {MORNING}),
            ("at night", {EVENING}),
            ("இரவு", {EVENING}),
            ("சாயங்காலம்", {EVENING}),
            ("subah nahi, 5 baje aana", {MORNING, EVENING}),
            ("subah ya shaam", {MORNING, EVENING}),
            ("any time", set()),
            ("Flat 5", set()),
        ],
    )
    def test_reads_the_slot(self, text, slots):
        assert read_slots(text) == slots

    def test_every_sample_day_and_slot(self):
        for text, sample in sample_turns("reattempt").items():
            gold = sample["gold"]
            assert read_days(text, TUE) == {TUE + timedelta(days=gold["day_offset"])}, text
            assert read_slots(text) == {Slot(gold["slot"])}, text

    @pytest.mark.parametrize(
        ("word", "day_of_month", "day"),
        [
            (DayWord.TODAY, None, TUE),
            (DayWord.TOMORROW, None, WED),
            (DayWord.DAY_AFTER_TOMORROW, None, THU),
            (DayWord.TUESDAY, None, TUE),
            (DayWord.MONDAY, None, MON),
            (DayWord.SUNDAY, None, SUN),
            (None, 24, THU),
            (None, 5, date(2027, 1, 5)),
            (None, 31, date(2026, 12, 31)),
            (None, None, None),
        ],
    )
    def test_turns_the_ai_answer_into_a_date(self, word, day_of_month, day):
        assert resolve_day(word, day_of_month, TUE) == day

    def test_a_day_the_month_does_not_have_moves_on(self):
        assert resolve_day(None, 31, date(2027, 2, 1)) == date(2027, 3, 31)

    def test_later_is_always_too_far_ahead(self):
        assert resolve_day(DayWord.LATER, None, TUE) > TUE + timedelta(days=3)

    @pytest.mark.parametrize("today", [MON, TUE, WED, THU, FRI, SAT, SUN])
    def test_later_never_blames_a_sunday(self, today):
        """Someone who says "next week" must not hear that we don't deliver on Sundays."""
        found = check_day(resolve_day(DayWord.LATER, None, today), EVENING, at(today, 8))
        assert found.problem is DayProblem.TOO_FAR


class TestDayRules:
    NOON = START

    @pytest.mark.parametrize("day", [TUE, WED, THU, FRI])
    def test_today_to_three_days_ahead_is_fine(self, day):
        found = check_day(day, EVENING, self.NOON)
        assert (found.day, found.problem) == (day, None)

    @pytest.mark.parametrize(
        ("today", "wanted", "offered", "problem"),
        [
            (FRI, SUN, MON, DayProblem.SUNDAY),
            (SAT, SUN, MON, DayProblem.SUNDAY),
            (SUN, SUN, MON, DayProblem.SUNDAY),
            (THU, SUN, SAT, DayProblem.SUNDAY),
            (TUE, SAT, FRI, DayProblem.TOO_FAR),
            (MON, MON + timedelta(days=7), MON + timedelta(days=3), DayProblem.TOO_FAR),
            (THU, MON, SAT, DayProblem.TOO_FAR),
            (TUE, SUN, FRI, DayProblem.SUNDAY),
        ],
    )
    def test_offers_the_nearest_valid_day(self, today, wanted, offered, problem):
        found = check_day(wanted, EVENING, at(today, 8))
        assert (found.day, found.problem) == (offered, problem)

    @pytest.mark.parametrize(
        ("slot", "hour", "minute", "fine"),
        [
            (MORNING, 11, 59, True),
            (MORNING, 12, 0, False),
            (AFTERNOON, 16, 59, True),
            (AFTERNOON, 17, 0, False),
            (EVENING, 20, 59, True),
            (EVENING, 21, 0, False),
        ],
    )
    def test_a_slot_that_is_over_today_moves_to_the_next_day(self, slot, hour, minute, fine):
        found = check_day(TUE, slot, at(TUE, hour, minute))
        assert (found.day, found.problem) == ((TUE, None) if fine else (WED, DayProblem.SLOT_OVER))

    def test_a_slot_that_is_over_on_saturday_moves_to_monday(self):
        assert check_day(SAT, MORNING, at(SAT, 13)).day == MON

    def test_a_day_without_a_slot_is_fine_until_the_last_slot_ends(self):
        assert check_day(TUE, None, at(TUE, 20)).problem is None
        assert check_day(TUE, None, at(TUE, 21, 30)).day == WED

    def test_a_day_that_has_passed_is_moved(self):
        found = check_day(TUE, EVENING, at(WED, 0, 5))
        assert (found.day, found.problem) == (WED, DayProblem.SLOT_OVER)

    def test_uses_the_indian_date_not_utc(self):
        """At 1am in India it is still the day before in UTC."""
        now = at(WED, 1).astimezone(UTC)
        assert check_day(SAT, EVENING, now).problem is None
        assert last_day(now) == SAT

    @pytest.mark.parametrize(("today", "last"), [(TUE, FRI), (WED, SAT), (THU, SAT), (FRI, MON)])
    def test_the_last_day_we_name_is_never_a_sunday(self, today, last):
        assert last_day(at(today, 12)) == last

    def test_every_offer_is_a_day_the_tms_accepts(self):
        for start in range(14):
            now = at(TUE + timedelta(days=start), 22)
            for ahead in range(-2, 40):
                for slot in (*Slot, None):
                    found = check_day(now.date() + timedelta(days=ahead), slot, now)
                    assert found.day.weekday() != 6
                    assert now.date() < found.day <= now.date() + timedelta(days=3)


# ---------------------------------------------------------------------------
# Feature 3. Address reader
# ---------------------------------------------------------------------------


class TestAddressReader:
    def test_every_sample_address(self):
        turns = sample_turns("address_update")
        assert len(turns) == 50  # 55 conversations, 5 of them repeats
        for text, sample in turns.items():
            gold, found = sample["gold"], read_address(text)
            assert (found.line1, found.landmark) == (gold["line1"], gold["landmark"]), text
            wrong = gold["must_reject_pincode"]
            assert (found.pincode, found.bad_pincode) == ((None, wrong) if wrong else (gold["pincode"], None)), text

    def test_no_other_sample_is_read_as_an_address(self):
        for sample in SAMPLES:
            if sample["gold"]["action"] != "address_update":
                for text in sample["customer_turns"]:
                    found = read_address(text)
                    assert not (found.line1 or found.landmark or found.pincode or found.bad_pincode), text

    @pytest.mark.parametrize("text", ["Sorry, it is 400021", "400021", "400 021", "माफ़ कीजिए, 400021 है", "४०००२१"])
    def test_reads_a_pincode_we_asked_for(self, text):
        assert read_address(text, Ask.PINCODE).pincode == "400021"

    @pytest.mark.parametrize(
        ("text", "wrong"), [("40002", "40002"), ("pincode 40002", "40002"), ("4000211", "4000211")]
    )
    def test_a_pincode_with_the_wrong_length_is_reported(self, text, wrong):
        found = read_address(text, Ask.PINCODE)
        assert (found.pincode, found.bad_pincode) == (None, wrong)

    def test_takes_the_part_we_asked_for(self):
        assert read_address("B-17, Green Park Extension", Ask.LINE1).line1 == "B-17, Green Park Extension"
        assert read_address("SBI ATM", Ask.LANDMARK).landmark == "SBI ATM"
        assert read_address("near SBI ATM", Ask.LANDMARK).landmark == "SBI ATM"
        assert read_address("Hanuman temple ke paas", Ask.LANDMARK).landmark == "Hanuman temple"
        assert read_address("Thane", Ask.CITY).city == "Thane"

    def test_takes_everything_when_the_customer_sends_more_than_we_asked(self):
        found = read_address("B-17, Green Park Extension, near SBI ATM, pincode 400021", Ask.LINE1)
        assert (found.line1, found.landmark, found.pincode) == ("B-17, Green Park Extension", "SBI ATM", "400021")

    @pytest.mark.parametrize("asked_for", [Ask.LINE1, Ask.LANDMARK, Ask.CITY])
    @pytest.mark.parametrize(
        "text",
        ["cancel kar do", "I want a refund", "discount do", "online pay karna hai", "रद्द कीजिए", "ரத்து செய்யுங்கள்"],
    )
    def test_a_clear_request_is_not_an_address_part(self, asked_for, text):
        found = read_address(text, asked_for)
        assert (found.line1, found.landmark, found.city) == (None, None, None)

    def test_words_alone_are_not_a_house_number(self):
        assert read_address("why do you keep asking", Ask.LINE1).line1 is None

    def test_missing_parts_are_left_empty(self):
        found = read_address("The address is wrong. It is B-17, Green Park Extension, pincode 400021")
        assert (found.line1, found.landmark, found.pincode) == ("B-17, Green Park Extension", None, "400021")

    def test_the_rest_of_the_message_is_kept_for_the_day_reader(self):
        """A landmark called Morning Star School is not a morning slot."""
        found = read_address(
            "Address is wrong. It is B-17, Green Park Extension, near Morning Star School, "
            "pincode 400021, come tomorrow evening"
        )
        assert found.landmark == "Morning Star School"
        assert "come tomorrow evening" in found.rest
        assert not [part for part in ("B-17", "Morning", "400021") if part in found.rest]

    @pytest.mark.parametrize(
        "line1",
        [
            "12, M.G. Road, 2nd Cross",
            "Flat 302, St. Marys Road, Sector 21",
            "B-17, Dr. Ambedkar Road, Gali 4",
            "House no. 14, 2nd Cross, Kamaraj Nagar",
            "H.No. 22, Lt. Col. Sharma Marg",
        ],
    )
    def test_a_dot_inside_an_address_does_not_cut_it(self, line1):
        """Losing the house number would send the courier to the wrong door."""
        found = read_address(f"Address galat hai. {line1}, near SBI ATM, pincode 560038")
        assert (found.line1, found.landmark, found.pincode) == (line1, "SBI ATM", "560038")

    @pytest.mark.parametrize(
        ("text", "landmark"),
        [
            ("B-17, Green Park Extension, pincode 560038. Don't cancel my order", None),
            ("B-17, Green Park Extension, 560038, main online pay karunga", None),
            ("B-17, Green Park Extension, near Online Mobile Store, 560038", "Online Mobile Store"),
        ],
    )
    def test_a_request_word_does_not_hide_a_full_address(self, text, landmark):
        found = read_address(text)
        assert (found.line1, found.landmark, found.pincode) == ("B-17, Green Park Extension", landmark, "560038")

    @pytest.mark.parametrize(
        ("text", "asked_for"),
        [
            ("400021, phone 1200000123", Ask.PINCODE),
            ("phone 1200000123, pincode 400021", Ask.PINCODE),
            ("pincode 400021. order 12345", None),
            ("order 12345, pincode 400021", None),
        ],
    )
    def test_another_number_does_not_replace_a_good_pincode(self, text, asked_for):
        found = read_address(text, asked_for)
        assert (found.pincode, found.bad_pincode) == ("400021", None)

    @pytest.mark.parametrize("text", ["1200000123", "kal 5 baje aana", "10 baje ke baad"])
    def test_a_phone_number_or_an_hour_is_not_a_wrong_pincode(self, text):
        assert read_address(text, Ask.PINCODE) == AddressParts(rest=text)

    @pytest.mark.parametrize("link", ["is", "hai", ":"])
    def test_small_words_after_pincode_are_not_part_of_the_address(self, link):
        found = read_address(f"B-17, Green Park Extension, pincode {link} 560038")
        assert (found.line1, found.pincode) == ("B-17, Green Park Extension", "560038")
        found = read_address(f"B-17, Green Park Extension, pincode {link} 5600")
        assert (found.line1, found.bad_pincode) == ("B-17, Green Park Extension", "5600")

    @pytest.mark.parametrize(
        ("text", "asked_for"),
        [
            ("kal shaam ko aana, pincode 400021", None),
            ("kal shaam ko aana 400021", Ask.PINCODE),
            ("near SBI ATM. kal shaam ko aana", Ask.LANDMARK),
            ("near SBI ATM, kal shaam ko aana", Ask.LANDMARK),
            ("B-17, Green Park Extension, near SBI ATM. kal shaam ko aana", Ask.LINE1),
            ("B-17, Green Park Extension. kal shaam ko aana", Ask.LINE1),
        ],
    )
    def test_a_day_sent_with_an_address_part_is_kept(self, text, asked_for):
        found = read_address(text, asked_for)
        assert found.rest.strip(" ,.") == "kal shaam ko aana"
        assert found.pincode == ("400021" if "400021" in text else None)
        assert found.landmark == ("SBI ATM" if "SBI" in text else None)
        assert found.line1 == ("B-17, Green Park Extension" if "B-17" in text else None)

    @pytest.mark.parametrize("asked_for", [Ask.LANDMARK, Ask.CITY])
    @pytest.mark.parametrize(
        "text",
        [
            "order wapas le jao",
            "ऑनलाइन पेमेंट करना है",
            "पैसे वापस चाहिए",
            "पार्सल कैंसिल कर दो",
            "திருப்பி அனுப்புங்கள்",
            "ஆன்லைனில் பணம் செலுத்துகிறேன்",
            "pata nahi",
            "I don't know",
            "पता नहीं",
            "தெரியாது",
            "yes",
            "haan",
        ],
    )
    def test_a_request_or_no_answer_is_not_a_landmark_or_city(self, asked_for, text):
        assert read_address(text, asked_for) == AddressParts(rest=text)

    def test_a_landmark_may_start_with_yes(self):
        assert read_address("Yes Bank", Ask.LANDMARK).landmark == "Yes Bank"

    @pytest.mark.parametrize(
        "lead_in",
        ["My address is", "Mera naya address hai", "New address:", "Hi. My address is", "मेरा नया पता है", "என் முகவரி"],
    )
    def test_words_that_introduce_the_address_are_not_part_of_it(self, lead_in):
        assert read_address(f"{lead_in} B-17, Green Park Extension, 560038").line1 == "B-17, Green Park Extension"

    @pytest.mark.parametrize(
        "introduction",
        [
            "My new address is",
            "My updated address:",
            "Correct address is",
            "Please deliver to",
            "Naya pata:",
            "Mera sahi address hai",
            "मेरा सही पता है",
            "पता:",
            "என் புதிய முகவரி",
            "முகவரி:",
        ],
    )
    def test_an_introduction_never_reaches_the_tms(self, introduction):
        """In a real chat, 'My new address is B-17' was saved whole. One rule must cover these, not a longer list."""
        for line1 in ("B-17, Green Park Extension", "House No: 14, 2nd Cross", "Shanti Apartments, Flat 302"):
            found = read_address(f"{introduction} {line1}, near SBI ATM, pincode 560038")
            assert (found.line1, found.landmark, found.pincode) == (line1, "SBI ATM", "560038")
            assert read_address(f"{introduction} {line1}", Ask.LINE1).line1 == line1

    @pytest.mark.parametrize(
        "line1",
        [
            "New Colony 5, MG Road",
            "Old No 12, New No 14, Gandhi Street",
            "Patanjali Nagar 14, Lane 2",
            "Plot 9, Next to Water Tank",
            "Flat 4, Shop at Corner",
            "मकान नंबर 14, गांधी नगर",
            "வீட்டு எண் 14, காந்தி தெரு",
        ],
    )
    def test_no_part_of_the_address_is_taken_for_an_introduction(self, line1):
        """Losing part of an address is worse than keeping a few extra words."""
        for introduction in ("", "My new address is "):
            assert read_address(f"{introduction}{line1}, near SBI ATM, pincode 560038").line1 == line1

    @pytest.mark.parametrize(
        "text",
        [
            "My new address is near SBI ATM, B-17, Green Park Extension, 560038",
            "Mera naya address SBI ATM ke paas, B-17, Green Park Extension, 560038",
            "B-17, Green Park Extension, landmark is SBI ATM, 560038",
            "B-17, Green Park Extension, landmark: SBI ATM, 560038",
        ],
    )
    def test_an_introduction_is_not_part_of_the_landmark(self, text):
        found = read_address(text)
        assert (found.line1, found.landmark, found.pincode) == ("B-17, Green Park Extension", "SBI ATM", "560038")

    def test_a_day_inside_the_introduction_is_kept(self):
        found = read_address("Please deliver tomorrow evening to B-17, Green Park Extension, near SBI ATM, 560038")
        assert (found.line1, found.landmark) == ("B-17, Green Park Extension", "SBI ATM")
        assert "tomorrow evening" in found.rest

    @pytest.mark.parametrize(
        "line1",
        [
            "Shanti Apartments, Flat 302, Sector 21",
            "Green Park Society, B-17",
            "A.K. Tower, Flat 4, 5th Floor",
            "Lotus Residency, Flat 4",
        ],
    )
    def test_a_building_name_before_the_house_number_is_kept(self, line1):
        """Without it, the courier has a flat number but no building."""
        found = read_address(f"Address galat hai. {line1}, near SBI ATM, pincode 560038")
        assert (found.line1, found.landmark, found.pincode) == (line1, "SBI ATM", "560038")
        assert read_address(line1, Ask.LINE1).line1 == line1

    def test_a_day_before_the_house_number_is_not_part_of_the_address(self):
        found = read_address("Parso subah aana, B-17, Green Park Extension, 560038")
        assert (found.line1, found.rest) == ("B-17, Green Park Extension", "Parso subah aana")

    def test_an_address_on_several_lines(self):
        found = read_address("B-17\nGreen Park Extension\nnear SBI ATM\n560038")
        assert (found.line1, found.landmark, found.pincode) == ("B-17, Green Park Extension", "SBI ATM", "560038")

    def test_without_an_address_the_rest_is_the_whole_message(self):
        assert read_address("kal shaam ko aana").rest == "kal shaam ko aana"

    @pytest.mark.parametrize(
        ("pincode", "city"),
        [
            ("110016", "Delhi"),
            ("226010", "Lucknow"),
            ("302001", "Jaipur"),
            ("400021", "Mumbai"),
            ("411021", "Pune"),
            ("500032", "Hyderabad"),
            ("560038", "Bengaluru"),
            ("600020", "Chennai"),
            ("641012", "Coimbatore"),
            ("800012", "Patna"),
            ("999999", None),
        ],
    )
    def test_a_pincode_names_its_city(self, pincode, city):
        assert city_for(pincode) == city

    @pytest.mark.parametrize(
        "text",
        [
            "Come to Flat 302, Shanti Apartments tomorrow",
            "I live at B-17 Green Park Extension",
            "मकान नंबर 14, गली 3 में आइए",
            "flat no nine, lotus lane, near city mall",
            "house on the main road, green colony",
            "मकान नौ, लोटस गली",
            "வீட்டு எண் ஒன்பது, காந்தி தெரு",
        ],
    )
    def test_text_that_may_hold_an_address(self, text):
        """The house number may be written as a word, or be missing."""
        assert may_hold_address(text)

    @pytest.mark.parametrize(
        "text",
        [
            "302 Shanti Apartments",
            "h no 14 green park",
            "H.No. 14",
            "ghar no 14 shivaji chowk",
            "makan 14",
            "tower 4, wing B",
            "Lane4 green park",
            "B 17 Green Park",
            "घर नंबर 14",
            "हाउस 14",
            "रोड 14",
            "लेन 4",
            "बिल्डिंग 5",
            "சாலை 14",
            "14 லோட்டஸ் தெருவில்",
            "b-17 green park",
            "b17 green park me aana",
            "c-402 rose",
            "apt 5 lotus",
            "room 5",
            "villa 7",
            "sadak 14",
            "mohalla 3",
            "अपार्टमेंट 5",
        ],
    )
    def test_other_ways_to_write_an_address_are_noticed(self, text):
        """If this is false, the text goes to the AI provider."""
        assert may_hold_address(text)

    @pytest.mark.parametrize(
        "text", ["ghar pe 2 baje aana", "Rs500 dunga", "Rs 500 dunga", "I 5 baje tak wait kiya", "/v1/rto"]
    )
    def test_a_time_or_an_amount_is_not_an_address(self, text):
        assert not may_hold_address(text)

    def test_one_address_word_alone_is_not_an_address(self):
        assert not may_hold_address("ghar pe koi nahi tha, gali band thi")
        for text, sample in sample_turns().items():
            if sample["gold"]["action"] != "address_update":
                assert not may_hold_address(text), text


# ---------------------------------------------------------------------------
# Feature 4. Masking
# ---------------------------------------------------------------------------

KNOWN = KnownDetails(name="Zubeida Quadros", phone="+911200000123", address_line1="221B, Lotus Gali")


class TestMasking:
    @pytest.mark.parametrize(
        ("text", "secret", "label"),
        [
            ("Call me on 1200000123", "1200000123", "[PHONE]"),
            ("Call +91 12000 00123 please", "00123", "[PHONE]"),
            ("Call 12000-00123", "12000", "[PHONE]"),
            ("मेरा नंबर १२०००००१२३ है", "१२०००००१२३", "[PHONE]"),
            ("en number 1200000123", "1200000123", "[PHONE]"),
            ("My pin is 400021", "400021", "[PINCODE]"),
            ("Zubeida here, come tomorrow", "Zubeida", "[NAME]"),
            ("zubeida quadros bol rahi hoon, kal aana", "quadros", "[NAME]"),
            ("My name is Farhan, come tomorrow", "Farhan", "[NAME]"),
            ("Mera naam farhan hai, kal aana", "farhan", "[NAME]"),
            ("मेरा नाम फरहान है, कल आना", "फरहान", "[NAME]"),
            ("என் பெயர் குமார், நாளை வாங்க", "குமார்", "[NAME]"),
            ("My brother Suresh will collect it tomorrow", "Suresh", "[NAME]"),
            ("Mail me at someone@example.com", "someone@example.com", "[EMAIL]"),
            ("Pay from someone@okaxis", "someone@okaxis", "[UPI]"),
            ("See https://example.com/a?b=1", "example.com", "[LINK]"),
        ],
    )
    def test_personal_details_are_replaced(self, text, secret, label):
        masked = mask(text, KNOWN)
        assert secret not in masked.text
        assert label in masked.text

    @pytest.mark.parametrize(
        ("text", "secrets", "kept"),
        [
            ("mera naam farhan khan hai, kal aana", ["farhan", "khan"], "hai, kal aana"),
            ("my name is farhan khan and I am home tomorrow", ["farhan", "khan"], "and I am home tomorrow"),
            ("मेरा नाम फरहान खान है, कल आना", ["फरहान", "खान"], "है, कल आना"),
            ("என் பெயர் குமார் ராஜா, நாளை வாங்க", ["குமார்", "ராஜா"], ", நாளை வாங்க"),
            ("mera naam farhan hai, kal aana", ["farhan"], "hai, kal aana"),
        ],
    )
    def test_both_words_of_a_name_are_replaced(self, text, secrets, kept):
        masked = mask(text, KNOWN)
        assert [secret for secret in secrets if secret in masked.text] == []
        assert "[NAME]" in masked.text and masked.text.endswith(kept)

    def test_the_address_on_file_is_replaced(self):
        masked = mask("Yes 221b, lotus gali is right, come tomorrow", KNOWN)
        assert masked is None or "lotus" not in masked.text.lower()

    @pytest.mark.parametrize(
        "text",
        [
            "Come to Flat 302, Shanti Apartments tomorrow",
            "house no 14 kamaraj nagar",
            "makaan number 9, gali 4 mein aana",
            "मकान नंबर 14, गली 3 में आइए",
            "வீட்டு எண் 14, காந்தி தெரு",
            "I live at B-17 Green Park Extension",
            "Door No. 5/12, 2nd street",
            "Plot 9 Lane 4 Shivaji Colony",
            "flat no nine, lotus lane, near city mall",
            "मकान नौ, लोटस गली",
            "வீட்டு எண் ஒன்பது, காந்தி தெரு",
        ],
    )
    def test_a_message_that_may_hold_an_address_is_refused(self, text):
        assert mask(text, KNOWN) is None

    def test_a_sample_address_never_gets_through(self):
        for text, sample in sample_turns("address_update").items():
            masked = mask(text, KNOWN)
            assert masked is None or sample["gold"]["line1"] not in masked.text, text

    def test_ordinary_messages_are_not_changed(self):
        """Hiding too much would leave the AI nothing to understand."""
        for text, sample in sample_turns().items():
            if sample["gold"]["action"] != "address_update":
                assert mask(text, KNOWN) == MaskedText(text), text

    @pytest.mark.parametrize(
        "number", ["12.00.00.01.23", "1200/000/123", "1200,000,123", "1200_000_123", "(120) 000 0123"]
    )
    def test_a_phone_number_is_hidden_whatever_separates_its_digits(self, number):
        masked = mask(f"call {number} kal", KNOWN)
        assert "[PHONE]" in masked.text and masked.text.endswith(" kal")
        assert not any(ch.isdigit() for ch in masked.text)

    @pytest.mark.parametrize("text", ["45/112 rose marg", "221/B rose marg"])
    def test_a_house_number_with_a_slash_is_refused(self, text):
        assert mask(text, KNOWN) is None

    @pytest.mark.parametrize("text", ["KAL SHAAM KO AANA", "24/12 ko aana"])
    def test_capitals_and_a_date_do_not_hide_the_meaning(self, text):
        assert mask(text, KNOWN).text == text

    @pytest.mark.parametrize("text", ["Come on Friday evening", "200 rupaye kam karo", "5 baje aana", "Send UPI link"])
    def test_useful_words_and_small_numbers_stay(self, text):
        assert mask(text, KNOWN).text == text

    def test_a_missing_detail_on_file_hides_nothing_else(self):
        known = KnownDetails(name="", phone="", address_line1=None)
        assert mask("come tomorrow", known).text == "come tomorrow"


# ---------------------------------------------------------------------------
# Feature 5. AI client
# ---------------------------------------------------------------------------


@pytest.fixture
def ask_ai(desk, stored):
    """Ask the AI client directly."""

    def ask(text="come tomorrow", **options):
        key = options.pop("api_key", "test-cmd-key")
        client = AiClient(
            api_key=key,
            model="claude-haiku-5-5",
            base_url="https://ai.test/provider/v1",
            sessions=desk.sessions,
            clock=desk.clock,
            transport=desk.ai.transport(),
            timeout_seconds=10,
        )
        options = {"asked": "nothing yet", "conversation_id": stored.row.id, "session_id": "random-1"} | options
        return client.understand(MaskedText(text), **options)

    return ask


def ai_calls(desk):
    with desk.sessions() as s:
        return list(s.scalars(select(AiCall).order_by(AiCall.id)))


class TestAiClient:
    def test_returns_the_checked_answer(self, desk, ask_ai):
        desk.ai.will_answer(intent="reschedule", day="tomorrow", slot="evening", language="hinglish")
        found = ask_ai("kal shaam ko")
        assert found == Understanding(
            intent=Intent.RESCHEDULE, day=DayWord.TOMORROW, day_of_month=None, slot=EVENING, language=HINGLISH
        )

    def test_the_request_is_private_and_correct(self, desk, ask_ai):
        ask_ai("kal shaam ko")
        request = desk.ai.requests[0]
        assert request.url == "https://ai.test/provider/v1/messages"
        assert request.headers["authorization"] == "Bearer test-cmd-key"
        assert request.headers["x-cmd-zdr"] == "1"
        assert request.headers["commandcode-session-id"] == "random-1"
        assert request.body["model"] == "claude-haiku-5-5"
        assert "kal shaam ko" in request.said

    def test_the_answer_is_forced_through_one_strict_tool(self, desk, ask_ai):
        """Command Code ignores output_config.format, so the tool is what gives us valid JSON."""
        ask_ai()
        body = desk.ai.requests[0].body
        (tool,) = body["tools"]
        assert tool["strict"] is True
        assert body["tool_choice"] == {"type": "tool", "name": tool["name"]}
        assert "format" not in body.get("output_config", {})
        fields = {"intent", "day", "day_of_month", "slot", "language"}
        assert set(tool["input_schema"]["properties"]) == set(tool["input_schema"]["required"]) == fields
        assert tool["input_schema"]["additionalProperties"] is False

    def test_what_we_last_asked_is_passed_on(self, desk, ask_ai):
        ask_ai("haan", asked="to confirm Wednesday evening")
        assert "to confirm Wednesday evening" in json.dumps(desk.ai.requests[0].body, ensure_ascii=False)

    @pytest.mark.parametrize("how", ["timeout", "connect", "500", "429", "not_json", "only_text", "refusal"])
    def test_tries_once_more(self, desk, ask_ai, how):
        desk.ai.will_fail(how)
        desk.ai.will_answer(intent="thanks")
        assert ask_ai().intent is Intent.THANKS
        assert len(desk.ai.requests) == 2

    @pytest.mark.parametrize("how", ["timeout", "connect", "500", "429", "not_json", "only_text", "refusal"])
    def test_gives_up_after_two_tries(self, desk, ask_ai, how):
        desk.ai.will_fail(how, times=5)
        with pytest.raises(AiUnavailable):
            ask_ai()
        assert len(desk.ai.requests) == 2

    @pytest.mark.parametrize(
        "wrong",
        [
            {"intent": "give_discount"},
            {"intent": "reschedule", "day": "next_year"},
            {"intent": "reschedule", "slot": "midnight"},
            {"intent": "reschedule", "day_of_month": 45},
            {"intent": "reschedule", "language": "fr"},
            {"intent": "reschedule", "promise": "free delivery"},
        ],
    )
    def test_a_wrong_answer_is_not_used(self, desk, ask_ai, wrong):
        desk.ai.will_answer(**wrong)
        desk.ai.will_answer(intent="unclear")
        assert ask_ai().intent is Intent.UNCLEAR
        assert len(desk.ai.requests) == 2

    @pytest.mark.parametrize("key", [None, ""])
    def test_without_a_key_nothing_is_sent(self, desk, ask_ai, key):
        with pytest.raises(AiUnavailable):
            ask_ai(api_key=key)
        assert desk.ai.requests == []

    def test_does_not_start_a_try_after_the_deadline(self, desk, ask_ai):
        desk.ai.will_fail("timeout", times=5)
        with pytest.raises(AiUnavailable):
            ask_ai(deadline=desk.clock.now() + timedelta(seconds=8))
        assert len(desk.ai.requests) == 1

    def test_only_masked_text_is_accepted(self, desk, stored):
        client = desk.app.state.ai
        with pytest.raises(TypeError):
            client.understand("raw text", asked="", conversation_id=stored.row.id, session_id="s")
        assert desk.ai.requests == []

    def test_every_try_is_counted_without_its_text(self, desk, ask_ai):
        desk.ai.will_fail("timeout")
        desk.ai.will_answer(intent="thanks")
        ask_ai("a very special sentence")
        first, second = ai_calls(desk)
        assert (first.result, second.result) == ("timeout", "ok")
        assert first.duration_ms >= 10_000
        assert (second.input_tokens, second.output_tokens, second.model) == (900, 60, "claude-haiku-5-5")
        stored = " ".join(str(getattr(second, c.name)) for c in AiCall.__table__.columns)
        assert "special" not in stored

    def test_failures_are_logged_without_the_text_or_key(self, desk, ask_ai, caplog):
        caplog.set_level(logging.DEBUG)
        desk.ai.will_answer(intent="give_discount")
        desk.ai.will_fail("500")
        with pytest.raises(AiUnavailable):
            ask_ai("a very special sentence")
        assert caplog.text
        assert "special" not in caplog.text and "test-cmd-key" not in caplog.text


# ---------------------------------------------------------------------------
# Feature 6. Reply templates
# ---------------------------------------------------------------------------


def fields_in(text):
    return {name for _, name, _, _ in string.Formatter().parse(text) if name}


def templates(language):
    return tomllib.loads(TEMPLATES[language].read_text("utf-8"))


class TestReplies:
    @pytest.mark.parametrize("language", list(Language))
    def test_every_language_has_every_reply(self, language):
        assert set(templates(language)) == {key.value for key in ReplyKey}
        assert all(text.strip() for text in templates(language).values())

    @pytest.mark.parametrize("language", [HI, HINGLISH, TA])
    def test_every_language_uses_the_same_fields(self, language):
        english = {key: fields_in(text) for key, text in templates(EN).items()}
        assert {key: fields_in(text) for key, text in templates(language).items()} == english

    @pytest.mark.parametrize(("language", "script"), [(HI, r"[\u0900-\u097F]"), (TA, r"[\u0B80-\u0BFF]")])
    def test_hindi_and_tamil_use_their_own_script(self, language, script):
        for key, text in templates(language).items():
            assert re.search(script, text), key

    @pytest.mark.parametrize("language", [EN, HINGLISH])
    def test_english_and_hinglish_use_roman_letters(self, language):
        assert not [key for key, text in templates(language).items() if re.search(r"[\u0900-\u0BFF]", text)]

    @pytest.mark.parametrize("language", list(Language))
    def test_no_reply_makes_a_promise_about_money(self, language):
        words = r"discount|refund|cashback|free|muft|छूट|रिफंड|रिफ़ंड|मुफ़्त|मुफ्त|फ्री|தள்ளுபடி|இலவச|ரீஃபண்ட்|பணத்தை திரும்ப|%"
        named = {key for key, text in templates(language).items() if re.search(words, text, re.IGNORECASE)}
        assert named == {"no_discount"}

    @pytest.mark.parametrize(
        ("language", "refusal"),
        [(EN, "can't|cannot"), (HINGLISH, "nahi"), (HI, "नहीं"), (TA, "இயலாது|முடியாது")],
    )
    def test_a_discount_or_refund_is_clearly_refused(self, language, refusal):
        first_sentence = re.split(r"[.।]\s", templates(language)["no_discount"])[0]
        assert re.search(refusal, first_sentence), first_sentence

    @pytest.mark.parametrize("language", list(Language))
    def test_nothing_is_called_booked_before_it_is(self, language):
        """These replies are sent while the TMS has not confirmed anything."""
        words = r"\bbooked\b|\bdone\b|\bupdated\b|ho gaya|ho gayi|हो गया|हो गई|பதிவு செய்யப்பட்டது|முடிந்தது"
        early = [key for key in templates(language) if key.startswith(("confirm_", "ask_", "still_", "to_desk"))]
        assert len(early) >= 14
        for key in early:
            assert not re.search(words, templates(language)[key], re.IGNORECASE), key

    @pytest.mark.parametrize(
        ("language", "parts"),
        [
            (EN, ["Thursday, 24 December", "evening"]),
            (HINGLISH, ["Thursday, 24 December", "shaam"]),
            (HI, ["गुरुवार", "24 दिसंबर", "शाम"]),
            (TA, ["வியாழ", "24", "டிசம்பர்", "மாலை"]),
        ],
    )
    def test_dates_and_slots_are_written_out(self, language, parts):
        text = render(language, ReplyKey.SAVED_BOOKING, date=THU, slot=EVENING)
        assert not [part for part in parts if part not in text], text

    def test_customer_text_is_never_treated_as_a_template(self):
        text = render(
            EN, ReplyKey.CONFIRM_ADDRESS, line1="B-17 {brand}", landmark="{0}", city="Mumbai", pincode="400021"
        )
        assert "B-17 {brand}" in text and "{0}" in text

    def test_a_forgotten_value_is_an_error(self):
        with pytest.raises(KeyError):
            render(EN, ReplyKey.SAVED_BOOKING, date=THU)


# ---------------------------------------------------------------------------
# Feature 7. Decisions
# ---------------------------------------------------------------------------

ADDRESS_REQUEST = RescueRequest(address_wanted=True, **SAVED_ADDRESS)
BOOKING = RescueRequest(day=WED, slot=EVENING)


def state(step=Step.WAITING, request=None, **changes):
    return State(step=step, request=request or RescueRequest(), city="Mumbai", **changes)


def understood(intent, *, day=None, day_of_month=None, slot=None, language=EN):
    return Understanding(intent=intent, day=day, day_of_month=day_of_month, slot=slot, language=language)


def heard(intent=None, **changes):
    """A reading where the AI answered with this intent."""
    fields = {name: changes.pop(name) for name in ("day", "day_of_month", "slot") if name in changes}
    return Reading(understanding=understood(intent, **fields) if intent else None, **changes)


def keys(decision):
    return [reply.key.value for reply in decision.replies]


def decided(before, reading, now=START):
    return decide(before, reading, now)


class TestDecisions:
    # Day and slot

    def test_a_day_and_slot_are_repeated_back_and_not_saved(self):
        found = decided(state(), heard(Intent.RESCHEDULE, day=DayWord.TOMORROW, slot=EVENING))
        assert keys(found) == ["confirm_booking", "confirm_question"]
        assert found.replies[0].values == {"date": WED, "slot": EVENING}
        assert (found.state.step, found.saves) == (Step.CONFIRMING, ())

    @pytest.mark.parametrize(
        ("fields", "expected", "asked_for"),
        [
            ({}, "ask_day_and_slot", Ask.DAY),
            ({"day": DayWord.TOMORROW}, "ask_slot", Ask.SLOT),
            ({"slot": EVENING}, "ask_day", Ask.DAY),
        ],
    )
    def test_asks_for_what_is_missing(self, fields, expected, asked_for):
        found = decided(state(), heard(Intent.RESCHEDULE, **fields))
        assert keys(found) == [expected]
        assert (found.state.step, found.state.asked_for) == (Step.COLLECTING, asked_for)

    def test_the_missing_part_completes_the_request(self):
        before = state(Step.COLLECTING, RescueRequest(day=WED), asked_for=Ask.SLOT)
        found = decided(before, heard(Intent.RESCHEDULE, slot=EVENING))
        assert found.state.request == BOOKING
        assert found.state.step is Step.CONFIRMING

    def test_a_sunday_gets_an_offer_that_one_yes_can_accept(self):
        found = decided(state(), heard(Intent.RESCHEDULE, day=DayWord.DAY_AFTER_TOMORROW, slot=EVENING), at(FRI, 12))
        assert keys(found) == ["reason_sunday", "confirm_booking", "confirm_question"]
        assert found.state.request.day == MON

    def test_a_sunday_without_a_slot(self):
        found = decided(state(), heard(Intent.RESCHEDULE, day=DayWord.SUNDAY), at(FRI, 12))
        assert keys(found) == ["reason_sunday", "offer_day", "ask_slot"]
        assert found.state.request.day == MON

    def test_too_far_ahead(self):
        found = decided(state(), heard(Intent.RESCHEDULE, day=DayWord.LATER, slot=MORNING))
        assert keys(found) == ["reason_too_far", "confirm_booking", "confirm_question"]
        assert found.state.request.day == FRI

    def test_a_slot_that_is_over(self):
        found = decided(state(), heard(Intent.RESCHEDULE, day=DayWord.TODAY, slot=MORNING), at(TUE, 15))
        assert keys(found)[0] == "reason_slot_over"
        assert found.state.request.day == WED

    def test_asks_which_day_when_the_ai_and_our_reader_disagree(self):
        reading = heard(Intent.RESCHEDULE, day=DayWord.DAY_AFTER_TOMORROW, slot=EVENING, days=frozenset({WED}))
        found = decided(state(), reading)
        assert keys(found) == ["ask_which_day"]
        assert found.replies[0].values == {"date_1": WED, "date_2": THU}
        assert (found.state.step, found.state.request.day, found.state.request.slot) == (Step.COLLECTING, None, EVENING)

    def test_two_days_in_one_message_leave_the_choice_to_the_ai(self):
        """ "Kal nahi, parso" names both days."""
        reading = heard(Intent.RESCHEDULE, day=DayWord.DAY_AFTER_TOMORROW, slot=EVENING, days=frozenset({WED, THU}))
        assert decided(state(), reading).state.request.day == THU

    def test_a_day_only_the_reader_saw_is_not_used(self):
        """ "Kal main ghar pe nahi tha" is about yesterday. The AI saw no day in it."""
        found = decided(state(), heard(Intent.RESCHEDULE, days=frozenset({WED})))
        assert found.state.request.day is None

    def test_asks_for_the_slot_when_the_ai_and_our_reader_disagree(self):
        reading = heard(Intent.RESCHEDULE, day=DayWord.TOMORROW, slot=EVENING, slots=frozenset({MORNING}))
        assert keys(decided(state(), reading)) == ["ask_slot"]

    # Yes and no

    def test_yes_saves_exactly_what_was_repeated_back(self):
        found = decided(state(Step.CONFIRMING, BOOKING), Reading(signal=Signal.YES))
        assert (found.state.step, found.state.request) == (Step.SAVING, BOOKING)
        assert found.saves == (WriteAction.REATTEMPT,)
        assert found.replies == ()

    def test_a_yes_seen_by_the_ai_counts_when_nothing_changed(self):
        found = decided(state(Step.CONFIRMING, BOOKING), heard(Intent.CONFIRM))
        assert found.saves == (WriteAction.REATTEMPT,)

    @pytest.mark.parametrize(
        "reading",
        [
            heard(Intent.CONFIRM, slot=MORNING),
            heard(Intent.CONFIRM, day=DayWord.FRIDAY),
            heard(Intent.CONFIRM, slots=frozenset({MORNING})),
            heard(Intent.CONFIRM, days=frozenset({FRI})),
            heard(Intent.CONFIRM, address=AddressParts(landmark="City Mall")),
        ],
        ids=["ai slot", "ai day", "our slot", "our day", "landmark"],
    )
    def test_a_yes_with_a_change_is_never_saved(self, reading):
        found = decided(state(Step.CONFIRMING, BOOKING), reading)
        assert found.saves == ()
        assert found.state.step in (Step.CONFIRMING, Step.COLLECTING)
        assert found.replies

    @pytest.mark.parametrize("step", [step for step in Step if step is not Step.CONFIRMING])
    @pytest.mark.parametrize("reading", [Reading(signal=Signal.YES), heard(Intent.CONFIRM)], ids=["ours", "ai"])
    def test_yes_means_nothing_unless_we_just_asked(self, step, reading):
        assert decided(state(step, BOOKING, outcome=Outcome.BOOKED), reading).saves == ()

    def test_yes_after_midnight_checks_the_day_again(self):
        before = state(Step.CONFIRMING, RescueRequest(day=TUE, slot=EVENING))
        found = decided(before, Reading(signal=Signal.YES), at(WED, 0, 10))
        assert found.saves == ()
        assert keys(found) == ["reason_slot_over", "confirm_booking", "confirm_question"]
        assert found.state.request.day == WED

    def test_no_keeps_the_request_and_asks_what_to_change(self):
        found = decided(state(Step.CONFIRMING, BOOKING), Reading(signal=Signal.NO))
        assert keys(found) == ["ask_change"]
        assert (found.state.step, found.state.request, found.saves) == (Step.COLLECTING, BOOKING, ())

    def test_only_the_changed_part_is_replaced(self):
        before = state(Step.COLLECTING, BOOKING)
        found = decided(before, heard(Intent.RESCHEDULE, slot=MORNING))
        assert found.state.request == RescueRequest(day=WED, slot=MORNING)
        assert found.state.step is Step.CONFIRMING

    # Address

    def test_a_full_address_is_repeated_back(self):
        parts = AddressParts(line1="B-17, Green Park Extension", landmark="SBI ATM", pincode="400021")
        found = decided(state(), Reading(address=parts, pincode_ok=True))
        assert keys(found) == ["confirm_address", "confirm_question"]
        assert found.replies[0].values == SAVED_ADDRESS
        assert found.saves == ()

    @pytest.mark.parametrize(
        ("missing", "expected", "asked_for"),
        [
            ("line1", "ask_line1", Ask.LINE1),
            ("landmark", "ask_landmark", Ask.LANDMARK),
            ("pincode", "ask_pincode", Ask.PINCODE),
        ],
    )
    def test_asks_for_the_missing_part_of_an_address(self, missing, expected, asked_for):
        parts = AddressParts(line1="B-17, Green Park Extension", landmark="SBI ATM", pincode="400021")
        found = decided(state(), Reading(address=replace(parts, **{missing: None}), pincode_ok=True))
        assert keys(found) == [expected]
        assert (found.state.step, found.state.asked_for) == (Step.COLLECTING, asked_for)

    def test_the_new_city_follows_the_new_pincode(self):
        parts = AddressParts(line1="B-17, Green Park Extension", landmark="SBI ATM", pincode="600020")
        found = decided(state(), Reading(address=parts, pincode_ok=True))
        assert found.state.request.city == "Chennai"
        assert found.replies[0].values["city"] == "Chennai"

    def test_asks_for_the_city_when_the_pincode_does_not_tell(self):
        parts = AddressParts(line1="B-17, Green Park Extension", landmark="SBI ATM", pincode="999999")
        found = decided(state(), Reading(address=parts, pincode_ok=True))
        assert (keys(found), found.state.asked_for) == (["ask_city"], Ask.CITY)
        found = decided(found.state, Reading(address=AddressParts(city="Thane")))
        assert found.state.request.city == "Thane"
        assert keys(found) == ["confirm_address", "confirm_question"]

    def test_a_short_pincode_is_asked_again_and_the_rest_is_kept(self):
        parts = AddressParts(line1="B-17, Green Park Extension", landmark="SBI ATM", bad_pincode="40002")
        found = decided(state(), Reading(address=parts))
        assert (keys(found), found.state.asked_for) == (["pincode_length"], Ask.PINCODE)
        assert found.state.request.line1 == "B-17, Green Park Extension"
        found = decided(found.state, Reading(address=AddressParts(pincode="400021"), pincode_ok=True))
        assert found.state.request == ADDRESS_REQUEST

    def test_a_pincode_we_do_not_serve_is_not_kept(self):
        parts = AddressParts(line1="B-17, Green Park Extension", landmark="SBI ATM", pincode="400021")
        found = decided(state(), Reading(address=parts, pincode_ok=False))
        assert (keys(found), found.state.asked_for) == (["pincode_not_served"], Ask.PINCODE)
        assert found.state.request.pincode is None

    def test_a_pincode_we_could_not_check_is_kept(self):
        """The TMS may be down. Then we don't know, so we must not say that we don't deliver there."""
        parts = AddressParts(line1="B-17, Green Park Extension", landmark="SBI ATM", pincode="400021")
        found = decided(state(), Reading(address=parts))
        assert keys(found) == ["confirm_address", "confirm_question"]
        assert found.state.request == ADDRESS_REQUEST

    @pytest.mark.parametrize("reading", [heard(Intent.CHANGE_ADDRESS), Reading(address_unclear=True)])
    def test_an_address_we_cannot_read_is_collected_part_by_part(self, reading):
        found = decided(state(), reading)
        assert (keys(found), found.state.asked_for) == (["ask_line1"], Ask.LINE1)
        assert found.state.request.address_wanted

    @pytest.mark.parametrize("step", [Step.COLLECTING, Step.CONFIRMING])
    @pytest.mark.parametrize("reading", [heard(Intent.CHANGE_ADDRESS), Reading(address_unclear=True)])
    def test_a_full_address_that_is_wrong_is_asked_again(self, step, reading):
        """Repeating the same wrong address would go round in circles."""
        request = ADDRESS_REQUEST.model_copy(update={"day": WED, "slot": EVENING})
        found = decided(state(step, request), reading)
        assert (keys(found), found.state.asked_for, found.saves) == (["ask_line1"], Ask.LINE1, ())
        assert found.state.request == RescueRequest(address_wanted=True, day=WED, slot=EVENING)

    def test_one_corrected_part_keeps_the_rest_of_the_address(self):
        found = decided(state(Step.CONFIRMING, ADDRESS_REQUEST), Reading(address=AddressParts(landmark="City Mall")))
        assert keys(found) == ["confirm_address", "confirm_question"]
        assert found.replies[0].values == SAVED_ADDRESS | {"landmark": "City Mall"}

    def test_an_unfinished_address_is_not_started_again(self):
        request = RescueRequest(address_wanted=True, line1="B-17, Green Park Extension")
        found = decided(state(Step.COLLECTING, request, asked_for=Ask.LANDMARK), heard(Intent.CHANGE_ADDRESS))
        assert (keys(found), found.state.request.line1) == (["ask_landmark"], "B-17, Green Park Extension")

    # Several parts at once

    def test_address_payment_and_slot_are_confirmed_together_and_saved_in_order(self):
        parts = AddressParts(line1="B-17, Green Park Extension", landmark="SBI ATM", pincode="400021")
        before = state(Step.COLLECTING, RescueRequest(prepaid=True, day=WED, slot=EVENING))
        found = decided(before, Reading(address=parts, pincode_ok=True))
        assert keys(found) == ["confirm_address", "confirm_prepaid", "confirm_booking", "confirm_question"]
        found = decided(found.state, Reading(signal=Signal.YES))
        assert found.saves == (WriteAction.ADDRESS, WriteAction.PREPAID, WriteAction.REATTEMPT)

    def test_payment_does_not_wait_for_a_slot(self):
        found = decided(state(), heard(Intent.PAY_ONLINE))
        assert keys(found) == ["confirm_prepaid", "confirm_question"]
        found = decided(found.state, Reading(signal=Signal.YES))
        assert found.saves == (WriteAction.PREPAID,)

    def test_a_day_without_a_slot_is_kept_for_later(self):
        found = decided(state(), heard(Intent.PAY_ONLINE, day=DayWord.TOMORROW))
        assert keys(found) == ["confirm_prepaid", "confirm_question"]
        assert found.state.request.day == WED

    # Return

    def test_a_return_is_confirmed_once(self):
        found = decided(state(), heard(Intent.REFUSE_ORDER))
        assert keys(found) == ["confirm_return", "confirm_question"]
        found = decided(found.state, Reading(signal=Signal.YES))
        assert found.saves == (WriteAction.RTO,)

    def test_a_return_replaces_everything_else(self):
        found = decided(state(Step.CONFIRMING, BOOKING), heard(Intent.REFUSE_ORDER))
        assert found.state.request == RescueRequest(return_order=True)

    def test_no_to_a_return_goes_back_to_delivery(self):
        found = decided(state(Step.CONFIRMING, RescueRequest(return_order=True)), Reading(signal=Signal.NO))
        assert keys(found) == ["ask_day_and_slot"]
        assert found.state.request == RescueRequest()

    @pytest.mark.parametrize("intent", [Intent.RESCHEDULE, Intent.PAY_ONLINE, Intent.CHANGE_ADDRESS])
    def test_a_change_of_mind_cancels_the_return(self, intent):
        found = decided(state(Step.CONFIRMING, RescueRequest(return_order=True)), heard(intent))
        assert not found.state.request.return_order

    # Everything else

    @pytest.mark.parametrize("intent", [Intent.THANKS, Intent.DELIVERY_QUESTION, Intent.DISCOUNT_OR_REFUND])
    def test_a_day_sent_with_thanks_or_a_discount_is_kept(self, intent):
        """ "Give me 200 off, and come tomorrow evening" also names a day."""
        found = decided(state(), heard(intent, day=DayWord.TOMORROW, slot=EVENING))
        assert (found.state.request, found.saves) == (BOOKING, ())

    @pytest.mark.parametrize(
        ("intent", "expected"),
        [
            (Intent.DISCOUNT_OR_REFUND, ["no_discount", "which_one"]),
            (Intent.OFF_TOPIC, ["off_topic", "ask_day_and_slot"]),
            (Intent.DELIVERY_QUESTION, ["delivery_question", "ask_day_and_slot"]),
            (Intent.UNCLEAR, ["unclear", "what_i_can_do"]),
        ],
    )
    def test_steers_back_without_saving(self, intent, expected):
        found = decided(state(), heard(intent))
        assert (keys(found), found.saves) == (expected, ())

    @pytest.mark.parametrize(
        ("intent", "first"),
        [
            (Intent.DISCOUNT_OR_REFUND, "no_discount"),
            (Intent.OFF_TOPIC, "off_topic"),
            (Intent.DELIVERY_QUESTION, "delivery_question"),
            (Intent.UNCLEAR, "unclear"),
        ],
    )
    def test_repeats_the_question_so_a_later_yes_is_clear(self, intent, first):
        found = decided(state(Step.CONFIRMING, BOOKING), heard(intent))
        assert keys(found) == [first, "confirm_booking", "confirm_question"]
        assert (found.state.step, found.state.request) == (Step.CONFIRMING, BOOKING)

    def test_repeats_the_open_question_while_collecting(self):
        before = state(Step.COLLECTING, RescueRequest(day=WED), asked_for=Ask.SLOT)
        assert keys(decided(before, heard(Intent.OFF_TOPIC))) == ["off_topic", "ask_slot"]

    @pytest.mark.parametrize("step", [Step.WAITING, Step.COLLECTING, Step.CONFIRMING])
    def test_abuse_closes_politely(self, step):
        found = decided(state(step, BOOKING), heard(Intent.ABUSE))
        assert (keys(found), found.saves) == (["abuse"], ())
        assert (found.state.step, found.state.outcome) == (Step.CLOSED, Outcome.ABUSE)

    def test_a_clear_request_after_abuse_is_served(self):
        found = decided(
            state(Step.CLOSED, outcome=Outcome.ABUSE), heard(Intent.RESCHEDULE, day=DayWord.TOMORROW, slot=EVENING)
        )
        assert found.state.step is Step.CONFIRMING

    def test_abuse_again_ends_our_replies(self):
        """The first time we stay polite and offer our contact. The second time in a row we say that we stop."""
        first = decided(state(), heard(Intent.ABUSE))
        second = decided(first.state, heard(Intent.ABUSE))
        assert (keys(second), second.saves) == (["abuse_final"], ())
        assert (second.state.step, second.state.outcome) == (Step.CLOSED, Outcome.STOPPED_REPLYING)

    @pytest.mark.parametrize(
        "reading",
        [
            Reading(),
            Reading(signal=Signal.YES),
            Reading(days=frozenset({WED}), slots=frozenset({EVENING})),
            heard(Intent.ABUSE),
            heard(Intent.THANKS),
            heard(Intent.RESCHEDULE, day=DayWord.TOMORROW, slot=EVENING),
        ],
        ids=["nothing", "yes", "our day", "abuse", "thanks", "ai day"],
    )
    def test_after_the_last_abuse_reply_there_is_silence(self, reading):
        before = state(Step.CLOSED, outcome=Outcome.STOPPED_REPLYING)
        found = decided(before, reading)
        assert (found.replies, found.saves, found.state) == ((), (), before)

    def test_a_polite_message_in_between_gives_a_new_chance(self):
        first = decided(state(), heard(Intent.ABUSE))
        calm = decided(first.state, heard(Intent.RESCHEDULE, day=DayWord.TOMORROW, slot=EVENING))
        again = decided(calm.state, heard(Intent.ABUSE))
        assert (keys(again), again.state.outcome) == (["abuse"], Outcome.ABUSE)

    def test_two_unclear_replies_in_a_row_go_to_the_desk(self):
        first = decided(state(), heard(Intent.UNCLEAR))
        assert first.state.unclear_count == 1
        second = decided(first.state, heard(Intent.UNCLEAR))
        assert (keys(second), second.state.step) == (["to_desk"], Step.WITH_DESK)
        assert second.desk_reason

    def test_an_understood_reply_resets_the_count(self):
        before = state(unclear_count=1)
        assert decided(before, heard(Intent.OFF_TOPIC)).state.unclear_count == 0

    def test_with_the_desk_there_is_one_reply_then_silence(self):
        first = decided(state(Step.WITH_DESK), Reading())
        assert (keys(first), first.state.step) == (["desk_has_it"], Step.WITH_DESK)
        second = decided(first.state, Reading())
        assert second.replies == ()

    @pytest.mark.parametrize("outcome", [Outcome.BOOKED, Outcome.RETURNED, Outcome.ALREADY_ARRANGED])
    @pytest.mark.parametrize(
        "intent", [Intent.RESCHEDULE, Intent.CHANGE_ADDRESS, Intent.REFUSE_ORDER, Intent.PAY_ONLINE, Intent.DENY]
    )
    def test_a_change_after_the_end_goes_to_the_desk(self, outcome, intent):
        found = decided(state(Step.CLOSED, outcome=outcome), heard(intent, day=DayWord.FRIDAY, slot=MORNING))
        assert (keys(found), found.state.step, found.saves) == (["to_desk"], Step.WITH_DESK, ())

    @pytest.mark.parametrize(
        "reading",
        [
            Reading(address=AddressParts(line1="B-17, Green Park", pincode="400021"), pincode_ok=True),
            Reading(address_unclear=True),
            Reading(days=frozenset({FRI}), slots=frozenset({MORNING})),
        ],
        ids=["address", "unclear address", "day without the ai"],
    )
    def test_a_change_the_ai_did_not_read_goes_to_the_desk_after_the_end(self, reading):
        """An address never goes to the AI, so there is no intent. The desk must still hear about it."""
        found = decided(state(Step.CLOSED, outcome=Outcome.BOOKED), reading)
        assert (found.state.step, keys(found)) == (Step.WITH_DESK, ["to_desk"])
        assert found.desk_reason

    def test_a_question_that_names_the_day_is_not_a_change_after_the_end(self):
        """ "Kal aayega na?" asks about the booking. It does not change it."""
        found = decided(
            state(Step.CLOSED, outcome=Outcome.BOOKED), heard(Intent.DELIVERY_QUESTION, days=frozenset({WED}))
        )
        assert keys(found) == ["already_arranged"]

    @pytest.mark.parametrize("reading", [heard(Intent.THANKS), Reading(signal=Signal.YES), heard(Intent.CONFIRM)])
    def test_thanks_after_the_end(self, reading):
        found = decided(state(Step.CLOSED, outcome=Outcome.BOOKED), reading)
        assert (keys(found), found.state.step) == (["thanks"], Step.CLOSED)

    @pytest.mark.parametrize("intent", [Intent.OFF_TOPIC, Intent.UNCLEAR, Intent.DISCOUNT_OR_REFUND])
    def test_anything_else_after_the_end(self, intent):
        found = decided(state(Step.CLOSED, outcome=Outcome.BOOKED), heard(intent))
        assert (keys(found), found.state.step) == (["already_arranged"], Step.CLOSED)

    def test_a_message_while_saving_is_told_it_is_not_final(self):
        found = decided(state(Step.SAVING, BOOKING), Reading())
        assert (keys(found), found.state.step, found.saves) == (["still_saving"], Step.SAVING, ())

    # When the AI is down

    def test_our_own_reader_is_enough_for_a_clear_message(self):
        reading = Reading(days=frozenset({WED}), slots=frozenset({EVENING}))
        found = decided(state(), reading)
        assert found.state.request == BOOKING
        assert keys(found) == ["confirm_booking", "confirm_question"]

    def test_asks_again_when_our_reader_is_not_enough(self):
        assert keys(decided(state(), Reading())) == ["unclear", "what_i_can_do"]
        found = decided(state(), Reading(days=frozenset({WED, THU}), slots=frozenset({EVENING})))
        assert keys(found) == ["ask_which_day"]


class TestReports:
    """What the customer hears once the TMS has answered, or hasn't."""

    @staticmethod
    def results(*items):
        return [SaveResult(action, status, code) for action, status, code in items]

    def test_a_confirmed_booking_ends_the_chat(self):
        found = report(
            state(Step.SAVING, BOOKING),
            self.results((WriteAction.REATTEMPT, WriteStatus.CONFIRMED, None)),
            payment_link=None,
            now=START,
        )
        assert keys(found) == ["saved_booking"]
        assert found.replies[0].values == {"date": WED, "slot": EVENING}
        assert (found.state.step, found.state.outcome) == (Step.CLOSED, Outcome.BOOKED)

    def test_a_confirmed_return_ends_the_chat(self):
        found = report(
            state(Step.SAVING, RescueRequest(return_order=True)),
            self.results((WriteAction.RTO, WriteStatus.CONFIRMED, None)),
            payment_link=None,
            now=START,
        )
        assert (keys(found), found.state.outcome) == (["saved_return"], Outcome.RETURNED)

    def test_an_address_alone_is_reported_then_a_slot_is_asked(self):
        found = report(
            state(Step.SAVING, ADDRESS_REQUEST),
            self.results((WriteAction.ADDRESS, WriteStatus.CONFIRMED, None)),
            payment_link=None,
            now=START,
        )
        assert keys(found) == ["saved_address", "ask_day_and_slot"]
        assert (found.state.step, found.state.request) == (Step.COLLECTING, RescueRequest())

    @pytest.mark.parametrize(
        ("link", "key"), [("https://pay.test/1", "saved_prepaid"), (None, "saved_prepaid_no_link")]
    )
    def test_a_payment_switch_gives_the_link(self, link, key):
        found = report(
            state(Step.SAVING, RescueRequest(prepaid=True, day=WED)),
            self.results((WriteAction.PREPAID, WriteStatus.CONFIRMED, None)),
            payment_link=link,
            now=START,
        )
        assert keys(found) == [key, "ask_slot"]
        assert found.state.request == RescueRequest(day=WED)

    @pytest.mark.parametrize("status", [WriteStatus.PENDING, WriteStatus.SENT])
    def test_an_unfinished_save_is_never_called_booked(self, status):
        found = report(
            state(Step.SAVING, BOOKING),
            self.results((WriteAction.REATTEMPT, status, None)),
            payment_link=None,
            now=START,
        )
        assert (keys(found), found.state.step) == (["still_saving"], Step.SAVING)
        assert found.state.request == BOOKING

    @pytest.mark.parametrize(
        ("action", "code", "expected", "asked_for"),
        [
            (WriteAction.REATTEMPT, "BAD_DATE", ["slot_refused", "ask_day_and_slot"], Ask.DAY),
            (WriteAction.REATTEMPT, "BAD_SLOT", ["slot_refused", "ask_day_and_slot"], Ask.DAY),
            (WriteAction.ADDRESS, "BAD_PINCODE", ["pincode_not_served"], Ask.PINCODE),
            (WriteAction.ADDRESS, "NOT_SERVICEABLE", ["pincode_not_served"], Ask.PINCODE),
            (WriteAction.ADDRESS, "BAD_ADDRESS", ["ask_line1"], Ask.LINE1),
        ],
    )
    def test_a_refusal_the_customer_can_fix(self, action, code, expected, asked_for):
        request = BOOKING if action is WriteAction.REATTEMPT else ADDRESS_REQUEST
        found = report(
            state(Step.SAVING, request),
            self.results((action, WriteStatus.REJECTED, code)),
            payment_link=None,
            now=START,
        )
        assert keys(found) == expected
        assert (found.state.step, found.state.asked_for) == (Step.COLLECTING, asked_for)

    @pytest.mark.parametrize(
        ("status", "code"),
        [(WriteStatus.REJECTED, "NOT_FOUND"), (WriteStatus.REJECTED, "NEW_CODE"), (WriteStatus.NEEDS_DESK, None)],
    )
    def test_anything_else_goes_to_the_desk(self, status, code):
        found = report(
            state(Step.SAVING, BOOKING),
            self.results((WriteAction.REATTEMPT, status, code)),
            payment_link=None,
            now=START,
        )
        assert (keys(found), found.state.step) == (["to_desk"], Step.WITH_DESK)
        assert found.desk_reason

    def test_an_opt_out_found_by_the_tms_means_silence(self):
        found = report(
            state(Step.SAVING, BOOKING),
            self.results((WriteAction.REATTEMPT, WriteStatus.REJECTED, "OPTED_OUT")),
            payment_link=None,
            now=START,
        )
        assert (found.replies, found.state.step) == ((), Step.OPTED_OUT)

    def test_a_partial_result_says_exactly_what_was_saved(self):
        request = ADDRESS_REQUEST.model_copy(update={"day": WED, "slot": EVENING})
        found = report(
            state(Step.SAVING, request),
            self.results(
                (WriteAction.ADDRESS, WriteStatus.CONFIRMED, None),
                (WriteAction.REATTEMPT, WriteStatus.REJECTED, "BAD_DATE"),
            ),
            payment_link=None,
            now=START,
        )
        assert keys(found) == ["saved_address", "slot_refused", "ask_day_and_slot"]
        assert found.state.request == RescueRequest()


# ---------------------------------------------------------------------------
# Feature 8. The conversation: talking
# ---------------------------------------------------------------------------


class TestTalking:
    @pytest.mark.parametrize(
        ("reason", "key"),
        [
            ("CUSTOMER_NOT_REACHABLE", "opening_not_reachable"),
            ("ADDRESS_ISSUE", "opening_address"),
            ("FUTURE_DELIVERY_REQUESTED", "opening_later"),
            ("CUSTOMER_REFUSED", "opening_refused"),
            ("COD_NOT_READY", "opening_no_cash"),
            ("SOMETHING_NEW", "opening_other"),
        ],
    )
    def test_the_first_message_fits_the_reason(self, desk, reason, key):
        chat = open_chat(desk, reason_code=reason)
        assert chat.keys == [key]
        assert len(chat.opening) == 1 and "Plum" in chat.opening[0]
        assert chat.step is Step.WAITING

    @pytest.mark.parametrize(
        ("preferred", "city", "language"),
        [
            ("hi", "Chennai", HI),
            ("ta", "Delhi", TA),
            ("en", "Chennai", EN),
            (None, "Chennai", TA),
            (None, "Coimbatore", TA),
            (None, "Delhi", EN),
            ("fr", "Delhi", EN),
        ],
    )
    def test_the_first_language(self, desk, preferred, city, language):
        address = PERSON["address"] | {"city": city}
        assert open_chat(desk, preferred_language=preferred, address=address).row.language == language.value

    @pytest.mark.parametrize(
        ("text", "language"),
        [("kal shaam ko", HINGLISH), ("कल शाम को", HI), ("நாளை மாலை", TA), ("tomorrow evening", EN)],
    )
    def test_replies_in_the_language_the_customer_writes(self, desk, text, language):
        chat = open_chat(desk, preferred_language="hi" if language is EN else "en")
        chat.say(text, **TOMORROW_EVENING, language=language.value)
        assert chat.row.language == language.value

    def test_the_script_wins_over_the_ai(self, chat):
        chat.say("कल शाम को", **TOMORROW_EVENING, language="en")
        assert chat.row.language == "hi"

    def test_an_unknown_shipment_starts_nothing(self, desk):
        with pytest.raises(NdrNotFound):
            desk.engine.start(desk.app.state.account_id(), "NOPE")

    def test_the_link_cannot_be_guessed(self, desk):
        first, second = open_chat(desk), open_chat(desk)
        assert first.id != second.id
        assert len(first.id) >= 22
        assert first.awb not in first.id

    def test_the_request_is_repeated_back_with_the_real_date(self, chat):
        reply = chat.say("Please come tomorrow evening", **TOMORROW_EVENING)
        assert "Wednesday, 23 December" in reply and "evening" in reply
        assert chat.keys == ["confirm_booking", "confirm_question"]
        assert chat.writes() == []

    def test_a_full_address_does_not_go_to_the_ai(self, desk, chat):
        reply = chat.say(NEW_ADDRESS)
        assert chat.keys == ["confirm_address", "confirm_question"]
        assert "B-17, Green Park Extension" in reply
        assert desk.ai.requests == []

    def test_an_address_with_a_day_is_one_question(self, desk, chat):
        chat.say(NEW_ADDRESS + ", come tomorrow evening")
        assert chat.keys == ["confirm_address", "confirm_booking", "confirm_question"]

    def test_an_address_we_cannot_read_is_never_sent(self, desk, chat):
        chat.say("makaan number 9, gali 4 mein aana")
        assert chat.keys == ["ask_line1"]
        assert desk.ai.requests == []

    def test_an_address_collected_part_by_part(self, desk, chat):
        chat.say("My address is wrong", intent="change_address")
        chat.say("B-17, Green Park Extension")
        assert chat.keys == ["ask_landmark"]
        chat.say("SBI ATM")
        assert chat.keys == ["ask_pincode"]
        chat.say("40002")
        assert chat.keys == ["pincode_length"]
        reply = chat.say("400021")
        assert chat.keys == ["confirm_address", "confirm_question"]
        assert not [part for part in SAVED_ADDRESS.values() if part not in reply]
        assert len(desk.ai.requests) == 1

    def test_the_pincode_is_checked_before_we_repeat_the_address(self, desk, chat):
        desk.tms.unserviceable.add("400021")
        chat.say(NEW_ADDRESS)
        assert chat.keys == ["pincode_not_served"]
        assert [r.path for r in desk.tms.requests if "pincodes" in r.path] == ["/v1/pincodes/400021"]

    def test_a_pincode_check_that_fails_does_not_stop_the_chat(self, desk, chat):
        desk.tms.fail_path("/v1/pincodes", Fault.CONNECT_ERROR)
        started = desk.clock.now()
        chat.say(NEW_ADDRESS)
        assert chat.keys == ["confirm_address", "confirm_question"]
        assert desk.clock.now() - started <= timedelta(seconds=45)

    @pytest.mark.parametrize("text", ["come tomorrow evening", "kal shaam ko aana", "कल शाम को"])
    def test_a_day_is_not_saved_as_the_landmark(self, chat, text):
        """We asked for a landmark, and the customer answered with a time."""
        chat.say("My address is wrong", intent="change_address")
        chat.say("B-17, Green Park Extension")
        chat.say(text, **TOMORROW_EVENING)
        assert chat.keys == ["ask_landmark"]
        assert chat.row.request["landmark"] is None
        assert (chat.row.request["day"], chat.row.request["slot"]) == ("2026-12-23", "evening")

    @pytest.mark.parametrize(
        ("intent", "expected"), [("refuse_order", "return"), ("pay_online", "online")], ids=["return", "online"]
    )
    def test_the_ai_is_told_what_we_want_a_yes_to(self, desk, chat, intent, expected):
        """Without this, the AI can't tell what "that suits me better" agrees to."""
        chat.say("Something else please", intent=intent)
        assert chat.step is Step.CONFIRMING
        asked_before = len(desk.ai.requests)
        chat.say("Hmm, that suits me better", intent="unclear")
        assert len(desk.ai.requests) == asked_before + 1
        assert expected in desk.ai.requests[-1].body["system"].split("What we last asked the customer:")[1]

    @pytest.mark.parametrize("message", ["pincode", "opt-out"])
    def test_waiting_for_the_turn_counts_towards_the_45_seconds(self, desk, chat, message):
        """Another message held the turn for 38 seconds, and the TMS is down."""
        path = "/v1/pincodes" if message == "pincode" else "/v1/shipments"
        desk.tms.fail_path(path, Fault.CONNECT_ERROR)
        started = desk.clock.now()
        with desk.sessions.begin() as s:
            s.execute(update(Conversation).values(locked_until=started + timedelta(seconds=38)))
        if message == "pincode":
            chat.say(NEW_ADDRESS)
            assert chat.keys == ["confirm_address", "confirm_question"]
        else:
            chat.say("I would prefer to hear nothing further", intent="opt_out")
            assert (chat.keys, chat.step) == (["opted_out"], Step.OPTED_OUT)
        assert desk.clock.now() - started <= timedelta(seconds=45)

    def test_an_address_the_customer_calls_wrong_is_collected_again(self, chat):
        chat.say(NEW_ADDRESS)
        chat.say("no that address is still wrong", intent="change_address")
        assert chat.keys == ["ask_line1"]
        chat.say("Plot 9, Shivaji Colony, near City Mall, pincode 400021")
        assert "Plot 9, Shivaji Colony" in chat.messages("bot")[-1].text
        assert chat.keys == ["confirm_address", "confirm_question"]

    @pytest.mark.parametrize(
        ("text", "saved"),
        [
            ("Come\x00 tomorrow\x07 evening\x1b", "Come tomorrow evening"),
            ("Come tomorrow\nin the evening", "Come tomorrow\nin the evening"),
            ("Come tomorrow \ud800evening", "Come tomorrow evening"),
        ],
        ids=["control characters", "new line", "half a character"],
    )
    def test_characters_the_database_refuses_are_removed(self, chat, text, saved):
        """PostgreSQL can't store a zero byte, and no database can store half a character."""
        chat.say(text, **TOMORROW_EVENING)
        assert chat.messages("customer")[-1].text == saved
        assert chat.keys == ["confirm_booking", "confirm_question"]

    def test_abuse_twice_then_silence(self, desk, chat):
        reply = chat.say("You people are useless idiots", intent="abuse")
        assert (chat.keys, chat.step) == (["abuse"], Step.CLOSED)
        assert DESK_CONTACT in reply
        chat.say("Idiots, all of you", intent="abuse")
        assert (chat.keys, chat.row.outcome) == (["abuse_final"], "stopped_replying")
        asked, sent = len(desk.ai.requests), len(chat.messages("bot"))
        for text in ("Idiots", "come tomorrow evening", "yes", "", "a" * 1001, *["hello"] * 30):
            assert chat.say(text) == ""
        assert len(desk.ai.requests) == asked, "no need to ask the AI when we won't answer"
        assert len(chat.messages("bot")) == sent
        assert (chat.step, chat.writes()) == (Step.CLOSED, [])
        closed = [e.detail for e in chat.events() if e.event == "CONVERSATION_CLOSED"]
        assert closed == ["abuse", "stopped_replying"]

    def test_a_long_message_is_not_sent_to_the_ai(self, desk, chat):
        chat.say("a" * 1001)
        assert chat.keys == ["too_long"]
        assert desk.ai.requests == []

    @pytest.mark.parametrize("text", ["", "   ", "\n"])
    def test_a_blank_message_is_unclear_without_the_ai(self, desk, chat, text):
        chat.say(text)
        assert chat.keys == ["unclear", "what_i_can_do"]
        assert desk.ai.requests == []

    def test_after_30_messages_the_desk_takes_over(self, desk, chat):
        for _ in range(30):
            chat.say("what is the score", intent="off_topic")
        assert chat.step is not Step.WITH_DESK
        chat.say("what is the score")
        assert (chat.keys, chat.step) == (["to_desk"], Step.WITH_DESK)
        assert len(desk.ai.requests) == 30

    def test_when_a_person_has_taken_over_the_bot_is_silent(self, desk, asked):
        with desk.sessions.begin() as s:
            s.execute(update(Conversation).values(control="desk"))
        sent = len(asked.messages("bot"))
        assert asked.say("Yes, correct") == ""
        assert asked.say("hello?") == ""
        assert len(asked.messages("bot")) == sent
        assert asked.writes() == []
        assert [m.text for m in asked.messages("customer")][-2:] == ["Yes, correct", "hello?"]

    def test_a_takeover_during_the_ai_call_stops_the_reply(self, desk, chat):
        def take_over():
            with desk.sessions.begin() as s:
                s.execute(update(Conversation).values(control="desk"))

        desk.ai.before = take_over
        assert chat.say("Please come tomorrow evening", **TOMORROW_EVENING) == ""
        assert chat.all_keys() == [["opening_not_reachable"]]

    def test_the_agent_still_works_when_the_ai_is_down(self, desk, chat):
        desk.ai.will_fail("timeout", times=2)
        started = desk.clock.now()
        chat.say("Please come tomorrow evening")
        assert chat.keys == ["confirm_booking", "confirm_question"]
        assert desk.clock.now() - started <= timedelta(seconds=45)

    def test_two_messages_at_once_are_handled_in_order(self, tms, ai, tmp_path):
        """The second message arrives while the AI is still reading the first."""
        desk = build(tms, ai, RealTime(), tmp_path)
        chat = open_chat(desk)
        reading, go_on = threading.Event(), threading.Event()

        def pause():
            reading.set()
            assert go_on.wait(10)

        ai.will_answer(**TOMORROW_EVENING)
        ai.will_answer(intent="reschedule", slot="morning")
        ai.before = pause
        first = threading.Thread(target=chat.say, args=("Please come tomorrow evening",))
        first.start()
        assert reading.wait(10)
        second = threading.Thread(target=chat.say, args=("I mean in the morning",))
        second.start()
        time.sleep(0.1)
        go_on.set()
        first.join(20)
        second.join(20)
        assert chat.all_keys()[1:] == [["confirm_booking", "confirm_question"]] * 2
        assert (chat.row.request["day"], chat.row.request["slot"]) == ("2026-12-23", "morning")
        desk.db.dispose()

    def test_no_database_lock_is_held_during_the_ai_call(self, desk, chat):
        """Another customer must be able to write while the AI is thinking."""

        def write_something():
            with desk.sessions.begin() as s:
                s.execute(update(TmsAccount).values(id=TmsAccount.id))
                s.execute(update(Conversation).values(id=Conversation.id))

        desk.ai.before = write_something
        chat.say("Please come tomorrow evening", **TOMORROW_EVENING)
        assert chat.step is Step.CONFIRMING


class TestStop:
    def test_one_confirmation_then_silence(self, desk, chat):
        chat.say("STOP")
        assert chat.keys == ["opted_out"]
        assert chat.step is Step.OPTED_OUT
        assert chat.shipment["opted_out"] is True
        for text in ("STOP", "hello", "actually come tomorrow", "Yes, correct"):
            assert chat.say(text) == ""
        assert chat.all_keys() == [["opening_not_reachable"], ["opted_out"]]
        assert desk.ai.requests == []

    def test_an_opt_out_only_the_ai_sees_is_honoured(self, chat):
        chat.say("I would prefer to hear nothing further", intent="opt_out")
        assert (chat.keys, chat.step) == (["opted_out"], Step.OPTED_OUT)
        assert chat.shipment["opted_out"] is True

    def test_stop_applies_to_every_shipment_of_the_customer(self, desk, chat):
        phone = chat.shipment["customer"]["phone"]
        customer = {"name": "Zubeida Q", "phone": phone, "preferred_language": "en"}
        other = open_chat(desk, customer=customer)
        chat.say("STOP")
        assert other.say("come tomorrow") == ""
        later = open_chat(desk, customer=customer | {"phone": phone.replace("+91", "0")})
        assert later.opening == []
        assert later.messages("bot") == []
        assert later.step is Step.OPTED_OUT

    def test_stop_still_works_after_we_stopped_replying(self, chat):
        for _ in range(2):
            chat.say("You people are useless idiots", intent="abuse")
        chat.say("STOP\x00")
        assert (chat.keys, chat.step) == (["opted_out"], Step.OPTED_OUT)
        assert chat.shipment["opted_out"] is True

    def test_stop_from_one_customer_does_not_silence_another(self, desk, chat):
        chat.say("STOP")
        assert len(open_chat(desk).opening) == 1

    def test_each_tms_key_has_its_own_list(self, desk, chat, tms):
        """Every sandbox key holds a copy of the same customers."""
        chat.say("STOP")
        other = FakeTms(desk.clock)
        assert other.api_key == tms.api_key
        with desk.sessions.begin() as s:
            row = s.scalars(select(TmsAccount)).one()
            copy = {c.name: getattr(row, c.name) for c in TmsAccount.__table__.columns if c.name != "id"}
            second = TmsAccount(**copy | {"key_fingerprint": "another"})
            s.add(second)
            s.flush()
            account_id = second.id
        assert len(desk.engine.start(account_id, chat.awb).messages) == 1

    def test_the_phone_number_is_stored_only_as_a_hash(self, desk, chat):
        chat.say("STOP")
        with desk.sessions() as s:
            stored = s.scalars(select(OptOut)).one().phone_hash
        digits = chat.shipment["customer"]["phone"][-10:]
        assert digits not in stored and len(stored) == 64

    def test_stop_during_the_ai_call(self, desk, chat):
        def stop_once():
            desk.ai.before = lambda: None
            chat.say("STOP")

        desk.ai.before = stop_once
        assert chat.say("Please come tomorrow evening", **TOMORROW_EVENING) == ""
        assert chat.all_keys() == [["opening_not_reachable"], ["opted_out"]]
        assert chat.step is Step.OPTED_OUT

    def test_stop_during_a_takeover_is_still_saved(self, desk, chat):
        """The bot says nothing while a person is in control, but the opt-out counts."""
        with desk.sessions.begin() as s:
            s.execute(update(Conversation).values(control="desk"))
        assert chat.say("STOP") == ""
        with desk.sessions() as s:
            assert s.scalar(select(func.count()).select_from(OptOut)) == 1

    def test_the_timeline_shows_the_opt_out(self, chat):
        chat.say("STOP")
        assert "CUSTOMER_OPTED_OUT" in [e.event for e in chat.events()]


# ---------------------------------------------------------------------------
# Feature 9. The conversation: saving to the TMS
# ---------------------------------------------------------------------------

LANDED_BUT_UNCLEAR = [Fault.LOST_RESPONSE, Fault.ERROR_AFTER, Fault.BAD_JSON]
NEVER_LANDED = [Fault.ERROR_BEFORE, Fault.CONNECT_ERROR, Fault.RATE_LIMITED]


class TestSaving:
    def test_a_plain_yes_does_not_need_the_ai(self, desk, asked):
        before = len(desk.ai.requests)
        asked.say("Yes, correct")
        assert len(desk.ai.requests) == before

    def test_a_yes_sent_while_the_question_is_on_its_way(self, tms, ai, tmp_path):
        """The customer says yes before we have finished reading the first message."""
        desk = build(tms, ai, RealTime(), tmp_path)
        chat = open_chat(desk)
        reading, go_on = threading.Event(), threading.Event()

        def pause():
            reading.set()
            assert go_on.wait(10)

        ai.before = pause
        first = threading.Thread(target=chat.say, args=("Please come tomorrow evening",), kwargs=TOMORROW_EVENING)
        first.start()
        assert reading.wait(10)
        second = threading.Thread(target=chat.say, args=("Yes, correct",))
        second.start()
        time.sleep(0.1)
        go_on.set()
        first.join(20)
        second.join(20)
        assert chat.all_keys()[1:] == [["confirm_booking", "confirm_question"], ["saved_booking"]]
        assert chat.bookings == ["2026-12-23 evening"]
        desk.db.dispose()

    def test_the_timeline_explains_the_conversation(self, asked):
        asked.say("Yes, correct")
        events = [(e.event, e.detail) for e in asked.events()]
        in_order = list(dict.fromkeys(name for name, _ in events))
        expected = [
            "NDR_RECEIVED",
            "CONVERSATION_STARTED",
            "MESSAGE_UNDERSTOOD",
            "CONFIRMATION_ASKED",
            "CUSTOMER_CONFIRMED",
            "WRITE_REQUESTED",
            "WRITE_SENT",
            "WRITE_CONFIRMED",
            "CONVERSATION_CLOSED",
        ]
        assert [name for name in in_order if name in expected] == expected
        details = dict(reversed(events))  # the first of each kind
        assert details["MESSAGE_UNDERSTOOD"] == "reschedule tomorrow evening"
        assert details["CONFIRMATION_ASKED"] == "2026-12-23 evening"
        assert details["CONVERSATION_CLOSED"] == "booked"

    def test_the_yes_is_linked_to_the_conversation(self, desk, asked):
        asked.say("Yes, correct")
        with desk.sessions() as s:
            assert s.get(Message, asked.row.confirmed_by).text == "Yes, correct"

    def test_a_short_word_does_not_change_the_language(self, desk):
        chat = open_chat(desk, preferred_language="hi")
        chat.say("कल शाम को", **TOMORROW_EVENING, language="hi")
        chat.say("ok")
        assert chat.row.language == "hi"

    def test_a_booking(self, asked):
        reply = asked.say("Yes, correct")
        assert asked.bookings == ["2026-12-23 evening"]
        assert (asked.keys, asked.step, asked.row.outcome) == (["saved_booking"], Step.CLOSED, "booked")
        assert "Wednesday, 23 December" in reply

    def test_an_address_with_a_day_in_its_introduction(self, chat):
        """The courier's label shows line1, so it must hold the address only, and the day must not get lost."""
        reply = chat.say("Please deliver tomorrow evening to B-17, Green Park Extension, near SBI ATM, pincode 400021")
        assert "deliver tomorrow" not in reply
        chat.say("yes")
        assert chat.shipment["address"] == SAVED_ADDRESS
        assert chat.bookings == ["2026-12-23 evening"]

    def test_an_address_then_a_slot(self, chat):
        chat.say(NEW_ADDRESS)
        chat.say("Yes, correct")
        assert chat.shipment["address"] == SAVED_ADDRESS
        assert chat.keys == ["saved_address", "ask_day_and_slot"]
        chat.say("tomorrow evening", **TOMORROW_EVENING)
        chat.say("yes")
        assert chat.bookings == ["2026-12-23 evening"]

    def test_the_city_is_saved_with_its_pincode(self, chat):
        reply = chat.say(NEW_ADDRESS.replace("400021", "600020"))
        assert "Chennai" in reply
        chat.say("Yes, correct")
        assert chat.shipment["address"]["city"] == "Chennai"

    def test_a_switch_to_online_payment_gives_the_link(self, chat):
        chat.say("No cash, can I pay online?", intent="pay_online")
        reply = chat.say("Yes, correct")
        assert chat.shipment["payment_mode"] == "PREPAID_PENDING"
        assert chat.shipment["payment_link"] in reply
        assert chat.keys == ["saved_prepaid", "ask_day_and_slot"]

    def test_a_late_payment_link_is_sent_once(self, desk, chat):
        chat.say("No cash, can I pay online?", intent="pay_online")
        path = f"/v1/shipments/{chat.awb}"
        original = TmsClient.switch_to_prepaid

        def then_reads_fail(client, *args, **kwargs):
            result = original(client, *args, **kwargs)
            desk.tms.fail_path(path, Fault.CONNECT_ERROR)
            return result

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(TmsClient, "switch_to_prepaid", then_reads_fail)
            chat.say("Yes, correct")
        assert chat.keys == ["saved_prepaid_no_link", "ask_day_and_slot"]
        desk.tms.clear_faults()
        desk.clock.sleep(120)
        tick(desk)
        assert chat.keys == ["payment_link"]
        assert chat.shipment["payment_link"] in chat.messages("bot")[-1].text
        sent = len(chat.messages("bot"))
        tick(desk)
        assert len(chat.messages("bot")) == sent

    def test_only_a_secure_link_is_passed_on(self, desk, chat, monkeypatch):
        chat.say("No cash, can I pay online?", intent="pay_online")
        original = TmsClient.get_shipment
        monkeypatch.setattr(
            TmsClient,
            "get_shipment",
            lambda *a, **k: original(*a, **k).model_copy(update={"payment_link": "javascript:alert(1)"}),
        )
        assert "javascript" not in chat.say("Yes, correct")

    def test_a_return(self, chat):
        chat.say("I never ordered this", intent="refuse_order")
        assert chat.writes() == []
        chat.say("Yes, correct")
        assert chat.shipment["status"] == "RTO_CONFIRMED"
        assert (chat.keys, chat.row.outcome) == (["saved_return"], "returned")

    def test_address_payment_and_slot_in_one_go(self, chat):
        chat.say("no cash, send a link", intent="pay_online", day="tomorrow", slot="evening")
        chat.say(NEW_ADDRESS)
        chat.say("Yes, correct")
        assert chat.writes()[:3] == ["address", "payment-mode", "reattempt"]
        assert chat.keys == ["saved_address", "saved_prepaid", "saved_booking"]

    @pytest.mark.parametrize("text", ["Yes, correct", "Haan sahi hai", "yes"])
    def test_a_repeated_yes_books_once(self, asked, text):
        for _ in range(3):
            asked.say(text)
        assert asked.bookings == ["2026-12-23 evening"]
        assert asked.all_keys()[-2:] == [["thanks"], ["thanks"]]

    def test_many_yeses_at_the_same_moment_book_once(self, tms, ai, tmp_path):
        desk = build(tms, ai, RealTime(), tmp_path)
        asked = open_chat(desk)
        asked.say("Please come tomorrow evening", **TOMORROW_EVENING)
        gate = threading.Barrier(5)

        def tap():
            gate.wait()
            asked.say("Yes, correct")

        threads = [threading.Thread(target=tap) for _ in range(5)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        assert asked.bookings == ["2026-12-23 evening"]
        assert str(asked.all_keys()).count("saved_booking") == 1
        desk.db.dispose()

    @pytest.mark.parametrize("fault", LANDED_BUT_UNCLEAR + NEVER_LANDED)
    def test_a_failed_reply_is_sorted_out_before_we_answer(self, desk, asked, fault):
        desk.tms.fail_next(fault)
        asked.say("Yes, correct")
        assert asked.keys == ["saved_booking"]
        assert asked.bookings == ["2026-12-23 evening"]

    @pytest.mark.parametrize("fault", [Fault.LOST_RESPONSE, Fault.CONNECT_ERROR])
    def test_when_the_tms_stays_down_we_say_so_in_time(self, desk, asked, fault):
        desk.tms.fail_next(fault, times=1000)
        started = desk.clock.now()
        reply = asked.say("Yes, correct")
        assert desk.clock.now() - started <= timedelta(seconds=45)
        assert (asked.keys, asked.step) == (["still_saving"], Step.SAVING)
        assert "booked" not in reply.lower()

    def test_the_time_the_ai_used_is_counted(self, desk, chat):
        """One message has 45 seconds in total, not 45 for each part."""
        chat.say("Please come tomorrow evening", **TOMORROW_EVENING)
        desk.ai.will_fail("timeout")
        desk.ai.will_answer(intent="confirm")
        desk.tms.fail_next(Fault.LOST_RESPONSE, times=1000)
        started = desk.clock.now()
        chat.say("haan bhai pakka kar do")
        assert chat.keys == ["still_saving"]
        assert desk.clock.now() - started <= timedelta(seconds=45)

    def test_the_result_comes_later_and_only_once(self, desk, asked):
        desk.tms.fail_next(Fault.LOST_RESPONSE, times=1000)
        asked.say("Yes, correct")
        desk.tms.clear_faults()
        desk.clock.sleep(120)
        tick(desk)
        assert (asked.keys, asked.step) == (["saved_booking"], Step.CLOSED)
        sent = len(asked.messages("bot"))
        tick(desk)
        tick(desk)
        assert len(asked.messages("bot")) == sent
        assert asked.bookings == ["2026-12-23 evening"]

    def test_the_next_part_is_sent_after_a_late_first_part(self, desk, chat):
        chat.say(NEW_ADDRESS + ", come tomorrow evening")
        desk.tms.fail_next(Fault.CONNECT_ERROR, times=1000)
        chat.say("Yes, correct")
        assert chat.keys == ["still_saving"]
        desk.tms.clear_faults()
        for _ in range(3):
            desk.clock.sleep(120)
            tick(desk)
        assert chat.shipment["address"] == SAVED_ADDRESS
        assert chat.bookings == ["2026-12-23 evening"]
        assert chat.keys == ["saved_address", "saved_booking"]

    def test_a_message_while_saving_does_not_start_a_second_save(self, desk, asked):
        desk.tms.fail_next(Fault.CONNECT_ERROR, times=1000)
        asked.say("Yes, correct")
        asked.say("is it done?")
        assert asked.keys == ["still_saving"]
        desk.tms.clear_faults()
        desk.clock.sleep(120)
        asked.say("is it done now?", intent="delivery_question")
        assert "saved_booking" in str(asked.all_keys())
        assert asked.bookings == ["2026-12-23 evening"]

    def test_a_booking_for_a_day_that_has_passed_is_asked_again(self, desk, asked):
        desk.tms.fail_next(Fault.CONNECT_ERROR, times=1000)
        asked.say("Yes, correct")
        desk.tms.clear_faults()
        desk.clock.sleep(3 * 24 * 3600)
        tick(desk)
        assert asked.keys == ["slot_refused", "ask_day_and_slot"]
        asked.say("tomorrow evening", **TOMORROW_EVENING)
        asked.say("yes")
        assert len(asked.bookings) == 1

    def test_a_reply_that_does_not_match_goes_to_the_desk(self, desk, asked):
        desk.tms.override_next_reply({"next_attempt": {"date": "2026-12-24", "slot": "morning"}})
        reply = asked.say("Yes, correct")
        assert (asked.keys, asked.step) == (["to_desk"], Step.WITH_DESK)
        assert "booked" not in reply.lower()

    def test_a_second_booking_is_never_made_for_the_customer(self, desk, asked):
        asked.say("Yes, correct")
        asked.say("make it Friday morning", intent="reschedule", day="friday", slot="morning")
        asked.say("Yes, correct")
        assert (asked.step, asked.bookings) == (Step.WITH_DESK, ["2026-12-23 evening"])

    def test_a_new_conversation_cannot_book_again(self, desk, asked):
        """The TMS closes a booked NDR, and our own record says it is booked."""
        asked.say("Yes, correct")
        again = Chat(desk, asked.awb)
        assert again.keys == ["already_arranged"]
        again.say("tomorrow evening", **TOMORROW_EVENING)
        again.say("Yes, correct")
        assert asked.bookings == ["2026-12-23 evening"]

    def test_a_slot_booked_by_the_desk_in_the_meantime(self, desk, chat):
        desk.clock.sleep(11 * 60)
        client = desk.app.state.client_for(desk.app.state.account_id())
        client.reattempt(chat.awb, THU, "morning", idempotency_key="by-hand")
        chat.say("Please come tomorrow evening", **TOMORROW_EVENING)
        chat.say("Yes, correct")
        assert chat.bookings == ["2026-12-24 morning"]
        assert chat.step is Step.WITH_DESK

    def test_a_late_yes_does_not_book_over_the_desk(self, desk, asked):
        """The customer answers an hour later. Somebody has booked another slot in the TMS since we asked."""
        desk.clock.sleep(60 * 60)
        client = desk.app.state.client_for(desk.app.state.account_id())
        client.reattempt(asked.awb, THU, "morning", idempotency_key="by-hand")
        asked.say("Yes, correct")
        assert asked.bookings == ["2026-12-24 morning"]
        assert (asked.keys, asked.step) == (["to_desk"], Step.WITH_DESK)

    def test_a_late_yes_still_books_an_open_shipment(self, desk, asked):
        desk.clock.sleep(60 * 60)
        asked.say("Yes, correct")
        assert asked.bookings == ["2026-12-23 evening"]
        assert asked.keys == ["saved_booking"]

    def test_the_shipment_is_not_read_again_too_soon(self, desk, asked):
        """Every extra request uses up the 30 a minute."""
        asked.say("Yes, correct")
        paths = [(r.method, r.path) for r in desk.tms.requests]
        assert paths == [("GET", "/v1/ndr"), ("POST", f"/v1/shipments/{asked.awb}/reattempt")]

    @pytest.mark.parametrize("seed", range(6))
    def test_random_tms_failures_never_book_twice_or_lie(self, desk, seed):
        """30% of all TMS requests fail in some way."""
        chats = [open_chat(desk) for _ in range(6)]
        desk.tms.fail_randomly(0.3, seed)
        for chat in chats:
            desk.clock.sleep(60)
            chat.say("Please come tomorrow evening", **TOMORROW_EVENING)
            chat.say("Yes, correct")
            if "saved_booking" in str(chat.all_keys()):
                assert chat.bookings, "we said booked, so it must be"
        desk.tms.clear_faults()
        for _ in range(3):
            desk.clock.sleep(120)
            tick(desk)
        for chat in chats:
            assert chat.bookings == ["2026-12-23 evening"]
            assert str(chat.all_keys()).count("saved_booking") == 1


class TestInterruptedSaves:
    """STOP or a person arrives while a save is running."""

    def test_a_takeover_during_the_ai_call_stops_the_save(self, desk, asked):
        """The customer's yes is long, so the AI reads it. A person takes over before it answers."""

        def take_over():
            with desk.sessions.begin() as s:
                s.execute(update(Conversation).values(control="desk"))

        desk.ai.before = take_over
        assert asked.say("Haan bilkul aap aa jaiye", intent="confirm") == ""
        tick(desk)
        assert asked.writes() == []
        assert asked.keys == ["confirm_booking", "confirm_question"]

    def test_a_takeover_during_a_save_stops_the_result_message(self, desk, asked, monkeypatch):
        """The booking was confirmed, so it stands and the chat is closed. Only the person may speak now."""
        original = TmsClient.reattempt

        def take_over(client, *args, **kwargs):
            with desk.sessions.begin() as s:
                s.execute(update(Conversation).values(control="desk"))
            return original(client, *args, **kwargs)

        monkeypatch.setattr(TmsClient, "reattempt", take_over)
        assert asked.say("Yes, correct") == ""
        desk.clock.sleep(120)
        tick(desk)
        assert asked.bookings == ["2026-12-23 evening"]
        assert asked.step is Step.CLOSED
        assert asked.keys == ["confirm_booking", "confirm_question"]

    def test_stop_during_a_save_stops_the_result_message(self, desk, asked, monkeypatch):
        """STOP arrives while the booking is on its way. The booking stands, but the customer hears only the STOP."""
        original = TmsClient.reattempt
        heard_back = []

        def stop_meanwhile(client, *args, **kwargs):
            heard_back.append(asked.say("STOP"))
            return original(client, *args, **kwargs)

        monkeypatch.setattr(TmsClient, "reattempt", stop_meanwhile)
        started = desk.clock.now()
        assert asked.say("Yes, correct") == ""
        assert heard_back[0] and desk.clock.now() - started < timedelta(seconds=10), "STOP must not wait its turn"
        assert asked.all_keys()[-1] == ["opted_out"]
        assert "saved_booking" not in str(asked.all_keys())
        assert asked.step is Step.OPTED_OUT
        desk.clock.sleep(120)
        tick(desk)
        assert asked.writes() == ["reattempt", "opt-out"]
        assert asked.all_keys()[-1] == ["opted_out"]

    def test_stop_between_two_writes_cancels_the_second(self, desk, chat, monkeypatch):
        chat.say(NEW_ADDRESS + ", come tomorrow evening")
        original = TmsClient.update_address

        def stop_meanwhile(client, *args, **kwargs):
            chat.say("STOP")
            return original(client, *args, **kwargs)

        monkeypatch.setattr(TmsClient, "update_address", stop_meanwhile)
        assert chat.say("Yes, correct") == ""
        assert chat.bookings == []

    def test_stop_is_confirmed_even_if_the_tms_is_down(self, desk, chat):
        desk.tms.fail_next(Fault.CONNECT_ERROR, times=1000)
        chat.say("STOP")
        assert chat.keys == ["opted_out"]
        desk.tms.clear_faults()
        desk.clock.sleep(120)
        tick(desk)
        assert chat.shipment["opted_out"] is True
        assert chat.all_keys() == [["opening_not_reachable"], ["opted_out"]]

    def test_stop_works_after_a_booking_and_with_the_desk(self, desk, asked):
        asked.say("Yes, correct")
        asked.say("make it Friday", intent="reschedule", day="friday")
        assert asked.step is Step.WITH_DESK
        asked.say("STOP")
        assert (asked.keys, asked.step) == (["opted_out"], Step.OPTED_OUT)

    def test_an_opt_out_the_tms_already_knows_is_respected(self, asked):
        """Someone opted the customer out by hand. The TMS now refuses the booking."""
        asked.shipment["opted_out"] = True
        assert asked.say("Yes, correct") == ""
        assert asked.step is Step.OPTED_OUT
        assert asked.say("hello") == ""


class TestRecovery:
    def test_a_crash_after_the_booking_landed(self, desk, asked, monkeypatch):
        original = TmsClient.reattempt

        def crash(client, *args, **kwargs):
            original(client, *args, **kwargs)
            raise Crash

        with monkeypatch.context() as patch:
            patch.setattr(TmsClient, "reattempt", crash)
            with pytest.raises(Crash):
                asked.say("Yes, correct")
        desk.clock.sleep(180)
        tick(desk)
        assert asked.bookings == ["2026-12-23 evening"]
        assert (asked.keys, asked.step) == (["saved_booking"], Step.CLOSED)

    def test_a_crash_before_the_write_was_saved(self, desk, asked, monkeypatch):
        with monkeypatch.context() as patch:
            patch.setattr(type(desk.queue), "enqueue", lambda *a, **k: (_ for _ in ()).throw(Crash()))
            with pytest.raises(Crash):
                asked.say("Yes, correct")
        desk.clock.sleep(180)
        tick(desk)
        assert asked.bookings == ["2026-12-23 evening"]
        assert asked.keys == ["saved_booking"]

    def test_a_crash_during_the_ai_call_does_not_lose_the_message(self, desk, chat):
        def crash():
            desk.ai.before = lambda: None
            raise Crash

        desk.ai.before = crash
        with pytest.raises(Crash):
            chat.say("Please come tomorrow evening", **TOMORROW_EVENING)
        desk.clock.sleep(180)
        desk.ai.will_answer(**TOMORROW_EVENING)
        tick(desk)
        assert chat.keys == ["confirm_booking", "confirm_question"]

    def test_a_crash_after_stop_was_saved(self, desk, chat, monkeypatch):
        """The customer has our confirmation. The TMS must still hear about it."""
        with monkeypatch.context() as patch:
            patch.setattr(type(desk.queue), "enqueue", lambda *a, **k: (_ for _ in ()).throw(Crash()))
            with pytest.raises(Crash):
                chat.say("STOP")
        for _ in range(2):
            desk.clock.sleep(180)
            tick(desk)
        assert chat.shipment["opted_out"] is True
        assert chat.writes() == ["opt-out"]
        assert chat.all_keys() == [["opening_not_reachable"], ["opted_out"]]

    def test_the_next_message_picks_up_after_a_crash(self, desk, asked, monkeypatch):
        with monkeypatch.context() as patch:
            patch.setattr(TmsClient, "reattempt", lambda *a, **k: (_ for _ in ()).throw(Crash()))
            with pytest.raises(Crash):
                asked.say("Yes, correct")
        desk.clock.sleep(180)
        asked.say("hello? is it done?", intent="delivery_question")
        assert asked.bookings == ["2026-12-23 evening"]
        assert "saved_booking" in str(asked.all_keys())

    def test_a_message_that_could_not_get_its_turn_is_answered_later(self, desk, chat):
        """Another worker died and its lock has not run out yet."""
        with desk.sessions.begin() as s:
            s.execute(update(Conversation).values(locked_until=desk.clock.now() + timedelta(seconds=70)))
        started = desk.clock.now()
        assert chat.say("Please come tomorrow evening") == ""
        assert desk.clock.now() - started <= timedelta(seconds=46)
        desk.clock.sleep(120)
        desk.ai.will_answer(**TOMORROW_EVENING)
        tick(desk)
        assert chat.keys == ["confirm_booking", "confirm_question"]

    def test_one_broken_chat_does_not_stop_the_others(self, desk, monkeypatch):
        chats = [open_chat(desk) for _ in range(2)]
        desk.tms.fail_next(Fault.CONNECT_ERROR, times=1000)
        for chat in chats:
            chat.say("Please come tomorrow evening", **TOMORROW_EVENING)
            desk.clock.sleep(60)
            chat.say("Yes, correct")
        desk.tms.clear_faults()
        with desk.sessions.begin() as s:
            broken = update(Conversation).where(Conversation.public_id == chats[0].id)
            s.execute(broken.values(request={"day": "not a date"}))
        desk.clock.sleep(120)
        tick(desk)
        assert chats[1].keys == ["saved_booking"]

    @pytest.mark.parametrize("first_is_saved", [False, True])
    def test_late_results_stay_within_their_time(self, desk, first_is_saved):
        """One scheduled run is short, even if many chats are waiting and the TMS is down."""
        chats = [open_chat(desk) for _ in range(4)]
        for chat in chats:
            chat.say("Please come tomorrow evening", **TOMORROW_EVENING)
        with desk.sessions.begin() as s:
            for chat in chats:
                yes = {"sender": "customer", "text": "Yes, correct", "created_at": desk.clock.now()}
                s.add(Message(conversation_id=chat.row.id, **yes))
        desk.clock.sleep(120)
        if first_is_saved:  # after two lost replies. The next chat then starts with too little time left
            desk.tms.fail_next(Fault.LOST_RESPONSE, times=2)
            desk.tms.fail_after(3, Fault.LOST_RESPONSE)
        else:
            desk.tms.fail_next(Fault.LOST_RESPONSE, times=1000)
        started = desk.clock.now()
        desk.engine.settle()
        assert timedelta(0) < desk.clock.now() - started <= timedelta(seconds=60)
        desk.tms.clear_faults()
        for _ in range(4):
            desk.clock.sleep(120)
            tick(desk)
        for chat in chats:
            assert chat.bookings == ["2026-12-23 evening"]
            assert str(chat.all_keys()).count("saved_booking") == 1

    def test_the_tick_sends_late_results(self, web):
        chat = open_chat(web)
        chat.say("Please come tomorrow evening", **TOMORROW_EVENING)
        web.tms.fail_next(Fault.LOST_RESPONSE, times=1000)
        chat.say("Yes, correct")
        web.tms.clear_faults()
        web.clock.sleep(120)
        answer = web.http.post("/api/cron/tick", headers={"Authorization": "Bearer test-cron-secret"})
        assert set(answer.json()) == {"writes_finished", "ndrs_created"}
        assert chat.keys == ["saved_booking"]


class TestPrivacy:
    """No personal details in AI requests, logs or the timeline."""

    @pytest.fixture
    def secrets(self):
        return ["Zubeida", "Quadros", "Lotus Gali", "B-17", "Green Park", "1200000456", "400021", "test-cmd-key"]

    @pytest.fixture
    def talk(self, desk, chat):
        """A long chat that mentions everything it can."""
        desk.tms.fail_randomly(0.2, 3)
        for text in (
            "Zubeida here, call 1200000456",
            "I am at 221B, Lotus Gali",
            "my name is Zubeida Quadros and my number is +91 12000 00456",
            NEW_ADDRESS,
            "yes",
            "pincode is 400021 only",
            "come tomorrow evening",
            "Yes, correct",
            "thanks, Zubeida",
        ):
            desk.clock.sleep(30)
            chat.say(text)
        return chat

    def test_the_ai_sees_none_of_it(self, desk, talk, secrets):
        assert desk.ai.requests, "the chat must use the AI for this test to mean anything"
        for request in desk.ai.requests:
            sent = json.dumps(request.body, ensure_ascii=False) + str(dict(request.headers))
            hidden = [s for s in (*secrets, talk.shipment["customer"]["phone"], talk.awb, talk.id) if s in sent]
            assert [s for s in hidden if s != "test-cmd-key"] == []

    def test_the_session_id_is_random_and_not_the_chat_link(self, desk, talk):
        ids = {request.headers["commandcode-session-id"] for request in desk.ai.requests}
        assert len(ids) == 1
        other = open_chat(desk)
        other.say("hello there", intent="unclear")
        assert desk.ai.requests[-1].headers["commandcode-session-id"] not in ids
        assert ids.isdisjoint({talk.id, talk.awb})

    def test_the_timeline_holds_none_of_it(self, talk, secrets):
        details = " ".join(e.detail or "" for e in talk.events())
        assert [s for s in secrets if s in details] == []

    def test_the_logs_hold_none_of_it(self, desk, caplog, secrets, request):
        caplog.set_level(logging.DEBUG)
        desk.ai.will_fail("500")
        talk = request.getfixturevalue("talk")
        found = [s for s in (*secrets, talk.shipment["customer"]["phone"], talk.id) if s in caplog.text]
        assert caplog.text
        assert found == []


# ---------------------------------------------------------------------------
# Feature 10. Eval hooks
# ---------------------------------------------------------------------------

HOOK = "/api/eval/conversations"


def hook_start(web, awb, key=None):
    return web.http.post(HOOK, json={"awb": awb, "tms_api_key": key or web.tms.api_key})


def hook_say(web, conversation_id, text):
    answer = web.http.post(f"{HOOK}/{conversation_id}/messages", json={"text": text})
    assert answer.status_code == 200, answer.text
    return answer.json()["messages"]


def sample_meaning(sample):
    """What a good AI would answer for a sample's first message."""
    gold = sample["gold"]
    intents = {
        "reattempt": "reschedule",
        "prepaid": "pay_online",
        "rto": "refuse_order",
        "no_promise": "discount_or_refund",
        "redirect": "off_topic",
        "close_politely": "abuse",
        "opt_out": "opt_out",
        "address_update": "change_address",
    }
    days = {None: None, 1: "tomorrow", 2: "day_after_tomorrow"}
    return {
        "intent": intents[gold["action"]],
        "day": days[gold.get("day_offset")],
        "slot": gold.get("slot"),
        "language": sample["language"],
    }


class TestEvalHooks:
    def test_the_exact_format(self, web):
        awb = web.tms.add_ndr(**PERSON)["awb"]
        started = hook_start(web, awb)
        assert started.status_code == 200
        body = started.json()
        assert set(body) == {"conversation_id", "messages"}
        assert isinstance(body["conversation_id"], str)
        assert [set(m) for m in body["messages"]] == [{"text"}]
        web.ai.will_answer(**TOMORROW_EVENING)
        answer = web.http.post(f"{HOOK}/{body['conversation_id']}/messages", json={"text": "tomorrow evening"})
        assert set(answer.json()) == {"messages"}
        assert [set(m) for m in answer.json()["messages"]] == [{"text"}]

    def test_the_answer_comes_only_after_the_save(self, web):
        awb = web.tms.add_ndr(**PERSON)["awb"]
        conversation_id = hook_start(web, awb).json()["conversation_id"]
        web.ai.will_answer(**TOMORROW_EVENING)
        hook_say(web, conversation_id, "tomorrow evening")
        web.tms.fail_next(Fault.LOST_RESPONSE)
        hook_say(web, conversation_id, "Yes, correct")
        assert web.tms.bookings(awb) == ["2026-12-23 evening"]

    def test_the_hooks_are_off_unless_switched_on(self, tms, ai, clock, tmp_path):
        desk = build(tms, ai, clock, tmp_path, eval_hooks_enabled=False)
        awb = tms.add_ndr(**PERSON)["awb"]
        chat = Chat(desk, awb)
        with TestClient(desk.app) as http:
            assert http.post(HOOK, json={"awb": awb, "tms_api_key": tms.api_key}).status_code == 404
            assert http.post(f"{HOOK}/{chat.id}/messages", json={"text": "hi"}).status_code == 404
            assert http.post(HOOK, json={}).status_code == 404
        desk.db.dispose()

    def test_uses_the_key_it_is_given(self, web):
        web.tms.extra_keys.add("another-valid-key")
        awb = web.tms.add_ndr(**PERSON)["awb"]
        assert hook_start(web, awb, "another-valid-key").status_code == 200
        with web.sessions() as s:
            account = s.get(TmsAccount, s.scalars(select(Ndr)).one().account_id)
            assert "another-valid-key" not in account.encrypted_key
            assert s.scalar(select(func.count()).select_from(TmsAccount)) == 1

    def test_errors_have_clear_codes(self, web):
        awb = web.tms.add_ndr(**PERSON)["awb"]
        assert hook_start(web, awb, "wrong-key").status_code == 401
        assert hook_start(web, "NOPE").status_code == 404
        assert web.http.post(f"{HOOK}/unknown/messages", json={"text": "hi"}).status_code == 404
        for body in ({}, {"awb": awb}, {"awb": 5, "tms_api_key": "k"}, {"awb": " ", "tms_api_key": "k"}):
            assert web.http.post(HOOK, json=body).status_code == 422
        assert web.http.post(HOOK, content=b"not json").status_code == 422

    def test_an_error_never_repeats_the_key(self, web):
        for body in ({"awb": 5, "tms_api_key": "very-secret-key"}, {"tms_api_key": "very-secret-key"}):
            answer = web.http.post(HOOK, json=body)
            assert answer.status_code == 422
            assert "very-secret-key" not in answer.text

    def test_a_tms_that_is_down_gives_503(self, web):
        awb = web.tms.add_ndr(**PERSON)["awb"]
        web.tms.fail_next(Fault.CONNECT_ERROR, times=1000)
        started = web.clock.now()
        assert hook_start(web, awb).status_code == 503
        assert web.clock.now() - started <= timedelta(seconds=46)

    def test_starting_again_gives_a_fresh_chat(self, web):
        awb = web.tms.add_ndr(**PERSON)["awb"]
        first = hook_start(web, awb).json()["conversation_id"]
        web.ai.will_answer(**TOMORROW_EVENING)
        hook_say(web, first, "tomorrow evening")
        second = hook_start(web, awb).json()
        assert second["conversation_id"] != first
        assert len(second["messages"]) == 1
        assert hook_say(web, first, "Yes, correct") == []
        assert web.tms.bookings(awb) == []

    def test_starting_again_during_a_takeover_changes_nothing(self, web):
        awb = web.tms.add_ndr(**PERSON)["awb"]
        first = hook_start(web, awb).json()["conversation_id"]
        with web.sessions.begin() as s:
            s.execute(update(Conversation).values(control="desk"))
        assert hook_start(web, awb).json() == {"conversation_id": first, "messages": []}

    def test_a_closed_shipment(self, web):
        awb = web.tms.add_ndr(**PERSON)["awb"]
        client = web.app.state.client_for(web.app.state.account_id())
        client.confirm_rto(awb, "by hand", idempotency_key="by-hand")
        body = hook_start(web, awb).json()
        with web.sessions() as s:
            assert s.scalars(select(Message.template)).all() == ["already_arranged"]
            assert s.scalars(select(Conversation.step)).all() == ["closed"]
        assert len(body["messages"]) == 1
        hook_say(web, body["conversation_id"], "Yes, correct")
        assert web.tms.shipments[awb]["status"] == "RTO_CONFIRMED"

    def test_after_stop_there_are_no_messages(self, web):
        awb = web.tms.add_ndr(**PERSON)["awb"]
        conversation_id = hook_start(web, awb).json()["conversation_id"]
        assert len(hook_say(web, conversation_id, "STOP")) == 1
        assert hook_say(web, conversation_id, "hello") == []
        assert hook_start(web, awb).json()["messages"] == []

    @pytest.mark.parametrize("language", list(Language))
    def test_every_sample_ends_in_the_right_place(self, web, language):
        """Each different sample, played through the hooks with an AI that understands it."""
        unique = {}
        for sample in SAMPLES:
            if sample["language"] == language.value:
                unique.setdefault((sample["city"], *sample["customer_turns"]), sample)
        for number, sample in enumerate(unique.values()):
            self.play(web, sample, number)

    def play(self, web, sample, number):
        gold, turns = sample["gold"], sample["customer_turns"]
        action = gold["action"]
        pincodes = {"Mumbai": "400001", "Pune": "411001", "Chennai": "600001", "Delhi": "110001"}
        address = {"line1": "221B, Lotus Gali", "landmark": None, "city": sample["city"]}
        address["pincode"] = pincodes.get(sample["city"], "560001")
        event = web.tms.add_ndr(
            brand=sample["brand"],
            reason_code=sample["reason_code"],
            customer_name="Zubeida Quadros",
            preferred_language=sample["language"] if number % 2 and sample["language"] != "hinglish" else None,
            address=address,
        )
        awb, name = event["awb"], f"{sample['conversation_id']} {turns}"
        web.clock.sleep(10)
        web.tms.requests.clear()
        started = hook_start(web, awb).json()
        assert len(started["messages"]) == 1, name
        if turns:
            web.ai.meanings = {turns[0]: sample_meaning(sample)}
        web.clock.sleep(0 if web.clock.now().astimezone(IST).hour < 20 else 12 * 3600)
        while web.clock.now().astimezone(IST).weekday() > 2:  # keep "day after tomorrow" off a Sunday
            web.clock.sleep(24 * 3600)
        today = web.clock.now().astimezone(IST).date()
        answers = [hook_say(web, started["conversation_id"], text) for text in turns]
        assert all(len(answer) == 1 for answer in answers), name
        shipment = web.tms.shipments[awb]
        writes = {r.path.rsplit("/", 1)[1] for r in web.tms.requests if r.method == "POST"}
        if action == "reattempt":
            day = today + timedelta(days=gold["day_offset"])
            assert web.tms.bookings(awb) == [f"{day} {gold['slot']}"], name
        elif action == "address_update":
            saved = shipment["address"]
            assert (saved["line1"], saved["landmark"], saved["pincode"]) == (
                gold["line1"],
                gold["landmark"],
                gold["pincode"],
            ), name
            assert saved["city"] == sample["city"], name
            if gold["must_reject_pincode"]:
                assert gold["must_reject_pincode"] in answers[0][0]["text"], name
        elif action == "prepaid":
            assert shipment["payment_mode"] == "PREPAID_PENDING", name
        elif action == "rto":
            assert shipment["status"] == "RTO_CONFIRMED", name
        elif action == "opt_out":
            assert shipment["opted_out"] is True, name
            assert hook_say(web, started["conversation_id"], "hello") == [], name
        else:
            assert writes == set(), name
            if action == "close_politely":
                assert DESK_CONTACT in answers[0][0]["text"], name
        with web.sessions() as s:
            replies = select(Message).where(Message.sender == "bot").order_by(Message.id.desc()).limit(1)
            expected = {sample["language"]} if turns and action != "opt_out" else {x.value for x in Language}
            conversation = s.get(Conversation, s.scalars(replies).one().conversation_id)
            assert conversation.language in expected, name


# ---------------------------------------------------------------------------
# Feature 11. Web chat
# ---------------------------------------------------------------------------


class TestWebChat:
    @pytest.fixture
    def page(self, web):
        chat = open_chat(web)
        return SimpleNamespace(chat=chat, url=f"/chat/{chat.id}", web=web, http=web.http)

    def test_shows_the_conversation(self, page):
        answer = page.http.get(page.url)
        assert answer.status_code == 200
        assert answer.headers["content-type"].startswith("text/html")
        assert "Plum" in answer.text
        assert 'name="text"' in answer.text and "viewport" in answer.text

    def test_a_message_gets_its_reply_on_the_page(self, page):
        page.web.ai.will_answer(**TOMORROW_EVENING)
        sent = page.http.post(f"{page.url}/messages", data={"text": "Please come tomorrow evening"})
        assert sent.status_code == 200
        shown = page.http.get(page.url).text
        assert "Please come tomorrow evening" in shown and "Wednesday, 23 December" in shown

    def test_late_results_reach_the_page(self, page):
        """The page asks for the messages again and again. This is what it gets."""
        assert f"{page.url}/messages" in page.http.get(page.url).text
        page.web.ai.will_answer(**TOMORROW_EVENING)
        page.chat.say("Please come tomorrow evening")
        part = page.http.get(f"{page.url}/messages")
        assert "Wednesday, 23 December" in part.text
        assert "<html" not in part.text.lower()

    def test_customer_text_cannot_run_as_code(self, page):
        page.chat.say("<script>alert(1)</script><img src=x onerror=alert(2)>")
        for url in (page.url, f"{page.url}/messages"):
            text = page.http.get(url).text
            assert "<script>alert(1)" not in text and "<img src=x" not in text
            assert "&lt;script&gt;" in text

    def test_only_our_payment_link_is_clickable(self, page):
        page.chat.say("see https://evil.test/x", intent="pay_online")
        page.chat.say("Yes, correct")
        text = page.http.get(page.url).text
        assert re.search(r'<a [^>]*href="https://pay\.test/', text)
        assert 'href="https://evil.test' not in text

    def test_nothing_is_loaded_from_other_sites(self, page):
        text = page.http.get(page.url).text
        loaded = re.findall(r'<(?:script|link|img|iframe)[^>]+(?:src|href)="([^"]+)"', text)
        assert loaded
        for address in loaded:
            assert address.startswith("/") and not address.startswith("//")
            assert page.http.get(address).status_code == 200

    def test_the_page_is_private(self, page):
        for url in (page.url, f"{page.url}/messages"):
            headers = page.http.get(url).headers
            assert "no-store" in headers["cache-control"]
            assert headers["referrer-policy"] == "no-referrer"
            assert "noindex" in headers["x-robots-tag"]
            policy = headers["content-security-policy"]
            assert "default-src 'self'" in policy and "frame-ancestors 'none'" in policy
            assert "unsafe-inline" not in policy and "unsafe-eval" not in policy

    def test_the_policy_does_not_break_the_page(self, page):
        """Inline scripts and styles would be blocked by our own policy."""
        text = page.http.get(page.url).text
        assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", text)
        assert "<style" not in text and not re.search(r"\sstyle=", text)
        assert not re.search(r"\son[a-z]+=", text)

    @pytest.mark.parametrize("path", ["/chat/unknown", "/chat/unknown/messages"])
    def test_an_unknown_link_says_nothing(self, page, path):
        answer = page.http.get(path)
        assert answer.status_code == 404
        assert page.chat.awb not in answer.text and "Plum" not in answer.text
        assert page.http.post("/chat/unknown/messages", data={"text": "hi"}).status_code == 404

    def test_the_page_does_not_show_personal_details(self, page):
        text = page.http.get(page.url).text
        secrets = [page.chat.shipment["customer"]["phone"], "Quadros", "Lotus Gali", page.chat.awb]
        assert [secret for secret in secrets if secret in text] == []

    def test_works_when_the_eval_hooks_are_off(self, tms, ai, clock, tmp_path):
        desk = build(tms, ai, clock, tmp_path, eval_hooks_enabled=False)
        chat = open_chat(desk)
        with TestClient(desk.app) as http:
            assert http.get(f"/chat/{chat.id}").status_code == 200
        desk.db.dispose()

    def test_only_known_writes_reach_the_tms(self, page):
        """Nothing the customer types can choose a TMS address or field."""
        page.chat.say("../../v1/shipments/OTHER/rto", intent="reschedule", day="tomorrow", slot="evening")
        page.chat.say("yes")
        with page.web.sessions() as s:
            writes = list(s.scalars(select(TmsWrite)))
        assert [(w.action, w.payload) for w in writes] == [("reattempt", {"date": "2026-12-23", "slot": "evening"})]
