"""Day 3 test cases: the reminder, starting chats by themselves and the ops console.

The eval harness has its own file, test_evals.py.

These tests define what Day 3 must do. The interfaces they use are described in features/day3/plan.md.
Time is simulated. Nothing here calls the real TMS or the real AI. All names and addresses are invented.
"""

import logging
import os
import re
import sqlite3
import subprocess
import sys
from contextlib import contextmanager
from datetime import timedelta
from decimal import Decimal
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError
from sqlalchemy import event, func, select, update

from app.agent import decide as rules
from app.agent.replies import ReplyKey, render
from app.agent.types import Ask, Outcome, RescueRequest, State, Step
from app.config import Settings
from app.db.models import Conversation, Message, Ndr, OptOut, TimelineEvent, TmsWrite
from app.llm.prices import UnknownModel, cost_in_rupees
from app.tms.writes import Slot, WriteAction
from tests.fake_tms.server import FakeTms, Fault
from tests.test_day2 import (
    EN,
    HI,
    HINGLISH,
    PERSON,
    ROOT,
    TA,
    TOMORROW_EVENING,
    TUE,
    WED,
    Chat,
    FakeAi,
    FakeClock,
    at,
    build,
    hook_say,
    hook_start,
    open_chat,
)

CRON = {"Authorization": "Bearer test-cron-secret"}
MODEL = "claude-haiku-5-5"
PASSWORD = "desk-password-நுழை"


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def tms(clock):
    return FakeTms(clock)


@pytest.fixture
def ai(clock):
    return FakeAi(clock)


@pytest.fixture
def make(tms, ai, clock, tmp_path):
    """Builds the whole app with the settings a test needs."""
    built = []

    def one(**settings):
        built.append(build(tms, ai, clock, tmp_path, **settings))
        return built[-1]

    yield one
    for desk in built:
        desk.db.dispose()


@pytest.fixture
def desk(make):
    return make()


@pytest.fixture
def chat(desk):
    return open_chat(desk)


def go_to(desk, moment):
    desk.clock.sleep((moment - desk.clock.now()).total_seconds())


def minutes(desk, number):
    desk.clock.sleep(number * 60)


def soon(desk, seconds=15):
    return desk.clock.now() + timedelta(seconds=seconds)


@contextmanager
def meanwhile(desk, number, action):
    """Runs action once, as soon as the app has finished its number-th database transaction.

    If the app needs fewer transactions, action runs at the end. So every order is a possible one.
    """
    left = [number]

    def finished(*_):
        left[0] -= 1
        if left[0] == 0:
            action()

    engine = desk.app.state.sessions.kw["bind"]
    event.listen(engine, "checkin", finished)
    try:
        yield
    finally:
        event.remove(engine, "checkin", finished)
    if left[0] > 0:
        action()


# ---------------------------------------------------------------------------
# Feature 1. Foundations
# ---------------------------------------------------------------------------


class TestDay3Foundations:
    BASE = {
        "tms_api_key": "k",
        "database_url": "sqlite://",
        "app_secret": "a",
        "cron_secret": "c",
        "webhook_secret": "w",
    }

    def test_new_settings_have_safe_defaults(self, monkeypatch):
        for name in ("CONSOLE_PASSWORD", "AUTO_START_HOURS", "REMINDER_MINUTES", "DESK_MINUTES"):
            monkeypatch.delenv(name, raising=False)
        settings = Settings(_env_file=None, **self.BASE)
        assert settings.console_password is None
        assert settings.auto_start_hours == 0
        assert (settings.reminder_minutes, settings.desk_minutes) == (60, 120)

    def test_the_console_password_is_not_shown(self):
        assert "open-sesame" not in repr(Settings(_env_file=None, **self.BASE, console_password="open-sesame"))

    @pytest.mark.parametrize("bad", [{"auto_start_hours": -1}, {"reminder_minutes": 0}, {"desk_minutes": 0}])
    def test_times_that_make_no_sense_are_refused(self, bad):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, **self.BASE, **bad)

    def test_the_new_settings_are_in_the_example_file(self):
        names = set(re.findall(r"^([A-Z_]+)=", (ROOT / ".env.example").read_text("utf-8"), re.M))
        assert {"CONSOLE_PASSWORD", "AUTO_START_HOURS", "REMINDER_MINUTES", "DESK_MINUTES"} <= names

    @pytest.mark.parametrize(
        ("tokens_in", "tokens_out", "rupees"),
        [(1_000_000, 0, "9.26505"), (0, 1_000_000, "46.32525"), (1290, 128, "0.0178815465"), (0, 0, "0")],
    )
    def test_what_the_ai_costs(self, tokens_in, tokens_out, rupees):
        """$0.10 and $0.50 per million tokens, at 92.6505 rupees a dollar."""
        assert cost_in_rupees(MODEL, tokens_in, tokens_out) == Decimal(rupees)

    def test_a_model_without_a_price_is_an_error(self):
        with pytest.raises(UnknownModel):
            cost_in_rupees("some-other-model", 1, 1)

    @pytest.mark.parametrize(
        ("language", "text"),
        [
            (EN, "Hi, a reminder about your Plum order. We are still waiting for your reply."),
            (
                HI,
                "नमस्ते, यह आपके Plum ऑर्डर के बारे में याद दिलाने के लिए है। हम अभी भी आपके जवाब का इंतज़ार कर रहे हैं।",
            ),
            (
                HINGLISH,
                "Namaste, yeh aapke Plum order ke baare mein ek reminder hai. "
                "Hum abhi bhi aapke jawab ka intezaar kar rahe hain.",
            ),
            (
                TA,
                "வணக்கம், இது உங்கள் Plum ஆர்டர் பற்றிய நினைவூட்டல். உங்கள் பதிலுக்காக இன்னும் காத்திருக்கிறோம்.",
            ),
        ],
    )
    def test_the_reminder_sentence(self, language, text):
        assert render(language, ReplyKey.REMINDER, brand="Plum") == text

    def test_the_migration_keeps_what_is_there(self, tmp_path):
        """On a temporary SQLite file. The environment wins over .env, so the real database is never used."""
        path = tmp_path / "migration_test.db"
        env = os.environ | {name.upper(): value for name, value in self.BASE.items()}
        env["DATABASE_URL"] = f"sqlite:///{path.as_posix()}"

        def alembic(*command):
            run = [sys.executable, "-m", "alembic", *command]
            done = subprocess.run(run, cwd=ROOT, env=env, capture_output=True, text=True)
            assert done.returncode == 0, f"{command}: {done.stdout}{done.stderr}"

        def ask(query):
            db = sqlite3.connect(path)
            try:
                found = db.execute(query).fetchall()
                db.commit()
                return found
            finally:
                db.close()

        alembic("upgrade", "0002")
        ask("INSERT INTO tms_accounts (id, key_fingerprint, encrypted_key, base_url) VALUES (1, 'f', 'e', 'u')")
        ask(
            "INSERT INTO ndrs (id, account_id, ndr_id, awb, brand, reason_code, attempt_no, payment_mode, cod_amount,"
            " customer_name, customer_phone, received_at)"
            " VALUES (7, 1, 'n', 'AWB7', 'Plum', 'OTHER', 1, 'COD', 499, 'Z', '0', '2026-12-22 06:30:00')"
        )
        ask(
            "INSERT INTO conversations (id, public_id, ai_session_id, ndr_pk, step, language, control, request,"
            " unclear_count, desk_replied, link_owed, shipment_read_at, started_at)"
            " VALUES (9, 'p', 'a', 7, 'waiting', 'en', 'bot', '{}', 0, 0, 0, '2026-12-22 06:30:00',"
            " '2026-12-22 06:30:00')"
        )
        alembic("upgrade", "head")
        assert ask("SELECT step, reminded_at, no_reply_at FROM conversations WHERE id = 9") == [("waiting", None, None)]
        assert ask("SELECT awb, outreach_done_at FROM ndrs WHERE id = 7") == [("AWB7", None)]
        alembic("downgrade", "0002")
        assert ask("SELECT step FROM conversations WHERE id = 9") == [("waiting",)]


# ---------------------------------------------------------------------------
# Feature 2. The reminder and the silent customer
# ---------------------------------------------------------------------------

BOOKING = RescueRequest(day=WED, slot=Slot.EVENING)
NOON = at(TUE, 12)


def keys(decision):
    return [reply.key.value for reply in decision.replies]


def follow_up(desk):
    return desk.engine.follow_up(soon(desk))


def open_chat_slowly(desk, **ndr):
    """The TMS allows 30 requests a minute, so many chats can't start at once."""
    desk.clock.sleep(4)
    return open_chat(desk, **ndr)


def counts(result):
    return (result.reminded, result.handed_over)


def handovers(chat):
    return [e.detail for e in chat.events() if e.event == "HANDED_TO_DESK"]


class TestReminderWords:
    """remind() decides what the reminder says. No database, TMS or AI."""

    def test_at_the_start_it_says_what_we_can_do(self):
        before = State(Step.WAITING)
        decision = rules.remind(before, NOON)
        assert keys(decision) == ["reminder", "what_i_can_do"]
        assert decision.state == before

    @pytest.mark.parametrize(
        ("request_so_far", "asked_for", "question"),
        [
            (RescueRequest(), Ask.DAY, "ask_day_and_slot"),
            (RescueRequest(slot=Slot.MORNING), Ask.DAY, "ask_day"),
            (RescueRequest(day=WED), Ask.SLOT, "ask_slot"),
            (RescueRequest(address_wanted=True), Ask.LINE1, "ask_line1"),
            (RescueRequest(address_wanted=True, line1="B-17, Green Park"), Ask.LANDMARK, "ask_landmark"),
            (RescueRequest(address_wanted=True, line1="B-17, Green Park", landmark="ATM"), Ask.PINCODE, "ask_pincode"),
        ],
    )
    def test_halfway_it_repeats_the_question(self, request_so_far, asked_for, question):
        before = State(Step.COLLECTING, request_so_far, asked_for=asked_for, unclear_count=1)
        decision = rules.remind(before, NOON)
        assert keys(decision) == ["reminder", question]
        assert decision.state == before

    def test_before_a_yes_it_repeats_everything(self):
        before = State(Step.CONFIRMING, BOOKING)
        decision = rules.remind(before, NOON)
        assert keys(decision) == ["reminder", "confirm_booking", "confirm_question"]
        assert decision.state == before
        assert decision.saves == ()

    def test_after_a_no_it_asks_again_what_to_change(self):
        """The customer said no to this booking, so we don't ask for a yes to it."""
        before = State(Step.COLLECTING, BOOKING, asked_for=None)
        assert keys(rules.remind(before, NOON)) == ["reminder", "ask_change"]

    def test_a_time_that_has_passed_is_not_offered_again(self):
        before = State(Step.CONFIRMING, RescueRequest(day=TUE, slot=Slot.MORNING))
        decision = rules.remind(before, NOON)
        assert decision.state.request.day == WED
        assert keys(decision) == ["reminder", "reason_slot_over", "confirm_booking", "confirm_question"]

    @pytest.mark.parametrize("step", [Step.SAVING, Step.WITH_DESK, Step.CLOSED, Step.OPTED_OUT])
    def test_nothing_when_we_are_not_waiting(self, step):
        before = State(step, BOOKING)
        decision = rules.remind(before, NOON)
        assert (decision.replies, decision.saves, decision.state) == ((), (), before)


class TestFollowUp:
    def test_one_reminder_after_an_hour(self, desk, chat):
        desk.clock.sleep(3599)
        assert counts(follow_up(desk)) == (0, 0)
        desk.clock.sleep(1)
        assert counts(follow_up(desk)) == (1, 0)
        assert chat.keys == ["reminder", "what_i_can_do"]
        assert "Plum" in chat.messages("bot")[-1].text
        assert chat.step is Step.WAITING

    def test_the_desk_gets_it_an_hour_later(self, desk, chat):
        minutes(desk, 60)
        follow_up(desk)
        minutes(desk, 59)
        assert counts(follow_up(desk)) == (0, 0)
        minutes(desk, 1)
        assert counts(follow_up(desk)) == (0, 1)
        assert handovers(chat) == ["no reply"]
        assert chat.row.no_reply_at == desk.clock.now()

    def test_the_customer_is_not_told_about_the_desk(self, desk, chat):
        for _ in range(60):
            minutes(desk, 60)
            follow_up(desk)
        assert chat.all_keys() == [["opening_not_reachable"], ["reminder", "what_i_can_do"]]
        assert handovers(chat) == ["no reply"]

    def test_a_late_start_still_gives_the_customer_an_hour(self, desk, chat):
        """The scheduled work was down for five hours."""
        minutes(desk, 300)
        assert counts(follow_up(desk)) == (1, 0)
        assert counts(follow_up(desk)) == (0, 0)
        minutes(desk, 60)
        assert counts(follow_up(desk)) == (0, 1)

    def test_a_late_reply_is_still_rescued(self, desk, chat):
        for _ in range(2):
            minutes(desk, 60)
            follow_up(desk)
        minutes(desk, 60)
        chat.say("Please come tomorrow evening", **TOMORROW_EVENING)
        assert chat.keys == ["confirm_booking", "confirm_question"]
        assert chat.row.no_reply_at is None
        chat.say("Yes, correct")
        assert chat.bookings == ["2026-12-23 evening"]

    def test_silent_again_after_the_reminder(self, desk, chat):
        """No second reminder. The desk gets it two hours after our last message."""
        minutes(desk, 60)
        follow_up(desk)
        minutes(desk, 10)
        chat.say("Please come tomorrow evening", **TOMORROW_EVENING)
        minutes(desk, 119)
        assert counts(follow_up(desk)) == (0, 0)
        minutes(desk, 1)
        assert counts(follow_up(desk)) == (0, 1)
        assert str(chat.all_keys()).count("reminder") == 1

    def test_silent_again_after_the_desk_got_it(self, desk, chat):
        for _ in range(2):
            minutes(desk, 60)
            follow_up(desk)
        chat.say("Please come tomorrow evening", **TOMORROW_EVENING)
        minutes(desk, 120)
        assert counts(follow_up(desk)) == (0, 1)
        assert handovers(chat) == ["no reply", "no reply"]

    def test_a_reminder_halfway_can_be_answered_with_yes(self, desk, chat):
        chat.say("Please come tomorrow evening", **TOMORROW_EVENING)
        minutes(desk, 60)
        follow_up(desk)
        assert chat.keys == ["reminder", "confirm_booking", "confirm_question"]
        chat.say("Yes, correct")
        assert chat.bookings == ["2026-12-23 evening"]

    def test_a_new_day_in_the_reminder_is_what_gets_booked(self, desk, chat):
        """The slot passes while we wait. The yes is to the day we offered in the reminder."""
        chat.say("Come today afternoon", intent="reschedule", day="today", slot="afternoon")
        go_to(desk, at(TUE, 17, 30))
        follow_up(desk)
        assert "Wednesday, 23 December" in chat.messages("bot")[-1].text
        chat.say("Yes, correct")
        assert chat.bookings == ["2026-12-23 afternoon"]

    @pytest.mark.parametrize(
        ("moment", "sent"),
        [(at(TUE, 20, 59), 1), (at(TUE, 21), 0), (at(WED, 2), 0), (at(WED, 8, 59), 0), (at(WED, 9), 1)],
    )
    def test_no_reminder_at_night(self, desk, chat, moment, sent):
        go_to(desk, moment)
        assert counts(follow_up(desk)) == (sent, 0)

    def test_a_chat_that_waits_for_the_morning(self, desk):
        go_to(desk, at(TUE, 20, 30))
        chat = open_chat(desk)
        for hour in (22, 23):
            go_to(desk, at(TUE, hour, 45))
            assert counts(follow_up(desk)) == (0, 0)
        go_to(desk, at(WED, 9))
        assert counts(follow_up(desk)) == (1, 0)
        go_to(desk, at(WED, 9, 59))
        assert counts(follow_up(desk)) == (0, 0)
        go_to(desk, at(WED, 10))
        assert counts(follow_up(desk)) == (0, 1)
        assert handovers(chat) == ["no reply"]

    def test_the_desk_can_get_it_at_night(self, desk):
        """The customer hears nothing about it, so it doesn't have to wait."""
        go_to(desk, at(TUE, 19, 30))
        open_chat(desk)
        go_to(desk, at(TUE, 20, 30))
        follow_up(desk)
        go_to(desk, at(TUE, 21, 30))
        assert counts(follow_up(desk)) == (0, 1)

    @pytest.mark.parametrize("step", [Step.SAVING, Step.WITH_DESK, Step.CLOSED, Step.OPTED_OUT])
    def test_only_while_we_wait_for_the_customer(self, desk, chat, step):
        with desk.sessions.begin() as s:
            s.execute(update(Conversation).values(step=step.value))
        for _ in range(3):
            minutes(desk, 60)
            assert counts(follow_up(desk)) == (0, 0)
        assert len(chat.messages("bot")) == 1

    def test_not_after_a_stop_on_another_shipment(self, desk, chat):
        customer = {"name": "Zubeida Q", "phone": chat.shipment["customer"]["phone"], "preferred_language": "en"}
        open_chat(desk, customer=customer).say("STOP")
        minutes(desk, 60)
        assert counts(follow_up(desk)) == (0, 0)
        assert chat.all_keys() == [["opening_not_reachable"]]

    @pytest.mark.parametrize("change", [{"control": "desk"}, {"replaced_at": NOON}])
    def test_not_after_a_takeover_or_a_newer_chat(self, desk, chat, change):
        with desk.sessions.begin() as s:
            s.execute(update(Conversation).values(**change))
        for _ in range(3):
            minutes(desk, 60)
            assert counts(follow_up(desk)) == (0, 0)
        assert len(chat.messages("bot")) == 1

    def test_not_while_we_owe_the_customer_an_answer(self, desk, chat):
        with desk.sessions.begin() as s:
            waiting = {"sender": "customer", "text": "kal shaam", "created_at": desk.clock.now()}
            s.add(Message(conversation_id=chat.row.id, **waiting))
        for _ in range(3):
            minutes(desk, 60)
            assert counts(follow_up(desk)) == (0, 0)
        assert len(chat.messages("bot")) == 1

    @pytest.mark.parametrize("number", [1, 2, 3])
    def test_stop_at_the_same_moment(self, desk, chat, number):
        minutes(desk, 60)
        with meanwhile(desk, number, lambda: chat.say("STOP")):
            follow_up(desk)
        assert chat.keys == ["opted_out"]
        minutes(desk, 60)
        assert counts(follow_up(desk)) == (0, 0)

    @pytest.mark.parametrize("number", [1, 2, 3])
    def test_a_reply_at_the_same_moment(self, desk, chat, number):
        minutes(desk, 60)
        with meanwhile(desk, number, lambda: chat.say("Please come tomorrow evening", **TOMORROW_EVENING)):
            follow_up(desk)
        assert chat.keys == ["confirm_booking", "confirm_question"]
        assert chat.step is Step.CONFIRMING
        chat.say("Yes, correct")
        assert chat.bookings == ["2026-12-23 evening"]

    @pytest.mark.parametrize("number", [1, 2, 3])
    def test_a_message_we_are_still_reading(self, desk, chat, number):
        """The customer has just written, and the AI is still working on it. A reminder now would be odd."""
        before = []

        def customer_writes():
            before.append(len(chat.messages("bot")))
            with desk.sessions.begin() as s:
                said = {"sender": "customer", "text": "kal shaam", "created_at": desk.clock.now()}
                s.add(Message(conversation_id=chat.row.id, **said))

        minutes(desk, 60)
        with meanwhile(desk, number, customer_writes):
            follow_up(desk)
        assert len(chat.messages("bot")) == before[0]

    @pytest.mark.parametrize("number", [1, 2, 3])
    def test_a_reply_at_the_moment_of_the_handover(self, desk, chat, number):
        minutes(desk, 60)
        follow_up(desk)
        minutes(desk, 60)
        with meanwhile(desk, number, lambda: chat.say("Please come tomorrow evening", **TOMORROW_EVENING)):
            follow_up(desk)
        assert chat.row.no_reply_at is None

    @pytest.mark.parametrize("number", [1, 2, 3])
    def test_a_takeover_at_the_same_moment(self, desk, chat, number):
        at_takeover = []

        def take_over():
            with desk.sessions.begin() as s:
                s.execute(update(Conversation).values(control="desk"))
            at_takeover.append(len(chat.messages("bot")))

        minutes(desk, 60)
        with meanwhile(desk, number, take_over):
            follow_up(desk)
        assert at_takeover == [len(chat.messages("bot"))]

    @pytest.mark.parametrize("number", [1, 2, 3])
    def test_two_runs_at_once(self, desk, chat, number):
        for expected in ("REMINDER_SENT", "HANDED_TO_DESK"):
            minutes(desk, 60)
            with meanwhile(desk, number, lambda: follow_up(desk)):
                follow_up(desk)
            assert [e.event for e in chat.events()].count(expected) == 1
        assert str(chat.all_keys()).count("reminder") == 1

    def test_one_broken_chat_does_not_stop_the_others(self, desk):
        chats = [open_chat(desk) for _ in range(3)]
        with desk.sessions.begin() as s:
            broken = update(Conversation).where(Conversation.public_id == chats[0].id)
            s.execute(broken.values(request={"day": "not a date"}))
        minutes(desk, 60)
        follow_up(desk)
        assert [len(c.messages("bot")) for c in chats[1:]] == [2, 2]

    @pytest.fixture
    def far_away(self, desk):
        """A database as slow as ours: 0.16 seconds for each query and commit."""

        def wait(*_):
            desk.clock.sleep(0.16)

        engine = desk.app.state.sessions.kw["bind"]

        def start():
            event.listen(engine, "before_cursor_execute", wait)
            event.listen(engine, "commit", wait)

        yield start
        for name in ("before_cursor_execute", "commit"):
            if event.contains(engine, name, wait):
                event.remove(engine, name, wait)

    def test_chats_that_are_not_due_hold_up_nobody(self, desk, far_away):
        """25 older chats got an answer an hour ago. One run has 15 seconds, and must not spend them on these."""
        early = [open_chat_slowly(desk) for _ in range(25)]
        minutes(desk, 60)
        assert counts(desk.engine.follow_up(soon(desk, 600))) == (25, 0)
        late = [open_chat_slowly(desk) for _ in range(3)]
        minutes(desk, 40)
        for chat in early:
            chat.say("Is this about my shoes?", intent="delivery_question")
        minutes(desk, 58)
        far_away()
        assert follow_up(desk).reminded == 3
        assert all("reminder" in str(chat.all_keys()) for chat in late)

    def test_customers_who_said_stop_elsewhere_hold_up_nobody(self, desk, far_away):
        """Nothing will ever be sent in these chats, so they must not be looked at on every run."""
        people = [{"name": "Zubeida Q", "phone": f"+9112{n:08}", "preferred_language": "en"} for n in range(25)]
        stopped = [open_chat_slowly(desk, customer=person) for person in people]
        for person in people:
            open_chat_slowly(desk, customer=person).say("STOP")
        chat = open_chat_slowly(desk)
        minutes(desk, 60)
        far_away()
        for _ in range(5):
            follow_up(desk)
            minutes(desk, 1)
        assert chat.keys == ["reminder", "what_i_can_do"]
        assert all(len(other.messages("bot")) == 1 for other in stopped)

    def test_does_not_start_when_the_time_is_up(self, desk, chat):
        minutes(desk, 60)
        assert counts(desk.engine.follow_up(desk.clock.now())) == (0, 0)
        assert counts(follow_up(desk)) == (1, 0)

    def test_in_the_customers_language(self, desk):
        chat = open_chat(desk, preferred_language="ta")
        minutes(desk, 60)
        follow_up(desk)
        assert "நினைவூட்டல்" in chat.messages("bot")[-1].text

    def test_the_times_are_settings(self, make):
        desk = make(reminder_minutes=5, desk_minutes=15)
        open_chat(desk)
        minutes(desk, 5)
        assert counts(follow_up(desk)) == (1, 0)
        minutes(desk, 9)
        assert counts(follow_up(desk)) == (0, 0)
        minutes(desk, 1)
        assert counts(follow_up(desk)) == (0, 1)

    def test_needs_neither_the_tms_nor_the_ai(self, desk, chat):
        desk.tms.requests.clear()
        for _ in range(3):
            minutes(desk, 60)
            follow_up(desk)
        assert desk.tms.requests == [] and desk.ai.requests == []

    def test_the_timeline_shows_it_without_personal_details(self, desk, chat):
        minutes(desk, 60)
        follow_up(desk)
        sent = [e for e in chat.events() if e.event == "REMINDER_SENT"]
        assert [e.actor for e in sent] == ["bot"]
        assert not sent[0].detail or "Plum" not in sent[0].detail

    def test_the_tick_does_it_and_answers_as_before(self, desk):
        with TestClient(desk.app) as http:
            chat = open_chat(desk)
            minutes(desk, 60)
            answer = http.post("/api/cron/tick", headers=CRON)
        assert answer.status_code == 200
        assert set(answer.json()) == {"writes_finished", "ndrs_created"}
        assert chat.keys == ["reminder", "what_i_can_do"]

    def test_a_hook_answer_never_holds_the_reminder(self, desk):
        with TestClient(desk.app) as http:
            web = SimpleNamespace(**vars(desk), http=http)
            awb = desk.tms.add_ndr(**PERSON)["awb"]
            conversation_id = hook_start(web, awb).json()["conversation_id"]
            minutes(desk, 60)
            follow_up(desk)
            desk.ai.will_answer(**TOMORROW_EVENING)
            answer = hook_say(web, conversation_id, "tomorrow evening please")
        assert len(answer) == 1 and "reminder" not in answer[0]["text"]


# ---------------------------------------------------------------------------
# Feature 3. Starting chats by themselves
# ---------------------------------------------------------------------------


def load(desk, account_id=None, **ndr):
    """One NDR that the scheduled work has just loaded from the TMS."""
    awb = desk.tms.add_ndr(**PERSON | {"reason_code": "CUSTOMER_NOT_REACHABLE", "brand": "Plum"} | ndr)["awb"]
    assert desk.app.state.intake.ingest_awb(account_id or desk.app.state.account_id(), awb)
    return awb


def start_due(desk, seconds=30):
    return desk.engine.start_due(desk.app.state.account_id(), soon(desk, seconds))


def chats_of(desk, awb):
    with desk.sessions() as s:
        query = select(Conversation).join(Ndr, Ndr.id == Conversation.ndr_pk).where(Ndr.awb == awb)
        return list(s.scalars(query.order_by(Conversation.id)))


def bot_messages(desk):
    with desk.sessions() as s:
        return list(s.scalars(select(Message.template).where(Message.sender == "bot").order_by(Message.id)))


class TestAutoStart:
    @pytest.fixture
    def auto(self, make):
        return make(auto_start_hours=24)

    def test_a_new_ndr_gets_its_chat(self, auto):
        awb = load(auto, reason_code="ADDRESS_ISSUE")
        assert start_due(auto) == 1
        (chat,) = chats_of(auto, awb)
        assert (chat.step, chat.control, chat.language) == ("waiting", "bot", "en")
        assert bot_messages(auto) == ["opening_address"]
        with auto.sessions() as s:
            events = list(s.scalars(select(TimelineEvent.event).order_by(TimelineEvent.id)))
            assert s.scalars(select(Ndr.outreach_done_at)).one() == auto.clock.now()
        assert events == ["NDR_RECEIVED", "CONVERSATION_STARTED"]

    def test_the_chat_goes_on_as_usual(self, auto):
        awb = load(auto)
        start_due(auto)
        auto.ai.will_answer(**TOMORROW_EVENING)
        public_id = chats_of(auto, awb)[0].public_id
        auto.engine.handle(public_id, "Please come tomorrow evening")
        auto.engine.handle(public_id, "Yes, correct")
        assert auto.tms.bookings(awb) == ["2026-12-23 evening"]

    def test_off_unless_it_is_switched_on(self, desk):
        load(desk)
        assert start_due(desk) == 0
        with TestClient(desk.app) as http:
            assert http.post("/api/cron/tick", headers=CRON).status_code == 200
        assert bot_messages(desk) == []

    def test_only_once(self, auto):
        load(auto)
        assert [start_due(auto) for _ in range(3)] == [1, 0, 0]
        assert bot_messages(auto) == ["opening_not_reachable"]

    @pytest.mark.parametrize(("age", "started"), [(timedelta(hours=23, minutes=59), 1), (timedelta(hours=24.1), 0)])
    def test_only_recent_failures(self, auto, age, started):
        load(auto, attempted_at=(auto.clock.now() - age).isoformat())
        assert start_due(auto) == started

    def test_the_hours_are_a_setting(self, make):
        desk = make(auto_start_hours=2)
        old = load(desk, attempted_at=(desk.clock.now() - timedelta(hours=3)).isoformat())
        new = load(desk, attempted_at=(desk.clock.now() - timedelta(hours=1)).isoformat())
        assert start_due(desk) == 1
        assert (len(chats_of(desk, old)), len(chats_of(desk, new))) == (0, 1)

    @pytest.mark.parametrize(
        ("moment", "started"),
        [(at(TUE, 20, 59), 1), (at(TUE, 21), 0), (at(WED, 3), 0), (at(WED, 8, 59), 0), (at(WED, 9), 1)],
    )
    def test_no_first_message_at_night(self, auto, moment, started):
        go_to(auto, moment)
        load(auto)
        assert start_due(auto) == started

    def test_a_night_on_hold_is_not_too_long(self, auto):
        go_to(auto, at(TUE, 21, 5))
        load(auto)
        assert start_due(auto) == 0
        go_to(auto, at(WED, 9))
        assert start_due(auto) == 1

    def test_the_eval_hook_never_waits_for_the_morning(self, auto):
        go_to(auto, at(TUE, 23))
        assert len(open_chat(auto).opening) == 1

    def test_ten_at_a_time_the_oldest_first(self, auto):
        now = auto.clock.now()
        ages = [5, 11, 3, 8, 1, 12, 7, 2, 10, 4, 9, 6]
        awbs = {age: load(auto, attempted_at=(now - timedelta(hours=age)).isoformat()) for age in ages}
        assert start_due(auto) == 10
        assert [age for age in sorted(ages) if not chats_of(auto, awbs[age])] == [1, 2]
        assert start_due(auto) == 2

    def test_a_shipment_that_had_a_chat_is_left_alone(self, auto):
        chat = open_chat(auto)
        with auto.sessions.begin() as s:
            s.execute(update(Conversation).values(step="closed", outcome="abuse"))
        assert start_due(auto) == 0
        assert len(chats_of(auto, chat.awb)) == 1

    @pytest.mark.parametrize("how", ["confirm_rto", "opt_out"])
    def test_a_shipment_that_changed_in_the_tms(self, auto, how):
        """Someone else returned it, or the customer opted out by phone. We say nothing and don't ask again."""
        awb = load(auto)
        client = auto.app.state.client_for(auto.app.state.account_id())
        details = {"reason": "by hand"} if how == "confirm_rto" else {}
        getattr(client, how)(awb, idempotency_key="by-hand", **details)
        assert start_due(auto) == 0
        assert bot_messages(auto) == []
        auto.tms.requests.clear()
        assert start_due(auto) == 0
        assert auto.tms.requests == []

    def test_an_opt_out_found_in_the_tms_counts_for_every_shipment(self, auto):
        customer = {"name": "Zubeida Q", "phone": "+911200000456", "preferred_language": "en"}
        first = load(auto, customer=customer)
        auto.app.state.client_for(auto.app.state.account_id()).opt_out(first, idempotency_key="by-hand")
        start_due(auto)
        load(auto, customer=customer)
        start_due(auto)
        assert bot_messages(auto) == []
        with auto.sessions() as s:
            assert s.scalar(select(func.count()).select_from(OptOut)) == 1

    def test_a_customer_who_said_stop_gets_nothing(self, auto):
        chat = open_chat(auto)
        chat.say("STOP")
        phone = chat.shipment["customer"]["phone"]
        load(auto, customer={"name": "Zubeida Q", "phone": phone, "preferred_language": "en"})
        start_due(auto)
        assert bot_messages(auto) == ["opening_not_reachable", "opted_out"]
        auto.tms.requests.clear()
        start_due(auto)
        assert auto.tms.requests == []

    def test_tries_again_after_the_tms_was_down(self, auto):
        for _ in range(3):
            load(auto)
        auto.tms.fail_next(Fault.CONNECT_ERROR, times=1000)
        began = auto.clock.now()
        assert start_due(auto) == 0
        assert auto.clock.now() - began <= timedelta(seconds=45)
        assert bot_messages(auto) == []
        auto.tms.clear_faults()
        minutes(auto, 1)
        assert start_due(auto) == 3

    def test_one_shipment_that_cannot_be_read_does_not_stop_the_others(self, auto):
        bad, *good = [load(auto) for _ in range(3)]
        auto.tms.fail_path(f"/v1/shipments/{bad}", Fault.ERROR_BEFORE)
        for _ in range(2):
            start_due(auto)
            minutes(auto, 1)
        assert [len(chats_of(auto, awb)) for awb in (bad, *good)] == [0, 1, 1]

    def test_does_not_start_when_the_time_is_up(self, auto):
        load(auto)
        assert start_due(auto, seconds=0) == 0
        assert start_due(auto) == 1

    def test_only_our_own_tms_key(self, auto):
        """The organisers' chats start through the hook, never by themselves."""
        auto.tms.extra_keys.add("another-key")
        other = auto.app.state.account_for("another-key")
        load(auto, account_id=other)
        assert start_due(auto) == 0
        with TestClient(auto.app) as http:
            auto.tms.fail_path("/v1/ndr", Fault.ERROR_BEFORE)  # so that our own key doesn't load it too
            http.post("/api/cron/tick", headers=CRON)
        assert bot_messages(auto) == []

    @pytest.mark.parametrize("number", range(1, 8))
    def test_two_runs_at_once_give_one_chat(self, auto, number):
        awb = load(auto)
        with meanwhile(auto, number, lambda: start_due(auto)):
            start_due(auto)
        assert len(chats_of(auto, awb)) == 1
        assert bot_messages(auto) == ["opening_not_reachable"]

    @pytest.mark.parametrize("number", range(1, 8))
    def test_a_hook_at_the_same_moment_keeps_its_chat(self, auto, number):
        """The test that started the chat must be able to go on with it."""
        awb = load(auto)
        started = []
        with meanwhile(auto, number, lambda: started.append(Chat(auto, awb))):
            start_due(auto)
        current = [c.public_id for c in chats_of(auto, awb) if c.replaced_at is None]
        assert current == [started[0].id]

    def test_the_tick_loads_an_ndr_and_starts_its_chat(self, auto):
        awb = auto.tms.add_ndr(**PERSON)["awb"]
        with TestClient(auto.app) as http:
            answer = http.post("/api/cron/tick", headers=CRON)
        assert answer.json() == {"writes_finished": 0, "ndrs_created": 1}
        assert len(chats_of(auto, awb)) == 1

    def test_logs_hold_no_personal_details(self, auto, caplog):
        caplog.set_level(logging.DEBUG)
        awb = load(auto)
        auto.tms.fail_next(Fault.CONNECT_ERROR, times=1000)
        start_due(auto)
        auto.tms.clear_faults()
        minutes(auto, 1)
        start_due(auto)
        phone = auto.tms.shipments[awb]["customer"]["phone"]
        assert [x for x in ("Zubeida", "Lotus Gali", phone, chats_of(auto, awb)[0].public_id) if x in caplog.text] == []

    @pytest.mark.parametrize("fault", [Fault.LOST_RESPONSE, Fault.CONNECT_ERROR, Fault.SLOW])
    def test_a_tick_ends_within_five_minutes(self, auto, fault):
        """Vercel stops a request after 300 seconds. Everything is waiting, and the TMS is in trouble."""
        chats = [open_chat(auto) for _ in range(8)]
        for chat in chats:
            chat.say("Please come tomorrow evening", **TOMORROW_EVENING)
            minutes(auto, 1)
        with auto.sessions.begin() as s:
            for chat in chats[:4]:
                yes = {"sender": "customer", "text": "Yes, correct", "created_at": auto.clock.now()}
                s.add(Message(conversation_id=chat.row.id, **yes))
        for chat in chats[4:]:
            auto.queue.enqueue(chat.row.ndr_pk, WriteAction.PREPAID, {})
        for _ in range(12):
            minutes(auto, 1)
            load(auto)
        minutes(auto, 2)
        auto.tms.fail_next(fault, times=10_000)
        began = auto.clock.now()
        with TestClient(auto.app) as http:
            assert http.post("/api/cron/tick", headers=CRON).status_code == 200
        assert auto.clock.now() - began <= timedelta(seconds=280)


# ---------------------------------------------------------------------------
# Feature 6. The console: login and live list
# ---------------------------------------------------------------------------


def login(http, password=PASSWORD):
    return http.post("/console/login", data={"password": password}, follow_redirects=False)


@pytest.fixture
def console(make):
    """The app with a console, and a browser that is logged in."""
    desk = make(console_password=PASSWORD)
    with TestClient(desk.app) as http:
        assert login(http).status_code == 303
        yield SimpleNamespace(**vars(desk), http=http)


@pytest.fixture
def stranger(console):
    """A second browser, without a login."""
    return TestClient(console.app)


def rows(console, query=""):
    """The list as the page shows it: (database id, status) for each chat, from the top."""
    answer = console.http.get(f"/console/rows{query}")
    assert answer.status_code == 200
    return [(int(a), b) for a, b in re.findall(r'data-chat="(\d+)"\s+data-status="(\w+)"', answer.text)]


def tabs(console, query=""):
    text = console.http.get(f"/console/rows{query}").text
    return {name: int(count) for name, count in re.findall(r'data-tab="(\w+)"\s+data-count="(\d+)"', text)}


def set_chat(console, chat, **values):
    with console.sessions.begin() as s:
        s.execute(update(Conversation).where(Conversation.public_id == chat.id).values(**values))


PAGES = ["/console", "/console/rows", "/console/conversations/{id}", "/console/conversations/{id}/live"]


def assert_private(headers):
    assert "no-store" in headers["cache-control"]
    assert headers["referrer-policy"] == "no-referrer"
    assert "noindex" in headers["x-robots-tag"]
    policy = headers["content-security-policy"]
    assert "default-src 'self'" in policy and "frame-ancestors 'none'" in policy
    assert "unsafe-inline" not in policy and "unsafe-eval" not in policy


class TestConsoleLogin:
    @pytest.mark.parametrize("password", [None, "", "   "])
    def test_no_password_means_no_console(self, make, password):
        """CONSOLE_PASSWORD is empty in the example file. That must not open the console to everybody."""
        desk = make(console_password=password)
        chat = open_chat(desk)
        with TestClient(desk.app) as http:
            for path in (*PAGES, "/console/login"):
                assert http.get(path.format(id=chat.row.id), follow_redirects=False).status_code == 404
            assert login(http, password or "").status_code == 404

    @pytest.mark.parametrize("path", PAGES[:2])
    def test_every_list_page_needs_a_login(self, console, stranger, path):
        chat = open_chat(console)
        answer = stranger.get(path, follow_redirects=False)
        assert answer.status_code in (303, 401)
        assert chat.awb not in answer.text and "Quadros" not in answer.text
        assert "/console/login" in str(answer.headers) + answer.text

    def test_the_login_page_asks_for_the_password(self, stranger):
        answer = stranger.get("/console/login")
        assert answer.status_code == 200
        assert 'type="password"' in answer.text and 'name="password"' in answer.text
        assert_private(answer.headers)

    def test_the_right_password_opens_the_list(self, console, stranger):
        chat = open_chat(console)
        answer = login(stranger)
        assert (answer.status_code, answer.headers["location"]) == (303, "/console")
        assert chat.awb in stranger.get("/console").text

    @pytest.mark.parametrize("password", ["", "wrong", "नमस्ते", PASSWORD + "x", PASSWORD[:-1], "\x00"])
    def test_a_wrong_password(self, stranger, password):
        answer = login(stranger, password)
        assert answer.status_code == 401
        assert "set-cookie" not in answer.headers
        assert stranger.get("/console", follow_redirects=False).status_code != 200

    def test_the_cookie_is_safe(self, console, stranger):
        cookie = login(stranger).headers["set-cookie"].lower()
        assert "httponly" in cookie and "samesite=strict" in cookie
        assert PASSWORD.lower() not in cookie and "desk-password" not in cookie
        secure = TestClient(console.app, base_url="https://desk.test")
        assert "secure" in login(secure).headers["set-cookie"].lower()

    def test_a_changed_cookie_is_refused(self, stranger):
        name, value = login(stranger).headers["set-cookie"].split(";")[0].split("=", 1)
        value = value.strip('"')
        digits = re.search(r"\d{9,}", value)
        later = value.replace(digits[0], str(int(digits[0]) + 999_999)) if digits else value + "x"
        for bad in (later, value[:-1] + ("0" if value[-1] != "0" else "1"), "", "x", ".", "9999999999.", "ü"):
            stranger.cookies.clear()
            answer = stranger.get(
                "/console", headers={"Cookie": f"{name}={bad}".encode("latin-1")}, follow_redirects=False
            )
            assert answer.status_code in (303, 401), bad

    def test_the_login_ends_after_twelve_hours(self, console):
        console.clock.sleep(12 * 3600 - 60)
        assert console.http.get("/console", follow_redirects=False).status_code == 200
        console.clock.sleep(120)
        assert console.http.get("/console", follow_redirects=False).status_code in (303, 401)

    def test_a_new_password_ends_old_logins(self, console):
        state = console.app.state
        state.settings = state.settings.model_copy(update={"console_password": SecretStr("a-new-password")})
        assert console.http.get("/console", follow_redirects=False).status_code in (303, 401)

    def test_logging_out(self, console):
        console.http.post("/console/logout", follow_redirects=False)
        assert console.http.get("/console", follow_redirects=False).status_code in (303, 401)

    def test_the_customer_chat_needs_no_login(self, console, stranger):
        assert stranger.get(f"/chat/{open_chat(console).id}").status_code == 200


class TestConsoleList:
    def test_shows_what_the_desk_needs(self, console):
        chat = open_chat(console, reason_code="ADDRESS_ISSUE", preferred_language="hi")
        minutes(console, 12)
        text = console.http.get("/console").text
        for words in (chat.awb, "Zubeida Quadros", "Mumbai", "Plum", "Address issue", "Hindi", "Waiting", "12 min"):
            assert words in text, words
        assert f"/console/conversations/{chat.row.id}" in text

    def test_the_phone_number_and_chat_link_are_not_in_the_list(self, console):
        chat = open_chat(console)
        text = console.http.get("/console").text
        assert chat.shipment["customer"]["phone"][-10:] not in text and chat.id not in text

    def test_an_empty_console(self, console):
        assert console.http.get("/console").status_code == 200
        assert rows(console) == []

    @pytest.mark.parametrize(
        ("values", "status", "words"),
        [
            ({}, "waiting", "Waiting"),
            ({"step": "collecting"}, "progress", "In progress"),
            ({"step": "confirming"}, "progress", "In progress"),
            ({"step": "saving"}, "progress", "In progress"),
            ({"step": "closed", "outcome": Outcome.BOOKED.value}, "booked", "Booked"),
            ({"step": "closed", "outcome": Outcome.RETURNED.value}, "returned", "Returned"),
            ({"step": "closed", "outcome": Outcome.ABUSE.value}, "closed", "abuse"),
            ({"step": "closed", "outcome": Outcome.STOPPED_REPLYING.value}, "closed", "abuse"),
            ({"step": "closed", "outcome": Outcome.ALREADY_ARRANGED.value}, "closed", "already arranged"),
            ({"step": "opted_out"}, "closed", "Opted out"),
            ({"step": "with_desk"}, "desk", "Needs the desk"),
            ({"step": "confirming", "no_reply_at": NOON}, "desk", "no reply"),
            ({"control": "desk"}, "desk", "Needs the desk"),
        ],
    )
    def test_each_status(self, console, values, status, words):
        chat = open_chat(console)
        if values:
            set_chat(console, chat, **values)
        assert rows(console) == [(chat.row.id, status)]
        row = console.http.get("/console/rows").text.split("data-chat=")[1]
        assert words in row

    def test_why_the_desk_has_it(self, console):
        chat = open_chat(console)
        chat.say("asdf", intent="unclear")
        chat.say("qwer", intent="unclear")
        assert rows(console) == [(chat.row.id, "desk")]
        assert "two unclear replies in a row" in console.http.get("/console/rows").text

    def test_a_change_that_could_not_be_saved(self, console):
        """The customer thinks it is being saved. The desk must see that the TMS doesn't have it."""
        chat = open_chat(console)
        chat.say("Please come tomorrow evening", **TOMORROW_EVENING)
        console.tms.fail_next(Fault.CONNECT_ERROR, times=1000)
        chat.say("Yes, correct")
        assert rows(console) == [(chat.row.id, "progress")]
        minutes(console, 16)
        console.queue.process_due()
        assert rows(console) == [(chat.row.id, "desk")]
        assert "not saved" in console.http.get("/console/rows").text
        console.tms.clear_faults()
        minutes(console, 2)
        console.queue.process_due()
        console.engine.settle()
        assert rows(console) == [(chat.row.id, "booked")]

    def test_a_stop_the_tms_does_not_know_about(self, console):
        chat = open_chat(console)
        console.tms.fail_next(Fault.CONNECT_ERROR, times=1000)
        chat.say("STOP")
        minutes(console, 16)
        console.queue.process_due()
        assert rows(console) == [(chat.row.id, "desk")]

    def test_the_desk_first_then_the_newest(self, console):
        chats = []
        for _ in range(4):
            chats.append(open_chat(console))
            minutes(console, 5)
        set_chat(console, chats[1], step="with_desk")
        chats[0].say("Please come tomorrow evening", **TOMORROW_EVENING)
        assert [n for n, _ in rows(console)] == [chats[n].row.id for n in (1, 0, 3, 2)]

    def test_only_the_current_chat_of_a_shipment(self, console):
        first = open_chat(console)
        second = Chat(console, first.awb)
        assert [n for n, _ in rows(console)] == [second.row.id]

    def test_shows_chats_from_every_tms_key(self, console):
        """The organisers start chats with a key of their own, and look for them here."""
        console.tms.extra_keys.add("another-key")
        awb = console.tms.add_ndr(**PERSON)["awb"]
        console.engine.start(console.app.state.account_for("another-key"), awb)
        assert awb in console.http.get("/console").text

    @pytest.fixture
    def mixed(self, console):
        chats = SimpleNamespace(
            plum=open_chat(console, brand="Plum", reason_code="ADDRESS_ISSUE", preferred_language="ta"),
            boat=open_chat(console, brand="boAt", reason_code="COD_NOT_READY", preferred_language="hi"),
            both=open_chat(console, brand="Plum", reason_code="COD_NOT_READY", preferred_language="en"),
        )
        set_chat(console, chats.both, step="with_desk")
        return chats

    @pytest.mark.parametrize(
        ("query", "expected"),
        [
            ("", {"plum", "boat", "both"}),
            ("?status=waiting", {"plum", "boat"}),
            ("?status=desk", {"both"}),
            ("?status=booked", set()),
            ("?brand=Plum", {"plum", "both"}),
            ("?reason=COD_NOT_READY", {"boat", "both"}),
            ("?language=ta", {"plum"}),
            ("?brand=Plum&reason=COD_NOT_READY&status=desk", {"both"}),
            ("?brand=Plum&language=hi", set()),
            ("?brand=&reason=&language=&awb=&status=", {"plum", "boat", "both"}),
            ("?brand=Nobody", set()),
        ],
    )
    def test_filters(self, console, mixed, query, expected):
        ids = {getattr(mixed, name).row.id for name in expected}
        assert {n for n, _ in rows(console, query)} == ids

    def test_the_tabs_count_within_the_other_filters(self, console, mixed):
        nothing = dict.fromkeys(("progress", "booked", "returned", "closed"), 0)
        assert tabs(console) == nothing | {"all": 3, "desk": 1, "waiting": 2}
        assert tabs(console, "?status=desk") == nothing | {"all": 3, "desk": 1, "waiting": 2}
        assert tabs(console, "?brand=boAt") == nothing | {"all": 1, "desk": 0, "waiting": 1}

    def test_find_a_shipment(self, console, mixed):
        awb = mixed.boat.awb
        for typed in (awb, awb.lower(), f"%20{awb}%20", awb[-3:]):
            assert (mixed.boat.row.id, "waiting") in rows(console, f"?awb={typed}")
        assert rows(console, "?awb=NOPE") == []
        for wildcard in ("%25", "_", "%25%25"):
            assert rows(console, f"?awb={wildcard}") == []

    def test_the_page_offers_every_brand_and_keeps_the_choice(self, console, mixed):
        text = console.http.get("/console?brand=boAt").text
        assert re.search(r'<option[^>]*value="Plum"', text)
        assert re.search(r'<option[^>]*value="boAt"[^>]*selected|<option[^>]*selected[^>]*value="boAt"', text)

    def test_the_list_refreshes_itself_with_the_same_filters(self, console, mixed):
        text = console.http.get("/console?brand=boAt&status=waiting").text
        address = re.search(r'hx-get="(/console/rows[^"]*)"', text)[1].replace("&amp;", "&")
        assert "every 5s" in text
        assert "<html" not in console.http.get(address).text.lower()
        assert [n for n, _ in rows(console, address.removeprefix("/console/rows"))] == [mixed.boat.row.id]

    def test_fifty_on_a_page(self, console):
        with console.sessions.begin() as s:
            first = open_chat(console).row
            copy = {c.name: getattr(first, c.name) for c in Conversation.__table__.columns if c.name != "id"}
            ndr = s.get(Ndr, first.ndr_pk)
            ndr_copy = {c.name: getattr(ndr, c.name) for c in Ndr.__table__.columns if c.name != "id"}
            for n in range(54):
                row = Ndr(**ndr_copy | {"ndr_id": f"more-{n}", "awb": f"MORE{n}"})
                s.add(row)
                s.flush()
                s.add(Conversation(**copy | {"public_id": f"more-{n}", "ndr_pk": row.id}))
        pages = [rows(console), rows(console, "?page=2"), rows(console, "?page=3")]
        assert [len(page) for page in pages] == [50, 5, 0]
        assert len({n for page in pages for n, _ in page}) == 55
        assert tabs(console)["all"] == 55
        assert re.search(r'href="/console\?[^"]*page=2', console.http.get("/console").text)

    @pytest.mark.parametrize("query", ["?page=0", "?page=-1", "?page=x", "?page=99999999999999999999", "?status=nope"])
    def test_a_strange_address_does_not_break_the_page(self, console, query):
        open_chat(console)
        assert console.http.get(f"/console{query}").status_code == 200

    def test_the_list_needs_few_queries(self, console):
        """One query to Supabase takes about 0.16 seconds, so never one per chat."""
        for _ in range(12):
            open_chat(console)
        seen = []
        engine = console.app.state.sessions.kw["bind"]

        def note(_conn, _cursor, statement, *_):
            seen.append(statement)

        event.listen(engine, "before_cursor_execute", note)
        try:
            rows(console)
        finally:
            event.remove(engine, "before_cursor_execute", note)
        assert 1 <= len([s for s in seen if s.lstrip().upper().startswith(("SELECT", "WITH"))]) <= 3

    def test_details_cannot_run_as_code(self, console):
        open_chat(console, brand="<b>Plum</b>", customer_name="<script>alert(1)</script>")
        for path in (
            "/console",
            "/console/rows",
            "/console?awb=%22%3E%3Cscript%3Ealert(2)",
            "/console?brand=%22%3E%3Cb%3E",
        ):
            text = console.http.get(path).text
            assert "<script>alert" not in text and "<b>Plum" not in text and '"><b>' not in text

    def test_the_pages_are_private_and_load_nothing_from_elsewhere(self, console):
        chat = open_chat(console)
        for path in PAGES[:2]:
            answer = console.http.get(path.format(id=chat.row.id))
            assert_private(answer.headers)
            check_page(console, answer.text)

    def test_reading_changes_nothing(self, console):
        chat = open_chat(console)
        before = (len(chat.messages()), len(chat.events()), len(console.tms.requests))
        console.http.get("/console")
        rows(console)
        assert (len(chat.messages()), len(chat.events()), len(console.tms.requests)) == before


def check_page(console, text):
    """No outside files, and nothing our own policy would block."""
    for address in re.findall(r'<(?:script|link|img|iframe)[^>]+(?:src|href)="([^"]+)"', text):
        assert address.startswith("/") and not address.startswith("//")
        assert console.http.get(address).status_code == 200
    assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", text)
    assert "<style" not in text and not re.search(r"\sstyle=", text)
    assert not re.search(r"\son[a-z]+=", text)


# ---------------------------------------------------------------------------
# Feature 7. The console: one chat with its timeline
# ---------------------------------------------------------------------------


class TestConsoleChat:
    @pytest.fixture
    def booked(self, console):
        chat = open_chat(console, reason_code="CUSTOMER_REFUSED")
        minutes(console, 5)
        chat.say("Please come tomorrow evening", **TOMORROW_EVENING)
        chat.say("Yes, correct")
        return SimpleNamespace(chat=chat, url=f"/console/conversations/{chat.row.id}")

    @pytest.mark.parametrize("path", PAGES[2:])
    def test_needs_a_login(self, console, stranger, path):
        chat = open_chat(console)
        answer = stranger.get(path.format(id=chat.row.id), follow_redirects=False)
        assert answer.status_code in (303, 401)
        assert chat.awb not in answer.text and "Quadros" not in answer.text

    def test_a_very_long_cookie_is_refused(self, stranger):
        """Python can't turn thousands of digits into a number. That must not be an error page."""
        name = login(stranger).headers["set-cookie"].split("=", 1)[0]
        stranger.cookies.clear()
        cookie = {"Cookie": f"{name}={'9' * 5000}.x"}
        assert stranger.get("/console", headers=cookie, follow_redirects=False).status_code == 303

    @pytest.mark.parametrize("name", ["brand", "reason", "language", "awb"])
    def test_a_nul_in_a_filter_is_ignored(self, console, name):
        """PostgreSQL refuses this character, so it must never reach the database."""
        chat = open_chat(console)
        sent = []

        def watch(_conn, _cursor, _statement, values, *_):
            sent.append(str(values))

        engine = console.app.state.sessions.kw["bind"]
        event.listen(engine, "before_cursor_execute", watch)
        try:
            found = rows(console, f"?{name}=%00")
        finally:
            event.remove(engine, "before_cursor_execute", watch)
        assert found == [(chat.row.id, "waiting")]
        assert sent and not any("\\x00" in values for values in sent)

    def test_shows_the_shipment_and_the_customer(self, console, booked):
        text = console.http.get(booked.url).text
        phone = booked.chat.shipment["customer"]["phone"]
        for words in (booked.chat.awb, "Zubeida Quadros", phone, "221B, Lotus Gali", "Mumbai", "400001", "Plum", "499"):
            assert words in text, words
        assert "Refused" in text and "English" in text

    def test_shows_who_said_what_in_order(self, console, booked):
        text = console.http.get(booked.url).text
        senders = re.findall(r'data-sender="(\w+)"', text)
        assert senders == ["bot", "customer", "bot", "customer", "bot"]
        assert (
            text.index("Please come tomorrow evening")
            < text.index("Yes, correct")
            < text.index("Your delivery is booked")
        )
        assert "12:05" in text  # Indian time. In UTC it was 6:35

    def test_a_message_from_a_person_is_marked(self, console, booked):
        with console.sessions.begin() as s:
            said = {"sender": "desk", "text": "Fatima here", "created_at": console.clock.now()}
            s.add(Message(conversation_id=booked.chat.row.id, **said))
        assert re.findall(r'data-sender="(\w+)"', console.http.get(booked.url).text)[-1] == "desk"

    def test_the_timeline_explains_a_booking(self, console, booked):
        """What we understood, what we asked, the yes, and what the TMS answered."""
        text = console.http.get(booked.url).text
        shown = re.findall(r'data-event="(\w+)"', text)
        assert shown == [e.event for e in booked.chat.events()]
        for name in ("MESSAGE_UNDERSTOOD", "CONFIRMATION_ASKED", "CUSTOMER_CONFIRMED", "WRITE_SENT", "WRITE_CONFIRMED"):
            assert name in shown
        assert "2026-12-23 evening" in text

    def test_the_timeline_uses_plain_words(self, console, booked):
        """No code names in the text itself, also for an event we add later."""
        names = [
            "NDR_RECEIVED", "CONVERSATION_STARTED", "MESSAGE_UNDERSTOOD", "CONFIRMATION_ASKED", "CUSTOMER_CONFIRMED",
            "HANDED_TO_DESK", "CONVERSATION_CLOSED", "CUSTOMER_OPTED_OUT", "REMINDER_SENT", "WRITE_REQUESTED",
            "WRITE_SENT", "WRITE_CONFIRMED", "WRITE_REJECTED", "WRITE_DELAYED", "WRITE_NEEDS_DESK", "SOMETHING_NEW",
        ]  # fmt: skip
        with console.sessions.begin() as s:
            for name in names:
                made = {"event": name, "detail": None, "actor": "bot", "at": console.clock.now()}
                s.add(TimelineEvent(ndr_pk=booked.chat.row.ndr_pk, **made))
        text = re.sub(r"<[^>]*>", " ", console.http.get(booked.url).text)
        assert [name for name in names if name in text] == []

    def test_the_chat_refreshes_itself(self, console, booked):
        assert f'hx-get="{booked.url}/live"' in console.http.get(booked.url).text
        booked.chat.say("thanks", intent="thanks")
        part = console.http.get(f"{booked.url}/live").text
        assert "You&#39;re welcome" in part or "You're welcome" in part
        assert "<html" not in part.lower()

    def test_the_timeline_covers_the_whole_shipment(self, console):
        """A second chat about the same shipment shows what the first one did."""
        first = open_chat(console)
        first.say("Please come tomorrow evening", **TOMORROW_EVENING)
        second = Chat(console, first.awb)
        text = console.http.get(f"/console/conversations/{second.row.id}").text
        assert re.findall(r'data-event="(\w+)"', text).count("CONVERSATION_STARTED") == 2
        assert "Please come tomorrow evening" not in text

    def test_other_customers_stay_out(self, console, booked):
        before = re.findall(r'data-event="(\w+)"', console.http.get(booked.url).text)
        other = open_chat(console, customer_name="Somebody Else")
        other.say("Is this about my shoes?", intent="delivery_question")
        text = console.http.get(booked.url).text
        assert "Somebody Else" not in text and "shoes" not in text and other.awb not in text
        assert re.findall(r'data-event="(\w+)"', text) == before

    @pytest.mark.parametrize("number", ["999999", "0", "-1", "abc", "99999999999999999999", "1%20OR%201=1"])
    def test_an_unknown_chat(self, console, booked, number):
        for path in (f"/console/conversations/{number}", f"/console/conversations/{number}/live"):
            answer = console.http.get(path)
            assert answer.status_code == 404
            assert booked.chat.awb not in answer.text

    def test_the_customers_words_cannot_run_as_code(self, console):
        chat = open_chat(console, customer_name="<b>Z</b>", courier_remark="<img src=x>")
        chat.say("<script>alert(1)</script> see https://evil.test/x")
        for path in PAGES[2:]:
            text = console.http.get(path.format(id=chat.row.id)).text
            assert "<script>alert(1)" not in text and "<b>Z</b>" not in text and "<img src=x" not in text
            assert "&lt;script&gt;" in text
            assert 'href="https://evil.test' not in text

    def test_private_and_nothing_from_elsewhere(self, console, booked):
        for path in (booked.url, f"{booked.url}/live"):
            answer = console.http.get(path)
            assert_private(answer.headers)
            check_page(console, answer.text)

    def test_logs_hold_no_personal_details(self, console, booked, caplog):
        caplog.set_level(logging.DEBUG)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        console.http.get(booked.url)
        console.http.get("/console")
        chat = booked.chat
        secrets = ("Zubeida", "Lotus Gali", chat.shipment["customer"]["phone"], chat.id, PASSWORD)
        assert [x for x in secrets if x in caplog.text] == []

    def test_a_write_the_tms_refused(self, console):
        chat = open_chat(console)
        write = {"action": "reattempt", "payload": {}, "source": "bot", "idempotency_key": "k", "status": "rejected"}
        now = console.clock.now()
        with console.sessions.begin() as s:
            s.add(TmsWrite(ndr_pk=chat.row.ndr_pk, created_at=now, next_try_at=now, **write))
        assert console.http.get(f"/console/conversations/{chat.row.id}").status_code == 200
