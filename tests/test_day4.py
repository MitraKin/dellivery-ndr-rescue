"""Day 4 test cases: taking over a chat, going live, the metrics, saving by hand and settings per brand.

These tests define what Day 4 must do. The interfaces they use are described in features/day4/plan.md.
Time is simulated. Nothing here calls the real TMS, the real AI or a hosting service. All names and addresses
are invented.
"""

import logging
import os
import re
import socket
import subprocess
import sys
import time
from datetime import timedelta
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event, select, text, update

from app.agent.replies import ReplyKey, render
from app.agent.types import Step
from app.db.models import AiCall, Conversation, Message, Ndr, OptOut, TmsWrite
from app.db.session import make_engine
from app.tms.writes import Slot, WriteAction, WriteSource, WriteStatus
from tests.fake_tms.server import FakeTms, Fault
from tests.test_day2 import (
    EN,
    FRI,
    HI,
    HINGLISH,
    HOOK,
    NEW_ADDRESS,
    PERSON,
    ROOT,
    SAVED_ADDRESS,
    SUN,
    TA,
    THU,
    TOMORROW_EVENING,
    TUE,
    WED,
    Chat,
    Crash,
    FakeAi,
    FakeClock,
    at,
    build,
    open_chat,
    tick,
)

PASSWORD = "desk-password-நுழை"
BOOKED = "2026-12-23 evening"
FRIDAY = {"date": FRI.isoformat(), "slot": "morning"}
ADDRESS = SAVED_ADDRESS
CHAT = "/console/conversations/{id}"
SECRETS = ("Zubeida", "Lotus Gali", "Green Park")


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


@pytest.fixture
def console(make):
    """The app with a console, and a browser that is logged in."""
    desk = make(console_password=PASSWORD)
    with TestClient(desk.app) as http:
        answer = http.post("/console/login", data={"password": PASSWORD}, follow_redirects=False)
        assert answer.status_code == 303
        yield SimpleNamespace(**vars(desk), http=http)


@pytest.fixture
def stranger(console):
    """A second browser, without a login."""
    return TestClient(console.app)


def minutes(desk, number):
    desk.clock.sleep(number * 60)


def follow_up(desk):
    result = desk.engine.follow_up(desk.clock.now() + timedelta(seconds=15))
    return result.reminded, result.handed_over


def ask_for_tomorrow(chat):
    chat.say("Please come tomorrow evening", **TOMORROW_EVENING)
    assert chat.step is Step.CONFIRMING
    return chat


def take(desk, chat):
    assert desk.engine.take_over(chat.row.id) == "done"
    return chat


def at_each_step(desk, number, action):
    """Runs action once, as soon as the app has finished its number-th database transaction from now.

    Returns a function that stops waiting, and runs action if it hasn't run yet.
    """
    left = [number]

    def finished(*_):
        left[0] -= 1
        if left[0] == 0:
            action()

    engine = desk.app.state.sessions.kw["bind"]
    event.listen(engine, "checkin", finished)

    def stop():
        event.remove(engine, "checkin", finished)
        if left[0] > 0:
            action()

    return stop


def names(chat):
    return [e.event for e in chat.events()]


# ---------------------------------------------------------------------------
# Feature 1. Taking over and handing back: the rules
# ---------------------------------------------------------------------------


class TestTakeOver:
    def test_the_bot_is_silent_afterwards(self, desk, chat):
        take(desk, chat)
        assert chat.say("Please come tomorrow evening") == ""
        assert chat.row.control == "desk" and len(chat.messages("bot")) == 1
        assert desk.ai.requests == []

    def test_twice_changes_nothing(self, desk, chat):
        take(desk, chat)
        take(desk, chat)
        assert names(chat).count("TAKEN_OVER") == 1
        assert [e.actor for e in chat.events() if e.event == "TAKEN_OVER"] == ["desk"]

    @pytest.mark.parametrize("step", ["waiting", "collecting", "confirming", "with_desk", "closed"])
    def test_at_any_step(self, desk, chat, step):
        with desk.sessions.begin() as s:
            s.execute(update(Conversation).values(step=step))
        take(desk, chat)
        assert desk.engine.say_as_desk(chat.row.id, "Hello, Fatima here") == "done"
        assert [m.sender for m in chat.messages()] == ["bot", "desk"]

    def test_an_unknown_chat(self, desk, chat):
        for press in (desk.engine.take_over, desk.engine.hand_back, desk.engine.close_chat, desk.engine.opt_out_for):
            assert press(999_999) == "not_found"
        assert desk.engine.say_as_desk(999_999, "Hello") == "not_found"

    def test_a_replaced_chat_is_over(self, desk, chat):
        """The customer is in the new chat, so nobody would read a message here."""
        number = chat.row.id
        Chat(desk, chat.awb)
        assert desk.engine.take_over(number) == "replaced"
        assert desk.engine.say_as_desk(number, "Hello") == "replaced"

    def test_only_after_taking_over(self, desk, chat):
        ask_for_tomorrow(chat)
        number = chat.row.id
        assert desk.engine.say_as_desk(number, "Hello") == "not_taken_over"
        for press in (desk.engine.hand_back, desk.engine.close_chat, desk.engine.opt_out_for):
            assert press(number) == "not_taken_over"
        assert chat.step is Step.CONFIRMING and chat.row.request["slot"] == "evening"
        assert chat.shipment["opted_out"] is False

    def test_starting_the_chat_again_keeps_the_takeover(self, desk, chat):
        take(desk, chat)
        again = desk.engine.start(desk.app.state.account_id(), chat.awb)
        assert (again.public_id, again.messages) == (chat.id, [])

    @pytest.mark.parametrize("words", ["", "   ", "\n\t", "\x00", "\ud83d"])
    def test_nothing_to_send(self, desk, chat, words):
        take(desk, chat)
        assert desk.engine.say_as_desk(chat.row.id, words) == "empty"
        assert chat.messages("desk") == []

    def test_a_message_has_a_limit(self, desk, chat):
        take(desk, chat)
        assert desk.engine.say_as_desk(chat.row.id, "x" * 1001) == "too_long"
        assert desk.engine.say_as_desk(chat.row.id, "x" * 1000) == "done"
        assert [len(m.text) for m in chat.messages("desk")] == [1000]

    def test_the_desk_may_write_at_night(self, desk, chat):
        take(desk, chat)
        desk.clock.sleep((at(TUE, 23) - desk.clock.now()).total_seconds())
        assert desk.engine.say_as_desk(chat.row.id, "நாளை வருகிறோம்") == "done"
        assert chat.messages("desk")[0].text == "நாளை வருகிறோம்"

    def test_the_desk_mark_goes_when_a_person_has_it(self, desk, chat):
        minutes(desk, 60)
        follow_up(desk)
        minutes(desk, 60)
        assert follow_up(desk) == (0, 1)
        take(desk, chat)
        assert chat.row.no_reply_at is None

    def test_no_reminder_during_a_takeover(self, desk, chat):
        take(desk, chat)
        desk.engine.say_as_desk(chat.row.id, "Hello, Fatima here")
        for _ in range(5):
            minutes(desk, 60)
            assert follow_up(desk) == (0, 0)
        assert len(chat.messages("bot")) == 1

    @pytest.mark.parametrize("number", range(1, 13))
    def test_at_the_same_moment_as_a_customer_message(self, desk, chat, number):
        """After "Take over" is answered, the bot says nothing more and asks for nothing more."""
        seen = []

        def press():
            take(desk, chat)
            seen.append(len(chat.messages("bot")))

        stop = at_each_step(desk, number, press)
        chat.say("Please come tomorrow evening", **TOMORROW_EVENING)
        stop()
        assert [len(chat.messages("bot"))] == seen
        assert chat.row.control == "desk"

    @pytest.mark.parametrize("number", range(1, 7))
    def test_at_the_same_moment_as_a_reminder(self, desk, chat, number):
        seen = []

        def press():
            take(desk, chat)
            seen.append(len(chat.messages("bot")))

        minutes(desk, 60)
        stop = at_each_step(desk, number, press)
        follow_up(desk)
        stop()
        assert [len(chat.messages("bot"))] == seen

    @pytest.mark.parametrize("number", range(1, 17))
    def test_at_the_same_moment_as_a_save(self, desk, chat, number):
        """The save finishes or never starts. The bot is silent, and the page can show the result."""
        ask_for_tomorrow(chat)
        seen = []

        def press():
            take(desk, chat)
            seen.append(len(chat.messages("bot")))

        stop = at_each_step(desk, number, press)
        chat.say("Yes, correct")
        stop()
        tick(desk)
        assert [len(chat.messages("bot"))] == seen
        assert len(chat.bookings) <= 1
        assert (chat.row.outcome == "booked") == (chat.bookings == [BOOKED])


class TestHandBack:
    def test_an_old_yes_books_nothing(self, desk, chat):
        """The bot asked about tomorrow. The desk then talked about Friday."""
        take(desk, ask_for_tomorrow(chat))
        desk.engine.say_as_desk(chat.row.id, "Would Friday morning be better?")
        assert desk.engine.hand_back(chat.row.id) == "done"
        chat.say("Yes, correct")
        assert chat.bookings == [] and chat.writes() == []

    def test_the_bot_starts_with_an_empty_request(self, desk, chat):
        take(desk, ask_for_tomorrow(chat))
        desk.engine.hand_back(chat.row.id)
        row = chat.row
        assert (row.step, row.control, row.outcome, row.asked_for) == ("waiting", "bot", None, None)
        assert row.request["day"] is None and row.request["slot"] is None
        assert len(chat.messages("bot")) == 2
        assert [e.actor for e in chat.events() if e.event == "HANDED_BACK"] == ["desk"]

    def test_the_chat_goes_on_as_usual(self, desk, chat):
        take(desk, chat)
        desk.engine.hand_back(chat.row.id)
        ask_for_tomorrow(chat)
        chat.say("Yes, correct")
        assert chat.bookings == [BOOKED] and chat.keys == ["saved_booking"]

    def test_a_chat_the_bot_gave_up_works_again(self, desk, chat):
        chat.say("asdf", intent="unclear")
        chat.say("qwer", intent="unclear")
        assert chat.step is Step.WITH_DESK
        take(desk, chat)
        desk.engine.hand_back(chat.row.id)
        chat.say("zxcv", intent="unclear")
        assert chat.keys == ["unclear", "what_i_can_do"]

    def test_a_waiting_customer_gets_an_answer(self, desk, chat):
        take(desk, chat)
        chat.say("Please come tomorrow evening")
        desk.ai.will_answer(**TOMORROW_EVENING)
        assert desk.engine.hand_back(chat.row.id) == "done"
        assert chat.keys == ["confirm_booking", "confirm_question"]
        assert len(chat.messages("bot")) == 2

    def test_only_the_last_message_is_answered(self, desk, chat):
        take(desk, chat)
        chat.say("Is this about my shoes?")
        desk.engine.say_as_desk(chat.row.id, "Yes, it is")
        chat.say("Hello?")
        chat.say("Please come tomorrow evening")
        desk.ai.will_answer(**TOMORROW_EVENING)
        desk.engine.hand_back(chat.row.id)
        assert len(desk.ai.requests) == 1 and len(chat.messages("bot")) == 2
        tick(desk)
        assert len(chat.messages("bot")) == 2

    def test_silent_when_the_desk_had_the_last_word(self, desk, chat):
        take(desk, chat)
        chat.say("Please come tomorrow evening")
        desk.engine.say_as_desk(chat.row.id, "We will")
        desk.engine.hand_back(chat.row.id)
        tick(desk)
        assert len(chat.messages("bot")) == 1 and desk.ai.requests == []

    def test_a_restart_before_the_answer(self, desk, chat):
        take(desk, chat)
        chat.say("Please come tomorrow evening")

        def crash():
            desk.ai.before = lambda: None
            raise Crash

        desk.ai.before = crash
        with pytest.raises(Crash):
            desk.engine.hand_back(chat.row.id)
        minutes(desk, 3)
        desk.ai.will_answer(**TOMORROW_EVENING)
        tick(desk)
        assert chat.keys == ["confirm_booking", "confirm_question"]

    def test_a_booking_that_was_confirmed_meanwhile(self, desk, chat):
        ask_for_tomorrow(chat)
        desk.tms.fail_next(Fault.CONNECT_ERROR, times=1000)
        chat.say("Yes, correct")
        take(desk, chat)
        desk.tms.clear_faults()
        minutes(desk, 2)
        tick(desk)
        assert chat.bookings == [BOOKED]
        assert desk.engine.hand_back(chat.row.id) == "done"
        assert (chat.step, chat.row.outcome) == (Step.CLOSED, "booked")
        chat.say("Come on Friday instead", intent="reschedule", day="friday")
        assert chat.step is Step.WITH_DESK and chat.bookings == [BOOKED]

    def test_a_return_that_was_confirmed(self, desk, chat):
        chat.say("I don't want it", intent="refuse_order")
        chat.say("Yes, correct")
        take(desk, chat)
        desk.engine.hand_back(chat.row.id)
        assert (chat.step, chat.row.outcome) == (Step.CLOSED, "returned")

    def test_a_change_the_tms_refused(self, desk, chat):
        """The bot must not say that something is arranged when nothing is."""
        ask_for_tomorrow(chat)
        desk.tms.fail_next(Fault.CONNECT_ERROR, times=1000)
        chat.say("Yes, correct")
        take(desk, chat)
        with desk.sessions.begin() as s:
            s.execute(update(TmsWrite).values(status="rejected", error_code="BAD_DATE"))
        desk.tms.clear_faults()
        minutes(desk, 2)
        tick(desk)
        assert desk.engine.hand_back(chat.row.id) == "done"
        assert (chat.step, chat.row.outcome) == (Step.WAITING, None)
        ask_for_tomorrow(chat)
        chat.say("Yes, correct")
        assert chat.bookings == [BOOKED]

    @pytest.mark.parametrize("press", ["hand_back", "close_chat"])
    def test_not_while_a_change_is_being_saved(self, desk, chat, press):
        ask_for_tomorrow(chat)
        desk.tms.fail_next(Fault.CONNECT_ERROR, times=1000)
        chat.say("Yes, correct")
        take(desk, chat)
        before = len(chat.messages())
        assert getattr(desk.engine, press)(chat.row.id) == "busy"
        assert chat.row.control == "desk" and len(chat.messages()) == before
        desk.tms.clear_faults()
        minutes(desk, 2)
        tick(desk)
        assert getattr(desk.engine, press)(chat.row.id) == "done"
        assert chat.row.outcome == "booked"

    def test_not_while_a_result_is_unclear(self, desk, chat):
        """The TMS may or may not have the booking. Somebody has to look first."""
        ask_for_tomorrow(chat)
        desk.tms.override_next_reply({"awb": "WRONG"})
        chat.say("Yes, correct")
        take(desk, chat)
        assert desk.engine.hand_back(chat.row.id) == "unclear"
        assert chat.row.control == "desk"

    def test_an_open_question_is_forgotten(self, desk):
        """The bot had asked for the street. A later message is not the answer to that."""
        chat = open_chat(desk, reason_code="ADDRESS_ISSUE")
        assert chat.row.asked_for == "line1"
        take(desk, chat)
        desk.engine.hand_back(chat.row.id)
        assert (chat.row.step, chat.row.asked_for) == ("waiting", None)

    def test_not_while_the_bot_is_still_thinking(self, desk, chat):
        """Taken over and handed back during one AI call. The old answer must not come out afterwards."""
        answers = []

        def both():
            desk.ai.before = lambda: None
            take(desk, chat)
            answers.append(desk.engine.hand_back(chat.row.id))

        desk.ai.before = both
        chat.say("Please come tomorrow evening", **TOMORROW_EVENING)
        assert answers == ["busy"]
        assert chat.row.control == "desk" and len(chat.messages("bot")) == 1

    def test_two_people_at_once(self, desk, chat):
        take(desk, chat)
        assert desk.engine.hand_back(chat.row.id) == "done"
        assert desk.engine.hand_back(chat.row.id) == "not_taken_over"
        assert names(chat).count("HANDED_BACK") == 1

    def test_silence_counts_from_the_desks_message(self, desk, chat):
        take(desk, chat)
        minutes(desk, 50)
        desk.engine.say_as_desk(chat.row.id, "When should we come?")
        desk.engine.hand_back(chat.row.id)
        minutes(desk, 59)
        assert follow_up(desk) == (0, 0)
        minutes(desk, 1)
        assert follow_up(desk) == (1, 0)
        minutes(desk, 60)
        assert follow_up(desk) == (0, 1)

    def test_only_one_reminder_in_all(self, desk, chat):
        minutes(desk, 60)
        assert follow_up(desk) == (1, 0)
        take(desk, chat)
        desk.engine.say_as_desk(chat.row.id, "When should we come?")
        desk.engine.hand_back(chat.row.id)
        minutes(desk, 119)
        assert follow_up(desk) == (0, 0)
        minutes(desk, 1)
        assert follow_up(desk) == (0, 1)
        assert str(chat.all_keys()).count("reminder") == 1

    def test_needs_no_tms(self, desk, chat):
        take(desk, chat)
        desk.engine.say_as_desk(chat.row.id, "Hello")
        desk.tms.requests.clear()
        desk.engine.hand_back(chat.row.id)
        assert desk.tms.requests == []


class TestCloseAndStop:
    def test_closing_without_a_result(self, desk, chat):
        take(desk, ask_for_tomorrow(chat))
        assert desk.engine.close_chat(chat.row.id) == "done"
        row = chat.row
        assert (row.step, row.outcome, row.control) == ("closed", "closed_by_desk", "bot")
        assert row.closed_at is not None
        assert [(e.actor, e.detail) for e in chat.events()][-1] == ("desk", "closed_by_desk")
        assert len(chat.messages("bot")) == 2 and chat.bookings == []

    def test_a_closed_chat_gets_no_reminder(self, desk, chat):
        take(desk, chat)
        desk.engine.close_chat(chat.row.id)
        for _ in range(4):
            minutes(desk, 60)
            assert follow_up(desk) == (0, 0)

    def test_a_message_opens_it_again(self, desk, chat):
        take(desk, ask_for_tomorrow(chat))
        desk.engine.close_chat(chat.row.id)
        chat.say("Yes, correct")
        assert chat.bookings == []
        ask_for_tomorrow(chat)
        chat.say("Yes, correct")
        assert chat.bookings == [BOOKED]

    def test_closing_a_booked_chat_keeps_the_result(self, desk, chat):
        ask_for_tomorrow(chat)
        chat.say("Yes, correct")
        take(desk, chat)
        desk.engine.close_chat(chat.row.id)
        assert chat.row.outcome == "booked"

    def test_closing_after_an_unclear_result(self, desk, chat):
        """The desk has looked in the TMS. Otherwise this chat would stay in its list for ever."""
        ask_for_tomorrow(chat)
        desk.tms.override_next_reply({"awb": "WRONG"})
        chat.say("Yes, correct")
        take(desk, chat)
        assert desk.engine.close_chat(chat.row.id) == "done"
        assert chat.row.outcome == "closed_by_desk"

    def test_the_customer_asked_the_desk_to_stop(self, desk, chat):
        take(desk, chat)
        assert chat.say("Please leave me alone, no more texts") == ""
        assert desk.engine.opt_out_for(chat.row.id) == "done"
        assert chat.shipment["opted_out"] is True and chat.writes() == ["opt-out"]
        assert chat.step is Step.OPTED_OUT and len(chat.messages("bot")) == 1
        with desk.sessions() as s:
            assert len(list(s.scalars(select(OptOut)))) == 1
        assert [e.actor for e in chat.events() if e.event == "CUSTOMER_OPTED_OUT"] == ["desk"]

    def test_a_stop_is_kept_when_the_tms_is_down(self, desk, chat):
        take(desk, chat)
        desk.tms.fail_next(Fault.CONNECT_ERROR, times=1000)
        assert desk.engine.opt_out_for(chat.row.id) == "done"
        assert desk.engine.say_as_desk(chat.row.id, "Sorry!") == "opted_out"
        desk.tms.clear_faults()
        minutes(desk, 3)
        tick(desk)
        assert chat.shipment["opted_out"] is True

    def test_nobody_writes_after_a_stop(self, desk, chat):
        """The page was open, the customer said STOP, and then the desk pressed Send."""
        take(desk, chat)
        chat.say("STOP")
        number = chat.row.id
        assert desk.engine.say_as_desk(number, "One more thing") == "opted_out"
        for press in (desk.engine.take_over, desk.engine.hand_back, desk.engine.close_chat, desk.engine.opt_out_for):
            assert press(number) == "opted_out"
        assert chat.messages("desk") == []

    def test_a_stop_on_another_shipment_counts_too(self, desk):
        person = {"name": "Zubeida Q", "phone": "+911200000789", "preferred_language": "en"}
        first, second = open_chat(desk, customer=person), open_chat(desk, customer=person)
        take(desk, first)
        second.say("STOP")
        assert desk.engine.say_as_desk(first.row.id, "Hello") == "opted_out"
        assert desk.engine.hand_back(first.row.id) == "opted_out"
        assert first.messages("desk") == []

    @pytest.mark.parametrize("number", range(1, 5))
    def test_a_stop_at_the_same_moment_as_a_message(self, desk, chat, number):
        """Whatever comes first, no message is saved after the opt-out."""
        take(desk, chat)
        stop = at_each_step(desk, number, lambda: chat.say("STOP"))
        desk.engine.say_as_desk(chat.row.id, "Hello")
        stop()
        assert [m.sender for m in chat.messages()][-1] == "customer"

    @pytest.mark.parametrize("button", ["hand_back", "close_chat"])
    def test_a_message_from_before_the_takeover_stays_unanswered(self, desk, chat, button):
        """The app stopped before it answered this yes. The desk has dealt with it since."""
        ask_for_tomorrow(chat)
        with desk.sessions.begin() as s:
            now = desk.clock.now()
            s.add(Message(conversation_id=chat.row.id, sender="customer", text="Yes, correct", created_at=now))
        take(desk, chat)
        desk.engine.say_as_desk(chat.row.id, "Hello, Fatima here")
        sent = len(chat.messages("bot"))
        assert getattr(desk.engine, button)(chat.row.id) == "done"
        minutes(desk, 3)
        tick(desk)
        assert len(chat.messages("bot")) == sent and chat.bookings == []

    @pytest.mark.parametrize(
        ("button", "returned", "links"),
        [("hand_back", False, 1), ("hand_back", True, 0), ("close_chat", False, 0), ("close_chat", True, 0)],
    )
    def test_an_owed_payment_link(self, desk, chat, button, returned, links):
        """The bot sends it after getting the chat back, but not for a returned order or after a close."""
        take(desk, chat)
        with desk.sessions.begin() as s:
            s.execute(update(Conversation).values(link_owed=True))
        chat.shipment["payment_link"] = "https://pay.test/late"
        if returned:
            write = desk.queue.enqueue(chat.row.ndr_pk, WriteAction.RTO, {"reason": "Not wanted"}, WriteSource.DESK)
            desk.queue.process(write, deadline=desk.clock.now() + timedelta(seconds=30))
        assert getattr(desk.engine, button)(chat.row.id) == "done"
        minutes(desk, 3)
        tick(desk)
        assert chat.all_keys().count(["payment_link"]) == links

    def test_no_personal_details_in_logs_or_timeline(self, desk, chat, caplog):
        caplog.set_level(logging.DEBUG)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        take(desk, chat)
        desk.engine.say_as_desk(chat.row.id, "Dear Zubeida, is it Lotus Gali?")
        desk.engine.hand_back(chat.row.id)
        take(desk, chat)
        desk.engine.opt_out_for(chat.row.id)
        seen = caplog.text + str([(e.event, e.detail) for e in chat.events()])
        phone = chat.shipment["customer"]["phone"]
        assert [x for x in (*SECRETS, phone, chat.id) if x in seen] == []


# ---------------------------------------------------------------------------
# Feature 2. Taking over in the console
# ---------------------------------------------------------------------------


def url(chat, end=""):
    return CHAT.format(id=chat.row.id) + end


def press(console, chat, button, **fields):
    return console.http.post(url(chat, f"/{button}"), data=fields, follow_redirects=False)


def page(console, chat):
    answer = console.http.get(url(chat))
    assert answer.status_code == 200
    return answer.text


def buttons(console, chat):
    """The addresses that the page offers to press for this chat."""
    base = re.escape(url(chat))
    return set(re.findall(rf'action="{base}/([\w-]+)"', page(console, chat)))


def control(text_of_page):
    return re.findall(r'data-control="(\w+)"', text_of_page)


def said(answer):
    return re.findall(r'data-answer="(\w+)"', answer.text)


BUTTONS = ["takeover", "messages", "release", "close", "opt-out"]
WITH_THE_DESK = {"messages", "release", "close", "opt-out"}


class TestConsoleTakeOver:
    def test_the_buttons_before_and_after(self, console):
        chat = open_chat(console)
        assert buttons(console, chat) == {"takeover"}
        assert control(page(console, chat)) == ["bot"]
        answer = press(console, chat, "takeover")
        assert (answer.status_code, answer.headers["location"]) == (303, url(chat))
        assert buttons(console, chat) >= WITH_THE_DESK
        assert "takeover" not in buttons(console, chat)
        assert control(page(console, chat)) == ["desk"]
        assert press(console, chat, "release").status_code == 303
        assert buttons(console, chat) == {"takeover"}

    def test_the_customer_sees_the_message(self, console, stranger):
        chat = open_chat(console)
        press(console, chat, "takeover")
        assert press(console, chat, "messages", text="Namaste, this is Fatima").status_code == 303
        assert "Namaste, this is Fatima" in stranger.get(f"/chat/{chat.id}/messages").text
        shown = page(console, chat)
        assert re.findall(r'data-sender="(\w+)"', shown) == ["bot", "desk"]
        assert "taken over" in console.http.get("/console/rows").text.lower()

    def test_the_whole_way(self, console):
        chat = open_chat(console)
        press(console, chat, "takeover")
        press(console, chat, "messages", text="When should we come?")
        console.ai.will_answer(**TOMORROW_EVENING)
        chat.say("tomorrow evening please")
        press(console, chat, "release")
        chat.say("Yes, correct")
        assert chat.bookings == [BOOKED]

    @pytest.mark.parametrize("button", BUTTONS)
    def test_every_button_needs_a_login(self, console, stranger, button):
        chat = open_chat(console)
        if button != "takeover":
            press(console, chat, "takeover")
        before = (len(chat.messages()), names(chat), chat.row.control)
        answer = stranger.post(url(chat, f"/{button}"), data={"text": "Hello"}, follow_redirects=False)
        assert answer.status_code in (303, 401)
        assert answer.headers.get("location", "/console/login") == "/console/login"
        assert (len(chat.messages()), names(chat), chat.row.control) == before

    @pytest.mark.parametrize("button", BUTTONS)
    def test_a_link_can_not_press_a_button(self, console, button):
        chat = open_chat(console)
        assert console.http.get(url(chat, f"/{button}")).status_code in (404, 405)
        assert chat.row.control == "bot"

    @pytest.mark.parametrize("button", BUTTONS)
    @pytest.mark.parametrize("number", ["999999", "0", "-1", "abc", "99999999999999999999"])
    def test_an_unknown_chat(self, console, button, number):
        answer = console.http.post(f"/console/conversations/{number}/{button}", data={"text": "Hello"})
        assert answer.status_code == 404

    def test_the_box_is_outside_the_part_that_reloads(self, console):
        """Otherwise what Fatima types is gone after five seconds."""
        chat = open_chat(console)
        press(console, chat, "takeover")
        part = console.http.get(url(chat, "/live")).text
        assert "<textarea" not in part and "<form" not in part
        assert control(part) == ["desk"]
        whole = page(console, chat)
        assert whole.index("<textarea") > whole.index("</ol>", whole.index('id="live"'))

    def test_the_line_about_promises(self, console):
        chat = open_chat(console)
        press(console, chat, "takeover")
        assert "No discounts, refunds or free delivery" in page(console, chat)

    @pytest.mark.parametrize(("words", "why"), [("   ", "empty"), ("x" * 1001, "too_long")])
    def test_a_message_that_can_not_be_sent(self, console, words, why):
        chat = open_chat(console)
        press(console, chat, "takeover")
        answer = press(console, chat, "messages", text=words)
        assert (answer.status_code, said(answer)) == (409, [why])
        assert words.strip() in answer.text and chat.messages("desk") == []

    def test_a_missing_text(self, console):
        chat = open_chat(console)
        press(console, chat, "takeover")
        assert said(press(console, chat, "messages")) == ["empty"]

    def test_a_stop_between_opening_the_page_and_sending(self, console):
        chat = open_chat(console)
        press(console, chat, "takeover")
        page(console, chat)
        chat.say("STOP")
        answer = press(console, chat, "messages", text="One more thing")
        assert (answer.status_code, said(answer)) == (409, ["opted_out"])
        assert chat.messages("desk") == []
        assert buttons(console, chat) == set() and control(page(console, chat)) == ["opted_out"]

    def test_no_box_when_the_stop_was_on_another_shipment(self, console):
        person = {"name": "Zubeida Q", "phone": "+911200000789", "preferred_language": "en"}
        first, second = open_chat(console, customer=person), open_chat(console, customer=person)
        press(console, first, "takeover")
        second.say("STOP")
        assert buttons(console, first) == set()
        assert control(console.http.get(url(first, "/live")).text) == ["opted_out"]

    def test_a_replaced_chat_has_no_buttons(self, console):
        chat = open_chat(console)
        old = chat.row.id
        Chat(console, chat.awb)
        answer = console.http.get(CHAT.format(id=old))
        assert control(answer.text) == ["replaced"] and "<textarea" not in answer.text

    def test_why_it_can_not_be_handed_back(self, console):
        chat = ask_for_tomorrow(open_chat(console))
        console.tms.fail_next(Fault.CONNECT_ERROR, times=1000)
        chat.say("Yes, correct")
        press(console, chat, "takeover")
        answer = press(console, chat, "release")
        assert (answer.status_code, said(answer)) == (409, ["busy"])
        assert "being saved" in answer.text

    def test_closing_takes_it_off_the_desks_list(self, console):
        chat = open_chat(console)
        press(console, chat, "takeover")
        assert 'data-status="desk"' in console.http.get("/console/rows").text
        press(console, chat, "close")
        rows = console.http.get("/console/rows").text
        assert 'data-status="closed"' in rows and "Closed by the desk" in rows

    def test_closing_an_unclear_result_takes_it_off_the_list(self, console):
        chat = ask_for_tomorrow(open_chat(console))
        console.tms.override_next_reply({"awb": "WRONG"})
        chat.say("Yes, correct")
        assert 'data-status="desk"' in console.http.get("/console/rows").text
        press(console, chat, "takeover")
        press(console, chat, "close")
        assert 'data-status="closed"' in console.http.get("/console/rows").text

    def test_the_customer_asked_to_stop(self, console):
        chat = open_chat(console)
        press(console, chat, "takeover")
        assert press(console, chat, "opt-out").status_code == 303
        assert chat.shipment["opted_out"] is True and buttons(console, chat) == set()

    @pytest.mark.parametrize("by_the_desk", [True, False])
    def test_a_stop_takes_it_off_the_desks_list(self, console, by_the_desk):
        """Nobody may write to this customer again, and the page has no buttons left to press."""
        chat = open_chat(console)
        take(console, chat)
        if by_the_desk:
            console.engine.opt_out_for(chat.row.id)
        else:
            chat.say("STOP")
        rows = console.http.get("/console/rows").text
        assert 'data-status="closed"' in rows and "Opted out" in rows

    def test_the_timeline_uses_plain_words(self, console):
        chat = open_chat(console)
        for button in ("takeover", "release", "takeover", "close"):
            press(console, chat, button)
        shown = page(console, chat)
        assert re.findall(r'data-event="(\w+)"', shown)[-4:] == [
            "TAKEN_OVER",
            "HANDED_BACK",
            "TAKEN_OVER",
            "CONVERSATION_CLOSED",
        ]
        plain = re.sub(r"<[^>]*>", " ", shown)
        assert "TAKEN_OVER" not in plain and "HANDED_BACK" not in plain

    def test_typed_words_can_not_run_as_code(self, console, stranger):
        chat = open_chat(console)
        press(console, chat, "takeover")
        bad = "</textarea><script>alert(1)</script>"
        press(console, chat, "messages", text=bad)
        refused = press(console, chat, "messages", text=bad + "x" * 1001)
        for shown in (page(console, chat), refused.text, stranger.get(f"/chat/{chat.id}/messages").text):
            assert "<script>alert" not in shown and "&lt;script&gt;" in shown

    def test_the_pages_stay_private(self, console):
        chat = open_chat(console)
        answers = [press(console, chat, "takeover"), press(console, chat, "messages", text=" ")]
        answers.append(console.http.get(url(chat)))
        for answer in answers:
            assert "no-store" in answer.headers["cache-control"]
            assert "default-src 'self'" in answer.headers["content-security-policy"]
        shown = answers[-1].text
        assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>|<style|\sstyle=|\son[a-z]+=", shown)

    def test_logs_hold_no_personal_details(self, console, caplog):
        caplog.set_level(logging.DEBUG)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        chat = open_chat(console)
        press(console, chat, "takeover")
        press(console, chat, "messages", text="Dear Zubeida of Lotus Gali")
        press(console, chat, "release")
        phone = chat.shipment["customer"]["phone"]
        assert [x for x in (*SECRETS, phone, chat.id, PASSWORD) if x in caplog.text] == []


# ---------------------------------------------------------------------------
# Feature 3. Ready for Google Cloud Run
# ---------------------------------------------------------------------------


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestGoingLive:
    @pytest.fixture
    def server(self, tmp_path):
        """The real web server, started the way the container starts it, with invented settings."""
        address = f"sqlite:///{(tmp_path / 'live_test.db').as_posix()}"
        engine = make_engine(address)
        from app.db.models import Base

        Base.metadata.create_all(engine)
        engine.dispose()
        port = free_port()
        settings = {
            "PORT": str(port),
            "DATABASE_URL": address,
            "TMS_API_KEY": "test-key",
            "TMS_BASE_URL": "http://127.0.0.1:9",
            "APP_SECRET": "test-app-secret",
            "CRON_SECRET": "test-cron-secret",
            "WEBHOOK_SECRET": "test-webhook-secret",
            "CONSOLE_PASSWORD": "test-console-password",
            "CMD_API_KEY": "",
            "EVAL_HOOKS_ENABLED": "true",
            "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]),
        }
        log = (tmp_path / "server.log").open("w+", encoding="utf-8")
        running = subprocess.Popen(
            [sys.executable, "-m", "app.server"], cwd=tmp_path, env=os.environ | settings, stdout=log, stderr=log
        )
        base = f"http://127.0.0.1:{port}"
        try:
            for _ in range(150):
                try:
                    httpx.get(f"{base}/console/login", timeout=2, trust_env=False)
                    break
                except httpx.TransportError:
                    assert running.poll() is None, "the server stopped"
                    time.sleep(0.2)
            yield SimpleNamespace(base=base, log=tmp_path / "server.log")
        finally:
            running.kill()
            running.wait()
            log.close()

    def test_the_server(self, server):
        """One test for all of it, because starting a server is slow."""
        with httpx.Client(base_url=server.base, trust_env=False, timeout=20) as http:
            assert http.get("/console/login").status_code == 200
            assert http.get("/static/console.css").status_code == 200
            password = {"password": "test-console-password"}
            behind_https = http.post("/console/login", data=password, headers={"X-Forwarded-Proto": "https"})
            assert "secure" in behind_https.headers["set-cookie"].lower()
            on_the_laptop = http.post("/console/login", data=password)
            assert "secure" not in on_the_laptop.headers["set-cookie"].lower()
            assert http.get("/chat/a-secret-link").status_code == 404
            assert http.post("/api/cron/tick").status_code in (401, 403)
        log = server.log.read_text(encoding="utf-8", errors="replace")
        assert "a-secret-link" not in log and "test-console-password" not in log

    def test_the_container(self):
        lines = (ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines()
        steps = [line.split(maxsplit=1) for line in lines if line.strip() and not line.startswith("#")]
        assert steps[0][0] == "FROM" and "python:3.13" in steps[0][1]
        assert ["CMD", '["python", "-m", "app.server"]'] in steps
        users = [what for step, what in (s for s in steps if len(s) == 2) if step == "USER"]
        assert users and users[-1] not in ("root", "0")
        copied = {name for s in steps if s[0] in ("COPY", "ADD") for name in s[1].split()[:-1]}
        assert "app" in {name.strip("./") for name in copied}
        assert not copied & {".", "./", ".env", "*"}

    def test_what_never_goes_into_the_container(self):
        """A container built on the laptop must not take the secrets or the dataset with it."""
        ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
        assert {".env", ".git"} <= set(ignored)
        assert "*.jsonl" in ignored or "**/*.jsonl" in ignored or "ndr_events.jsonl" in ignored

    def test_the_database_connection_suits_the_transaction_pooler(self):
        """That pooler gives each transaction another connection, so prepared statements would get lost."""

        class Stop(Exception):
            pass

        seen = []

        def before(_dialect, _record, _args, options):
            seen.append(dict(options))
            raise Stop

        engine = make_engine("postgresql+psycopg://user:word@localhost:6543/test")
        event.listen(engine, "do_connect", before)
        with pytest.raises(Stop):
            engine.connect()
        assert "prepare_threshold" in seen[0] and seen[0]["prepare_threshold"] is None

    def test_a_connection_that_died_while_waiting(self, tmp_path):
        """Google stops the app between requests. The database may close the connection in that time."""
        engine = make_engine(f"sqlite:///{tmp_path / 'test.db'}")
        try:
            with engine.connect() as connection:
                raw = connection.connection.dbapi_connection
                connection.execute(text("SELECT 1"))
            raw.close()
            with engine.connect() as connection:
                assert connection.execute(text("SELECT 1")).scalar() == 1
        finally:
            engine.dispose()

    @pytest.mark.parametrize("length", [101, 5_000, 100_000])
    def test_a_very_long_shipment_number(self, desk, length):
        with TestClient(desk.app, raise_server_exceptions=False) as http:
            answer = http.post(HOOK, json={"awb": "9" * length, "tms_api_key": desk.tms.api_key})
        assert answer.status_code == 404
        assert desk.tms.requests == []

    def test_the_eval_hooks_still_work(self, desk):
        awb = desk.tms.add_ndr(**PERSON)["awb"]
        with TestClient(desk.app) as http:
            answer = http.post(HOOK, json={"awb": awb, "tms_api_key": desk.tms.api_key})
        assert answer.status_code == 200 and len(answer.json()["messages"]) == 1


# ---------------------------------------------------------------------------
# Feature 4. Metrics
# ---------------------------------------------------------------------------


def metrics(console, query=""):
    console.http.post("/console/login", data={"password": PASSWORD})  # a login ends after twelve hours
    answer = console.http.get(f"/console/metrics{query}")
    assert answer.status_code == 200
    return dict(re.findall(r'data-metric="(\w+)"\s+data-value="([^"]*)"', answer.text))


def figures(console, query=""):
    """Contacted, replied, resolved and rescued."""
    found = metrics(console, query)
    return tuple(int(found[name]) for name in ("contacted", "replied", "resolved", "rescued"))


def book(chat):
    ask_for_tomorrow(chat)
    chat.say("Yes, correct")
    assert chat.bookings == [BOOKED]
    return chat


def give_back(chat):
    chat.say("I don't want it", intent="refuse_order")
    chat.say("Yes, correct")
    return chat


class TestMetrics:
    def test_nothing_yet(self, console):
        assert figures(console) == (0, 0, 0, 0)
        found = metrics(console)
        assert found["minutes_from_failure"] == found["minutes_from_message"] == found["cost_per_rescue"] == ""

    def test_who_counts_as_what(self, console):
        open_chat(console)
        open_chat(console).say("Is this about my shoes?", intent="delivery_question")
        book(open_chat(console))
        give_back(open_chat(console))
        assert figures(console) == (4, 3, 2, 1)
        text_shown = console.http.get("/console/metrics").text
        assert "Rescues booked" in text_shown and "25%" in text_shown and "75%" in text_shown

    def test_shipments_are_counted_not_chats(self, console):
        first = open_chat(console)
        first.say("Is this about my shoes?", intent="delivery_question")
        second = Chat(console, first.awb)
        book(second)
        assert figures(console) == (1, 1, 1, 1)

    def test_already_booked_or_returned_is_not_contacted(self, console):
        """Nothing was left to rescue. Counting it would change the percentage."""
        awb = console.tms.add_ndr(**PERSON)["awb"]
        account = console.app.state.account_id()
        assert console.app.state.intake.ingest_awb(account, awb)
        console.tms.shipments[awb]["status"] = "RTO_CONFIRMED"
        chat = Chat(console, awb)
        assert chat.keys == ["already_arranged"]
        assert figures(console) == (0, 0, 0, 0)

    def test_starting_again_after_a_booking_keeps_the_result(self, console):
        chat = book(open_chat(console))
        Chat(console, chat.awb)
        assert figures(console) == (1, 1, 1, 1)

    def test_an_opted_out_customer_without_a_message_is_not_contacted(self, console):
        person = {"name": "Zubeida Q", "phone": "+911200000789", "preferred_language": "en"}
        open_chat(console, customer=person).say("STOP")
        assert open_chat(console, customer=person).opening == []
        assert figures(console) == (1, 1, 0, 0)

    def test_an_address_alone_is_not_a_rescue(self, console):
        chat = open_chat(console, reason_code="ADDRESS_ISSUE")
        chat.say(NEW_ADDRESS)
        chat.say("Yes, correct")
        assert chat.writes() == ["address"]
        assert figures(console) == (1, 1, 0, 0)

    @pytest.mark.parametrize("fault", [Fault.CONNECT_ERROR, Fault.ERROR_BEFORE])
    def test_a_booking_without_the_tms_does_not_count(self, console, fault):
        chat = ask_for_tomorrow(open_chat(console))
        console.tms.fail_next(fault, times=1000)
        chat.say("Yes, correct")
        assert figures(console) == (1, 1, 0, 0)
        console.tms.clear_faults()
        minutes(console, 3)
        tick(console)
        assert figures(console) == (1, 1, 1, 1)

    def test_a_booking_that_was_returned_later_is_no_rescue(self, console):
        chat = book(open_chat(console))
        minutes(console, 5)
        number = console.queue.enqueue(chat.row.ndr_pk, WriteAction.RTO, {"reason": "x"}, source=WriteSource.DESK)
        assert console.queue.process(number) is WriteStatus.CONFIRMED
        assert figures(console) == (1, 1, 1, 0)

    def test_the_time_is_the_median(self, console):
        for wait in (4, 10, 60):
            failed = (console.clock.now() - timedelta(minutes=100)).isoformat()
            chat = ask_for_tomorrow(open_chat(console, attempted_at=failed))
            minutes(console, wait)
            chat.say("Yes, correct")
        found = metrics(console)
        assert abs(int(found["minutes_from_message"]) - 10) <= 1
        assert abs(int(found["minutes_from_failure"]) - 110) <= 1

    def test_the_cost_covers_every_chat(self, console):
        """Also the calls for customers who were not rescued."""
        with console.sessions() as s:
            assert list(s.scalars(select(AiCall))) == []
        open_chat(console).say("Is this about my shoes?", intent="delivery_question")
        chat = book(open_chat(console))
        with console.sessions.begin() as s:
            assert len(list(s.scalars(select(AiCall)))) == 2
            s.execute(update(AiCall).values(input_tokens=1_000_000, output_tokens=0))
        both = float(metrics(console)["cost_per_rescue"])
        with console.sessions.begin() as s:
            first = select(Conversation.id).where(Conversation.public_id != chat.id).scalar_subquery()
            s.execute(update(AiCall).where(AiCall.conversation_id == first).values(input_tokens=0))
        assert both > 0 and abs(both - 2 * float(metrics(console)["cost_per_rescue"])) <= 0.02
        assert "AI only" in console.http.get("/console/metrics").text

    def test_a_model_without_a_price(self, console):
        book(open_chat(console))
        with console.sessions.begin() as s:
            s.execute(update(AiCall).values(model="some-new-model"))
        assert metrics(console)["cost_per_rescue"] == ""
        assert "not known" in console.http.get("/console/metrics").text

    def test_the_period_goes_by_our_first_message(self, console):
        old = open_chat(console)
        minutes(console, 60 * 24 * 8)
        book_later = open_chat(console)
        minutes(console, 60 * 24 * 2)
        open_chat(console)
        assert figures(console, "?period=all")[0] == 3
        assert figures(console, "?period=7d")[0] == figures(console)[0] == 2
        assert figures(console, "?period=today")[0] == 1
        book_later.say("Is this about my shoes?", intent="delivery_question")
        old.say("Is this about my shoes?", intent="delivery_question")
        assert figures(console, "?period=today")[:2] == (1, 0)

    def test_today_starts_at_midnight_in_india(self, console):
        console.clock.sleep((at(WED, 0) - timedelta(minutes=5) - console.clock.now()).total_seconds())
        open_chat(console)
        minutes(console, 10)
        open_chat(console)
        assert figures(console, "?period=today")[0] == 1
        console.clock.sleep((at(WED, 6) - console.clock.now()).total_seconds())
        assert figures(console, "?period=today")[0] == 1

    def test_the_filters(self, console):
        open_chat(console, brand="Plum", reason_code="ADDRESS_ISSUE", preferred_language="ta")
        open_chat(console, brand="boAt", reason_code="COD_NOT_READY", preferred_language="hi")
        open_chat(console, brand="Plum", reason_code="COD_NOT_READY", preferred_language="en")
        for query, count in {
            "?brand=Plum": 2,
            "?reason=COD_NOT_READY": 2,
            "?language=ta": 1,
            "?brand=Plum&reason=COD_NOT_READY": 1,
            "?brand=Nobody": 0,
            "?brand=%00": 3,
            "?period=nonsense": 3,
        }.items():
            assert figures(console, query)[0] == count, query

    def test_the_console_loads_it_with_the_same_filters(self, console):
        open_chat(console)
        whole = console.http.get("/console?brand=Plum&language=en&period=today").text
        address = re.search(r'hx-get="(/console/metrics[^"]*)"[^>]*hx-trigger="load, every 60s"', whole)[1]
        for part in ("brand=Plum", "language=en", "period=today"):
            assert part in address
        assert console.http.get(address.replace("&amp;", "&")).status_code == 200

    def test_the_periods_can_be_chosen(self, console):
        shown = console.http.get("/console/metrics?brand=Plum&period=today").text
        links = [link.replace("&amp;", "&") for link in re.findall(r'<a href="(/console[^"]*)"', shown)]
        assert len(links) == 3 and all("brand=Plum" in link for link in links)
        assert all(console.http.get(link).status_code == 200 for link in links)
        assert shown.count('aria-current="page"') == 1

    def test_needs_a_login_and_shows_no_names(self, console, stranger):
        chat = book(open_chat(console))
        answer = stranger.get("/console/metrics", follow_redirects=False)
        assert answer.status_code in (303, 401) and "data-metric" not in answer.text
        answer = console.http.get("/console/metrics")
        assert chat.awb not in answer.text and "Zubeida" not in answer.text
        assert "no-store" in answer.headers["cache-control"] and "<html" not in answer.text.lower()

    def test_a_takeover_does_not_change_the_figures(self, console):
        chat = open_chat(console)
        press(console, chat, "takeover")
        press(console, chat, "messages", text="Hello")
        assert figures(console) == (1, 0, 0, 0)


# ---------------------------------------------------------------------------
# Feature 5. Saving a result by hand
# ---------------------------------------------------------------------------


@pytest.fixture
def taken(console):
    """A chat that the desk has taken over."""
    chat = open_chat(console)
    press(console, chat, "takeover")
    return chat


def save(console, chat, action, **fields):
    return press(console, chat, "result", action=action, **fields)


def in_the_box(answer):
    found = re.search(r"<textarea[^>]*>(.*?)</textarea>", answer.text, re.DOTALL)
    return found[1] if found else None


def reads(console, chat):
    return [r for r in console.tms.requests if r.method == "POST" and chat.awb in r.path]


class TestSavingByHand:
    def test_a_slot(self, console, taken):
        answer = save(console, taken, "reattempt", **FRIDAY)
        assert (answer.status_code, said(answer)) == (200, ["done"])
        assert "Saved in the TMS" in answer.text
        assert taken.bookings == ["2026-12-25 morning"]
        assert in_the_box(answer) == render(EN, ReplyKey.SAVED_BOOKING, date=FRI, slot=Slot.MORNING)
        assert [e.actor for e in taken.events() if e.event == "WRITE_REQUESTED"] == ["desk"]
        assert names(taken)[-1] == "WRITE_CONFIRMED"

    def test_the_reply_box_is_ready_to_type_in(self, console, taken):
        """The page loads again after every message, and the box is below the timeline."""
        assert re.search(r"<textarea[^>]* autofocus", page(console, taken))

    def test_typed_words_are_shown_when_the_box_is_gone(self, console, taken):
        """A colleague handed the chat back while this person was typing."""
        console.engine.hand_back(taken.row.id)
        answer = press(console, taken, "messages", text="We can come at <b>six</b>")
        assert said(answer) == ["not_taken_over"] and in_the_box(answer) is None
        assert "We can come at &lt;b&gt;six&lt;/b&gt;" in answer.text

    def test_the_person_sends_the_sentence(self, console, taken):
        """Saving sends nothing by itself."""
        before = len(taken.messages())
        words = in_the_box(save(console, taken, "reattempt", **FRIDAY))
        assert len(taken.messages()) == before
        press(console, taken, "messages", text=words)
        assert taken.messages("desk")[-1].text == words

    @pytest.mark.parametrize("language", [HI, HINGLISH, TA])
    def test_the_sentence_is_in_the_customers_language(self, console, language):
        chat = open_chat(console, preferred_language=language.value)
        press(console, chat, "takeover")
        answer = save(console, chat, "reattempt", **FRIDAY)
        assert in_the_box(answer) == render(language, ReplyKey.SAVED_BOOKING, date=FRI, slot=Slot.MORNING)

    def test_an_address_and_then_a_slot(self, console, taken):
        answer = save(console, taken, "address", **ADDRESS)
        assert said(answer) == ["done"] and in_the_box(answer) == render(EN, ReplyKey.SAVED_ADDRESS)
        assert taken.shipment["address"] == ADDRESS
        assert said(save(console, taken, "reattempt", **FRIDAY)) == ["done"]
        assert taken.writes()[-2:] == ["address", "reattempt"]

    def test_online_payment_with_the_link(self, console, taken):
        answer = save(console, taken, "prepaid")
        assert said(answer) == ["done"]
        assert taken.shipment["payment_mode"] == "PREPAID_PENDING"
        assert f"https://pay.test/{taken.awb}" in in_the_box(answer)

    def test_a_payment_link_that_comes_later(self, console, taken):
        """The sentence promises the link. The bot sends it once it has the chat back."""
        original = console.tms._switch_prepaid

        def without_link(*args):
            answer = original(*args)
            answer.payload["payment_link"] = console.tms.shipments[taken.awb]["payment_link"] = None
            return answer

        console.tms._switch_prepaid = without_link
        answer = save(console, taken, "prepaid")
        assert in_the_box(answer) == render(EN, ReplyKey.SAVED_PREPAID_NO_LINK)
        console.tms.shipments[taken.awb]["payment_link"] = "https://pay.test/late"
        tick(console)
        assert len(taken.messages("bot")) == 1
        press(console, taken, "release")
        for _ in range(2):
            minutes(console, 2)
            tick(console)
        assert [k for k in taken.all_keys() if k == ["payment_link"]] == [["payment_link"]]

    def test_a_return_needs_are_you_sure(self, console, taken):
        assert said(save(console, taken, "rto")) == ["bad_details"]
        assert taken.writes() == []
        answer = save(console, taken, "rto", sure="yes")
        assert said(answer) == ["done"] and in_the_box(answer) == render(EN, ReplyKey.SAVED_RETURN)
        assert taken.shipment["status"] == "RTO_CONFIRMED"

    def test_handing_back_afterwards(self, console, taken):
        save(console, taken, "reattempt", **FRIDAY)
        press(console, taken, "release")
        assert (taken.step, taken.row.outcome) == (Step.CLOSED, "booked")
        assert follow_up(console) == (0, 0)

    @pytest.mark.parametrize("first", ["bot", "desk"])
    @pytest.mark.parametrize(
        ("action", "fields"), [("reattempt", FRIDAY), ("rto", {"sure": "yes"}), ("address", ADDRESS), ("prepaid", {})]
    )
    def test_nothing_after_a_booking(self, console, first, action, fields):
        """The courier would come twice, or the parcel would go somewhere else."""
        chat = open_chat(console)
        if first == "bot":
            book(chat)
        press(console, chat, "takeover")
        if first == "desk":
            save(console, chat, "reattempt", date=WED.isoformat(), slot="evening")
        assert "data-booked" in page(console, chat)
        assert "result" not in buttons(console, chat)
        before = len(reads(console, chat))
        answer = save(console, chat, action, **fields)
        assert (answer.status_code, said(answer)) == (409, ["already_arranged"])
        assert chat.bookings == [BOOKED] and len(reads(console, chat)) == before
        assert chat.shipment["status"] == "REATTEMPT_SCHEDULED"

    @pytest.mark.parametrize("number", range(1, 21))
    def test_two_people_book_at_once(self, console, taken, number):
        """Whatever the order, the TMS hears about one booking."""
        other = {"date": THU.isoformat(), "slot": "evening"}
        answers = []

        def second():
            answers.append(console.engine.save_by_hand(taken.row.id, WriteAction.REATTEMPT, other).answer)

        stop = at_each_step(console, number, second)
        answers.append(console.engine.save_by_hand(taken.row.id, WriteAction.REATTEMPT, FRIDAY).answer)
        stop()
        assert len(taken.bookings) == 1
        assert sorted(answers) == ["already_arranged", "done"]

    @pytest.mark.parametrize("number", range(1, 21))
    def test_a_booking_and_a_return_at_once(self, console, taken, number):
        def second():
            console.engine.save_by_hand(taken.row.id, WriteAction.RTO, {})

        stop = at_each_step(console, number, second)
        console.engine.save_by_hand(taken.row.id, WriteAction.REATTEMPT, FRIDAY)
        stop()
        assert len([w for w in taken.writes() if w in ("reattempt", "rto")]) == 1

    def test_pressing_twice(self, console, taken):
        for _ in range(2):
            save(console, taken, "reattempt", **FRIDAY)
        assert taken.bookings == ["2026-12-25 morning"]

    def test_not_while_the_bot_is_saving(self, console):
        chat = ask_for_tomorrow(open_chat(console))
        console.tms.fail_next(Fault.CONNECT_ERROR, times=1000)
        chat.say("Yes, correct")
        press(console, chat, "takeover")
        console.tms.clear_faults()
        assert said(save(console, chat, "reattempt", **FRIDAY)) == ["busy"]
        minutes(console, 2)
        tick(console)
        assert chat.bookings == [BOOKED]

    @pytest.mark.parametrize("status", ["REATTEMPT_SCHEDULED", "RTO_CONFIRMED"])
    def test_the_tms_already_has_a_result(self, console, taken, status):
        """Somebody arranged it outside our app. We must not book on top of it."""
        console.tms.shipments[taken.awb]["status"] = status
        assert said(save(console, taken, "reattempt", **FRIDAY)) == ["already_arranged"]
        assert taken.bookings == [] and reads(console, taken) == []

    def test_opted_out_in_the_tms(self, console, taken):
        console.tms.shipments[taken.awb]["opted_out"] = True
        assert said(save(console, taken, "reattempt", **FRIDAY)) == ["opted_out"]
        assert taken.bookings == []
        assert said(press(console, taken, "messages", text="Hello")) == ["opted_out"]

    def test_the_tms_can_not_be_read(self, console, taken):
        console.tms.fail_next(Fault.CONNECT_ERROR, times=1000)
        assert said(save(console, taken, "reattempt", **FRIDAY)) == ["tms_down"]
        console.tms.clear_faults()
        minutes(console, 30)
        tick(console)
        assert taken.bookings == []

    def test_a_lost_answer_books_once(self, console, taken):
        original = type(console.queue).process

        def lose_the_answer(queue, *args, **kwargs):
            console.tms.fail_next(Fault.LOST_RESPONSE)
            return original(queue, *args, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(type(console.queue), "process", lose_the_answer)
            assert said(save(console, taken, "reattempt", **FRIDAY)) == ["done"]
        assert taken.bookings == ["2026-12-25 morning"]
        assert len({r.key for r in reads(console, taken)}) == 1 and len(reads(console, taken)) == 2

    def test_still_saving(self, console, taken, monkeypatch):
        original = type(console.queue).process

        def tms_goes_down(queue, *args, **kwargs):
            console.tms.fail_next(Fault.CONNECT_ERROR, times=1000)
            return original(queue, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(type(console.queue), "process", tms_goes_down)
            answer = save(console, taken, "reattempt", **FRIDAY)
        assert said(answer) == ["still_saving"] and "Don&#39;t enter it again" in answer.text.replace("'", "&#39;")
        assert not in_the_box(answer)
        assert "result" not in buttons(console, taken)
        assert said(press(console, taken, "release")) == ["busy"]
        console.tms.clear_faults()
        minutes(console, 3)
        tick(console)
        assert taken.bookings == ["2026-12-25 morning"]
        assert press(console, taken, "release").status_code == 303

    def test_a_refusal(self, console, taken, monkeypatch):
        original = type(console.queue).process

        def customer_stops_first(queue, *args, **kwargs):
            console.tms.shipments[taken.awb]["opted_out"] = True
            return original(queue, *args, **kwargs)

        monkeypatch.setattr(type(console.queue), "process", customer_stops_first)
        answer = save(console, taken, "reattempt", **FRIDAY)
        assert (answer.status_code, said(answer)) == (409, ["refused"])
        assert taken.bookings == [] and not in_the_box(answer)

    @pytest.mark.parametrize(
        ("action", "fields"),
        [
            ("reattempt", {}),
            ("reattempt", {"date": SUN.isoformat(), "slot": "morning"}),
            ("reattempt", {"date": "2026-12-21", "slot": "morning"}),
            ("reattempt", {"date": "2026-12-26", "slot": "morning"}),
            ("reattempt", {"date": TUE.isoformat(), "slot": "morning"}),
            ("reattempt", {"date": FRI.isoformat(), "slot": "night"}),
            ("reattempt", {"date": "soon", "slot": "morning"}),
            ("address", ADDRESS | {"line1": ""}),
            ("address", ADDRESS | {"landmark": " "}),
            ("address", ADDRESS | {"city": ""}),
            ("address", ADDRESS | {"pincode": "40002"}),
            ("address", {}),
            ("opt_out", {}),
            ("discount", {}),
            ("", {}),
        ],
    )
    def test_details_that_are_missing_or_wrong(self, console, taken, action, fields):
        answer = save(console, taken, action, **fields)
        assert (answer.status_code, said(answer)) == (409, ["bad_details"])
        assert taken.writes() == [] and taken.shipment["opted_out"] is False

    def test_a_pincode_we_do_not_serve(self, console, taken):
        console.tms.unserviceable.add(ADDRESS["pincode"])
        assert said(save(console, taken, "address", **ADDRESS)) == ["bad_pincode"]
        assert taken.writes() == []

    def test_only_days_that_can_be_booked_are_offered(self, console, taken):
        def days():
            return re.findall(r'<option value="(2026-\d\d-\d\d)"', page(console, taken))

        assert days() == [d.isoformat() for d in (TUE, WED, THU, FRI)]
        minutes(console, 60 * 24 * 2)
        console.http.post("/console/login", data={"password": PASSWORD})
        assert days() == ["2026-12-24", "2026-12-25", "2026-12-26"]

    def test_only_after_taking_over(self, console):
        chat = open_chat(console)
        assert "result" not in buttons(console, chat)
        assert said(save(console, chat, "reattempt", **FRIDAY)) == ["not_taken_over"]
        assert chat.bookings == []

    def test_not_after_a_stop(self, console, taken):
        taken.say("STOP")
        assert said(save(console, taken, "reattempt", **FRIDAY)) == ["opted_out"]
        assert taken.bookings == []

    def test_needs_a_login(self, console, stranger, taken):
        answer = stranger.post(url(taken, "/result"), data={"action": "reattempt"} | FRIDAY, follow_redirects=False)
        assert answer.status_code in (303, 401) and taken.bookings == []

    @pytest.mark.parametrize("number", ["999999", "abc"])
    def test_an_unknown_chat(self, console, number):
        answer = console.http.post(f"/console/conversations/{number}/result", data={"action": "reattempt"} | FRIDAY)
        assert answer.status_code == 404

    def test_it_counts_as_a_rescue(self, console, taken):
        save(console, taken, "reattempt", **FRIDAY)
        assert figures(console) == (1, 0, 1, 1)

    def test_the_queue_itself_still_allows_a_change(self, console, taken):
        """Day 1 asks for this. Only the console refuses it."""
        first = console.queue.enqueue(taken.row.ndr_pk, WriteAction.REATTEMPT, FRIDAY, source=WriteSource.DESK)
        other = FRIDAY | {"slot": "evening"}
        assert console.queue.enqueue(taken.row.ndr_pk, WriteAction.REATTEMPT, other, source=WriteSource.DESK) != first

    def test_logs_hold_no_personal_details(self, console, taken, caplog):
        caplog.set_level(logging.DEBUG)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        save(console, taken, "address", **ADDRESS)
        save(console, taken, "address", **ADDRESS | {"pincode": "1"})
        phone = taken.shipment["customer"]["phone"]
        assert [x for x in (*SECRETS, phone, taken.id) if x in caplog.text] == []
        with console.sessions() as s:
            address = s.scalars(select(Ndr.address_line1)).one()
        assert address not in str([e.detail for e in taken.events()])


# ---------------------------------------------------------------------------
# Feature 6. Settings per brand
# ---------------------------------------------------------------------------

BRANDS = [
    "The Souled Store",
    "Bombay Shaving Co",
    "boAt",
    "Lenskart Lite",
    "Sugar Cosmetics",
    "Snitch",
    "Wakefit",
    "Bewakoof",
    "Plum",
    "Mamaearth",
]


class TestBrandFiles:
    @pytest.fixture
    def write(self, tmp_path):
        folder = tmp_path / "brands"
        folder.mkdir()

        def one(content, name="plum.toml"):
            (folder / name).write_text(content, encoding="utf-8")
            return folder

        return one

    def test_the_files_we_ship_allow_everything(self):
        """The organisers' tests use these brands. A limit here would fail their cases."""
        from app.brands import load_brands

        brands = load_brands()
        assert len(list((ROOT / "config" / "brands").glob("*.toml"))) == len(BRANDS)
        for name in BRANDS:
            brand = brands.get(name)
            assert brand.name == name
            assert set(brand.languages) == {EN, HI, HINGLISH, TA}
            allowed = brand.allowed
            assert allowed.online_payment and allowed.address_change and allowed.returns

    def test_a_brand_without_a_file(self):
        from app.brands import load_brands

        brand = load_brands().get("A New Brand")
        assert set(brand.languages) == {EN, HI, HINGLISH, TA} and brand.allowed.returns

    @pytest.mark.parametrize(
        ("content", "named"),
        [
            ('languages = ["en"]', "brand"),
            ('brand = ""', "brand"),
            ('brand = "Plum"\nlanguages = []', "languages"),
            ('brand = "Plum"\nlanguages = ["en", "xx"]', "xx"),
            ('brand = "Plum"\nlanguages = ["en", "en"]', "languages"),
            ('brand = "Plum"\nlangauges = ["en"]', "langauges"),
            ('brand = "Plum"\n[allow]\nrefund = true', "refund"),
            ('brand = "Plum"\n[allow]\nreturn = "no"', "return"),
            ('brand = "Plum"\n[wording.en]\nthankyou = "Hi"', "thankyou"),
            ('brand = "Plum"\n[wording.xx]\nthanks = "Hi"', "xx"),
            ('brand = "Plum"\n[wording.en]\nthanks = " "', "thanks"),
            ('brand = "Plum"\n[wording.en]\nsaved_booking = "Booked for {date}."', "saved_booking"),
            ('brand = "Plum"\n[wording.en]\nthanks = "Thanks, {customer}"', "thanks"),
            ('brand = "Plum', "plum.toml"),
        ],
    )
    def test_a_mistake_in_a_file_stops_the_start(self, make, write, content, named):
        from app.brands import BrandFileError

        with pytest.raises(BrandFileError) as error:
            make(brands_folder=write(content))
        assert named in str(error.value) and "plum.toml" in str(error.value)

    def test_two_files_for_one_brand(self, make, write):
        from app.brands import BrandFileError

        write('brand = "Plum"')
        with pytest.raises(BrandFileError):
            make(brands_folder=write('brand = "plum"', "plum_2.toml"))

    def test_a_missing_folder(self, make, tmp_path):
        from app.brands import BrandFileError

        with pytest.raises(BrandFileError):
            make(brands_folder=tmp_path / "nothing")

    def test_the_container_has_the_files(self):
        assert re.search(r"^COPY .*\bconfig\b", (ROOT / "Dockerfile").read_text(encoding="utf-8"), re.MULTILINE)


class TestBrandRules:
    @pytest.fixture
    def plum(self, make, tmp_path):
        """Builds the app with one brand file, for Plum."""
        folder = tmp_path / "brands"
        folder.mkdir()

        def one(content, **settings):
            (folder / "plum.toml").write_text(f'brand = "Plum"\n{content}', encoding="utf-8")
            return make(brands_folder=folder, **settings)

        return one

    def test_a_brands_own_sentence(self, plum):
        desk = plum('[wording.en]\nthanks = "You are welcome! Team Plum"')
        chat = open_chat(desk)
        assert "You are welcome! Team Plum" in chat.say("thanks", intent="thanks")
        other = open_chat(desk, brand="boAt")
        assert "Team Plum" not in other.say("thanks", intent="thanks")
        hindi = open_chat(desk, preferred_language="hi")
        assert "Team Plum" not in "".join(hindi.opening)

    def test_the_fields_are_filled_in(self, plum):
        desk = plum('[wording.en]\nsaved_booking = "Plum comes on {date} in the {slot}!"')
        chat = open_chat(desk)
        ask_for_tomorrow(chat)
        assert chat.say("Yes, correct") == "Plum comes on Wednesday, 23 December in the evening!"

    def test_also_in_the_first_message_and_the_reminder(self, plum):
        desk = plum(
            '[wording.en]\nopening_not_reachable = "{brand} here, until {last_day}!"\nreminder = "{brand} waits!"'
        )
        chat = open_chat(desk)
        assert chat.opening == ["Plum here, until Friday, 25 December!"]
        minutes(desk, 60)
        follow_up(desk)
        assert chat.messages("bot")[-1].text.startswith("Plum waits!")

    def test_also_for_the_desks_sentence(self, plum):
        desk = plum('[wording.en]\nsaved_booking = "Plum comes on {date} in the {slot}!"')
        chat = take(desk, open_chat(desk))
        saved = desk.engine.save_by_hand(chat.row.id, WriteAction.REATTEMPT, FRIDAY)
        assert saved.suggestion == "Plum comes on Friday, 25 December in the morning!"

    def test_a_missing_language_uses_the_first(self, plum):
        desk = plum('languages = ["hi", "en"]')
        tamil = open_chat(desk, preferred_language="ta")
        assert tamil.row.language == "hi"
        tamil.say("நாளை மாலை வாருங்கள்", **TOMORROW_EVENING | {"language": "ta"})
        assert tamil.row.language == "hi"
        tamil.say("Please come tomorrow evening", **TOMORROW_EVENING)
        assert tamil.row.language == "en"
        assert open_chat(desk, brand="boAt", preferred_language="ta").row.language == "ta"

    @pytest.mark.parametrize(
        ("limit", "words", "meaning"),
        [
            ("online_payment", "Can I pay online?", {"intent": "pay_online"}),
            ("address_change", "I have moved", {"intent": "change_address"}),
            ("address_change", NEW_ADDRESS, {}),
            ("return", "I don't want it", {"intent": "refuse_order"}),
        ],
    )
    def test_what_a_brand_does_not_allow_goes_to_the_desk(self, plum, limit, words, meaning):
        desk = plum(f"[allow]\n{limit} = false")
        chat = open_chat(desk)
        chat.say(words, **meaning)
        assert (chat.step, chat.keys) == (Step.WITH_DESK, ["to_desk"])
        detail = [e.detail for e in chat.events() if e.event == "HANDED_TO_DESK"]
        assert len(detail) == 1 and "not allowed" in detail[0] and "Green Park" not in detail[0]
        assert chat.writes() == []
        other = open_chat(desk, brand="boAt")
        other.say(words, **meaning)
        assert other.step is not Step.WITH_DESK

    @pytest.mark.parametrize(
        ("limit", "reason", "usual"),
        [
            ("online_payment", "COD_NOT_READY", "opening_no_cash"),
            ("address_change", "ADDRESS_ISSUE", "opening_address"),
            ("return", "CUSTOMER_REFUSED", "opening_refused"),
        ],
    )
    def test_it_is_not_offered(self, plum, limit, reason, usual):
        desk = plum(f"[allow]\n{limit} = false")
        chat = open_chat(desk, reason_code=reason)
        assert chat.keys == ["opening_other"] and chat.row.asked_for is None
        assert open_chat(desk, reason_code=reason, brand="boAt").keys == [usual]
        minutes(desk, 60)
        follow_up(desk)
        assert chat.keys == ["reminder", "ask_day_and_slot"]

    def test_not_offered_after_an_unclear_message(self, plum):
        chat = open_chat(plum("[allow]\nreturn = false"))
        chat.say("asdf", intent="unclear")
        assert chat.keys == ["unclear", "ask_day_and_slot"]

    def test_deliveries_and_stop_always_work(self, plum):
        desk = plum("[allow]\nonline_payment = false\naddress_change = false\nreturn = false")
        book(open_chat(desk))
        chat = open_chat(desk)
        chat.say("STOP")
        assert chat.shipment["opted_out"] is True

    def test_the_desk_is_not_limited(self, plum):
        """A person decides. The limits are for the bot."""
        desk = plum("[allow]\nreturn = false")
        chat = take(desk, open_chat(desk))
        assert desk.engine.save_by_hand(chat.row.id, WriteAction.RTO, {}).answer == "done"
