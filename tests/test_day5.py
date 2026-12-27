"""Day 5 test cases: the main address, the way to the customer's page, test chats and automatic chats.

These tests define what the first part of Day 5 must do. The design is in features/day5/plan.md.
Time is simulated. Nothing here calls the real TMS or the real AI. All names and addresses are invented.
"""

import logging
import re
from datetime import timedelta
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event, func, select

from app.db.models import AiCall, Conversation, Message, Ndr
from tests.fake_tms.server import FakeTms, Fault
from tests.test_day2 import PERSON, TOMORROW_EVENING, TUE, WED, FakeAi, FakeClock, at, build, open_chat

PASSWORD = "desk-password-நுழை"
CRON = {"Authorization": "Bearer test-cron-secret"}
TEST_CHATS = "/console/test-chats"
CHAT_PAGE = re.compile(r"/console/conversations/(\d+)")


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
    """Builds the whole app, with a browser that is logged in to the console."""
    built = []

    def one(**settings):
        desk = build(tms, ai, clock, tmp_path, **{"console_password": PASSWORD} | settings)
        http = TestClient(desk.app)
        if desk.app.state.settings.console_password is not None:
            http.post("/console/login", data={"password": PASSWORD}, follow_redirects=False)
        built.append(SimpleNamespace(**vars(desk), http=http))
        return built[-1]

    yield one
    for desk in built:
        desk.db.dispose()


@pytest.fixture
def console(make):
    return make()


@pytest.fixture
def stranger(console):
    """A second browser, without a login."""
    return TestClient(console.app)


def load(desk, account_id=None, **ndr):
    """One failed delivery that the scheduled work has already loaded, without a chat."""
    details = PERSON | {"reason_code": "CUSTOMER_NOT_REACHABLE", "brand": "Plum", "preferred_language": "en"} | ndr
    awb = desk.tms.add_ndr(**details)["awb"]
    assert desk.app.state.intake.ingest_awb(account_id or desk.app.state.account_id(), awb)
    return awb


def chats(desk):
    """Every chat there is, as (shipment number, chat), the oldest first."""
    with desk.sessions() as s:
        query = select(Ndr.awb, Conversation).join(Conversation, Conversation.ndr_pk == Ndr.id)
        return [(awb, chat) for awb, chat in s.execute(query.order_by(Conversation.id))]


def bot_messages(desk):
    with desk.sessions() as s:
        return list(s.scalars(select(Message.template).where(Message.sender == "bot").order_by(Message.id)))


def assert_private(answer):
    assert "no-store" in answer.headers["cache-control"]
    assert "default-src 'self'" in answer.headers["content-security-policy"]
    assert answer.headers["referrer-policy"] == "no-referrer"


# ---------------------------------------------------------------------------
# Feature 1. The main address, and the way to the customer's page
# ---------------------------------------------------------------------------


def customer_links(text):
    """The links to a customer's page, each as its whole tag."""
    return re.findall(r'<a\b[^>]*href="/chat/[^"]+"[^>]*>', text)


class TestMainAddress:
    def test_a_visitor_gets_the_login(self, stranger):
        answer = stranger.get("/")
        assert answer.status_code == 200
        assert answer.url.path == "/console/login"
        assert 'type="password"' in answer.text

    def test_someone_who_is_logged_in_gets_the_console(self, console):
        """The login cookie is only sent to /console, so / can't tell who is logged in."""
        answer = console.http.get("/")
        assert (answer.status_code, answer.url.path) == (200, "/console")

    def test_a_browser_does_not_keep_the_redirect(self, stranger):
        answer = stranger.get("/", follow_redirects=False)
        assert answer.status_code in (302, 303, 307)
        assert_private(answer)

    def test_without_a_console_it_is_our_page_not_found(self, make):
        answer = make(console_password=None).http.get("/")
        assert answer.status_code == 404
        assert "This page was not found." in answer.text

    @pytest.mark.parametrize("path", ["/nothing-here", "/chat", "/chat/no-such-chat"])
    def test_other_unknown_addresses_stay_unknown(self, stranger, path):
        assert stranger.get(path).status_code == 404


class TestCustomerPage:
    def test_the_chats_page_leads_to_it(self, console, stranger):
        chat = open_chat(console)
        (link,) = customer_links(console.http.get(f"/console/conversations/{chat.row.id}").text)
        assert f'href="/chat/{chat.id}"' in link
        page = stranger.get(f"/chat/{chat.id}")
        assert page.status_code == 200 and "Plum" in page.text

    def test_it_opens_in_a_new_tab(self, console):
        """The console stays open next to it, and the new page has no hold on the console."""
        chat = open_chat(console)
        (link,) = customer_links(console.http.get(f"/console/conversations/{chat.row.id}").text)
        assert 'target="_blank"' in link and "noopener" in link

    def test_the_page_says_who_is_writing(self, console):
        """Whoever writes there writes as the customer. The desk must know that."""
        chat = open_chat(console)
        text = console.http.get(f"/console/conversations/{chat.row.id}").text
        assert re.search(r"counts? as the customer", text)

    def test_also_during_a_takeover_and_after_a_refusal(self, console):
        chat = open_chat(console)
        url = f"/console/conversations/{chat.row.id}"
        console.http.post(f"{url}/takeover")
        refused = console.http.post(f"{url}/messages", data={"text": " "})
        assert refused.status_code == 409
        assert len(customer_links(console.http.get(url).text)) == len(customer_links(refused.text)) == 1

    def test_never_in_the_list(self, console):
        chat = open_chat(console)
        for path in ("/console", "/console/rows", "/console/metrics"):
            text = console.http.get(path).text
            assert chat.id not in text and customer_links(text) == []

    def test_only_when_the_test_hooks_are_on(self, make):
        """In real use nobody on the desk may write as the customer."""
        desk = make(eval_hooks_enabled=False)
        chat = open_chat(desk)
        for end in ("", "/live"):
            answer = desk.http.get(f"/console/conversations/{chat.row.id}{end}")
            assert answer.status_code == 200
            assert chat.id not in answer.text and "/chat/" not in answer.text

    def test_not_without_a_login(self, console, stranger):
        chat = open_chat(console)
        answer = stranger.get(f"/console/conversations/{chat.row.id}")
        assert answer.url.path == "/console/login" and chat.id not in answer.text


# ---------------------------------------------------------------------------
# Feature 2. Starting a test chat from the console
# ---------------------------------------------------------------------------


def start(desk, browser=None, **fields):
    return (browser or desk.http).post(TEST_CHATS, data=fields, follow_redirects=False)


def started(desk, answer):
    """The shipment number and the chat that a press led to."""
    assert answer.status_code == 303, answer.text
    number = int(CHAT_PAGE.fullmatch(answer.headers["location"])[1])
    return next((awb, chat) for awb, chat in chats(desk) if chat.id == number)


def said(answer):
    return re.findall(r'data-answer="(\w+)"', answer.text)


def the_form(text):
    """The part of the console page that starts a test chat."""
    return re.search(rf'<form[^>]*action="{TEST_CHATS}".*?</form>', text, re.S)


def offered(form, name):
    select_tag = re.search(rf'<select[^>]*name="{name}".*?</select>', form, re.S)[0]
    return set(re.findall(r'<option value="([^"]*)"', select_tag))


class TestTestChats:
    def test_one_press_starts_a_chat(self, console):
        awb = load(console, reason_code="ADDRESS_ISSUE")
        answer = start(console, reason="ADDRESS_ISSUE", language="en")
        found, chat = started(console, answer)
        assert (found, chat.step, chat.control) == (awb, "waiting", "bot")
        assert bot_messages(console) == ["opening_address"]
        assert_private(answer)

    def test_the_whole_way_for_a_judge(self, console, stranger):
        """Press the button, open the customer's page, write as the customer, and see the booking in the console."""
        awb = load(console)
        page = console.http.post(TEST_CHATS, data={})
        assert page.status_code == 200 and awb in page.text
        (link,) = customer_links(page.text)
        address = re.search(r'href="([^"]+)"', link)[1]
        console.ai.will_answer(**TOMORROW_EVENING)
        stranger.post(f"{address}/messages", data={"text": "Please come tomorrow evening"})
        stranger.post(f"{address}/messages", data={"text": "Yes, correct"})
        assert console.tms.bookings(awb) == ["2026-12-23 evening"]
        assert 'data-status="booked"' in console.http.get("/console/rows").text

    def test_nothing_is_written_to_the_tms(self, console):
        load(console)
        console.tms.requests.clear()
        started(console, start(console))
        assert {r.method for r in console.tms.requests} == {"GET"}
        with console.sessions() as s:
            assert s.scalar(select(func.count()).select_from(AiCall)) == 0

    @pytest.mark.parametrize("reason", ["ADDRESS_ISSUE", "COD_NOT_READY", "CUSTOMER_REFUSED"])
    @pytest.mark.parametrize("language", ["en", "hi", "ta"])
    def test_the_choice_counts(self, console, reason, language):
        awbs = {
            (r, lang): load(console, reason_code=r, preferred_language=lang)
            for r in ("ADDRESS_ISSUE", "COD_NOT_READY", "CUSTOMER_REFUSED")
            for lang in ("en", "hi", "ta")
        }
        found, chat = started(console, start(console, reason=reason, language=language))
        assert (found, chat.language) == (awbs[reason, language], language)

    def test_without_a_choice_the_newest_failure_comes_first(self, console):
        now = console.clock.now()
        awbs = {age: load(console, attempted_at=(now - timedelta(days=age)).isoformat()) for age in (3, 1, 5, 2)}
        order = [started(console, start(console, reason="", language=""))[0] for _ in awbs]
        assert order == [awbs[age] for age in (1, 2, 3, 5)]

    def test_a_customer_without_a_language(self, console):
        awb = load(console, preferred_language=None)
        assert said(start(console, language="hi")) == ["none_left"]
        assert started(console, start(console))[0] == awb

    def test_a_shipment_with_a_chat_is_left_alone(self, console):
        chat = open_chat(console)
        assert said(start(console)) == ["none_left"]
        assert [c.public_id for _, c in chats(console)] == [chat.id]
        assert chat.row.replaced_at is None

    @pytest.mark.parametrize("how", ["confirm_rto", "opt_out"])
    def test_one_that_changed_in_the_tms_is_passed_over(self, console, how):
        now = console.clock.now()
        good = load(console, attempted_at=(now - timedelta(hours=2)).isoformat())
        changed = load(console, attempted_at=(now - timedelta(hours=1)).isoformat())
        client = console.app.state.client_for(console.app.state.account_id())
        details = {"reason": "by hand"} if how == "confirm_rto" else {}
        getattr(client, how)(changed, idempotency_key="by-hand", **details)
        assert started(console, start(console))[0] == good
        assert len(bot_messages(console)) == 1

    def test_a_customer_who_said_stop_is_passed_over(self, console):
        chat = open_chat(console)
        chat.say("STOP")
        phone = chat.shipment["customer"]["phone"]
        load(console, customer={"name": "Zubeida Q", "phone": phone, "preferred_language": "en"})
        assert said(start(console)) == ["none_left"]
        assert bot_messages(console) == ["opening_not_reachable", "opted_out"]

    def test_many_that_changed_do_not_hide_a_good_one(self, console):
        now = console.clock.now()
        good = load(console, attempted_at=(now - timedelta(days=2)).isoformat())
        client = console.app.state.client_for(console.app.state.account_id())
        for n in range(8):
            client.confirm_rto(load(console), idempotency_key=f"by-hand-{n}", reason="by hand")
        console.clock.sleep(120)
        for _ in range(4):
            answer = start(console)
            if answer.status_code == 303:
                break
            console.clock.sleep(60)
        assert started(console, answer)[0] == good

    def test_only_our_own_tms_key(self, console):
        """The organisers' shipments are theirs. Their chats start through the hook."""
        console.tms.extra_keys.add("another-key")
        load(console, account_id=console.app.state.account_for("another-key"))
        assert said(start(console)) == ["none_left"]
        assert chats(console) == []

    def test_none_left(self, console):
        load(console, reason_code="ADDRESS_ISSUE", preferred_language="ta")
        answer = start(console, reason="COD_NOT_READY", language="ta")
        assert (answer.status_code, said(answer)) == (409, ["none_left"])
        assert the_form(answer.text)
        assert chats(console) == []
        assert_private(answer)

    @pytest.mark.parametrize("fault", [Fault.CONNECT_ERROR, Fault.LOST_RESPONSE, Fault.ERROR_BEFORE])
    def test_the_tms_is_down(self, console, fault):
        load(console)
        console.tms.fail_next(fault, times=1000)
        began = console.clock.now()
        answer = start(console)
        assert (answer.status_code, said(answer)) == (409, ["tms_down"])
        assert console.clock.now() - began <= timedelta(seconds=45)
        assert chats(console) == []
        console.tms.clear_faults()
        console.clock.sleep(60)
        started(console, start(console))

    def test_two_presses_give_two_shipments(self, console):
        awbs = {load(console), load(console)}
        assert {started(console, start(console))[0] for _ in range(2)} == awbs
        assert said(start(console)) == ["none_left"]

    @pytest.mark.parametrize("number", range(1, 9))
    def test_two_judges_at_the_same_moment(self, console, number):
        """Each gets a shipment of their own. Nobody's chat is replaced by the other's."""
        for _ in range(2):
            load(console)
        left, answers = [number], []

        def finished(*_):
            left[0] -= 1
            if left[0] == 0:
                answers.append(start(console))

        engine = console.app.state.sessions.kw["bind"]
        event.listen(engine, "checkin", finished)
        try:
            answers.append(start(console))
        finally:
            event.remove(engine, "checkin", finished)
        if len(answers) == 1:
            answers.append(start(console))
        assert len({started(console, answer)[0] for answer in answers}) == 2
        assert [chat.replaced_at for _, chat in chats(console)] == [None, None]

    def test_automatic_chats_do_not_start_it_again(self, make):
        desk = make(auto_start_hours=24)
        load(desk)
        started(desk, start(desk))
        assert desk.engine.start_due(desk.app.state.account_id(), desk.clock.now() + timedelta(seconds=30)) == 0
        assert len(chats(desk)) == 1

    def test_also_at_night(self, console):
        """A person asked for it, as with the eval hooks. Only chats that start by themselves wait."""
        console.clock.sleep((at(TUE, 23) - console.clock.now()).total_seconds())
        console.http.post("/console/login", data={"password": PASSWORD})
        load(console)
        started(console, start(console))

    def test_only_when_the_test_hooks_are_on(self, make):
        desk = make(eval_hooks_enabled=False)
        load(desk)
        page = desk.http.get("/console")
        assert page.status_code == 200 and TEST_CHATS not in page.text
        assert start(desk).status_code == 404
        assert chats(desk) == []

    def test_needs_a_login(self, console, stranger):
        load(console)
        answer = start(console, stranger)
        assert (answer.status_code, answer.headers["location"]) == (303, "/console/login")
        assert chats(console) == []

    def test_a_link_can_not_start_one(self, console):
        load(console)
        assert console.http.get(TEST_CHATS).status_code in (404, 405)
        assert chats(console) == []

    @pytest.mark.parametrize("value", ["\x00", "x" * 5000, "<script>alert(1)</script>", "' OR 1=1 --", "🙂"])
    @pytest.mark.parametrize("field", ["reason", "language"])
    def test_strange_values(self, console, field, value):
        load(console)
        answer = start(console, **{field: value})
        assert answer.status_code in (303, 409)
        assert "<script>alert" not in answer.text

    def test_the_form_offers_what_exists(self, console):
        for reason in ("ADDRESS_ISSUE", "COD_NOT_READY"):
            load(console, reason_code=reason)
        form = the_form(console.http.get("/console").text)[0]
        assert 'method="post"' in form
        assert offered(form, "reason") == {"", "ADDRESS_ISSUE", "COD_NOT_READY"}
        assert offered(form, "language") == {"", "en", "hi", "ta"}

    def test_the_form_is_outside_the_parts_that_reload(self, console):
        """Otherwise a choice would jump back every 5 seconds."""
        load(console)
        for path in ("/console/rows", "/console/metrics"):
            assert TEST_CHATS not in console.http.get(path).text

    def test_the_filters_still_work(self, console):
        chat = open_chat(console, brand="Plum")
        open_chat(console, brand="boAt")
        text = console.http.get("/console?brand=Plum").text
        assert re.findall(r'data-chat="(\d+)"', text) == [str(chat.row.id)]
        assert len(re.findall(r'<form[^>]*method="get"', text)) == 1

    def test_logs_hold_no_personal_details(self, console, caplog):
        caplog.set_level(logging.DEBUG)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        awb = load(console)
        console.tms.fail_next(Fault.CONNECT_ERROR, times=1000)
        start(console)
        console.tms.clear_faults()
        console.clock.sleep(60)
        _, chat = started(console, start(console))
        phone = console.tms.shipments[awb]["customer"]["phone"]
        assert [x for x in ("Zubeida", "Lotus Gali", phone, chat.public_id) if x in caplog.text] == []


# ---------------------------------------------------------------------------
# Feature 3. Switching on automatic chats. No new code: these guard what the switch relies on
# ---------------------------------------------------------------------------


def run_job(desk):
    answer = desk.http.post("/api/cron/tick", headers=CRON)
    assert answer.status_code == 200


class TestAutomaticChats:
    @pytest.fixture
    def auto(self, make):
        return make(auto_start_hours=24)

    def test_everyone_is_reached_within_thirty_minutes(self, auto):
        """The brief's promise, with the job every 5 minutes and a failed delivery every 6."""
        auto.clock.sleep((at(WED, 9) - auto.clock.now()).total_seconds())
        failed = {}
        for minute in range(0, 120, 5):
            if minute < 90:
                for _ in range(1 if minute % 30 else 2):
                    awb = auto.tms.add_ndr(**PERSON)["awb"]
                    failed[awb] = auto.clock.now()
            run_job(auto)
            auto.clock.sleep((at(WED, 9) + timedelta(minutes=minute + 5) - auto.clock.now()).total_seconds())
        reached = {awb: chat.started_at for awb, chat in chats(auto)}
        assert set(reached) == set(failed) and len(failed) > 15
        assert max(reached[awb] - failed[awb] for awb in failed) <= timedelta(minutes=30)

    def test_the_old_ones_in_the_sandbox_get_nothing(self, auto):
        """Switching it on must not write to the customers whose deliveries failed days ago."""
        for n in range(60):
            days = 1 + n % 5
            when = auto.clock.now() - timedelta(days=days, minutes=n + 1)
            auto.tms.add_ndr(**PERSON, attempted_at=when.isoformat())
        new = auto.tms.add_ndr(**PERSON)["awb"]
        for _ in range(3):
            run_job(auto)
            auto.clock.sleep(300)
        with auto.sessions() as s:
            assert s.scalar(select(func.count()).select_from(Ndr)) == 61
        assert [awb for awb, _ in chats(auto)] == [new]

    def test_a_night_waits_until_nine(self, auto):
        auto.clock.sleep((at(TUE, 22) - auto.clock.now()).total_seconds())
        awb = auto.tms.add_ndr(**PERSON)["awb"]
        run_job(auto)
        assert chats(auto) == []
        auto.clock.sleep((at(WED, 9) - auto.clock.now()).total_seconds())
        run_job(auto)
        assert [found for found, _ in chats(auto)] == [awb]
