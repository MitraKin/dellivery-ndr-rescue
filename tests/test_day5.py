"""Day 5 test cases: the main address, the way to the customer's page, test chats, automatic chats, masking places,
a customer who can't give a part of the address, and the deliveries that nobody has contacted yet.

These tests define what Day 5 must do. The designs are in features/day5: plan.md, 04-masking-places.md,
05-no-house-number.md and 06-not-contacted.md.
Time is simulated. Nothing here calls the real TMS or the real AI. All names and addresses are invented.
"""

import logging
import re
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event, func, select

from app.agent.address import AddressParts
from app.agent.decide import Reading
from app.agent.types import Ask, RescueRequest, Step
from app.db.models import AiCall, Conversation, Message, Ndr
from app.llm.masking import MaskedText, mask
from app.llm.schemas import DayWord, Intent
from tests.fake_tms.server import FakeTms, Fault
from tests.test_day2 import (
    EVENING,
    KNOWN,
    PERSON,
    SAVED_ADDRESS,
    TOMORROW_EVENING,
    TUE,
    WED,
    FakeAi,
    FakeClock,
    at,
    build,
    decided,
    heard,
    keys,
    open_chat,
    sample_turns,
    state,
)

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


# ---------------------------------------------------------------------------
# Feature 4. An address without a house number never reaches the AI
# ---------------------------------------------------------------------------

# A message about a place, and the words in it that must not reach the AI.
PLACES = [
    ("mera ghar shanti niwas ke paas hai, andheri west", ["shanti", "andheri"]),
    ("send it to my brother in andheri east", ["andheri"]),
    ("shanti apartments ke paas aana", ["shanti"]),
    ("SHANTI NIWAS KE PAAS AANA", ["SHANTI"]),
    ("new address: krishna kunj, lokhandwala complex, near the lake", ["krishna", "lokhandwala", "lake"]),
    ("I stay opposite rose garden", ["rose", "garden"]),
    ("deliver behind saraswati mandir", ["saraswati", "mandir"]),
    ("12/4 rose marg", ["rose"]),
    ("ramnagar mein hoon", ["ramnagar"]),
    ("SBI ATM ke paas hoon", ["SBI"]),
    ("hamare samne rose mall hai", ["rose"]),
    ("शांति निवास के पास आना", ["शांति"]),
    ("मेरा नया पता कृष्णा कुंज, लोखंडवाला है", ["कृष्णा", "लोखंडवाला"]),
    ("हनुमान मंदिर के सामने आइए", ["हनुमान"]),
    ("हमारे सामने लोटस मॉल है", ["लोटस"]),
    ("சாந்தி இல்லம், அண்ணா நகர் மேற்கு", ["சாந்தி"]),
    ("முருகன் கோவில் அருகில் வாங்க", ["முருகன்"]),
]
# An answer to "please send your house number and street", without any word that shows it is a place.
BARE_PLACES = [
    ("lokhandwala, andheri", ["lokhandwala", "andheri"]),
    ("Prestige Whitefield", ["Prestige", "Whitefield"]),
    ("जुहू तारा", ["जुहू", "तारा"]),
    ("மயிலாப்பூர்", ["மயிலாப்பூர்"]),
]
# Messages with a word that can belong to a place, but without one.
NOT_PLACES = [
    "ghar pe nahi tha, kal aana",
    "mere paas credit card nahi hai",
    "flat pe koi nahi tha",
    "kal building ke gate pe milo",
    "address sahi hai, kal bhej do",
    "I live alone and work late, come on sunday",
    "next friday evening",
    "मेरे पास क्रेडिट कार्ड नहीं है",
    "दरवाज़ा बंद था क्या?",
    "பக்கத்து வீட்டில் கொடுங்க",
]
# What a customer may want instead, when we have asked for the address.
OTHER_WISHES = [
    "I don't want this order any more",
    "cancel kar do",
    "paise kam karo to lunga",
    "online payment karna hai",
    "kal shaam ko aana",
    "come on 24 december",
    "come on 24th december",
    "नहीं चाहिए, वापस ले जाओ",
    "ஆர்டர் வேண்டாம், ரத்து செய்யுங்கள்",
]
MOVES = {"intent": "change_address"}


def asked_for_address():
    """What masking is told when our last question was about the address."""
    return replace(KNOWN, address_expected=True)


def got_through(secrets, sent):
    return [secret for secret in secrets if secret.casefold() in sent.casefold()]


def sent_to_ai(desk):
    return "\n".join(request.said for request in desk.ai.requests)


class TestMaskingPlaces:
    @pytest.mark.parametrize(("text", "secrets"), PLACES)
    def test_a_place_is_hidden(self, text, secrets):
        masked = mask(text, KNOWN)
        assert masked is None or got_through(secrets, masked.text) == []

    @pytest.mark.parametrize(("text", "secrets"), BARE_PLACES)
    def test_an_answer_to_our_question_is_hidden(self, text, secrets):
        masked = mask(text, asked_for_address())
        assert masked is None or got_through(secrets, masked.text) == []

    @pytest.mark.parametrize(
        ("text", "secret", "kept"),
        [
            ("shanti niwas ke paas hoon, kal shaam ko aana", "shanti", "kal shaam ko aana"),
            ("I stay opposite rose garden, come tomorrow at 5 pm", "rose", "come tomorrow at 5 pm"),
            ("शांति निवास के पास हूँ, कल शाम को आना", "शांति", "कल शाम को आना"),
            ("முருகன் கோவில் அருகில், நாளை மாலை வாங்க", "முருகன்", "நாளை மாலை வாங்க"),
        ],
    )
    def test_the_rest_of_the_message_still_reaches_the_ai(self, text, secret, kept):
        """Refusing the whole message would lose the day the customer gave."""
        masked = mask(text, KNOWN)
        assert secret not in masked.text
        assert "[ADDRESS]" in masked.text and masked.text.endswith(kept)

    @pytest.mark.parametrize(
        ("text", "secrets", "kept"),
        [
            ("Shanti Niwas ke paas hoon, call 1200000456", ["shanti", "1200000456"], "ke paas hoon"),
            ("zubeida, rose villa ke paas aana", ["zubeida", "rose"], "ke paas aana"),
        ],
    )
    def test_the_other_details_are_still_hidden(self, text, secrets, kept):
        masked = mask(text, KNOWN)
        assert got_through(secrets, masked.text) == []
        assert kept in masked.text

    def test_a_house_number_is_not_mistaken_for_a_time(self):
        masked = mask("krishna kunj 14, kal 5 baje aana", KNOWN)
        assert "14" not in masked.text and masked.text.endswith("kal 5 baje aana")

    @pytest.mark.parametrize("text", NOT_PLACES)
    def test_a_message_without_a_place_is_not_changed(self, text):
        assert mask(text, KNOWN) == MaskedText(text)

    @pytest.mark.parametrize("text", OTHER_WISHES)
    def test_another_wish_is_heard_when_we_asked_for_the_address(self, text):
        assert mask(text, asked_for_address()) == MaskedText(text)

    def test_the_samples_are_heard_when_we_asked_for_the_address(self):
        for text, sample in sample_turns().items():
            if sample["gold"]["action"] != "address_update" and sample["reason_code"] == "ADDRESS_ISSUE":
                assert mask(text, asked_for_address()) == MaskedText(text), text


class TestPlacesInAChat:
    """The same through the whole app: what really goes out to the AI, and what the customer hears."""

    @pytest.mark.parametrize(("text", "secrets"), [*PLACES, *BARE_PLACES])
    def test_nothing_goes_out_after_we_asked_for_the_address(self, console, text, secrets):
        chat = open_chat(console, reason_code="ADDRESS_ISSUE")
        chat.say(text, **MOVES)
        assert got_through(secrets, sent_to_ai(console)) == []

    @pytest.mark.parametrize(("text", "secrets"), PLACES)
    def test_nothing_goes_out_when_we_asked_for_something_else(self, console, text, secrets):
        chat = open_chat(console)
        chat.say(text, **MOVES)
        assert got_through(secrets, sent_to_ai(console)) == []

    def test_a_new_place_when_we_asked_whether_the_address_is_correct(self, console):
        """No part is asked for here, but the customer is about to correct the address."""
        chat = open_chat(console, reason_code="ADDRESS_ISSUE")
        chat.say("Flat 9, Rose Villa, near City Mall, 400050")
        assert chat.keys == ["confirm_address", "confirm_question"]
        chat.say("lokhandwala hai", intent="change_address")
        assert got_through(["lokhandwala"], sent_to_ai(console)) == []

    def test_the_customer_is_asked_for_the_missing_part_and_can_finish(self, console):
        chat = open_chat(console, reason_code="ADDRESS_ISSUE")
        chat.say("shanti niwas, andheri west", **MOVES)
        assert chat.keys == ["ask_line1"]
        assert chat.writes() == []
        chat.say("Flat 9, Shanti Niwas, near City Mall, 400050")
        chat.say("yes")
        assert chat.writes() == ["address"]

    def test_a_place_without_a_clear_wish_does_not_go_to_the_desk(self, console):
        chat = open_chat(console, reason_code="ADDRESS_ISSUE")
        for text in ("lokhandwala, andheri", "krishna kunj"):
            chat.say(text)
        assert ["to_desk"] not in chat.all_keys()

    def test_a_day_given_with_a_place_is_kept(self, console):
        chat = open_chat(console)
        chat.say("shanti niwas ke paas hoon, kal shaam ko aana", **TOMORROW_EVENING)
        assert chat.keys == ["confirm_booking", "confirm_question"]
        chat.say("haan")
        assert chat.bookings == [f"{WED} evening"]

    def test_an_answer_about_the_day_keeps_its_words_after_an_address(self, console):
        """Once we ask for a day, the reply is no longer read as an address."""
        chat = open_chat(console, reason_code="ADDRESS_ISSUE")
        chat.say("Flat 9, Rose Villa, near City Mall, 400050")
        chat.say("yes")
        chat.say("jab cousin aayega tab", intent="unclear")
        assert console.ai.requests[-1].said == "jab cousin aayega tab"

    def test_the_logs_hold_no_place(self, console, caplog):
        caplog.set_level(logging.DEBUG)
        for text, _ in PLACES[:6]:
            open_chat(console, reason_code="ADDRESS_ISSUE").say(text)
        assert caplog.text
        assert got_through(["shanti", "andheri", "lokhandwala", "rose garden"], caplog.text) == []


# ---------------------------------------------------------------------------
# Feature 5. A customer who can't give a part of the address
# ---------------------------------------------------------------------------

NO_ANSWER_REASON = "address question not answered twice in a row"
# Two ways to talk about the address without giving a part of it.
NO_PART = [heard(Intent.CHANGE_ADDRESS), Reading(address_unclear=True)]
ASKED = {Ask.LINE1: "ask_line1", Ask.LANDMARK: "ask_landmark", Ask.PINCODE: "ask_pincode", Ask.CITY: "ask_city"}

# (a first message, then two replies without a house number). The first message only starts the question.
STUCK_CHATS = {
    "en": ("my address is wrong", "Shanti Niwas", "there is no house number"),
    "hinglish": ("mera address galat hai", "Shanti Niwas", "ghar ka number nahi hai"),
    "hi": ("पता गलत है", "शांति निवास", "मकान नंबर नहीं है"),
    "ta": ("முகவரி தவறு", "சாந்தி நிவாஸ்", "வீட்டு எண் இல்லை"),
}


def asking(part, unclear_count=0):
    """The state after we asked for this part. The other parts are already there."""
    request = RescueRequest(address_wanted=True, **SAVED_ADDRESS | {part.value: None})
    return state(Step.COLLECTING, request, asked_for=part, unclear_count=unclear_count)


def asking_for_everything(unclear_count=0):
    """The state after we asked for the house and street, with nothing given yet."""
    request = RescueRequest(address_wanted=True)
    return state(Step.COLLECTING, request, asked_for=Ask.LINE1, unclear_count=unclear_count)


class TestNoAnswerToAnAddressQuestion:
    """The same address question twice without an answer: the desk takes over."""

    @pytest.mark.parametrize("reading", NO_PART, ids=["ai", "not sent to the ai"])
    @pytest.mark.parametrize("part", ASKED)
    def test_asked_once_more_and_then_the_desk(self, part, reading):
        first = decided(asking(part), reading)
        assert (keys(first), first.state.asked_for, first.desk_reason) == ([ASKED[part]], part, None)
        second = decided(first.state, reading)
        assert (keys(second), second.state.step) == (["to_desk"], Step.WITH_DESK)
        assert (second.desk_reason, second.saves) == (NO_ANSWER_REASON, ())

    @pytest.mark.parametrize(
        "reading",
        [
            Reading(address=AddressParts(landmark="City Mall")),
            Reading(address=AddressParts(pincode="400050"), pincode_ok=True),
            heard(Intent.CHANGE_ADDRESS, day=DayWord.TOMORROW),
            heard(Intent.CHANGE_ADDRESS, slot=EVENING),
        ],
        ids=["landmark", "pincode", "day", "slot"],
    )
    def test_anything_new_gives_two_more_tries(self, reading):
        found = decided(asking_for_everything(unclear_count=1), reading)
        assert (keys(found), found.state.unclear_count) == (["ask_line1"], 0)
        again = decided(found.state, NO_PART[0])
        assert keys(again) == ["ask_line1"]
        assert keys(decided(again.state, NO_PART[0])) == ["to_desk"]

    def test_the_part_we_asked_for_leads_to_the_next_question(self):
        found = decided(
            asking_for_everything(unclear_count=1), Reading(address=AddressParts(line1="Flat 4, Rose Lane"))
        )
        assert (keys(found), found.state.unclear_count) == (["ask_landmark"], 0)

    @pytest.mark.parametrize("readings", [[heard(Intent.UNCLEAR), NO_PART[0]], [NO_PART[0], heard(Intent.UNCLEAR)]])
    def test_an_unclear_reply_counts_too(self, readings):
        first = decided(asking_for_everything(), readings[0])
        assert keys(first)[-1] == "ask_line1"
        assert keys(decided(first.state, readings[1])) == ["to_desk"]

    @pytest.mark.parametrize("before", [state(), state(Step.COLLECTING, asked_for=Ask.DAY)], ids=["start", "day"])
    def test_our_first_address_question_is_not_a_try(self, before):
        found = decided(before, NO_PART[0])
        assert (keys(found), found.state.unclear_count) == (["ask_line1"], 0)

    def test_a_return_is_still_heard(self):
        found = decided(asking_for_everything(unclear_count=1), heard(Intent.REFUSE_ORDER))
        assert keys(found) == ["confirm_return", "confirm_question"]

    def test_a_question_about_the_day_is_not_counted(self):
        before = state(Step.COLLECTING, asked_for=Ask.DAY)
        for _ in range(3):
            found = decided(before, heard(Intent.RESCHEDULE))
            assert keys(found) == ["ask_day_and_slot"]
            before = found.state


class TestNoHouseNumberInAChat:
    """The same through the whole app."""

    @pytest.mark.parametrize("language", STUCK_CHATS)
    def test_the_desk_gets_the_chat(self, console, language):
        console.ai.meanings = {"": {"intent": "change_address", "language": language}}
        chat = open_chat(console, reason_code="ADDRESS_ISSUE", preferred_language=language)
        for text in STUCK_CHATS[language]:
            chat.say(text)
        assert chat.all_keys()[-3:] == [["ask_line1"], ["ask_line1"], ["to_desk"]]
        assert chat.writes() == []
        assert NO_ANSWER_REASON in console.http.get("/console/rows").text

    def test_a_pincode_the_customer_does_not_know(self, console):
        chat = open_chat(console, reason_code="ADDRESS_ISSUE")
        for text in ("Flat 4, Rose Lane, near City Mall, 40005", "I have to look", "I can't find it"):
            chat.say(text, intent="change_address")
        assert chat.keys == ["to_desk"]

    def test_the_number_sent_late_is_saved_without_the_desk(self, console):
        chat = open_chat(console, reason_code="ADDRESS_ISSUE")
        for text in ("my address is wrong", "Shanti Niwas"):
            chat.say(text, intent="change_address")
        chat.say("Flat 4, Shanti Niwas, near City Mall, 400050")
        chat.say("yes")
        assert chat.writes() == ["address"]
        assert ["to_desk"] not in chat.all_keys()

    def test_an_address_sent_in_pieces_is_saved_without_the_desk(self, console):
        chat = open_chat(console, reason_code="ADDRESS_ISSUE")
        console.ai.meanings = {"": {"intent": "change_address"}}
        for text in (
            "my address is wrong",
            "Shanti Niwas",
            "near City Mall",
            "Andheri side",
            "400050",
            "Flat 4, Rose Lane",
        ):
            chat.say(text)
        assert chat.keys == ["confirm_address", "confirm_question"]
        chat.say("yes")
        assert chat.writes() == ["address"]
        assert ["to_desk"] not in chat.all_keys()

    def test_a_chat_the_desk_gives_back_starts_a_new_count(self, console):
        console.ai.meanings = {"": {"intent": "change_address"}}
        chat = open_chat(console, reason_code="ADDRESS_ISSUE")
        for text in STUCK_CHATS["en"]:
            chat.say(text)
        assert chat.step is Step.WITH_DESK
        console.engine.take_over(chat.row.id)
        console.engine.hand_back(chat.row.id)
        chat.say("Shanti Niwas")
        chat.say("Shanti Niwas")
        assert chat.keys == ["ask_line1"]


# ---------------------------------------------------------------------------
# Feature 6. The deliveries that nobody has contacted yet
# ---------------------------------------------------------------------------

NEW = "?status=new"
NO_CHAT = {"not_needed", "night", "tms_down"}


def waiting(desk, query=""):
    """The tab as the page shows it: (database id, status) for each delivery, from the top."""
    answer = desk.http.get(f"/console/rows{NEW}{query}")
    assert answer.status_code == 200
    return [(int(a), b) for a, b in re.findall(r'data-delivery="(\d+)"\s+data-status="(\w+)"', answer.text)]


def waiting_count(desk, query=""):
    """The number on the tab, which every view of the console shows."""
    return int(re.search(r'data-view="new"\s+data-count="(\d+)"', desk.http.get(f"/console/rows{query}").text)[1])


def number_of(desk, awb):
    with desk.sessions() as s:
        return s.scalars(select(Ndr.id).where(Ndr.awb == awb)).one()


def see(desk, awb, browser=None):
    return (browser or desk.http).get(f"/console/deliveries/{number_of(desk, awb)}", follow_redirects=False)


def contact(desk, awb, browser=None):
    """Press "Start chat" on the page of this delivery."""
    path = f"/console/deliveries/{number_of(desk, awb)}/chat"
    return (browser or desk.http).post(path, follow_redirects=False)


def move_to(desk, moment):
    """Go to this time, and log in again, because a login ends after 12 hours."""
    desk.clock.sleep((moment - desk.clock.now()).total_seconds())
    desk.http.post("/console/login", data={"password": PASSWORD}, follow_redirects=False)


class TestNotContactedList:
    def test_shows_a_delivery_without_a_chat(self, console):
        awb = load(console, reason_code="ADDRESS_ISSUE", preferred_language="hi")
        assert waiting(console) == [(number_of(console, awb), "new")]
        text = console.http.get(f"/console{NEW}").text
        for words in (awb, "Zubeida Quadros", "Mumbai", "Plum", "Address issue", "Hindi", "Not contacted yet"):
            assert words in text, words
        assert f"/console/deliveries/{number_of(console, awb)}" in text

    def test_chats_and_deliveries_are_never_mixed(self, console):
        chat, awb = open_chat(console), load(console)
        assert waiting(console) == [(number_of(console, awb), "new")]
        assert "data-chat=" not in console.http.get(f"/console/rows{NEW}").text
        text = console.http.get("/console/rows").text
        assert re.findall(r'data-chat="(\d+)"', text) == [str(chat.row.id)]
        assert "data-delivery=" not in text and awb not in text

    def test_the_chat_tabs_count_chats_only(self, console):
        open_chat(console)
        load(console)
        load(console)
        for query in ("", NEW, "?status=waiting"):
            text = console.http.get(f"/console/rows{query}").text
            counts = dict(re.findall(r'data-tab="(\w+)"\s+data-count="(\d+)"', text))
            assert (counts["all"], counts["waiting"], waiting_count(console, query)) == ("1", "1", 2)

    def test_the_chosen_tab_is_marked(self, console):
        load(console)
        for query, view in (("", "all"), (NEW, "new"), ("?status=desk", "desk")):
            text = console.http.get(f"/console/rows{query}").text
            (chosen,) = [tag for tag in re.findall(r"<a [^>]*>", text) if 'aria-current="page"' in tag]
            assert f'data-tab="{view}"' in chosen or f'data-view="{view}"' in chosen

    def test_a_replaced_chat_still_counts_as_contacted(self, console):
        awb = open_chat(console).awb
        console.engine.start(console.app.state.account_id(), awb)
        assert waiting(console) == [] and waiting_count(console) == 0

    def test_a_finished_chat_counts_as_contacted(self, console):
        open_chat(console).say("STOP")
        assert waiting(console) == [] and waiting_count(console) == 0

    def test_no_phone_number(self, console):
        awb = load(console)
        phone = console.tms.shipments[awb]["customer"]["phone"]
        assert phone[-10:] not in console.http.get(f"/console{NEW}").text

    def test_the_newest_failure_first(self, console):
        now = console.clock.now()
        awbs = {age: load(console, attempted_at=(now - timedelta(days=age)).isoformat()) for age in (3, 1, 5, 2)}
        assert [n for n, _ in waiting(console)] == [number_of(console, awbs[age]) for age in (1, 2, 3, 5)]
        assert "5 d ago" in console.http.get(f"/console/rows{NEW}").text

    def test_a_failure_without_a_time_counts_from_when_we_got_it(self, console):
        now = console.clock.now()
        old, unknown = load(console, attempted_at=(now - timedelta(days=2)).isoformat()), load(console)
        with console.sessions.begin() as s:
            s.get(Ndr, number_of(console, unknown)).attempted_at = None
        assert [n for n, _ in waiting(console)] == [number_of(console, unknown), number_of(console, old)]
        assert see(console, unknown).status_code == 200

    @pytest.mark.parametrize(
        ("query", "expected"),
        [
            ("", {"plum", "boat", "both"}),
            ("&brand=Plum", {"plum", "both"}),
            ("&reason=COD_NOT_READY", {"boat", "both"}),
            ("&language=ta", {"plum"}),
            ("&brand=Plum&reason=COD_NOT_READY&language=en", {"both"}),
            ("&brand=Nobody", set()),
            ("&awb=NOPE", set()),
            ("&awb=%25", set()),
            ("&awb=_", set()),
        ],
    )
    def test_filters(self, console, query, expected):
        awbs = {
            "plum": load(console, brand="Plum", reason_code="ADDRESS_ISSUE", preferred_language="ta"),
            "boat": load(console, brand="boAt", reason_code="COD_NOT_READY", preferred_language="hi"),
            "both": load(console, brand="Plum", reason_code="COD_NOT_READY", preferred_language="en"),
        }
        assert {n for n, _ in waiting(console, query)} == {number_of(console, awbs[name]) for name in expected}
        # The number on the tab follows the filters in every view, so a search shows where a shipment is.
        assert waiting_count(console, NEW + query) == waiting_count(console, "?" + query[1:]) == len(expected)

    def test_find_a_shipment(self, console):
        awb, _ = load(console), load(console)
        for typed in (awb, awb.lower(), f"%20{awb}%20"):
            assert waiting(console, f"&awb={typed}") == [(number_of(console, awb), "new")]

    @pytest.mark.parametrize(
        ("preferred", "city", "language", "words"),
        [
            ("hi", "Chennai", "hi", "Hindi"),
            (None, "Chennai", "ta", "Tamil"),
            (None, "Coimbatore", "ta", "Tamil"),
            (None, "Mumbai", "en", "English"),
            ("fr", "Mumbai", "en", "English"),
        ],
    )
    def test_the_language_the_chat_will_start_in(self, console, preferred, city, language, words):
        awb = load(console, preferred_language=preferred, address=PERSON["address"] | {"city": city})
        assert waiting(console, f"&language={language}") == [(number_of(console, awb), "new")]
        assert waiting(console, "&language=hinglish") == []
        row = console.http.get(f"/console/rows{NEW}").text.split("data-delivery=")[1]
        assert f"<td>{words}</td>" in row
        assert f"<dd>{words}</dd>" in see(console, awb).text
        contact(console, awb)
        assert [chat.language for _, chat in chats(console)] == [language]

    def test_fifty_on_a_page(self, console):
        first = number_of(console, load(console))
        with console.sessions.begin() as s:
            row = s.get(Ndr, first)
            copy = {c.name: getattr(row, c.name) for c in Ndr.__table__.columns if c.name != "id"}
            s.add_all(Ndr(**copy | {"ndr_id": f"more-{n}", "awb": f"MORE{n}"}) for n in range(54))
        pages = [waiting(console), waiting(console, "&page=2"), waiting(console, "&page=3")]
        assert [len(page) for page in pages] == [50, 5, 0]
        assert len({n for page in pages for n, _ in page}) == waiting_count(console) == 55
        links = re.findall(r'href="(/console\?[^"]*page=2[^"]*)"', console.http.get(f"/console{NEW}").text)
        assert links and all("status=new" in link for link in links)

    def test_the_list_refreshes_itself_and_keeps_the_filters(self, console):
        load(console)
        text = console.http.get(f"/console{NEW}&brand=Plum").text
        address = re.search(r'hx-get="(/console/rows[^"]*)"', text)[1].replace("&amp;", "&")
        assert "status=new" in address and "brand=Plum" in address
        assert re.search(r'<input[^>]*name="status"[^>]*value="new"', text)

    def test_few_queries_however_many_deliveries(self, console):
        for _ in range(12):
            load(console)
        open_chat(console)
        engine = console.app.state.sessions.kw["bind"]
        for query in ("", NEW, f"{NEW}&brand=Plum&language=en"):
            seen = []

            def note(_conn, _cursor, statement, *_, seen=seen):
                seen.append(statement)

            event.listen(engine, "before_cursor_execute", note)
            try:
                console.http.get(f"/console/rows{query}")
            finally:
                event.remove(engine, "before_cursor_execute", note)
            assert 1 <= len([s for s in seen if s.lstrip().upper().startswith(("SELECT", "WITH"))]) <= 3

    @pytest.mark.parametrize("query", ["&page=0", "&page=x", "&page=99999999999999999999", "&awb=%00", "&brand=%00"])
    def test_a_strange_address_does_not_break_the_page(self, console, query):
        load(console)
        assert console.http.get(f"/console{NEW}{query}").status_code == 200

    def test_an_empty_tab(self, console):
        open_chat(console)
        assert waiting(console) == [] and waiting_count(console) == 0
        assert "No chats match" not in console.http.get(f"/console{NEW}").text

    def test_details_cannot_run_as_code(self, console):
        bad = "<script>alert(1)</script>"
        awb = load(console, brand="<b>Plum</b>", customer_name=bad, courier_remark=bad)
        for text in (console.http.get(f"/console{NEW}").text, see(console, awb).text):
            assert "<script>alert" not in text and "<b>Plum" not in text

    def test_needs_a_login(self, console, stranger):
        awb = load(console)
        for path in (f"/console{NEW}", f"/console/deliveries/{number_of(console, awb)}"):
            answer = stranger.get(path)
            assert answer.url.path == "/console/login" and awb not in answer.text


class TestDeliveryPage:
    def test_shows_the_delivery_and_its_timeline(self, console):
        awb = load(console, reason_code="ADDRESS_ISSUE", courier_remark="House not found")
        answer = see(console, awb)
        phone = console.tms.shipments[awb]["customer"]["phone"]
        for words in (awb, "Zubeida Quadros", phone, "221B, Lotus Gali", "400001", "Plum", "Address issue"):
            assert words in answer.text, words
        assert "House not found" in answer.text
        assert re.findall(r'data-event="(\w+)"', answer.text) == ["NDR_RECEIVED"]
        assert "Failed delivery received from the TMS" in answer.text

    def test_the_page_is_private_and_loads_nothing_from_elsewhere(self, console):
        answer = see(console, load(console))
        assert_private(answer)
        for address in re.findall(r'<(?:script|link|img|iframe)[^>]+(?:src|href)="([^"]+)"', answer.text):
            assert address.startswith("/static/") and console.http.get(address).status_code == 200
        assert "<style" not in answer.text and not re.search(r"\sstyle=|\son[a-z]+=", answer.text)

    def test_looking_changes_nothing(self, console):
        awb = load(console)
        console.tms.requests.clear()
        see(console, awb)
        waiting(console)
        assert console.tms.requests == [] and chats(console) == []
        with console.sessions() as s:
            assert s.get(Ndr, number_of(console, awb)).outreach_done_at is None

    def test_a_delivery_that_has_a_chat_leads_to_it(self, console):
        chat = open_chat(console)
        console.engine.start(console.app.state.account_id(), chat.awb)
        newest = chats(console)[-1][1]
        for answer in (see(console, chat.awb), contact(console, chat.awb)):
            assert (answer.status_code, answer.headers["location"]) == (303, f"/console/conversations/{newest.id}")
            assert_private(answer)
        assert len(chats(console)) == 2

    @pytest.mark.parametrize("number", ["0", "x", "99999", "9" * 30, "-1", "%00"])
    def test_one_that_does_not_exist(self, console, number):
        load(console)
        path = f"/console/deliveries/{number}"
        for answer in (console.http.get(path), console.http.post(f"{path}/chat")):
            assert answer.status_code == 404
            assert_private(answer)
        assert chats(console) == []


class TestStartChat:
    def test_one_press_opens_the_chat(self, console):
        other, awb = load(console), load(console, reason_code="ADDRESS_ISSUE")
        answer = contact(console, awb)
        found, chat = started(console, answer)
        assert (found, chat.step, chat.control) == (awb, "waiting", "bot")
        assert bot_messages(console) == ["opening_address"]
        assert_private(answer)
        assert waiting(console) == [(number_of(console, other), "new")]

    def test_the_page_has_the_button(self, console):
        awb = load(console)
        form = re.search(r'<form[^>]*action="(/console/deliveries/\d+/chat)"[^>]*>', see(console, awb).text)
        assert form and 'method="post"' in form[0]
        assert form[1] == f"/console/deliveries/{number_of(console, awb)}/chat"

    def test_nothing_is_written_to_the_tms(self, console):
        awb = load(console)
        console.tms.requests.clear()
        started(console, contact(console, awb))
        assert {r.method for r in console.tms.requests} == {"GET"}
        with console.sessions() as s:
            assert s.scalar(select(func.count()).select_from(AiCall)) == 0

    def test_the_customer_can_answer_and_book(self, console):
        awb = load(console)
        _, chat = started(console, contact(console, awb))
        console.ai.will_answer(**TOMORROW_EVENING)
        console.engine.handle(chat.public_id, "Please come tomorrow evening")
        console.engine.handle(chat.public_id, "Yes, correct")
        assert console.tms.bookings(awb) == ["2026-12-23 evening"]

    def test_it_gets_the_one_reminder(self, console):
        started(console, contact(console, load(console)))
        console.clock.sleep(61 * 60)
        run_job(console)
        assert "reminder" in bot_messages(console)[-1]

    def test_a_second_press_leads_to_the_same_chat(self, console):
        awb = load(console)
        _, chat = started(console, contact(console, awb))
        assert started(console, contact(console, awb))[1].id == chat.id
        assert len(chats(console)) == 1 and len(bot_messages(console)) == 1

    @pytest.mark.parametrize("number", range(1, 9))
    @pytest.mark.parametrize("other", ["press", "job", "hook"])
    def test_two_at_the_same_moment(self, make, other, number):
        """A second person, the scheduled work or the test hook comes in between. The customer gets one chat."""
        desk = make(auto_start_hours=24)
        awb, account = load(desk), desk.app.state.account_id()
        left = [number]

        def meanwhile():
            if other == "press":
                contact(desk, awb)
            elif other == "job":
                desk.engine.start_due(account, desk.clock.now() + timedelta(seconds=30))
            else:
                desk.engine.start(account, awb)

        def finished(*_):
            left[0] -= 1
            if left[0] == 0:
                meanwhile()

        engine = desk.app.state.sessions.kw["bind"]
        event.listen(engine, "checkin", finished)
        try:
            answer = contact(desk, awb)
        finally:
            event.remove(engine, "checkin", finished)
        assert answer.status_code == 303
        current = [chat for _, chat in chats(desk) if chat.replaced_at is None]
        assert len(current) == 1
        # Only the test hook may replace a chat, and only one that was there before it.
        assert len(chats(desk)) == 1 or other == "hook"

    @pytest.mark.parametrize("how", ["confirm_rto", "opt_out"])
    def test_one_that_changed_in_the_tms_gets_no_chat(self, console, how):
        awb = load(console)
        client = console.app.state.client_for(console.app.state.account_id())
        getattr(client, how)(awb, idempotency_key="by-hand", **({"reason": "by hand"} if how == "confirm_rto" else {}))
        answer = contact(console, awb)
        assert (answer.status_code, said(answer)) == (409, ["not_needed"])
        assert chats(console) == []
        assert_private(answer)

    def test_a_customer_who_said_stop_gets_no_chat(self, console):
        chat = open_chat(console)
        chat.say("STOP")
        phone = chat.shipment["customer"]["phone"]
        awb = load(console, customer={"name": "Zubeida Q", "phone": phone, "preferred_language": "en"})
        assert said(contact(console, awb)) == ["not_needed"]
        assert bot_messages(console) == ["opening_not_reachable", "opted_out"]

    def test_one_that_needs_no_chat_stays_in_the_list_at_the_end(self, console):
        now = console.clock.now()
        old = load(console, attempted_at=(now - timedelta(days=3)).isoformat())
        settled = load(console, attempted_at=(now - timedelta(days=1)).isoformat())
        client = console.app.state.client_for(console.app.state.account_id())
        client.confirm_rto(settled, idempotency_key="by-hand", reason="by hand")
        contact(console, settled)
        assert waiting(console) == [(number_of(console, old), "new"), (number_of(console, settled), "settled")]
        assert waiting_count(console) == 2
        assert "No chat needed" in console.http.get(f"/console/rows{NEW}").text
        page = see(console, settled)
        assert page.status_code == 200 and "/chat" not in page.text
        console.tms.requests.clear()
        assert said(contact(console, settled)) == ["not_needed"]
        assert console.tms.requests == []

    @pytest.mark.parametrize("fault", [Fault.CONNECT_ERROR, Fault.LOST_RESPONSE, Fault.ERROR_BEFORE])
    def test_the_tms_is_down(self, console, fault):
        awb = load(console)
        console.tms.fail_next(fault, times=1000)
        began = console.clock.now()
        answer = contact(console, awb)
        assert (answer.status_code, said(answer)) == (409, ["tms_down"])
        assert console.clock.now() - began <= timedelta(seconds=45)
        assert chats(console) == [] and waiting(console) == [(number_of(console, awb), "new")]
        console.tms.clear_faults()
        console.clock.sleep(60)
        started(console, contact(console, awb))

    @pytest.mark.parametrize(
        ("hour", "minute", "allowed"), [(8, 59, False), (9, 0, True), (20, 59, True), (21, 0, False), (23, 30, False)]
    )
    def test_new_contact_only_from_nine_to_nine(self, console, hour, minute, allowed):
        awb = load(console)
        move_to(console, at(WED, hour) + timedelta(minutes=minute))
        console.tms.requests.clear()
        answer = contact(console, awb)
        if allowed:
            started(console, answer)
            return
        assert (answer.status_code, said(answer)) == (409, ["night"])
        assert "9 am" in answer.text and "9 pm" in answer.text
        assert chats(console) == [] and console.tms.requests == []
        # Nothing was decided, so the morning finds it as it was.
        assert waiting(console) == [(number_of(console, awb), "new")]

    def test_at_night_an_existing_chat_still_opens(self, console):
        awb = load(console)
        _, chat = started(console, contact(console, awb))
        move_to(console, at(TUE, 23))
        assert started(console, contact(console, awb))[1].id == chat.id

    def test_each_refusal_says_something_different(self, console):
        awb = load(console)
        console.tms.fail_next(Fault.CONNECT_ERROR, times=1000)
        answers = [contact(console, awb)]
        console.tms.clear_faults()
        console.clock.sleep(60)
        client = console.app.state.client_for(console.app.state.account_id())
        client.opt_out(awb, idempotency_key="by-hand")
        answers.append(contact(console, awb))
        other = load(console)
        move_to(console, at(TUE, 22))
        answers.append(contact(console, other))
        words = [re.search(r'data-answer="(\w+)"[^>]*>([^<]+)<', answer.text).groups() for answer in answers]
        assert {name for name, _ in words} == NO_CHAT
        assert len({sentence.strip() for _, sentence in words}) == 3
        assert all('role="alert"' in answer.text for answer in answers)

    def test_works_without_the_test_hooks(self, make):
        """The test chats are for judges. This button is the desk's own work."""
        desk = make(eval_hooks_enabled=False)
        awb = load(desk)
        assert started(desk, contact(desk, awb))[0] == awb

    def test_a_shipment_loaded_with_another_key_uses_that_key(self, console):
        console.tms.extra_keys.add("another-key")
        awb = load(console, account_id=console.app.state.account_for("another-key"))
        console.tms.api_key = "our-own-key-no-longer-works"
        assert started(console, contact(console, awb))[0] == awb

    def test_needs_a_login(self, console, stranger):
        awb = load(console)
        answer = contact(console, awb, stranger)
        assert (answer.status_code, answer.headers["location"]) == (303, "/console/login")
        assert chats(console) == []

    def test_a_link_can_not_start_one(self, console):
        awb = load(console)
        answer = console.http.get(f"/console/deliveries/{number_of(console, awb)}/chat")
        assert answer.status_code in (404, 405)
        assert chats(console) == []

    def test_logs_hold_no_personal_details(self, console, caplog):
        caplog.set_level(logging.DEBUG)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        awb = load(console)
        console.tms.fail_next(Fault.CONNECT_ERROR, times=1000)
        contact(console, awb)
        console.tms.clear_faults()
        console.clock.sleep(60)
        _, chat = started(console, contact(console, awb))
        phone = console.tms.shipments[awb]["customer"]["phone"]
        assert [x for x in ("Zubeida", "Lotus Gali", phone, chat.public_id) if x in caplog.text] == []
