"""The ops console, for desk staff: a login, a live list of every current chat and of the deliveries without
a chat, and one page for each chat and each delivery.

The pages only read the database. The list that reloads is built with three queries at most, however many
chats or deliveries there are. The whole console page adds one more for its filter choices. A chat's page
takes four queries, and a delivery's page three. The desk's buttons go to the engine, which decides again on
every press, because the page they were pressed on may be old. Saving a result by hand is one of them.
"""

import hmac
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.routing import APIRoute
from jinja2 import Environment, FileSystemLoader
from pydantic import BaseModel
from sqlalchemy import ColumnElement, Select, and_, case, exists, func, or_, select
from sqlalchemy.engine import Row
from sqlalchemy.orm import Session
from starlette.datastructures import QueryParams

from app.agent.chats import (
    BOT,
    CONFIRMATION_ASKED,
    CONTROL_BOT,
    CONTROL_DESK,
    CONVERSATION_CLOSED,
    CONVERSATION_STARTED,
    CUSTOMER,
    CUSTOMER_CONFIRMED,
    CUSTOMER_OPTED_OUT,
    HANDED_BACK,
    HANDED_TO_DESK,
    MESSAGE_UNDERSTOOD,
    REMINDER_SENT,
    TAKEN_OVER,
)
from app.agent.desk import MESSAGE_LIMIT, DeskAnswer
from app.agent.opening import TAMIL_CITIES, first_language
from app.agent.optouts import is_opted_out, phone_hash
from app.agent.outreach import FAILED_AT, StartOutcome, TestOutcome, current_chat
from app.agent.readers import check_day
from app.agent.types import Language, Outcome, Step
from app.api.chat import HEADERS
from app.clock import IST
from app.db.models import Conversation, Message, Ndr, TimelineEvent, TmsWrite
from app.metrics import Figures, Scope, figures, period_start
from app.security import SecretBox
from app.tms.intake import NDR_RECEIVED
from app.tms.writes import (
    BOOKING_ACTIONS,
    WRITE_CONFIRMED,
    WRITE_DELAYED,
    WRITE_NEEDS_DESK,
    WRITE_REJECTED,
    WRITE_REQUESTED,
    WRITE_SENT,
    Slot,
    WriteAction,
    WriteStatus,
)

LOGIN_PATH = "/console/login"
COOKIE = "console_session"
COOKIE_PATH = "/console"
LIFETIME_SECONDS = 12 * 3600
PAGE_SIZE = 50
STATUS_TABS = {
    "desk": "Needs the desk",
    "waiting": "Waiting",
    "progress": "In progress",
    "booked": "Booked",
    "returned": "Returned",
    "closed": "Closed",
}
# The deliveries that have no chat yet. It is a view of its own, not a chat status, so it is not in STATUS_TABS.
NEW_VIEW = "new"
NEW_LABEL = "Not contacted yet"
PERIODS = {"today": "Today", "7d": "Last 7 days", "all": "All time"}
DEFAULT_PERIOD = "7d"
LANGUAGES = {"en": "English", "hi": "Hindi", "hinglish": "Hinglish", "ta": "Tamil"}
# The languages a test chat can start in. Hinglish is left out: the TMS never gives it as a preferred language.
TEST_LANGUAGES = [(code, LANGUAGES[code]) for code in ("en", "hi", "ta")]
# How long a test chat press may take to read the TMS and open the chat.
TEST_CHAT_SECONDS = 30
REASON_LABELS = {
    "CUSTOMER_NOT_REACHABLE": "Customer not reachable",
    "ADDRESS_ISSUE": "Address issue",
    "FUTURE_DELIVERY_REQUESTED": "Future delivery requested",
    "CUSTOMER_REFUSED": "Refused",
    "COD_NOT_READY": "COD not ready",
}
_STATUS_TEXT = {"booked": "Booked", "returned": "Returned", "waiting": "Waiting", "progress": "In progress"}
_CLOSED_TEXT = {
    Outcome.ABUSE.value: "Closed: abuse",
    # After two abusive messages we say once that we stop replying. That is also a close for abuse.
    Outcome.STOPPED_REPLYING.value: "Closed: abuse",
    Outcome.ALREADY_ARRANGED.value: "Closed: already arranged",
    Outcome.CLOSED_BY_DESK.value: "Closed by the desk",
}
_EVENT_TEXT = {
    NDR_RECEIVED: "Failed delivery received from the TMS",
    CONVERSATION_STARTED: "Chat started",
    MESSAGE_UNDERSTOOD: "Customer's message understood",
    CONFIRMATION_ASKED: "We asked the customer to confirm",
    CUSTOMER_CONFIRMED: "Customer said yes",
    HANDED_TO_DESK: "Handed to the desk",
    CONVERSATION_CLOSED: "Chat closed",
    CUSTOMER_OPTED_OUT: "Customer opted out",
    TAKEN_OVER: "A person took over the chat",
    HANDED_BACK: "Handed back to the bot",
    REMINDER_SENT: "Reminder sent",
    WRITE_REQUESTED: "Change requested",
    WRITE_SENT: "Change sent to the TMS",
    WRITE_CONFIRMED: "TMS confirmed the change",
    WRITE_REJECTED: "TMS refused the change",
    WRITE_DELAYED: "Saving the change is taking longer than usual",
    WRITE_NEEDS_DESK: "The desk needs to check this change",
}
_SENDERS = {CUSTOMER: "Customer", BOT: "Bot", "desk": "Desk"}
# Who has the chat, as the page says it. "replaced" and "opted_out" chats have no buttons.
_CONTROL_TEXT = {
    "replaced": "A newer chat exists for this shipment.",
    "opted_out": "This customer asked us to stop. Nobody may write to them.",
    CONTROL_BOT: "The bot has this chat.",
    CONTROL_DESK: "A person has this chat. The bot is silent.",
}
# What a saved result led to. These two show the page as a success.
_SAVED_TEXT = {
    DeskAnswer.DONE: "Saved in the TMS. Check the message in the box, then send it to the customer.",
    DeskAnswer.STILL_SAVING: "Still saving. Don't enter it again: the system keeps trying.",
}
# The fields each result needs. Anything else in the form is left out.
_RESULT_FIELDS = {
    WriteAction.REATTEMPT: ("date", "slot"),
    WriteAction.ADDRESS: ("line1", "landmark", "city", "pincode"),
}
# Why a press changed nothing. NOT_FOUND has no sentence: it is our 404 page.
_REFUSED_TEXT = {
    DeskAnswer.REPLACED: "A newer chat exists for this shipment. Nothing was changed.",
    DeskAnswer.OPTED_OUT: "This customer asked us to stop, so nothing was sent or changed.",
    DeskAnswer.NOT_TAKEN_OVER: "Take over the chat first. Nothing was changed.",
    DeskAnswer.EMPTY: "Type a message before you send it.",
    DeskAnswer.TOO_LONG: f"The message is longer than {MESSAGE_LIMIT:,} characters. It was not sent.",
    DeskAnswer.BUSY: "The bot is busy or a change is still being saved. Try again in a moment.",
    DeskAnswer.UNCLEAR: "The result of a change is not clear. Check it in the TMS first, then close the chat.",
    DeskAnswer.BAD_DETAILS: "Something is missing or wrong in what you entered. Nothing was saved.",
    DeskAnswer.BAD_PINCODE: "We don't deliver to this pincode. Nothing was saved.",
    DeskAnswer.TMS_DOWN: "The TMS could not be reached. Nothing was saved. Try again in a moment.",
    DeskAnswer.ALREADY_ARRANGED: "A delivery or a return is already arranged. Nothing was saved.",
    DeskAnswer.REFUSED: "The TMS refused the change. Nothing was saved.",
}
# Why a test chat did not start. A started one opens its chat's page instead.
_TEST_CHAT_TEXT = {
    TestOutcome.NONE_LEFT: "No failed delivery like this is left without a chat. Choose another reason or language.",
    TestOutcome.TMS_DOWN: "The TMS could not be reached. No chat was started. Try again in a moment.",
}
# Why a press for one delivery's chat did not start one. A started one, or one that exists, leads to its chat.
_NO_CHAT_TEXT = {
    StartOutcome.NIGHT: "New chats start between 9 am and 9 pm. No chat was started.",
    StartOutcome.TMS_DOWN: "The TMS could not be reached. No chat was started. Try again in a moment.",
    StartOutcome.NOT_NEEDED: (
        "No chat was started. The customer opted out, or this delivery is closed or already arranged."
    ),
}
# Cookies and addresses come from outside. Python refuses to turn thousands of digits into a number.
_DIGITS = re.compile(r"[0-9]{1,12}")
# The largest id the database column holds.
_MAX_ID = 2**31 - 1
_IN_PROGRESS = (Step.COLLECTING.value, Step.CONFIRMING.value, Step.SAVING.value)
_TEMPLATES = Environment(loader=FileSystemLoader(Path(__file__).parents[1] / "web" / "templates"), autoescape=True)


@dataclass(frozen=True)
class _Filters:
    """What the desk asked to see. An empty value means all."""

    status: str = ""
    brand: str = ""
    reason: str = ""
    language: str = ""
    awb: str = ""
    page: int = 1
    period: str = DEFAULT_PERIOD

    def query(self, path: str = "/console", **changes: str | int) -> str:
        """An address for these filters with the changes made. Empty values, page 1 and 7 days are left out."""
        values = replace(self, **changes)
        pairs = [
            ("status", values.status),
            ("brand", values.brand),
            ("reason", values.reason),
            ("language", values.language),
            ("awb", values.awb),
            ("page", str(values.page) if values.page > 1 else ""),
            ("period", values.period if values.period != DEFAULT_PERIOD else ""),
        ]
        encoded = urlencode([(name, value) for name, value in pairs if value])
        return f"{path}?{encoded}" if encoded else path


@dataclass(frozen=True)
class _Tab:
    """One status tab, with its count within the other filters."""

    key: str
    label: str
    count: int
    href: str
    active: bool


@dataclass(frozen=True)
class _Row:
    """One chat in the list, as the desk reads it. Never a phone number or the customer's chat link."""

    id: int
    awb: str
    customer: str
    city: str
    brand: str
    reason: str
    language: str
    status: str
    status_text: str
    ago: str


@dataclass(frozen=True)
class _Board:
    """The tabs and one page of rows, with the links between pages. The rows are deliveries when `deliveries` is set."""

    tabs: list[_Tab]
    new_tab: _Tab
    deliveries: bool
    rows: list[_Row]
    total: int
    poll: str
    prev_href: str | None
    next_href: str | None


@dataclass(frozen=True)
class _Figure:
    """One rescue figure: its code name, its plain value and what the desk reads."""

    name: str
    label: str
    value: str
    shown: str


@dataclass(frozen=True)
class _Shipment:
    """The shipment and its customer. Only the chat's own page shows the phone number."""

    awb: str
    customer: str
    phone: str
    address: str
    brand: str
    reason: str
    language: str
    cod_amount: int
    remark: str
    attempted: str


@dataclass(frozen=True)
class _Said:
    """One message of the chat."""

    sender: str
    who: str
    text: str
    time: str


@dataclass(frozen=True)
class _Event:
    """One timeline entry, in plain words. The code name is only for the page's attribute."""

    name: str
    text: str
    detail: str
    time: str


@dataclass(frozen=True)
class _Delivery:
    """One failed delivery with no chat, as its own page shows it. It has no messages, only the timeline."""

    number: int
    shipment: _Shipment
    events: list[_Event]
    settled: bool


@dataclass(frozen=True)
class _Detail:
    """Everything one chat's page shows."""

    path: str
    control: str
    control_text: str
    shipment: _Shipment
    messages: list[_Said]
    events: list[_Event]
    # A booking or a return exists or is on its way, so no other result may be saved.
    booked: bool
    days: list[tuple[str, str]]
    # Whoever opens it writes as the customer, so it is None unless the test hooks are on.
    customer_page: str | None


@dataclass(frozen=True)
class _Press:
    """What a press led to, when the page is shown again, and what belongs in the reply box."""

    answer: DeskAnswer
    typed: str

    @property
    def saved(self) -> bool:
        return self.answer in _SAVED_TEXT

    @property
    def words(self) -> str:
        return _SAVED_TEXT[self.answer] if self.saved else _REFUSED_TEXT[self.answer]


class _ResultForm(BaseModel):
    """The result form. Every field may be missing, so that a wrong form gets our answer and never a 422."""

    action: str = ""
    date: str = ""
    slot: str = ""
    line1: str = ""
    landmark: str = ""
    city: str = ""
    pincode: str = ""
    sure: str = ""


class _Refused(Exception):
    """Stops a request before its page runs. It carries the answer to send instead."""

    def __init__(self, response: Response) -> None:
        super().__init__()
        self.response = response


class _GuardedRoute(APIRoute):
    """Sends a refused request's answer, so that redirects and 404s keep our headers."""

    def get_route_handler(self) -> Callable[[Request], Awaitable[Response]]:
        handler = super().get_route_handler()

        async def guarded(request: Request) -> Response:
            try:
                return await handler(request)
            except _Refused as refused:
                return refused.response

        return guarded


def _password(request: Request) -> str | None:
    """The console password. None when it is unset or only spaces, and then there is no console at all."""
    secret = request.app.state.settings.console_password
    if secret is None:
        return None
    text = secret.get_secret_value()
    return text if text.strip() else None


def _box(request: Request) -> SecretBox:
    """Built from settings on each call: the app does not keep it on its state."""
    return SecretBox(request.app.state.settings.app_secret.get_secret_value())


def _signature(request: Request, end: int, password: str) -> str:
    """Signs the end time with the password, so that a new password ends every old login."""
    return _box(request).fingerprint(f"console|{end}|{password}")


def _logged_in(request: Request) -> bool:
    """A strange or old cookie is simply not logged in, never an error."""
    end_text, _, signature = request.cookies.get(COOKIE, "").partition(".")
    password = _password(request)
    if password is None or not _DIGITS.fullmatch(end_text):
        return False
    end = int(end_text)
    now = request.app.state.clock.now().timestamp()
    # Our own clock decides too, and a cookie that claims a far-off end is refused.
    if not now < end <= now + LIFETIME_SECONDS:
        return False
    expected = _signature(request, end, password)
    return hmac.compare_digest(signature.encode(), expected.encode())


def _guard(request: Request) -> None:
    """Runs before every console address. No password means no console; no login means the login page."""
    if _password(request) is None:
        raise _Refused(_render("not_found.html", status_code=404))
    if request.url.path == LOGIN_PATH or _logged_in(request):
        return
    # A page that HTMX loads cannot redirect by itself, so the header tells it where to go.
    if "HX-Request" in request.headers:
        raise _Refused(HTMLResponse("", status_code=401, headers=HEADERS | {"HX-Redirect": LOGIN_PATH}))
    raise _Refused(RedirectResponse(LOGIN_PATH, status_code=303, headers=HEADERS))


router = APIRouter(route_class=_GuardedRoute, dependencies=[Depends(_guard)])


@router.get(LOGIN_PATH)
def login_page() -> HTMLResponse:
    """The form for the password."""
    return _render("console_login.html")


@router.post(LOGIN_PATH)
def login(request: Request, password: Annotated[str, Form()] = "") -> Response:
    """Checks the password and sets the login cookie. A wrong password sets no cookie."""
    expected = _password(request)
    if expected is None or not hmac.compare_digest(password.encode(), expected.encode()):
        return _render("console_login.html", status_code=401, failed=True)
    end = int(request.app.state.clock.now().timestamp()) + LIFETIME_SECONDS
    response = RedirectResponse("/console", status_code=303, headers=HEADERS)
    response.set_cookie(
        COOKIE,
        f"{end}.{_signature(request, end, expected)}",
        max_age=LIFETIME_SECONDS,
        path=COOKIE_PATH,
        httponly=True,
        samesite="strict",
        secure=request.url.scheme == "https",
    )
    return response


@router.post("/console/logout")
def logout() -> Response:
    """Removes the login cookie."""
    response = RedirectResponse(LOGIN_PATH, status_code=303, headers=HEADERS)
    response.delete_cookie(COOKIE, path=COOKIE_PATH)
    return response


@router.get("/console")
def page(request: Request) -> HTMLResponse:
    """The whole console: the test chat, the filters, the tabs and the list."""
    return _console_page(request)


@router.post("/console/test-chats")
def start_test_chat(
    request: Request,
    reason: Annotated[str, Form()] = "",
    language: Annotated[str, Form()] = "",
) -> Response:
    """A person starts a chat for one failed delivery that has none, to try the customer's side.

    Only when the test hooks are on. Otherwise it is our 404 page, as for an address that is not there.
    """
    state = request.app.state
    if not state.settings.eval_hooks_enabled:
        return _render("not_found.html", status_code=404)
    deadline = state.clock.now() + timedelta(seconds=TEST_CHAT_SECONDS)
    found = state.engine.start_test_chat(state.account_id(), _without_nul(reason), _without_nul(language), deadline)
    if found.outcome is TestOutcome.STARTED:
        return RedirectResponse(f"/console/conversations/{found.conversation_id}", status_code=303, headers=HEADERS)
    return _console_page(request, status_code=409, refused=found.outcome)


def _console_page(request: Request, status_code: int = 200, refused: TestOutcome | None = None) -> HTMLResponse:
    """The console page. A refused test chat is shown above its form, which stays there to be tried again."""
    filters = _filters(request.query_params)
    state = request.app.state
    with state.sessions() as s:
        brands, reasons = _choices(s)
        board = _board(s, state.clock.now(), filters)
    return _render(
        "console.html",
        status_code=status_code,
        filters=filters,
        board=board,
        brands=brands,
        reasons=[(code, _reason_label(code)) for code in reasons],
        languages=list(LANGUAGES.items()),
        test_chats=state.settings.eval_hooks_enabled,
        test_languages=TEST_LANGUAGES,
        refused=refused,
        refused_words=_TEST_CHAT_TEXT[refused] if refused else "",
    )


@router.get("/console/rows")
def rows(request: Request) -> HTMLResponse:
    """Only the tabs and the table, which the page asks for again every 5 seconds."""
    filters = _filters(request.query_params)
    with request.app.state.sessions() as s:
        board = _board(s, request.app.state.clock.now(), filters)
    return _render("console_rows.html", filters=filters, board=board)


@router.get("/console/metrics")
def metrics(request: Request) -> HTMLResponse:
    """Only the rescue figures. They load by themselves, so that the list stays quick."""
    filters = _filters(request.query_params)
    since = period_start(filters.period, request.app.state.clock.now())
    scope = Scope(since, filters.brand, filters.reason, filters.language)
    with request.app.state.sessions() as s:
        found = figures(s, scope)
    periods = [(label, filters.query(period=key, page=1), filters.period == key) for key, label in PERIODS.items()]
    return _render("console_metrics.html", periods=periods, figures=_figure_texts(found))


@router.get("/console/conversations/{number}")
def conversation(request: Request, number: str) -> HTMLResponse:
    """One chat: the shipment, the messages and the shipment's timeline."""
    return _chat_page(request, number, "console_chat.html")


@router.get("/console/conversations/{number}/live")
def conversation_live(request: Request, number: str) -> HTMLResponse:
    """Only the messages and the timeline, which the page asks for again every 5 seconds."""
    return _chat_page(request, number, "console_live.html")


@router.get("/console/deliveries/{number}")
def delivery(request: Request, number: str) -> Response:
    """One failed delivery that has no chat: its shipment and timeline. If it has a chat, that chat is shown."""
    return _delivery_page(request, number)


@router.post("/console/deliveries/{number}/chat")
def start_delivery_chat(request: Request, number: str) -> Response:
    """The desk starts the chat of one delivery. It opens our web chat and sends nothing to a real phone."""
    ndr_id = _chat_id(number)
    if ndr_id is None:
        return _render("not_found.html", status_code=404)
    state = request.app.state
    deadline = state.clock.now() + timedelta(seconds=TEST_CHAT_SECONDS)
    found = state.engine.start_chat(ndr_id, deadline)
    if found.conversation_id is not None:
        return _to_chat(found.conversation_id)
    if found.outcome is StartOutcome.NOT_FOUND:
        return _render("not_found.html", status_code=404)
    return _delivery_page(request, number, status_code=409, refused=found.outcome)


@router.post("/console/conversations/{number}/takeover")
def take_over(request: Request, number: str) -> Response:
    """The bot is silent from now on."""
    return _press(request, number, request.app.state.engine.take_over)


@router.post("/console/conversations/{number}/messages")
def send(request: Request, number: str, text: Annotated[str, Form()] = "") -> Response:
    """A person writes to the customer. A missing text is an empty one."""
    say = request.app.state.engine.say_as_desk
    return _press(request, number, lambda chat_id: say(chat_id, text), typed=text)


@router.post("/console/conversations/{number}/release")
def release(request: Request, number: str) -> Response:
    """Hands the chat back to the bot."""
    return _press(request, number, request.app.state.engine.hand_back)


@router.post("/console/conversations/{number}/close")
def close(request: Request, number: str) -> Response:
    """Closes the chat without a result."""
    return _press(request, number, request.app.state.engine.close_chat)


@router.post("/console/conversations/{number}/opt-out")
def opt_out(request: Request, number: str) -> Response:
    """The customer asked the desk to stop."""
    return _press(request, number, request.app.state.engine.opt_out_for)


@router.post("/console/conversations/{number}/result")
def result(request: Request, number: str, form: Annotated[_ResultForm, Form()]) -> Response:
    """Saves in the TMS what the customer agreed with a person."""
    chat_id = _chat_id(number)
    if chat_id is None:
        return _render("not_found.html", status_code=404)
    action = form.action
    # A return without the tick is incomplete. No action says so, after the engine's own refusals.
    if action == WriteAction.RTO and form.sure != "yes":
        action = ""
    details = {name: getattr(form, name) for name in _RESULT_FIELDS.get(action, ())}
    saved = request.app.state.engine.save_by_hand(chat_id, action, details)
    if saved.answer is DeskAnswer.NOT_FOUND:
        return _render("not_found.html", status_code=404)
    return _chat_page(request, number, "console_chat.html", _Press(saved.answer, saved.suggestion))


def _press(request: Request, number: str, act: Callable[[int], DeskAnswer], typed: str = "") -> Response:
    """Does one button's work. Done goes back to the chat's page; a refusal shows it again and says why."""
    chat_id = _chat_id(number)
    answer = DeskAnswer.NOT_FOUND if chat_id is None else act(chat_id)
    if answer is DeskAnswer.NOT_FOUND:
        return _render("not_found.html", status_code=404)
    if answer is DeskAnswer.DONE:
        return RedirectResponse(f"/console/conversations/{chat_id}", status_code=303, headers=HEADERS)
    return _chat_page(request, number, "console_chat.html", _Press(answer, typed))


def _chat_id(number: str) -> int | None:
    """The path is taken as text, so that a strange one gets our 404 and headers."""
    if _DIGITS.fullmatch(number) and int(number) <= _MAX_ID:
        return int(number)
    return None


def _chat_page(request: Request, number: str, template: str, pressed: _Press | None = None) -> HTMLResponse:
    """A chat that doesn't exist, or a number that can't be one, is simply not found."""
    chat_id = _chat_id(number)
    detail = None
    if chat_id is not None:
        state = request.app.state
        with state.sessions() as s:
            detail = _detail(s, _box(request), chat_id, state.clock.now(), testing=state.settings.eval_hooks_enabled)
    if detail is None:
        return _render("not_found.html", status_code=404)
    status_code = 200 if pressed is None or pressed.saved else 409
    return _render(template, status_code, chat=detail, pressed=pressed, limit=MESSAGE_LIMIT, slots=list(Slot))


def _detail(s: Session, box: SecretBox, conversation_id: int, now: datetime, *, testing: bool) -> _Detail | None:
    """Four queries. The timeline is the whole shipment's, but the messages are this chat's only."""
    found = s.execute(
        select(Conversation, Ndr, _booked())
        .join(Ndr, Ndr.id == Conversation.ndr_pk)
        .where(Conversation.id == conversation_id)
    ).one_or_none()
    if found is None:
        return None
    chat, ndr, booked = found
    messages = s.scalars(select(Message).where(Message.conversation_id == chat.id).order_by(Message.id))
    events = s.scalars(select(TimelineEvent).where(TimelineEvent.ndr_pk == ndr.id).order_by(TimelineEvent.id))
    control = _control(s, box, chat, ndr)
    return _Detail(
        path=f"/console/conversations/{chat.id}",
        control=control,
        control_text=_CONTROL_TEXT[control],
        shipment=_shipment(ndr, chat.language),
        messages=[_said(message) for message in messages],
        events=[_event(event) for event in events],
        booked=booked,
        days=_bookable_days(now),
        customer_page=f"/chat/{chat.public_id}" if testing else None,
    )


def _to_chat(chat_id: int) -> RedirectResponse:
    """Sends the desk to a chat's page. A redirect, so that reloading the page does not press again."""
    return RedirectResponse(f"/console/conversations/{chat_id}", status_code=303, headers=HEADERS)


def _delivery_page(
    request: Request, number: str, status_code: int = 200, refused: StartOutcome | None = None
) -> Response:
    """A delivery's page. A delivery that has a current chat leads to that chat instead."""
    ndr_id = _chat_id(number)
    if ndr_id is None:
        return _render("not_found.html", status_code=404)
    state = request.app.state
    with state.sessions() as s:
        found = _delivery_detail(s, ndr_id)
        chat = None if found is None else current_chat(s, ndr_id)
    if found is None:
        return _render("not_found.html", status_code=404)
    if chat is not None:
        return _to_chat(chat)
    words = _NO_CHAT_TEXT[refused] if refused else ""
    return _render("console_delivery.html", status_code, delivery=found, refused=refused, refused_words=words)


def _delivery_detail(s: Session, ndr_id: int) -> _Delivery | None:
    """Two queries: the delivery and its timeline. The timeline is the shipment's, as on a chat's page."""
    ndr = s.get(Ndr, ndr_id)
    if ndr is None:
        return None
    language = first_language(ndr.preferred_language, ndr.city).value
    events = s.scalars(select(TimelineEvent).where(TimelineEvent.ndr_pk == ndr.id).order_by(TimelineEvent.id))
    return _Delivery(
        number=ndr.id,
        shipment=_shipment(ndr, language),
        events=[_event(event) for event in events],
        settled=ndr.outreach_done_at is not None,
    )


def _booked() -> ColumnElement[bool]:
    """True if a booking or a return of this NDR exists that the TMS has not refused."""
    return (
        select(TmsWrite.id)
        .where(
            TmsWrite.ndr_pk == Ndr.id,
            TmsWrite.action.in_([action.value for action in BOOKING_ACTIONS]),
            TmsWrite.status != WriteStatus.REJECTED.value,
        )
        .exists()
    )


def _bookable_days(now: datetime) -> list[tuple[str, str]]:
    """Today and the next 3 days, without those that can no longer be booked, as value and label."""
    today = now.astimezone(IST).date()
    days = [today + timedelta(days=ahead) for ahead in range(4)]
    # With no slot, a day counts as long as its last slot is open.
    return [(day.isoformat(), day.strftime("%A, %d %b")) for day in days if check_day(day, None, now).problem is None]


def _control(s: Session, box: SecretBox, chat: Conversation, ndr: Ndr) -> str:
    """Who has the chat. A STOP on another shipment counts too, so it is read from the list."""
    if chat.replaced_at is not None:
        return "replaced"
    if chat.step == Step.OPTED_OUT.value or is_opted_out(s, ndr.account_id, phone_hash(box, ndr.customer_phone)):
        return "opted_out"
    return chat.control


def _shipment(ndr: Ndr, language: str) -> _Shipment:
    return _Shipment(
        awb=ndr.awb,
        customer=ndr.customer_name,
        phone=ndr.customer_phone,
        address=", ".join(part for part in (ndr.address_line1, ndr.city, ndr.pincode) if part),
        brand=ndr.brand,
        reason=_reason_label(ndr.reason_code),
        language=LANGUAGES.get(language, language),
        cod_amount=ndr.cod_amount,
        remark=ndr.courier_remark or "",
        attempted=_when(ndr.attempted_at) if ndr.attempted_at else "",
    )


def _said(message: Message) -> _Said:
    who = _SENDERS.get(message.sender, message.sender)
    return _Said(sender=message.sender, who=who, text=message.text, time=_when(message.created_at))


def _event(event: TimelineEvent) -> _Event:
    # An event added later has no sentence yet. It is still shown, with its name made readable.
    text = _EVENT_TEXT.get(event.event, event.event.replace("_", " ").capitalize())
    return _Event(name=event.event, text=text, detail=event.detail or "", time=_when(event.at))


def _when(moment: datetime) -> str:
    return moment.astimezone(IST).strftime("%d %b %Y, %H:%M")


def _figure_texts(found: Figures) -> list[_Figure]:
    """The figures as the page shows them."""

    def share(count: int) -> str:
        return f"{count} ({round(100 * count / found.contacted)}%)" if found.contacted else str(count)

    def number(name: str, label: str, value: object, shown: str) -> _Figure:
        return _Figure(name, label, "", "not known") if value is None else _Figure(name, label, str(value), shown)

    failure, message, cost = found.minutes_from_failure, found.minutes_from_message, found.cost_per_rescue
    return [
        number("contacted", "Contacted", found.contacted, str(found.contacted)),
        number("replied", "Replied", found.replied, share(found.replied)),
        number("resolved", "Resolved", found.resolved, str(found.resolved)),
        number("rescued", "Rescues booked", found.rescued, share(found.rescued)),
        number("minutes_from_failure", "Time from failed delivery", failure, f"{failure} min"),
        number("minutes_from_message", "Time from our first message", message, f"{message} min"),
        number("cost_per_rescue", "AI cost per rescue", cost, f"₹{cost}"),
    ]


def _filters(params: QueryParams) -> _Filters:
    """Reads the address. A strange status or page is treated as not given, never as an error."""
    status = params.get("status", "")
    period = params.get("period", "")
    return _Filters(
        status=status if status in STATUS_TABS or status == NEW_VIEW else "",
        brand=_text(params, "brand"),
        reason=_text(params, "reason"),
        language=_text(params, "language"),
        awb=_text(params, "awb"),
        page=_page(params.get("page", "")),
        period=period if period in PERIODS else DEFAULT_PERIOD,
    )


def _text(params: QueryParams, name: str) -> str:
    """One typed filter, without the spaces around it."""
    return _without_nul(params.get(name, "")).strip()


def _without_nul(text: str) -> str:
    """PostgreSQL refuses the NUL character, so it is dropped from anything a person types."""
    return text.replace("\x00", "")


def _page(text: str) -> int:
    try:
        return max(1, int(text))
    except ValueError:
        return 1


def _board(s: Session, now: datetime, filters: _Filters) -> _Board:
    """The tabs and one page of rows, with at most three queries: the chat counts, the deliveries count, one page."""
    counts = _counts(s, filters)
    uncontacted = _uncontacted(s, filters)
    deliveries = filters.status == NEW_VIEW
    total = uncontacted if deliveries else _chat_total(counts, filters)
    found: list[Row] = []
    # Past the last page there is nothing to fetch. This also keeps huge page numbers out of SQL.
    if (filters.page - 1) * PAGE_SIZE < total:
        found = list(s.execute(_deliveries_listing(filters) if deliveries else _listing(filters)).all())
    new_tab = _Tab(NEW_VIEW, NEW_LABEL, uncontacted, filters.query(status=NEW_VIEW, page=1), deliveries)
    return _Board(
        tabs=_tabs(counts, filters),
        new_tab=new_tab,
        deliveries=deliveries,
        rows=[_delivery_row(item, now) if deliveries else _row(item, now) for item in found],
        total=total,
        poll=filters.query("/console/rows"),
        prev_href=filters.query(page=filters.page - 1) if filters.page > 1 else None,
        next_href=filters.query(page=filters.page + 1) if filters.page * PAGE_SIZE < total else None,
    )


def _chat_total(counts: dict[str, int], filters: _Filters) -> int:
    """How many chats the list has: those of the chosen status tab, or every chat when no tab is chosen."""
    return counts.get(filters.status, 0) if filters.status else sum(counts.values())


def _tabs(counts: dict[str, int], filters: _Filters) -> list[_Tab]:
    """The status tabs. Their counts ignore the status tab itself, but keep the other filters."""
    tabs = []
    for key, label in {"all": "All chats", **STATUS_TABS}.items():
        status = "" if key == "all" else key
        count = sum(counts.values()) if key == "all" else counts.get(key, 0)
        tabs.append(_Tab(key, label, count, filters.query(status=status, page=1), filters.status == status))
    return tabs


def _counts(s: Session, filters: _Filters) -> dict[str, int]:
    """How many current chats are in each status, within the other filters. One query."""
    sub = (
        select(_status().label("status"))
        .select_from(Conversation)
        .join(Ndr, Ndr.id == Conversation.ndr_pk)
        .where(*_scope(filters))
        .subquery()
    )
    pairs = s.execute(select(sub.c.status, func.count()).group_by(sub.c.status)).all()
    return {status: count for status, count in pairs}


def _listing(filters: _Filters) -> Select:
    """One page of chats: the desk first, then the newest last message."""
    status = _status()
    last = _last_activity()
    stmt = (
        select(
            Conversation.id,
            Ndr.awb,
            Ndr.customer_name,
            Ndr.city,
            Ndr.brand,
            Ndr.reason_code,
            Conversation.language,
            Conversation.step,
            Conversation.outcome,
            Conversation.no_reply_at,
            Conversation.control,
            status.label("status"),
            last.label("last_at"),
            _handover().label("handover"),
            _unsaved().label("unsaved"),
        )
        .select_from(Conversation)
        .join(Ndr, Ndr.id == Conversation.ndr_pk)
        .where(*_scope(filters))
    )
    if filters.status:
        stmt = stmt.where(status == filters.status)
    return (
        stmt.order_by(case((status == "desk", 0), else_=1), last.desc(), Conversation.id.desc())
        .offset((filters.page - 1) * PAGE_SIZE)
        .limit(PAGE_SIZE)
    )


def _choices(s: Session) -> tuple[list[str], list[str]]:
    """The brands and reason codes in the database, for the filter lists. One query."""
    pairs = s.execute(select(Ndr.brand, Ndr.reason_code).distinct()).all()
    return sorted({brand for brand, _ in pairs}), sorted({code for _, code in pairs})


def _scope(filters: _Filters) -> list[ColumnElement[bool]]:
    """The conditions every chat query shares. Only the current chat of each shipment counts."""
    return [Conversation.replaced_at.is_(None), *_shipment_filters(filters, Conversation.language)]


def _shipment_filters(filters: _Filters, language: ColumnElement[str]) -> list[ColumnElement[bool]]:
    """The filters the desk typed. The language is the one the chat has, or would start in."""
    clauses: list[ColumnElement[bool]] = []
    if filters.brand:
        clauses.append(Ndr.brand == filters.brand)
    if filters.reason:
        clauses.append(Ndr.reason_code == filters.reason)
    if filters.language:
        clauses.append(language == filters.language)
    if filters.awb:
        clauses.append(Ndr.awb.ilike(_contains(filters.awb), escape="\\"))
    return clauses


def _delivery_scope(filters: _Filters) -> list[ColumnElement[bool]]:
    """The conditions for the deliveries with no chat of any kind, settled ones included."""
    return [~exists().where(Conversation.ndr_pk == Ndr.id), *_shipment_filters(filters, _start_language())]


def _start_language() -> ColumnElement[str]:
    """The language a chat would start in, worked out in SQL. The same rule as first_language, which shows it."""
    spoken = [language.value for language in Language]
    return case(
        (Ndr.preferred_language.in_(spoken), Ndr.preferred_language),
        (Ndr.city.in_(sorted(TAMIL_CITIES)), Language.TA.value),
        else_=Language.EN.value,
    )


def _uncontacted(s: Session, filters: _Filters) -> int:
    """How many deliveries have no chat, within the other filters. Settled ones count too. One query."""
    return s.scalar(select(func.count(Ndr.id)).where(*_delivery_scope(filters))) or 0


def _deliveries_listing(filters: _Filters) -> Select:
    """One page of deliveries with no chat: the ones not contacted yet first, then the newest failure."""
    settled = Ndr.outreach_done_at.is_not(None)
    status = case((settled, "settled"), else_="new")
    stmt = select(
        Ndr.id,
        Ndr.awb,
        Ndr.customer_name,
        Ndr.city,
        Ndr.brand,
        Ndr.reason_code,
        Ndr.preferred_language,
        status.label("status"),
        FAILED_AT.label("failed_at"),
    ).where(*_delivery_scope(filters))
    return (
        stmt.order_by(case((settled, 1), else_=0), FAILED_AT.desc(), Ndr.id.desc())
        .offset((filters.page - 1) * PAGE_SIZE)
        .limit(PAGE_SIZE)
    )


def _contains(text: str) -> str:
    """A pattern for "contains this", with % and _ and the escape character taken literally."""
    safe = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{safe}%"


def _status() -> ColumnElement[str]:
    """A chat's status, worked out in the database. The desk check comes first."""
    return case(
        (_needs_desk(), "desk"),
        (Conversation.outcome == Outcome.BOOKED.value, "booked"),
        (Conversation.outcome == Outcome.RETURNED.value, "returned"),
        (Conversation.step == Step.WAITING.value, "waiting"),
        (Conversation.step.in_(_IN_PROGRESS), "progress"),
        else_="closed",
    )


def _needs_desk() -> ColumnElement[bool]:
    """A person has to look: the chat went to the desk, no reply came, a person took over, or a change is unsaved."""
    # Nobody may write to a customer who said STOP, so a taken-over chat has nothing left to do then.
    taken_over = and_(Conversation.control == CONTROL_DESK, Conversation.step != Step.OPTED_OUT.value)
    return or_(
        Conversation.step == Step.WITH_DESK.value,
        Conversation.no_reply_at.is_not(None),
        taken_over,
        _unsaved(),
    )


def _unsaved() -> ColumnElement[bool]:
    """A write the desk was told about, which the TMS has neither confirmed nor refused."""
    return (
        select(TmsWrite.id)
        .where(
            TmsWrite.ndr_pk == Ndr.id,
            TmsWrite.desk_alerted_at.is_not(None),
            TmsWrite.status.not_in((WriteStatus.CONFIRMED.value, WriteStatus.REJECTED.value)),
        )
        .exists()
    )


def _handover() -> ColumnElement[str | None]:
    """The reason the last time the chat went to the desk."""
    return (
        select(TimelineEvent.detail)
        .where(TimelineEvent.ndr_pk == Ndr.id, TimelineEvent.event == HANDED_TO_DESK)
        .order_by(TimelineEvent.id.desc())
        .limit(1)
        .scalar_subquery()
    )


def _last_activity() -> ColumnElement[datetime]:
    """When the last message was, or when the chat started if no message exists yet."""
    last = select(func.max(Message.created_at)).where(Message.conversation_id == Conversation.id).scalar_subquery()
    return func.coalesce(last, Conversation.started_at)


def _row(item: Row, now: datetime) -> _Row:
    return _Row(
        id=item.id,
        awb=item.awb,
        customer=item.customer_name,
        city=item.city or "",
        brand=item.brand,
        reason=_reason_label(item.reason_code),
        language=LANGUAGES.get(item.language, item.language),
        status=item.status,
        status_text=_status_text(item),
        ago=_ago(item.last_at, now),
    )


def _delivery_row(item: Row, now: datetime) -> _Row:
    """One delivery with no chat. The language shown is the one its chat would start in."""
    language = first_language(item.preferred_language, item.city).value
    return _Row(
        id=item.id,
        awb=item.awb,
        customer=item.customer_name,
        city=item.city or "",
        brand=item.brand,
        reason=_reason_label(item.reason_code),
        language=LANGUAGES[language],
        status=item.status,
        status_text="No chat needed" if item.status == "settled" else NEW_LABEL,
        ago=_ago(item.failed_at, now),
    )


def _status_text(item: Row) -> str:
    if item.status == "desk":
        reason = _desk_reason(item)
        return f"Needs the desk: {reason}" if reason else "Needs the desk"
    if item.status == "closed":
        if item.step == Step.OPTED_OUT.value:
            return "Opted out"
        return _CLOSED_TEXT.get(item.outcome or "", "Closed")
    return _STATUS_TEXT[item.status]


def _desk_reason(item: Row) -> str:
    """The most urgent reason first: an unsaved change, a takeover, a silent customer, then the last handover."""
    if item.unsaved:
        return "a change is not saved in the TMS"
    if item.control == CONTROL_DESK:
        return "taken over"
    if item.no_reply_at is not None:
        return "no reply"
    return item.handover or ""


def _reason_label(code: str) -> str:
    return REASON_LABELS.get(code, code.replace("_", " ").capitalize())


def _ago(last: datetime, now: datetime) -> str:
    minutes = int((now - last).total_seconds() // 60)
    if minutes < 60:
        return f"{max(minutes, 0)} min ago"
    hours = minutes // 60
    if hours < 24:
        return f"{hours} h ago"
    return f"{hours // 24} d ago"


def _render(template: str, status_code: int = 200, **values: object) -> HTMLResponse:
    html = _TEMPLATES.get_template(template).render(values)
    return HTMLResponse(html, status_code=status_code, headers=HEADERS)
