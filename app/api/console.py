"""The ops console, for desk staff: a login, and a live list of every current chat.

Nothing here calls the TMS or the AI. The pages only read the database, and the list is
built with three queries at most, however many chats there are.
"""

import hmac
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Annotated
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.routing import APIRoute
from jinja2 import Environment, FileSystemLoader
from sqlalchemy import ColumnElement, Select, case, func, or_, select
from sqlalchemy.engine import Row
from sqlalchemy.orm import Session
from starlette.datastructures import QueryParams

from app.agent.chats import CONTROL_DESK, HANDED_TO_DESK
from app.agent.types import Outcome, Step
from app.api.chat import HEADERS
from app.db.models import Conversation, Message, Ndr, TimelineEvent, TmsWrite
from app.security import SecretBox
from app.tms.writes import WriteStatus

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
LANGUAGES = {"en": "English", "hi": "Hindi", "hinglish": "Hinglish", "ta": "Tamil"}
REASON_LABELS = {
    "CUSTOMER_NOT_REACHABLE": "Customer not reachable",
    "ADDRESS_ISSUE": "Address issue",
    "FUTURE_DELIVERY_REQUESTED": "Future delivery requested",
    "CUSTOMER_REFUSED": "Customer refused",
    "COD_NOT_READY": "COD not ready",
}
_STATUS_TEXT = {"booked": "Booked", "returned": "Returned", "waiting": "Waiting", "progress": "In progress"}
_CLOSED_TEXT = {
    Outcome.ABUSE.value: "Closed: abuse",
    # After two abusive messages we say once that we stop replying. That is also a close for abuse.
    Outcome.STOPPED_REPLYING.value: "Closed: abuse",
    Outcome.ALREADY_ARRANGED.value: "Closed: already arranged",
}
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

    def query(self, path: str = "/console", **changes: str | int) -> str:
        """An address for these filters with the changes made. Empty values and page 1 are left out."""
        values = replace(self, **changes)
        pairs = [
            ("status", values.status),
            ("brand", values.brand),
            ("reason", values.reason),
            ("language", values.language),
            ("awb", values.awb),
            ("page", str(values.page) if values.page > 1 else ""),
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
    """The tabs and one page of rows, with the links between pages."""

    tabs: list[_Tab]
    rows: list[_Row]
    total: int
    poll: str
    prev_href: str | None
    next_href: str | None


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


def _signature(request: Request, end: int, password: str) -> str:
    """Signs the end time with the password, so that a new password ends every old login.

    The secret box is built from settings on each call: the app does not keep it on its state.
    """
    box = SecretBox(request.app.state.settings.app_secret.get_secret_value())
    return box.fingerprint(f"console|{end}|{password}")


def _logged_in(request: Request) -> bool:
    """A strange or old cookie is simply not logged in, never an error."""
    end_text, _, signature = request.cookies.get(COOKIE, "").partition(".")
    password = _password(request)
    if password is None or not end_text.isdigit():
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
    """The whole console: the filters, the tabs and the list."""
    filters = _filters(request.query_params)
    with request.app.state.sessions() as s:
        brands, reasons = _choices(s)
        board = _board(s, request.app.state.clock.now(), filters)
    return _render(
        "console.html",
        filters=filters,
        board=board,
        brands=brands,
        reasons=[(code, _reason_label(code)) for code in reasons],
        languages=list(LANGUAGES.items()),
    )


@router.get("/console/rows")
def rows(request: Request) -> HTMLResponse:
    """Only the tabs and the table, which the page asks for again every 5 seconds."""
    filters = _filters(request.query_params)
    with request.app.state.sessions() as s:
        board = _board(s, request.app.state.clock.now(), filters)
    return _render("console_rows.html", filters=filters, board=board)


def _filters(params: QueryParams) -> _Filters:
    """Reads the address. A strange status or page is treated as not given, never as an error."""
    status = params.get("status", "")
    return _Filters(
        status=status if status in STATUS_TABS else "",
        brand=params.get("brand", "").strip(),
        reason=params.get("reason", "").strip(),
        language=params.get("language", "").strip(),
        awb=params.get("awb", "").strip(),
        page=_page(params.get("page", "")),
    )


def _page(text: str) -> int:
    try:
        return max(1, int(text))
    except ValueError:
        return 1


def _board(s: Session, now: datetime, filters: _Filters) -> _Board:
    """The tabs and one page of rows, with at most two queries."""
    counts = _counts(s, filters)
    total = counts.get(filters.status, 0) if filters.status else sum(counts.values())
    found: list[Row] = []
    # Past the last page there is nothing to fetch. This also keeps huge page numbers out of SQL.
    if (filters.page - 1) * PAGE_SIZE < total:
        found = list(s.execute(_listing(filters)).all())
    return _Board(
        tabs=_tabs(counts, filters),
        rows=[_row(item, now) for item in found],
        total=total,
        poll=filters.query("/console/rows"),
        prev_href=filters.query(page=filters.page - 1) if filters.page > 1 else None,
        next_href=filters.query(page=filters.page + 1) if filters.page * PAGE_SIZE < total else None,
    )


def _tabs(counts: dict[str, int], filters: _Filters) -> list[_Tab]:
    """The status tabs. Their counts ignore the status tab itself, but keep the other filters."""
    tabs = []
    for key, label in {"all": "All", **STATUS_TABS}.items():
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
    """The conditions every query shares. Only the current chat of each shipment counts."""
    clauses: list[ColumnElement[bool]] = [Conversation.replaced_at.is_(None)]
    if filters.brand:
        clauses.append(Ndr.brand == filters.brand)
    if filters.reason:
        clauses.append(Ndr.reason_code == filters.reason)
    if filters.language:
        clauses.append(Conversation.language == filters.language)
    if filters.awb:
        clauses.append(Ndr.awb.ilike(_contains(filters.awb), escape="\\"))
    return clauses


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
    return or_(
        Conversation.step == Step.WITH_DESK.value,
        Conversation.no_reply_at.is_not(None),
        Conversation.control == CONTROL_DESK,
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
    """The most urgent reason first: an unsaved change, then a silent customer, then the last handover."""
    if item.unsaved:
        return "a change is not saved in the TMS"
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
