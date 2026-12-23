"""Web chat: the customer's page and the message form.

Anyone who has the link can read the chat, so nothing here logs the path, and no answer may be
stored, indexed or passed on to another site.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Form, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from jinja2 import Environment, FileSystemLoader
from markupsafe import Markup, escape
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.agent.engine import BOT, CUSTOMER, ConversationNotFound
from app.agent.replies import ReplyKey
from app.clock import IST
from app.db.models import Conversation, Message, Ndr

router = APIRouter()

HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "X-Robots-Tag": "noindex, nofollow",
    "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
}
# Only replies that carry our payment link may have a clickable address.
LINK_KEYS = frozenset({ReplyKey.SAVED_PREPAID, ReplyKey.PAYMENT_LINK})
_LINK = re.compile(r"https://[^\s<]+")
_templates = Environment(loader=FileSystemLoader(Path(__file__).parents[1] / "web" / "templates"), autoescape=True)


@dataclass(frozen=True)
class _Bubble:
    """One message as the page shows it."""

    mine: bool
    body: Markup
    time: str


@dataclass(frozen=True)
class _Chat:
    """What the page may show: the brand and the messages, never the customer's details."""

    brand: str
    bubbles: list[_Bubble]


@router.get("/chat/{public_id}")
def page(request: Request, public_id: str) -> HTMLResponse:
    """The whole chat page."""
    chat = _load(request.app.state.sessions, public_id)
    if chat is None:
        return _not_found()
    return _render("chat.html", public_id=public_id, brand=chat.brand, bubbles=chat.bubbles)


@router.get("/chat/{public_id}/messages")
def messages(request: Request, public_id: str) -> HTMLResponse:
    """Only the message list, which the page asks for again and again."""
    return _message_list(request.app.state.sessions, public_id)


@router.post("/chat/{public_id}/messages")
async def send(request: Request, public_id: str, text: Annotated[str, Form()] = "") -> Response:
    """Pass the customer's message to the agent and answer once it is done."""
    return await run_in_threadpool(_send, request, public_id, text)


def _send(request: Request, public_id: str, text: str) -> Response:
    # A blank message would count as an unclear reply, and two of those hand the chat to the desk.
    if text.strip():
        try:
            request.app.state.engine.handle(public_id, text)
        except ConversationNotFound:
            return _not_found()
    if "HX-Request" not in request.headers:
        # Without JavaScript the browser shows whatever we return, so send it back to the whole page.
        return RedirectResponse(f"/chat/{public_id}#latest", status_code=303, headers=HEADERS)
    return _message_list(request.app.state.sessions, public_id)


def _message_list(sessions: sessionmaker[Session], public_id: str) -> HTMLResponse:
    chat = _load(sessions, public_id)
    if chat is None:
        return _not_found()
    return _render("messages.html", bubbles=chat.bubbles)


def _load(sessions: sessionmaker[Session], public_id: str) -> _Chat | None:
    with sessions() as s:
        found = s.execute(
            select(Conversation.id, Ndr.brand)
            .join(Ndr, Ndr.id == Conversation.ndr_pk)
            .where(Conversation.public_id == public_id)
        ).one_or_none()
        if found is None:
            return None
        rows = s.scalars(select(Message).where(Message.conversation_id == found.id).order_by(Message.id))
        return _Chat(found.brand, [_bubble(row) for row in rows])


def _bubble(message: Message) -> _Bubble:
    sent = message.created_at.astimezone(IST)
    return _Bubble(
        mine=message.sender == CUSTOMER,
        body=_body(message),
        time=sent.strftime("%I:%M %p").lstrip("0").lower(),
    )


def _body(message: Message) -> Markup:
    """The text as safe HTML. It is escaped first, so the only tags in it are links we add."""
    text = str(escape(message.text))
    keys = set((message.template or "").split(","))
    if message.sender == BOT and keys & LINK_KEYS:
        text = _LINK.sub(r'<a href="\g<0>" target="_blank" rel="noopener noreferrer">\g<0></a>', text)
    return Markup(text)


def _not_found() -> HTMLResponse:
    """The same plain page for every unknown link, with nothing about any shipment."""
    return _render("not_found.html", status_code=404)


def _render(template: str, status_code: int = 200, **values: object) -> HTMLResponse:
    html = _templates.get_template(template).render(values)
    return HTMLResponse(html, status_code=status_code, headers=HEADERS)
