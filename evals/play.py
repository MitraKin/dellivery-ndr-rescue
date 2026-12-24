"""Plays one sample chat through the eval hooks, the way the organisers' tests do, and records what happened.

Each chat gets its own app, fake TMS and temporary database, all deleted afterwards. Nothing is read from the
environment or from .env: every setting is passed in. Time is simulated: the chat starts at 10:00 IST and jumps
forward whenever the harness sleeps on the clock, while the AI's real time still counts.
"""

import tempfile
import threading
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import TypeVar

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.agent.chats import BOT, MESSAGE_UNDERSTOOD
from app.agent.types import Step
from app.clock import IST, Clock, SystemClock
from app.config import Settings
from app.db.models import AiCall, Base, Conversation, Message, TimelineEvent, TmsWrite
from app.db.session import make_engine
from app.main import create_app
from evals.ai import AiLine, ChatAi
from evals.cases import Case
from tests.fake_tms.server import FakeTms

TMS_BASE_URL = "https://tms.test"
APP_SECRET = "eval-app-secret"
CRON_SECRET = "eval-cron-secret"
WEBHOOK_SECRET = "eval-webhook-secret"
# All invented. Indian mobile numbers never start with 1, so this number can't belong to a real customer.
CUSTOMER_NAME = "Ishita Padmanabhan"
CUSTOMER_PHONE = "+911200000789"
OLD_LINE1 = "Plot 12, Old Mill Road"
OLD_PINCODE = "600001"
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday")
# The chats of one week start on Tuesday 22 Dec 2026. Monday is the Monday after it.
FIRST_TUESDAY = date(2026, 12, 22)
CHAT_HOUR = 10
# An hour at a time, so the reminder and then the desk both come due.
TICKS = 3


class HookFailed(Exception):
    """The app did not answer a hook as the organisers' tests expect."""


@dataclass(frozen=True)
class Turn:
    """What happened at one step: the opening, one customer message, or one tick of the clock."""

    said: str | None
    replies: tuple[str, ...]
    keys: tuple[str, ...]
    writes: tuple[str, ...]
    understood: str | None


@dataclass(frozen=True)
class AiUse:
    """One row of ai_calls. The text that was sent is never kept."""

    model: str
    input_tokens: int | None
    output_tokens: int | None
    result: str
    duration_ms: int


@dataclass(frozen=True)
class Played:
    """The whole chat, as the harness saw it at the end."""

    turns: tuple[Turn, ...]
    today: date
    step: str
    outcome: str | None
    language: str
    with_desk: bool
    bookings: tuple[str, ...]
    shipment: dict[str, object]
    leaks: int
    ai_calls: tuple[AiUse, ...]


class PlayClock:
    """Starts at the chat's time and runs like a real clock. sleep() jumps it forward without waiting."""

    def __init__(self, start: datetime) -> None:
        self._start = start
        self._real: Clock = SystemClock()
        self._began = self._real.now()
        self._jumped = timedelta(0)
        self._lock = threading.Lock()

    def now(self) -> datetime:
        with self._lock:
            return self._start + (self._real.now() - self._began) + self._jumped

    def sleep(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("cannot sleep for a negative time")
        with self._lock:
            self._jumped += timedelta(seconds=seconds)


def chat_day(weekday: str) -> date:
    """The date of a weekday in the sample week."""
    return FIRST_TUESDAY + timedelta(days=(WEEKDAYS.index(weekday) - 1) % 7)


def old_address(city: str) -> dict[str, object]:
    """The address on the invented shipment before any change."""
    return {"line1": OLD_LINE1, "landmark": None, "city": city, "pincode": OLD_PINCODE}


def play(case: Case, line: AiLine) -> Played:
    """Play the chat and return what happened. CallLimitReached and HookFailed are not caught here."""
    today = chat_day(case.weekday)
    start = datetime(today.year, today.month, today.day, CHAT_HOUR, tzinfo=IST)
    clock = PlayClock(start)
    fake = FakeTms(clock)
    awb = str(fake.add_ndr(**_shipment_changes(case))["awb"])
    ai = line.chat(case, _secrets(case))
    with tempfile.TemporaryDirectory(prefix="eval-chat-", ignore_cleanup_errors=True) as folder:
        settings = _settings(line, fake.api_key, Path(folder) / "chat.sqlite3")
        _create_tables(settings.database_url)
        app = create_app(settings, transport=fake.transport(), ai_transport=ai, clock=clock)
        with TestClient(app) as client:
            return _run(case, client, app, fake, awb, ai, clock, settings, today)


def _run(
    case: Case,
    client: TestClient,
    app: FastAPI,
    fake: FakeTms,
    awb: str,
    ai: ChatAi,
    clock: PlayClock,
    settings: Settings,
    today: date,
) -> Played:
    sessions: sessionmaker[Session] = app.state.sessions
    watch = _Watch(sessions)
    started = _post(client, "/api/eval/conversations", {"awb": awb, "tms_api_key": fake.api_key})
    conversation_id = str(started["conversation_id"])
    turns = [watch.turn(None)]
    for text in case.customer_turns:
        _post(client, f"/api/eval/conversations/{conversation_id}/messages", {"text": text})
        turns.append(watch.turn(text))
    if case.gold.action == "opt_out":
        _post(client, f"/api/eval/conversations/{conversation_id}/messages", {"text": "hello"})
        turns.append(watch.turn("hello"))
    if case.gold.action in ("opt_out", "no_reply"):
        for _ in range(TICKS):
            clock.sleep(3600)
            _tick(client, settings)
            turns.append(watch.turn(None))
    return _end_state(sessions, fake, awb, conversation_id, tuple(turns), ai, today)


def _end_state(
    sessions: sessionmaker[Session],
    fake: FakeTms,
    awb: str,
    conversation_id: str,
    turns: tuple[Turn, ...],
    ai: ChatAi,
    today: date,
) -> Played:
    with sessions() as session:
        conversation = session.scalars(select(Conversation).where(Conversation.public_id == conversation_id)).one()
        rows = session.scalars(select(AiCall).where(AiCall.conversation_id == conversation.id).order_by(AiCall.id))
        uses = tuple(
            AiUse(
                model=row.model,
                input_tokens=row.input_tokens,
                output_tokens=row.output_tokens,
                result=row.result,
                duration_ms=row.duration_ms,
            )
            for row in rows
        )
        step = str(conversation.step)
        with_desk = step == Step.WITH_DESK or conversation.no_reply_at is not None
        outcome, language = conversation.outcome, str(conversation.language)
    record = fake.shipments[awb]
    shipment: dict[str, object] = {
        "status": str(record["status"]),
        "payment_mode": str(record["payment_mode"]),
        "address": dict(_as_dict(record["address"])),
        "opted_out": record["opted_out"] is True,
    }
    return Played(
        turns=turns,
        today=today,
        step=step,
        outcome=outcome,
        language=language,
        with_desk=with_desk,
        bookings=tuple(fake.bookings(awb)),
        shipment=shipment,
        leaks=ai.leaks,
        ai_calls=uses,
    )


def _as_dict(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError("the fake TMS holds an address that is not a mapping")
    return value


def _settings(line: AiLine, tms_key: str, database: Path) -> Settings:
    """Every setting is given here, so no environment variable or .env file can change the run."""
    return Settings(
        _env_file=None,
        tms_base_url=TMS_BASE_URL,
        tms_api_key=SecretStr(tms_key),
        database_url=f"sqlite:///{database.as_posix()}",
        app_secret=SecretStr(APP_SECRET),
        cron_secret=SecretStr(CRON_SECRET),
        webhook_secret=SecretStr(WEBHOOK_SECRET),
        tms_timeout_seconds=10,
        write_budget_seconds=45,
        desk_alert_seconds=900,
        cmd_api_key=SecretStr(line.api_key),
        cmd_model=line.model,
        cmd_base_url=line.base_url,
        ai_timeout_seconds=10,
        turn_budget_seconds=45,
        eval_hooks_enabled=True,
        desk_contact="desk@eval.invalid",
        console_password=None,
        auto_start_hours=0,
        reminder_minutes=60,
        desk_minutes=120,
    )


def _create_tables(url: str) -> None:
    engine = make_engine(url)
    try:
        Base.metadata.create_all(engine)
    finally:
        engine.dispose()


def _shipment_changes(case: Case) -> dict[str, object]:
    return {
        "brand": case.brand,
        "reason_code": case.reason_code,
        "customer": {"name": CUSTOMER_NAME, "phone": CUSTOMER_PHONE, "preferred_language": None},
        "address": old_address(case.city),
    }


def _address_secrets(line: str | None) -> list[str]:
    """The whole address line, and each part between commas, so that a partly masked address still counts."""
    if not line:
        return []
    return [line, *(part.strip() for part in line.split(","))]


def _secrets(case: Case) -> frozenset[str]:
    """Personal details the AI must never see. The harness looks for these in every request."""
    gold = case.gold
    found = [
        *CUSTOMER_NAME.split(),
        CUSTOMER_PHONE[-10:],
        OLD_PINCODE,
        gold.pincode,
        gold.must_reject_pincode,
        *case.private,
        *_address_secrets(OLD_LINE1),
        *_address_secrets(gold.line1),
        *_address_secrets(gold.landmark),
    ]
    return frozenset(item for item in found if item)


def _post(client: TestClient, url: str, body: dict[str, object]) -> dict[str, object]:
    response = client.post(url, json=body)
    if response.status_code != 200:
        raise HookFailed(f"{url} answered {response.status_code}")
    return response.json()


def _tick(client: TestClient, settings: Settings) -> None:
    response = client.post(
        "/api/cron/tick",
        headers={"Authorization": f"Bearer {settings.cron_secret.get_secret_value()}"},
    )
    if response.status_code != 200:
        raise HookFailed(f"the tick answered {response.status_code}")


_Row = TypeVar("_Row", Message, TmsWrite, TimelineEvent)


class _Watch:
    """Reads what the app wrote since the last look, so each turn gets only its own rows."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions
        self._last: dict[str, int] = {"messages": 0, "writes": 0, "events": 0}

    def turn(self, said: str | None) -> Turn:
        with self._sessions() as session:
            messages = self._since(session, Message, "messages")
            writes = self._since(session, TmsWrite, "writes")
            events = self._since(session, TimelineEvent, "events")
        bot = [message for message in messages if message.sender == BOT]
        understood = [event.detail for event in events if event.event == MESSAGE_UNDERSTOOD]
        return Turn(
            said=said,
            replies=tuple(message.text for message in bot),
            keys=tuple(key for message in bot for key in _keys(message.template)),
            writes=tuple(write.action for write in writes),
            understood=understood[-1] if understood else None,
        )

    def _since(self, session: Session, model: type[_Row], name: str) -> list[_Row]:
        rows = list(session.scalars(select(model).where(model.id > self._last[name]).order_by(model.id)))
        if rows:
            self._last[name] = rows[-1].id
        return rows


def _keys(template: str | None) -> tuple[str, ...]:
    return tuple(part for part in (template or "").split(",") if part)
