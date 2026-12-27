"""Scheduled work for chats: starting chats for new failed deliveries, and following up customers who are silent.

Reminders use no TMS or AI. Starting a chat reads the shipment from the TMS first, outside any transaction, and
only then locks the NDR's row. Each chat is handled in its own short transaction that locks it first, so a customer
who writes, a person who takes over or a second run at the same moment is seen before anything is done.
"""

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum, auto

from sqlalchemy import ColumnElement, Select, exists, func, select, update
from sqlalchemy.orm import Session, sessionmaker

from app.agent.chats import (
    BOT,
    CONTROL_BOT,
    DESK,
    HANDED_TO_DESK,
    REMINDER_SENT,
    lock_chat,
    may_speak,
    state_of,
)
from app.agent.decide import remind
from app.agent.opening import ARRANGEMENTS, Opener
from app.agent.optouts import add_opt_out, is_opted_out, phone_hash
from app.agent.replies import ReplyKey
from app.agent.saving import Saver
from app.agent.speaker import Speaker
from app.agent.types import Language, Step
from app.brands import Brands
from app.clock import IST, Clock
from app.db.models import Conversation, Message, Ndr, TmsWrite
from app.security import SecretBox
from app.timeline import record
from app.tms.schemas import Shipment
from app.tms.writes import WriteStatus

# The steps where the next move is the customer's.
_WAITING_STEPS = (Step.WAITING.value, Step.COLLECTING.value, Step.CONFIRMING.value)
# New contact is only made from the first hour up to, but not including, the last one (IST).
_FIRST_CONTACT_HOUR = 9
_LAST_CONTACT_HOUR = 21
_NO_REPLY = "no reply"
# One run reads at most this many NDRs from the TMS, so it stays inside the rate limit.
START_BATCH = 10
# The shipment status of an NDR the customer can still be rescued from.
OPEN_STATUS = "NDR"
# A failure counts from when the TMS says it was attempted, or from when we received it if it gives no time.
# Public, so that the console sorts the deliveries that have no chat in the same order.
FAILED_AT = func.coalesce(Ndr.attempted_at, Ndr.received_at)

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FollowUps:
    """How many chats one run reminded, and how many it marked for the desk."""

    reminded: int
    handed_over: int


class TestOutcome(Enum):
    """What a press for a test chat led to. The values are the words the console shows."""

    STARTED = "started"
    NONE_LEFT = "none_left"
    TMS_DOWN = "tms_down"


@dataclass(frozen=True)
class TestChat:
    """What a test chat press led to, and the id of the new chat when one was opened."""

    outcome: TestOutcome
    conversation_id: int | None = None


class StartOutcome(Enum):
    """What a press for one delivery's chat led to. The values are the words the console's answer uses."""

    STARTED = "started"
    HAS_CHAT = "has_chat"
    NIGHT = "night"
    NOT_NEEDED = "not_needed"
    TMS_DOWN = "tms_down"
    NOT_FOUND = "not_found"


@dataclass(frozen=True)
class StartResult:
    """What a press led to, and the id of the chat that was started or is already there, when there is one."""

    outcome: StartOutcome
    conversation_id: int | None = None


class _Due(Enum):
    """What a silent chat is due for."""

    REMINDER = auto()
    DESK = auto()


class Outreach:
    """Follows up chats that are waiting for the customer. Holds no state between runs."""

    def __init__(
        self,
        *,
        sessions: sessionmaker[Session],
        clock: Clock,
        box: SecretBox,
        speaker: Speaker,
        opener: Opener,
        saver: Saver,
        brands: Brands,
        auto_start_hours: int,
        reminder_minutes: int,
        desk_minutes: int,
    ) -> None:
        self._sessions = sessions
        self._clock = clock
        self._box = box
        self._speaker = speaker
        self._opener = opener
        self._saver = saver
        self._brands = brands
        self._auto_start_hours = auto_start_hours
        self._reminder_after = timedelta(minutes=reminder_minutes)
        self._desk_after = timedelta(minutes=desk_minutes)

    def start_due(self, account_id: int, deadline: datetime) -> int:
        """Start a chat for each recent failed delivery of this account that has none. Returns how many.

        Nothing starts when the setting is off, outside the hours of contact, or once the deadline has come.
        An NDR that cannot be read is left alone, so the next run tries it again.
        """
        if not self._may_start(deadline):
            return 0
        started = 0
        for ndr_pk, awb in self._new_failures(account_id):
            if not self._may_start(deadline):
                break
            try:
                if self._start_one(account_id, ndr_pk, awb, deadline):
                    started += 1
            except Exception as error:  # noqa: BLE001 - one broken NDR must not stop the others
                # Only the type: the message or traceback could hold customer data.
                _log.error("NDR %d could not be started: %s", ndr_pk, type(error).__name__)
        return started

    def _may_start(self, deadline: datetime) -> bool:
        """True if the setting is on, the hours allow new contact, and the deadline has not come."""
        now = self._clock.now()
        return self._auto_start_hours > 0 and now < deadline and _may_contact(now)

    def start_test_chat(self, account_id: int, reason: str, language: str, deadline: datetime) -> TestChat:
        """Open a chat for the newest failed delivery that matches and has none. Empty filters mean any.

        A person asked for it, so the hours of contact and the automatic setting don't apply. A shipment that gives
        no chat is passed over, and the next one is tried, until the deadline. Nothing is read inside a transaction.
        """
        while self._clock.now() < deadline:
            found = self._newest_unstarted(account_id, reason, language)
            if found is None:
                return TestChat(TestOutcome.NONE_LEFT)
            ndr_pk, awb = found
            shipment = self._saver.read_shipment(account_id, awb, deadline)
            if shipment is None:
                return TestChat(TestOutcome.TMS_DOWN)
            conversation_id = self._open_unless_settled(account_id, ndr_pk, shipment)
            if conversation_id is not None:
                return TestChat(TestOutcome.STARTED, conversation_id)
        return TestChat(TestOutcome.TMS_DOWN)

    def start_chat(self, ndr_pk: int, deadline: datetime) -> StartResult:
        """Start the chat of one failed delivery that a person asked for, unless it needs none.

        The checks run in this order and the first that decides is the answer. The TMS is read with no transaction
        open, and nothing is saved unless a chat is opened or the answer needs a mark on the delivery.
        """
        with self._sessions() as s:
            ndr = s.get(Ndr, ndr_pk)
            if ndr is None:
                return StartResult(StartOutcome.NOT_FOUND)
            current = current_chat(s, ndr_pk)
            account_id, awb, settled = ndr.account_id, ndr.awb, ndr.outreach_done_at is not None
        if current is not None:
            return StartResult(StartOutcome.HAS_CHAT, current)
        if not _may_contact(self._clock.now()):
            return StartResult(StartOutcome.NIGHT)
        if settled:
            return StartResult(StartOutcome.NOT_NEEDED)
        shipment = self._saver.read_shipment(account_id, awb, deadline)
        if shipment is None:
            return StartResult(StartOutcome.TMS_DOWN)
        started = self._open_unless_settled(account_id, ndr_pk, shipment)
        if started is not None:
            return StartResult(StartOutcome.STARTED, started)
        # Someone else may have opened a chat while the TMS was read, so the chat is looked for once more.
        with self._sessions() as s:
            current = current_chat(s, ndr_pk)
        if current is not None:
            return StartResult(StartOutcome.HAS_CHAT, current)
        return StartResult(StartOutcome.NOT_NEEDED)

    def _unstarted(self, account_id: int, *clauses: ColumnElement[bool]) -> Select[tuple[int, str]]:
        """The failed deliveries of this account with no chat and no decision yet, plus the given conditions."""
        return select(Ndr.id, Ndr.awb).where(
            Ndr.account_id == account_id,
            Ndr.outreach_done_at.is_(None),
            ~exists().where(Conversation.ndr_pk == Ndr.id),
            *clauses,
        )

    def _new_failures(self, account_id: int) -> list[tuple[int, str]]:
        """The oldest recent failed deliveries of this account with no chat of any kind and no decision yet."""
        since = self._clock.now() - timedelta(hours=self._auto_start_hours)
        query = self._unstarted(account_id, since <= FAILED_AT).order_by(FAILED_AT, Ndr.id).limit(START_BATCH)
        with self._sessions() as s:
            return [(row.id, row.awb) for row in s.execute(query)]

    def _newest_unstarted(self, account_id: int, reason: str, language: str) -> tuple[int, str] | None:
        """The newest failed delivery of this account that matches the filters and has no chat, or None."""
        clauses: list[ColumnElement[bool]] = []
        if reason:
            clauses.append(Ndr.reason_code == reason)
        if language:
            clauses.append(Ndr.preferred_language == language)
        query = self._unstarted(account_id, *clauses).order_by(FAILED_AT.desc(), Ndr.id.desc()).limit(1)
        with self._sessions() as s:
            row = s.execute(query).first()
        return None if row is None else (row.id, row.awb)

    def _start_one(self, account_id: int, ndr_pk: int, awb: str, deadline: datetime) -> bool:
        """Start the chat for one NDR if it still needs one. True if a chat was opened.

        The TMS is read first, with no transaction open. The rest is shared with the test chats.
        """
        shipment = self._saver.read_shipment(account_id, awb, deadline)
        if shipment is None:
            return False
        return self._open_unless_settled(account_id, ndr_pk, shipment) is not None

    def _open_unless_settled(self, account_id: int, ndr_pk: int, shipment: Shipment) -> int | None:
        """Open the chat for one NDR unless it needs none. Returns the new chat's id, or None.

        Runs after the TMS was read, with no transaction open. The NDR's row is locked first, and a chat that
        appeared in the meantime, such as one from the eval hook, is kept as it is. Every NDR looked at here is
        marked as done, so the next run moves on to the next one.
        """
        with self._sessions.begin() as s:
            # An UPDATE on the row makes any other run or hook wait for this transaction, as the engine's start does.
            s.execute(update(Ndr).where(Ndr.id == ndr_pk).values(id=Ndr.id))
            ndr = s.get(Ndr, ndr_pk)
            if ndr.outreach_done_at is not None or _has_chat(s, ndr_pk):
                return None
            now = self._clock.now()
            ndr.outreach_done_at = now
            hashed = phone_hash(self._box, ndr.customer_phone)
            if shipment.opted_out:
                # Only the TMS knows about this STOP, so keep it for the next shipment too.
                add_opt_out(s, account_id, hashed, now)
                return None
            if shipment.status != OPEN_STATUS or is_opted_out(s, account_id, hashed) or _arranged(s, ndr_pk):
                return None
            started = self._opener.open_chat(s, ndr_pk, account_id, True, now)
            return s.scalar(select(Conversation.id).where(Conversation.public_id == started.public_id))

    def follow_up(self, deadline: datetime) -> FollowUps:
        """Remind or mark every chat that is due. No new chat is started once the deadline has come."""
        done: list[_Due] = []
        for conversation_id in self._silent_chats():
            if self._clock.now() >= deadline:
                break
            try:
                due = self._follow_up_chat(conversation_id)
            except Exception as error:  # noqa: BLE001 - one broken chat must not stop the others
                # Only the type: the message or traceback could hold customer data.
                _log.error("Conversation %d could not be followed up: %s", conversation_id, type(error).__name__)
                continue
            if due is not None:
                done.append(due)
        return FollowUps(reminded=done.count(_Due.REMINDER), handed_over=done.count(_Due.DESK))

    def _silent_chats(self) -> list[int]:
        """The chats that are due for something, longest silent first. Each is checked again under its lock.

        Only these are locked, so a slow database can't spend the whole run on chats that are not due.
        """
        last_messages = select(func.max(Message.id)).group_by(Message.conversation_id)
        query = (
            select(Conversation, Message)
            .join(Message, Message.conversation_id == Conversation.id)
            .where(
                Message.id.in_(last_messages),
                Message.sender.in_((BOT, DESK)),
                Conversation.step.in_(_WAITING_STEPS),
                Conversation.control == CONTROL_BOT,
                Conversation.replaced_at.is_(None),
                Conversation.no_reply_at.is_(None),
            )
            .order_by(Message.created_at, Message.id)
        )
        now = self._clock.now()
        with self._sessions() as s:
            return [conv.id for conv, last in s.execute(query) if self._due(conv, last, now) is not None]

    def _follow_up_chat(self, conversation_id: int) -> _Due | None:
        """Do what this chat is due for, if it is still waiting. None if there was nothing to do."""
        with self._sessions.begin() as s:
            lock_chat(s, conversation_id)
            now = self._clock.now()
            conv = s.get(Conversation, conversation_id)
            if conv.step not in _WAITING_STEPS or not may_speak(conv) or conv.no_reply_at is not None:
                return None
            ndr = s.get(Ndr, conv.ndr_pk)
            if is_opted_out(s, ndr.account_id, phone_hash(self._box, ndr.customer_phone)):
                # They said STOP on another shipment. End this chat without a message, and without an
                # opt-out event, which would make settle send the TMS a second opt-out.
                conv.step = Step.OPTED_OUT.value
                conv.closed_at = now
                return None
            last = s.scalars(
                select(Message).where(Message.conversation_id == conv.id).order_by(Message.id.desc()).limit(1)
            ).one()
            due = self._due(conv, last, now)
            if due is _Due.REMINDER:
                self._remind(s, conv, ndr, now)
            elif due is _Due.DESK:
                # The step is kept, so a late answer is still understood.
                conv.no_reply_at = now
                record(s, ndr.id, HANDED_TO_DESK, _NO_REPLY, BOT, now)
            return due

    def _due(self, conv: Conversation, last: Message, now: datetime) -> _Due | None:
        """Silence is counted from our last message, so a late run still gives the customer the full wait."""
        if last.sender not in (BOT, DESK):
            return None
        silent = now - last.created_at
        if (last.template or "").split(",")[0] == ReplyKey.REMINDER.value:
            return _Due.DESK if silent >= self._desk_after - self._reminder_after else None
        if conv.reminded_at is not None:
            return _Due.DESK if silent >= self._desk_after else None
        if silent >= self._reminder_after and _may_contact(now):
            return _Due.REMINDER
        return None

    def _remind(self, s: Session, conv: Conversation, ndr: Ndr, now: datetime) -> None:
        """Send the reminder and keep what it repeats. Runs inside the caller's transaction."""
        decision = remind(state_of(conv), now, self._brands.get(ndr.brand).allowed)
        after = decision.state
        conv.step = after.step.value
        conv.request = after.request.model_dump(mode="json")
        conv.asked_for = after.asked_for.value if after.asked_for else None
        conv.reminded_at = now
        self._speaker.say(
            s,
            conv,
            brand=ndr.brand,
            language=Language(conv.language),
            reply_to=None,
            replies=decision.replies,
            now=now,
        )
        record(s, ndr.id, REMINDER_SENT, None, BOT, now)


def _may_contact(now: datetime) -> bool:
    """False at night, when new contact is held."""
    return _FIRST_CONTACT_HOUR <= now.astimezone(IST).hour < _LAST_CONTACT_HOUR


def _has_chat(s: Session, ndr_pk: int) -> bool:
    """True if the NDR has a chat of any kind, including one that was replaced."""
    return s.scalar(select(Conversation.id).where(Conversation.ndr_pk == ndr_pk).limit(1)) is not None


def current_chat(s: Session, ndr_pk: int) -> int | None:
    """The id of the NDR's current chat, the one that was not replaced, or None if it has none."""
    query = select(Conversation.id).where(Conversation.ndr_pk == ndr_pk, Conversation.replaced_at.is_(None))
    return s.scalar(query.limit(1))


def _arranged(s: Session, ndr_pk: int) -> bool:
    """True if a re-attempt or a return was asked for and has not been refused.

    The same check as Opener's, which is private to it. Kept here so an NDR that is already arranged gets no chat.
    """
    found = s.scalar(
        select(TmsWrite.id)
        .where(
            TmsWrite.ndr_pk == ndr_pk,
            TmsWrite.action.in_(ARRANGEMENTS),
            TmsWrite.status != WriteStatus.REJECTED.value,
        )
        .limit(1)
    )
    return found is not None
