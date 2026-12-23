"""Scheduled work with customers who have not answered: one reminder, and after that the desk.

No TMS or AI is used. Each chat is handled in its own short transaction that locks it first, so a customer
who writes, a person who takes over or a second run at the same moment is seen before anything is done.
"""

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum, auto

from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from app.agent.chats import (
    BOT,
    CONTROL_BOT,
    HANDED_TO_DESK,
    REMINDER_SENT,
    lock_chat,
    may_speak,
    state_of,
)
from app.agent.decide import remind
from app.agent.optouts import is_opted_out, phone_hash
from app.agent.replies import ReplyKey
from app.agent.speaker import Speaker
from app.agent.types import Language, Step
from app.clock import IST, Clock
from app.db.models import Conversation, Message, Ndr
from app.security import SecretBox
from app.timeline import record

# The steps where the next move is the customer's.
_WAITING_STEPS = (Step.WAITING.value, Step.COLLECTING.value, Step.CONFIRMING.value)
# New contact is only made from the first hour up to, but not including, the last one (IST).
_FIRST_CONTACT_HOUR = 9
_LAST_CONTACT_HOUR = 21
_NO_REPLY = "no reply"

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FollowUps:
    """How many chats one run reminded, and how many it marked for the desk."""

    reminded: int
    handed_over: int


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
        reminder_minutes: int,
        desk_minutes: int,
    ) -> None:
        self._sessions = sessions
        self._clock = clock
        self._box = box
        self._speaker = speaker
        self._reminder_after = timedelta(minutes=reminder_minutes)
        self._desk_after = timedelta(minutes=desk_minutes)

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
                Message.sender == BOT,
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
        if last.sender != BOT:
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
        decision = remind(state_of(conv), now)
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
