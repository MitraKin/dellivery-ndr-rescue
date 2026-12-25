"""What a person on the desk can do to a chat: take it over, write to the customer, hand it back or close it.

Every press runs in short transactions that lock the chat's row first. The bot's turn is taken only when the bot
must be quiet before the chat goes back to it, and the TMS and the AI are never called inside a transaction.
The engine passes in the few steps that need them.
"""

from collections.abc import Callable
from datetime import datetime, timedelta
from enum import StrEnum

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.agent.chats import (
    CONTROL_BOT,
    CONTROL_DESK,
    CONVERSATION_CLOSED,
    CUSTOMER,
    CUSTOMER_OPTED_OUT,
    DESK,
    HANDED_BACK,
    TAKEN_OVER,
    lock_chat,
)
from app.agent.optouts import add_opt_out, is_opted_out, phone_hash
from app.agent.types import Outcome, RescueRequest, Step
from app.clock import Clock
from app.db.models import Conversation, Message, Ndr, TmsWrite
from app.security import SecretBox
from app.timeline import record
from app.tms.writes import WriteAction, WriteSource, WriteStatus

MESSAGE_LIMIT = 1000
# Handing back makes the shipment older than the bot's own freshness limit, so the next yes reads it again.
STALE_READ = timedelta(minutes=11)
_UNFINISHED = (WriteStatus.PENDING, WriteStatus.SENT)


class DeskAnswer(StrEnum):
    """What a press or a message led to. Only DONE changed anything."""

    DONE = "done"
    NOT_FOUND = "not_found"
    REPLACED = "replaced"
    OPTED_OUT = "opted_out"
    NOT_TAKEN_OVER = "not_taken_over"
    EMPTY = "empty"
    TOO_LONG = "too_long"
    BUSY = "busy"
    UNCLEAR = "unclear"


class Desk:
    """The desk's presses on one chat. Holds no state between calls; everything is in the database."""

    def __init__(
        self,
        *,
        sessions: sessionmaker[Session],
        clock: Clock,
        box: SecretBox,
        turn_budget_seconds: float,
        take_turn: Callable[[int, datetime], datetime | None],
        release_turn: Callable[[int, datetime], None],
        answer_through: Callable[[int, int, datetime], None],
        send_opt_out: Callable[[int, datetime, WriteSource], None],
    ) -> None:
        self._sessions = sessions
        self._clock = clock
        self._box = box
        self._turn_budget_seconds = turn_budget_seconds
        self._take_turn = take_turn
        self._release_turn = release_turn
        self._answer_through = answer_through
        self._send_opt_out = send_opt_out

    def take_over(self, conversation_id: int) -> DeskAnswer:
        """The bot is silent from now on. A second press changes nothing."""
        now = self._clock.now()
        with self._sessions.begin() as s:
            conv = _lock(s, conversation_id)
            refused = self._refusal(s, conv, need_desk=False)
            if refused is not None:
                return refused
            if conv.control == CONTROL_DESK:
                return DeskAnswer.DONE
            conv.control = CONTROL_DESK
            conv.no_reply_at = None
            record(s, conv.ndr_pk, TAKEN_OVER, None, DESK, now)
            return DeskAnswer.DONE

    def say(self, conversation_id: int, text: str) -> DeskAnswer:
        """Save one message from the desk. The text is already cleaned of control characters."""
        words = text.strip()
        now = self._clock.now()
        with self._sessions.begin() as s:
            conv = _lock(s, conversation_id)
            refused = self._refusal(s, conv, need_desk=True)
            if refused is not None:
                return refused
            if not words:
                return DeskAnswer.EMPTY
            if len(words) > MESSAGE_LIMIT:
                return DeskAnswer.TOO_LONG
            s.add(Message(conversation_id=conv.id, sender=DESK, text=words, created_at=now))
            return DeskAnswer.DONE

    def hand_back(self, conversation_id: int) -> DeskAnswer:
        """Give the chat back to the bot, which answers the customer's last message if it was unanswered."""
        return self._leave_bot(conversation_id, close=False)

    def close(self, conversation_id: int) -> DeskAnswer:
        """End the chat without a result unless the TMS already confirmed one. The bot answers nothing."""
        return self._leave_bot(conversation_id, close=True)

    def opt_out_for(self, conversation_id: int) -> DeskAnswer:
        """The customer asked the desk to stop. Same as STOP, except the customer gets no message.

        The TMS is told afterwards. If it is down now, the write queue sends it on a later tick.
        """
        now = self._clock.now()
        with self._sessions.begin() as s:
            conv = _lock(s, conversation_id)
            refused = self._refusal(s, conv, need_desk=True)
            if refused is not None:
                return refused
            ndr = s.get(Ndr, conv.ndr_pk)
            add_opt_out(s, ndr.account_id, phone_hash(self._box, ndr.customer_phone), now)
            conv.step = Step.OPTED_OUT.value
            conv.closed_at = conv.closed_at or now
            record(s, ndr.id, CUSTOMER_OPTED_OUT, None, DESK, now)
            ndr_pk = ndr.id
        self._send_opt_out(ndr_pk, self._deadline(), WriteSource.DESK)
        return DeskAnswer.DONE

    # Helpers

    def _refusal(self, s: Session, conv: Conversation | None, *, need_desk: bool) -> DeskAnswer | None:
        """The reason a press is refused, or None. Runs inside a transaction that has locked the chat."""
        if conv is None:
            return DeskAnswer.NOT_FOUND
        if conv.replaced_at is not None:
            return DeskAnswer.REPLACED
        ndr = s.get(Ndr, conv.ndr_pk)
        hashed = phone_hash(self._box, ndr.customer_phone)
        if conv.step == Step.OPTED_OUT.value or is_opted_out(s, ndr.account_id, hashed):
            return DeskAnswer.OPTED_OUT
        if need_desk and conv.control != CONTROL_DESK:
            return DeskAnswer.NOT_TAKEN_OVER
        return None

    def _leave_bot(self, conversation_id: int, *, close: bool) -> DeskAnswer:
        """Hand back or close: take the bot's turn without waiting, change the chat, then answer if needed."""
        now = self._clock.now()
        until = self._take_turn(conversation_id, now)
        if until is None:
            return self._refused_while_busy(conversation_id)
        try:
            answer, reply_to = self._give_back(conversation_id, close=close)
            if reply_to is not None:
                self._answer_through(conversation_id, reply_to, self._deadline())
            return answer
        finally:
            self._release_turn(conversation_id, until)

    def _refused_while_busy(self, conversation_id: int) -> DeskAnswer:
        """The bot holds the chat's turn. Say why not if the press is refused anyway, else that it is busy."""
        with self._sessions() as s:
            refused = self._refusal(s, s.get(Conversation, conversation_id), need_desk=True)
        return refused or DeskAnswer.BUSY

    def _give_back(self, conversation_id: int, *, close: bool) -> tuple[DeskAnswer, int | None]:
        """Change the chat in one transaction. Returns the answer, and the customer message the bot must now answer."""
        now = self._clock.now()
        with self._sessions.begin() as s:
            conv = _lock(s, conversation_id)
            refused = self._refusal(s, conv, need_desk=True)
            if refused is not None:
                return refused, None
            writes = list(s.scalars(select(TmsWrite).where(TmsWrite.ndr_pk == conv.ndr_pk).order_by(TmsWrite.id)))
            if _busy(conv, writes):
                return DeskAnswer.BUSY, None
            if close:
                _forget_alerts(writes)
            elif _unclear(writes):
                return DeskAnswer.UNCLEAR, None
            step, outcome = _resting_place(conv, writes, close=close)
            reply_to = _back_to_bot(s, conv, step, outcome, now, close=close)
            if close:
                record(s, conv.ndr_pk, CONVERSATION_CLOSED, outcome.value if outcome else None, DESK, now)
            else:
                record(s, conv.ndr_pk, HANDED_BACK, None, DESK, now)
        return DeskAnswer.DONE, reply_to

    def _deadline(self) -> datetime:
        return self._clock.now() + timedelta(seconds=self._turn_budget_seconds)


def _lock(s: Session, conversation_id: int) -> Conversation | None:
    """Lock the chat's row for this transaction, then read it. None if there is no such chat."""
    lock_chat(s, conversation_id)
    return s.get(Conversation, conversation_id)


def _busy(conv: Conversation, writes: list[TmsWrite]) -> bool:
    """True while a change is being saved. The desk waits for the result rather than deciding over it."""
    return conv.step == Step.SAVING.value or any(write.status in _UNFINISHED for write in writes)


def _unclear(writes: list[TmsWrite]) -> bool:
    """True if the TMS result is unclear and a person has already been told. Somebody has to look first."""
    return any(write.status == WriteStatus.NEEDS_DESK and write.desk_alerted_at is not None for write in writes)


def _forget_alerts(writes: list[TmsWrite]) -> None:
    """A person has looked, so unclear writes leave the desk's list."""
    for write in writes:
        if write.status == WriteStatus.NEEDS_DESK:
            write.desk_alerted_at = None


def _confirmed(writes: list[TmsWrite], action: WriteAction) -> bool:
    return any(write.action == action and write.status == WriteStatus.CONFIRMED for write in writes)


def _resting_place(conv: Conversation, writes: list[TmsWrite], *, close: bool) -> tuple[Step, Outcome | None]:
    """Where the chat rests once the desk is done: a confirmed result keeps its outcome, otherwise it waits."""
    if _confirmed(writes, WriteAction.RTO):
        return Step.CLOSED, Outcome.RETURNED
    if _confirmed(writes, WriteAction.REATTEMPT):
        return Step.CLOSED, Outcome.BOOKED
    if close:
        return Step.CLOSED, Outcome.CLOSED_BY_DESK
    if conv.outcome == Outcome.ALREADY_ARRANGED.value:
        return Step.CLOSED, Outcome.ALREADY_ARRANGED
    return Step.WAITING, None


def _back_to_bot(
    s: Session, conv: Conversation, step: Step, outcome: Outcome | None, now: datetime, *, close: bool
) -> int | None:
    """Give the chat to the bot with an empty request. Returns the customer message to answer, if one was left."""
    conv.control = CONTROL_BOT
    conv.step = step.value
    conv.outcome = outcome.value if outcome else None
    conv.request = RescueRequest().model_dump(mode="json")
    conv.asked_for = None
    conv.unclear_count = 0
    conv.desk_replied = False
    conv.confirmed_by = None
    conv.no_reply_at = None
    conv.shipment_read_at = now - STALE_READ
    conv.closed_at = (conv.closed_at or now) if step is Step.CLOSED else None
    if close or outcome is Outcome.RETURNED:
        # A link owed for a chat that is closed, or for an order that goes back, must never be sent.
        conv.link_owed = False
    # The bot answers nothing after a close. The next message opens the chat again.
    answer_id = None if close else _answer_target(s, conv.id)
    _mark_unanswered_handled(s, conv.id, now, keep=answer_id)
    return answer_id


def _answer_target(s: Session, conversation_id: int) -> int | None:
    """The customer's message to answer after a hand-back: the chat's last message, if the customer wrote it."""
    last = s.scalars(
        select(Message).where(Message.conversation_id == conversation_id).order_by(Message.id.desc()).limit(1)
    ).first()
    if last is None or last.sender != CUSTOMER:
        return None
    last.handled_at = None
    return last.id


def _mark_unanswered_handled(s: Session, conversation_id: int, now: datetime, *, keep: int | None) -> None:
    """Every customer message the bot has not answered counts as handled, except the one it is about to answer."""
    unanswered = s.scalars(
        select(Message).where(
            Message.conversation_id == conversation_id,
            Message.sender == CUSTOMER,
            Message.handled_at.is_(None),
        )
    )
    for message in unanswered:
        if message.id != keep:
            message.handled_at = now
