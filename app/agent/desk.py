"""What a person on the desk can do to a chat: take it over, write to the customer, save a result, hand it back
or close it.

Every press runs in short transactions that lock the chat's row first. The bot's turn is taken only when the bot
must be quiet before the chat goes back to it, and the TMS and the AI are never called inside a transaction.
The engine passes in the few steps that need them.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum

from pydantic import BaseModel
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
from app.agent.outreach import OPEN_STATUS
from app.agent.readers import check_day
from app.agent.replies import ReplyKey
from app.agent.saving import Saver
from app.agent.types import Language, Outcome, RescueRequest, Step
from app.brands import Brands
from app.clock import Clock
from app.db.models import Conversation, Message, Ndr, TmsWrite
from app.security import SecretBox
from app.timeline import record
from app.tms.writes import (
    PAYLOAD_MODELS,
    AddressPayload,
    AlreadyBooked,
    ReattemptPayload,
    WriteAction,
    WriteBlocked,
    WriteQueue,
    WriteSource,
    WriteStatus,
)

MESSAGE_LIMIT = 1000
# Handing back makes the shipment older than the bot's own freshness limit, so the next yes reads it again.
STALE_READ = timedelta(minutes=11)
_UNFINISHED = (WriteStatus.PENDING, WriteStatus.SENT)
# A fixed sentence, so nothing typed by anyone reaches the TMS as the reason.
DESK_RETURN_REASON = "The desk confirmed the return with the customer"


class DeskAnswer(StrEnum):
    """What a press or a message led to.

    Of the answers to a button or a message, only DONE changed anything. Saving a result can also leave a write
    behind with STILL_SAVING, REFUSED or UNCLEAR, and remembers an opt-out it finds in the TMS.
    """

    DONE = "done"
    NOT_FOUND = "not_found"
    REPLACED = "replaced"
    OPTED_OUT = "opted_out"
    NOT_TAKEN_OVER = "not_taken_over"
    EMPTY = "empty"
    TOO_LONG = "too_long"
    BUSY = "busy"
    UNCLEAR = "unclear"
    BAD_DETAILS = "bad_details"
    BAD_PINCODE = "bad_pincode"
    TMS_DOWN = "tms_down"
    ALREADY_ARRANGED = "already_arranged"
    REFUSED = "refused"
    STILL_SAVING = "still_saving"


@dataclass(frozen=True)
class SaveAnswer:
    """What saving a result by hand led to, and the sentence the person may send if it was saved."""

    answer: DeskAnswer
    suggestion: str = ""


@dataclass(frozen=True)
class _Target:
    """The shipment behind a chat that a result may be saved for."""

    ndr_pk: int
    account_id: int
    awb: str
    brand: str
    language: Language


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
        saver: Saver,
        brands: Brands,
        queue: WriteQueue,
        pincode_ok: Callable[[int, str, datetime, datetime], bool | None],
        mark_opted_out: Callable[[Session, Conversation, Ndr, datetime], None],
        tms_timeout_seconds: float,
    ) -> None:
        self._sessions = sessions
        self._clock = clock
        self._box = box
        self._turn_budget_seconds = turn_budget_seconds
        self._take_turn = take_turn
        self._release_turn = release_turn
        self._answer_through = answer_through
        self._send_opt_out = send_opt_out
        self._saver = saver
        self._brands = brands
        self._queue = queue
        self._pincode_ok = pincode_ok
        self._mark_opted_out = mark_opted_out
        # A request that has started can run this long past its deadline, so ours end this much earlier.
        self._overrun = timedelta(seconds=tms_timeout_seconds)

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

    def save_by_hand(self, conversation_id: int, action: str, details: Mapping[str, str]) -> SaveAnswer:
        """Save in the TMS what the customer agreed with a person. Never a second booking, and no message is sent."""
        deadline = self._deadline()
        target = self._saving_target(conversation_id)
        if isinstance(target, DeskAnswer):
            return SaveAnswer(target)
        checked = self._checked_details(action, details)
        if checked is None:
            return SaveAnswer(DeskAnswer.BAD_DETAILS)
        kind, payload = checked
        refused = self._check_with_tms(conversation_id, target, payload, deadline)
        if refused is not None:
            return SaveAnswer(refused)
        # The TMS took time, so a colleague or the customer may have changed things.
        target = self._saving_target(conversation_id)
        if isinstance(target, DeskAnswer):
            return SaveAnswer(target)
        try:
            write_id = self._queue.enqueue(
                target.ndr_pk, kind, payload.model_dump(mode="json"), WriteSource.DESK, one_booking=True
            )
        except (AlreadyBooked, WriteBlocked):
            return SaveAnswer(DeskAnswer.ALREADY_ARRANGED)
        status = self._queue.process(write_id, deadline=deadline - self._overrun)
        if status is WriteStatus.CONFIRMED:
            return SaveAnswer(DeskAnswer.DONE, self._suggest(conversation_id, target, kind, payload, deadline))
        if status is WriteStatus.REJECTED:
            return SaveAnswer(DeskAnswer.REFUSED)
        if status is WriteStatus.NEEDS_DESK:
            return SaveAnswer(DeskAnswer.UNCLEAR)
        return SaveAnswer(DeskAnswer.STILL_SAVING)

    # Saving a result by hand

    def _saving_target(self, conversation_id: int) -> _Target | DeskAnswer:
        """The shipment to save for, or why nothing may be saved for this chat now."""
        with self._sessions() as s:
            conv = s.get(Conversation, conversation_id)
            refused = self._refusal(s, conv, need_desk=True)
            if refused is not None:
                return refused
            if conv.step == Step.SAVING.value:
                return DeskAnswer.BUSY
            ndr = s.get(Ndr, conv.ndr_pk)
            return _Target(ndr.id, ndr.account_id, ndr.awb, ndr.brand, Language(conv.language))

    def _checked_details(self, action: str, details: Mapping[str, str]) -> tuple[WriteAction, BaseModel] | None:
        """The action and its checked details, or None if something is missing or wrong."""
        try:
            kind = WriteAction(action)
            # An opt-out has its own button, which also puts the customer on our list.
            if kind is WriteAction.OPT_OUT:
                return None
            given = {"reason": DESK_RETURN_REASON} if kind is WriteAction.RTO else details
            payload = PAYLOAD_MODELS[kind].model_validate(dict(given))
        except ValueError:  # pydantic's ValidationError is one too
            return None
        now = self._clock.now()
        if isinstance(payload, ReattemptPayload) and check_day(payload.date, payload.slot, now).problem is not None:
            return None
        return kind, payload

    def _check_with_tms(
        self, conversation_id: int, target: _Target, payload: BaseModel, deadline: datetime
    ) -> DeskAnswer | None:
        """Ask the TMS whether this can still be saved. None if it can."""
        if isinstance(payload, AddressPayload):
            limit = deadline - self._overrun
            served = self._pincode_ok(target.account_id, payload.pincode, self._clock.now(), limit)
            if served is None:
                return DeskAnswer.TMS_DOWN
            if not served:
                return DeskAnswer.BAD_PINCODE
        shipment = self._saver.read_shipment(target.account_id, target.awb, deadline)
        if shipment is None:
            return DeskAnswer.TMS_DOWN
        if shipment.opted_out:
            self._remember_opt_out(conversation_id)
            return DeskAnswer.OPTED_OUT
        return None if shipment.status == OPEN_STATUS else DeskAnswer.ALREADY_ARRANGED

    def _remember_opt_out(self, conversation_id: int) -> None:
        """The TMS already has this customer's opt-out, so we put them on our list too."""
        with self._sessions.begin() as s:
            conv = _lock(s, conversation_id)
            self._mark_opted_out(s, conv, s.get(Ndr, conv.ndr_pk), self._clock.now())

    def _suggest(
        self, conversation_id: int, target: _Target, kind: WriteAction, payload: BaseModel, deadline: datetime
    ) -> str:
        """The sentence about the saved result, in the chat's language and the brand's words."""
        render = self._brands.get(target.brand).render
        if isinstance(payload, ReattemptPayload):
            return render(target.language, ReplyKey.SAVED_BOOKING, date=payload.date, slot=payload.slot)
        if kind is WriteAction.ADDRESS:
            return render(target.language, ReplyKey.SAVED_ADDRESS)
        if kind is WriteAction.RTO:
            return render(target.language, ReplyKey.SAVED_RETURN)
        link = self._saver.payment_link(target.account_id, target.awb, deadline)
        if link is not None:
            return render(target.language, ReplyKey.SAVED_PREPAID, link=link)
        self._owe_link(conversation_id)
        return render(target.language, ReplyKey.SAVED_PREPAID_NO_LINK)

    def _owe_link(self, conversation_id: int) -> None:
        """The bot sends the link once it has the chat again. Never for a chat closed in the meantime."""
        with self._sessions.begin() as s:
            conv = _lock(s, conversation_id)
            if conv.outcome != Outcome.CLOSED_BY_DESK.value:
                conv.link_owed = True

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
