"""The conversation engine: starts a chat, takes each customer message, and saves confirmed changes to the TMS.

Every database step runs in its own short transaction. The AI and the TMS are only called outside them,
and the row lock is always the first statement of a transaction.
"""

import logging
import secrets
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta

from sqlalchemy import ColumnElement, and_, func, or_, select, update
from sqlalchemy.orm import Session, sessionmaker

from app.agent.address import read_address
from app.agent.decide import Decision, Reading, Reply, SaveResult, decide, report
from app.agent.optouts import add_opt_out, is_opted_out, phone_hash
from app.agent.readers import Signal, last_day, read_days, read_language, read_signal, read_slots
from app.agent.replies import ReplyKey, render
from app.agent.saving import Agreement, Saver, agreed_writes, is_final
from app.agent.types import Ask, Language, Outcome, RescueRequest, State, Step
from app.clock import IST, Clock
from app.db.models import Conversation, Message, Ndr, TimelineEvent, TmsWrite
from app.llm.client import AiClient, AiUnavailable
from app.llm.masking import KnownDetails, MaskedText, mask
from app.llm.schemas import Intent, Understanding
from app.security import SecretBox
from app.timeline import record
from app.tms.client import TmsClient
from app.tms.errors import TmsError
from app.tms.intake import NdrIntake
from app.tms.writes import WriteAction, WriteQueue, WriteStatus

MAX_CHARACTERS = 1000
MAX_CUSTOMER_MESSAGES = 30
PINCODE_SECONDS = 15
# The NDR load may use the turn budget minus this, so the rest is left for the reply.
LOAD_MARGIN_SECONDS = 10
# A turn's lock outlasts its budget, so a worker that dies does not block the chat for ever.
TURN_MARGIN_SECONDS = 30
WAIT_SECONDS = 0.5
# One scheduled run. A chat is not started with less than SETTLE_ROOM left, or the AI would have no time.
SETTLE_TIME = timedelta(seconds=60)
SETTLE_ROOM = timedelta(seconds=20)
# A newer message still has a worker of its own waiting to answer it.
UNHANDLED_AFTER = timedelta(seconds=60)
# Older than this, the shipment is read again before we ask for a yes. Each read counts towards the rate limit.
SHIPMENT_FRESH_FOR = timedelta(minutes=10)
OPEN_STATUS = "NDR"

CUSTOMER = "customer"
BOT = "bot"
CONTROL_BOT = "bot"
CONTROL_DESK = "desk"
TAMIL_CITIES = frozenset({"Chennai", "Coimbatore"})
ARRANGEMENTS = (WriteAction.REATTEMPT.value, WriteAction.RTO.value)
OPENINGS = {
    "CUSTOMER_NOT_REACHABLE": ReplyKey.OPENING_NOT_REACHABLE,
    "ADDRESS_ISSUE": ReplyKey.OPENING_ADDRESS,
    "FUTURE_DELIVERY_REQUESTED": ReplyKey.OPENING_LATER,
    "CUSTOMER_REFUSED": ReplyKey.OPENING_REFUSED,
    "COD_NOT_READY": ReplyKey.OPENING_NO_CASH,
}

# Timeline events. The details hold intent, day, slot, date, outcome or a desk reason, never text.
CONVERSATION_STARTED = "CONVERSATION_STARTED"
MESSAGE_UNDERSTOOD = "MESSAGE_UNDERSTOOD"
CONFIRMATION_ASKED = "CONFIRMATION_ASKED"
CUSTOMER_CONFIRMED = "CUSTOMER_CONFIRMED"
HANDED_TO_DESK = "HANDED_TO_DESK"
CONVERSATION_CLOSED = "CONVERSATION_CLOSED"
CUSTOMER_OPTED_OUT = "CUSTOMER_OPTED_OUT"

_log = logging.getLogger(__name__)


class NdrNotFound(Exception):
    """The TMS has no NDR with this shipment number."""


class ConversationNotFound(Exception):
    """No conversation has this public id."""


@dataclass(frozen=True)
class Started:
    """A new conversation: its public id, and the opening messages the bot sent (none if nothing was sent)."""

    public_id: str
    messages: list[str]


@dataclass(frozen=True)
class _Intake:
    """What saving a customer message left to do: which rows it touched, and whether it was a STOP."""

    conversation_id: int
    message_id: int
    ndr_pk: int
    stopped: bool


@dataclass(frozen=True)
class _Snapshot:
    """What one answer needs, copied out of the database so no transaction is open during the AI or TMS call."""

    conversation_id: int
    message_id: int
    ndr_pk: int
    account_id: int
    awb: str
    brand: str
    customer_name: str
    customer_phone: str
    address_line1: str | None
    ai_session_id: str
    shipment_read_at: datetime
    state: State
    language: Language
    text: str
    customer_count: int


@dataclass(frozen=True)
class _Read:
    """Our reading of one message, and the AI's reading if the AI was asked."""

    reading: Reading
    understanding: Understanding | None = None


@dataclass(frozen=True)
class _Answer:
    """The decision for one message, the language to reply in, and whether the customer opted out.

    `opt_out` is a STOP the AI read, which we confirm. `opted_out_in_tms` is an opt-out the TMS already has,
    after which we say nothing.
    """

    decision: Decision
    language: Language
    understanding: Understanding | None = None
    opt_out: bool = False
    opted_out_in_tms: bool = False


@dataclass(frozen=True)
class _Opening:
    """The first state of a new chat, and the first message if there is one."""

    step: Step
    outcome: Outcome | None
    key: ReplyKey | None
    asked: Ask | None


class ConversationEngine:
    """Runs one conversation at a time per NDR. Holds no state between calls; everything is in the database."""

    def __init__(
        self,
        *,
        sessions: sessionmaker[Session],
        clock: Clock,
        box: SecretBox,
        client_for: Callable[[int], TmsClient],
        intake: NdrIntake,
        queue: WriteQueue,
        ai: AiClient,
        desk_contact: str,
        turn_budget_seconds: float,
        tms_timeout_seconds: float,
    ) -> None:
        self._sessions = sessions
        self._clock = clock
        self._box = box
        self._client_for = client_for
        self._intake = intake
        self._queue = queue
        self._ai = ai
        self._desk_contact = desk_contact
        self._turn_budget_seconds = turn_budget_seconds
        self._tms_timeout_seconds = tms_timeout_seconds
        self._saver = Saver(
            sessions=sessions,
            clock=clock,
            client_for=client_for,
            queue=queue,
            tms_timeout_seconds=tms_timeout_seconds,
        )

    def start(self, account_id: int, awb: str) -> Started:
        """Open a chat for one NDR, unless a person already controls its current chat."""
        arrived = self._clock.now()
        loaded = self._intake.load(
            account_id, awb, deadline=arrived + timedelta(seconds=self._turn_budget_seconds - LOAD_MARGIN_SECONDS)
        )
        if loaded is None:
            raise NdrNotFound("The TMS has no NDR with this shipment number")
        with self._sessions.begin() as s:
            s.execute(update(Ndr).where(Ndr.id == loaded.ndr_pk).values(id=Ndr.id))
            current = s.scalar(
                select(Conversation).where(Conversation.ndr_pk == loaded.ndr_pk, Conversation.replaced_at.is_(None))
            )
            if current is not None and current.control == CONTROL_DESK:
                return Started(current.public_id, [])
            return self._open_chat(s, loaded.ndr_pk, account_id, loaded.is_open, self._clock.now())

    def handle(self, public_id: str, text: str) -> list[str]:
        """The bot's replies to this one customer message. Usually one, joined from its parts."""
        arrived = self._clock.now()
        deadline = arrived + timedelta(seconds=self._turn_budget_seconds)
        intake = self._receive(public_id, _clean(text), arrived)
        if intake is None:
            return []
        if intake.stopped:
            self._send_opt_out(intake.ndr_pk, deadline)
            return self._replies_to(intake.message_id)
        until = self._take_turn(intake.conversation_id, deadline)
        if until is None:
            return []
        try:
            self._answer_through(intake.conversation_id, intake.message_id, deadline)
        finally:
            self._release_turn(intake.conversation_id, until)
        return self._replies_to(intake.message_id)

    def settle(self) -> int:
        """Scheduled work: report late TMS results, send owed links and answer messages a crash left behind.

        Returns how many chats were handled.
        """
        started = self._clock.now()
        end = started + SETTLE_TIME
        left_since = started - UNHANDLED_AFTER
        handled = 0
        for conversation_id in self._unsettled(left_since):
            now = self._clock.now()
            if end - now < SETTLE_ROOM:
                break
            deadline = min(now + timedelta(seconds=self._turn_budget_seconds), end)
            try:
                if self._settle_chat(conversation_id, deadline, left_since):
                    handled += 1
            except Exception as error:  # noqa: BLE001 - one broken chat must not stop the others
                # Only the type: the message or traceback could hold customer data.
                _log.error("Conversation %d could not be settled: %s", conversation_id, type(error).__name__)
        return handled

    # Scheduled work

    def _unsettled(self, left_since: datetime) -> list[int]:
        """Chats that are saving, owe a payment link, or have an unanswered message or an unsent opt-out."""
        unanswered = select(Message.conversation_id).where(
            Message.sender == CUSTOMER, Message.handled_at.is_(None), Message.created_at <= left_since
        )
        owes_link = and_(
            Conversation.link_owed.is_(True),
            Conversation.control == CONTROL_BOT,
            Conversation.replaced_at.is_(None),
        )
        query = (
            select(Conversation.id)
            .where(
                or_(
                    Conversation.step == Step.SAVING.value,
                    owes_link,
                    Conversation.id.in_(unanswered),
                    _opt_out_unsent(),
                )
            )
            .order_by(Conversation.id)
        )
        with self._sessions() as s:
            return list(s.scalars(query))

    def _settle_chat(self, conversation_id: int, deadline: datetime, left_since: datetime) -> bool:
        """Finish what one chat is waiting for. False if another worker has its turn."""
        until = self._take_turn(conversation_id, give_up=self._clock.now())
        if until is None:
            return False
        try:
            self._send_missed_opt_out(conversation_id, deadline)
            # Writes already sent are left to the write queue, which the same tick has just run.
            self._collect(conversation_id, deadline, resend=False)
            self._send_owed_link(conversation_id, deadline)
            with self._sessions() as s:
                last_left = s.scalar(
                    select(func.max(Message.id)).where(
                        Message.conversation_id == conversation_id,
                        Message.sender == CUSTOMER,
                        Message.handled_at.is_(None),
                        Message.created_at <= left_since,
                    )
                )
            if last_left is not None:
                self._answer_through(conversation_id, last_left, deadline)
        finally:
            self._release_turn(conversation_id, until)
        return True

    def _send_missed_opt_out(self, conversation_id: int, deadline: datetime) -> None:
        """Tell the TMS about a STOP that a crash cut off after we saved it. The customer gets no message."""
        with self._sessions() as s:
            ndr_pk = s.scalar(select(Conversation.ndr_pk).where(Conversation.id == conversation_id, _opt_out_unsent()))
        if ndr_pk is not None:
            self._send_opt_out(ndr_pk, deadline)

    def _send_owed_link(self, conversation_id: int, deadline: datetime) -> None:
        """Send the payment link we could not read when the payment was switched."""
        with self._sessions() as s:
            conv = s.get(Conversation, conversation_id)
            if not conv.link_owed or not _may_speak(conv):
                return
            ndr = s.get(Ndr, conv.ndr_pk)
            account_id, awb = ndr.account_id, ndr.awb
        link = self._saver.payment_link(account_id, awb, deadline)
        if link is None:
            return
        now = self._clock.now()
        with self._sessions.begin() as s:
            self._lock_conversation(s, conversation_id)
            conv = s.get(Conversation, conversation_id)
            ndr = s.get(Ndr, conv.ndr_pk)
            if not conv.link_owed or not _may_speak(conv):
                return
            if not self._opted_out(s, ndr):
                self._say(
                    s,
                    conv,
                    brand=ndr.brand,
                    language=Language(conv.language),
                    reply_to=None,
                    replies=(Reply(ReplyKey.PAYMENT_LINK, {"link": link}),),
                    now=now,
                )
            conv.link_owed = False

    # Starting a chat

    def _open_chat(self, s: Session, ndr_pk: int, account_id: int, is_open: bool, now: datetime) -> Started:
        """Replace the current chat, if any, and open a new one with its first message."""
        ndr = s.get(Ndr, ndr_pk)
        for old in s.scalars(
            select(Conversation).where(Conversation.ndr_pk == ndr_pk, Conversation.replaced_at.is_(None))
        ):
            old.replaced_at = now
        s.flush()
        opted_out = is_opted_out(s, account_id, phone_hash(self._box, ndr.customer_phone))
        closed = not opted_out and (not is_open or self._arranged(s, ndr_pk))
        opening = _opening_for(ndr.reason_code, opted_out=opted_out, closed=closed)
        language = _first_language(ndr.preferred_language, ndr.city)
        conv = Conversation(
            public_id=secrets.token_urlsafe(24),
            ai_session_id=secrets.token_urlsafe(24),
            ndr_pk=ndr_pk,
            step=opening.step.value,
            language=language.value,
            control=CONTROL_BOT,
            request=RescueRequest().model_dump(mode="json"),
            asked_for=opening.asked.value if opening.asked else None,
            unclear_count=0,
            outcome=opening.outcome.value if opening.outcome else None,
            desk_replied=False,
            link_owed=False,
            shipment_read_at=now,
            started_at=now,
            closed_at=now if closed else None,
        )
        s.add(conv)
        s.flush()
        record(s, ndr_pk, CONVERSATION_STARTED, ndr.reason_code, BOT, now)
        if closed:
            record(s, ndr_pk, CONVERSATION_CLOSED, Outcome.ALREADY_ARRANGED.value, BOT, now)
        replies = (Reply(opening.key),) if opening.key else ()
        text = self._say(s, conv, brand=ndr.brand, language=language, reply_to=None, replies=replies, now=now)
        return Started(conv.public_id, [] if text is None else [text])

    def _arranged(self, s: Session, ndr_pk: int) -> bool:
        """True if a re-attempt or a return was asked for and has not been refused."""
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

    # Saving a customer message

    def _receive(self, public_id: str, text: str, now: datetime) -> _Intake | None:
        """Save the message at once. Handles a STOP and any message nobody should answer. None: nothing to answer."""
        with self._sessions.begin() as s:
            locked = s.execute(
                update(Conversation).where(Conversation.public_id == public_id).values(id=Conversation.id)
            )
            if locked.rowcount != 1:
                raise ConversationNotFound("No conversation has this public id")
            conv = s.scalars(select(Conversation).where(Conversation.public_id == public_id)).one()
            message = Message(conversation_id=conv.id, sender=CUSTOMER, text=text, created_at=now)
            s.add(message)
            s.flush()
            ndr = s.get(Ndr, conv.ndr_pk)
            if self._opted_out(s, ndr):
                message.handled_at = now
                return None
            if read_signal(text) is Signal.STOP:
                self._opt_out(s, conv, ndr, message, now)
                return _Intake(conv.id, message.id, ndr.id, stopped=True)
            if not _may_speak(conv):
                message.handled_at = now
                return None
            return _Intake(conv.id, message.id, ndr.id, stopped=False)

    def _opted_out(self, s: Session, ndr: Ndr) -> bool:
        return is_opted_out(s, ndr.account_id, phone_hash(self._box, ndr.customer_phone))

    def _opt_out(self, s: Session, conv: Conversation, ndr: Ndr, message: Message, now: datetime) -> None:
        """Save the opt-out, end the chat and confirm it once, inside the caller's transaction."""
        self._mark_opted_out(s, conv, ndr, now)
        if _may_speak(conv):
            self._say(
                s,
                conv,
                brand=ndr.brand,
                language=Language(conv.language),
                reply_to=message.id,
                replies=(Reply(ReplyKey.OPTED_OUT),),
                now=now,
            )
        message.handled_at = now

    def _mark_opted_out(self, s: Session, conv: Conversation, ndr: Ndr, now: datetime) -> None:
        """Put the customer on our list and end the chat, without a message."""
        add_opt_out(s, ndr.account_id, phone_hash(self._box, ndr.customer_phone), now)
        conv.step = Step.OPTED_OUT.value
        conv.closed_at = conv.closed_at or now
        record(s, ndr.id, CUSTOMER_OPTED_OUT, None, CUSTOMER, now)

    def _send_opt_out(self, ndr_pk: int, deadline: datetime) -> None:
        """Send the opt-out to the TMS. A request that has started can run past its deadline, so it ends early.

        If the TMS is down, the write queue tries again later.
        """
        write_id = self._queue.enqueue(ndr_pk, WriteAction.OPT_OUT, {})
        self._queue.process(write_id, deadline=deadline - timedelta(seconds=self._tms_timeout_seconds))

    # The turn: one message at a time per chat

    def _take_turn(self, conversation_id: int, give_up: datetime) -> datetime | None:
        """Lock the chat for this worker. Returns the lock's end time, or None if give_up passes first."""
        while True:
            now = self._clock.now()
            until = now + timedelta(seconds=self._turn_budget_seconds + TURN_MARGIN_SECONDS)
            if self._claim_turn(conversation_id, now, until):
                return until
            if now >= give_up:
                return None
            self._clock.sleep(WAIT_SECONDS)

    def _claim_turn(self, conversation_id: int, now: datetime, until: datetime) -> bool:
        with self._sessions.begin() as s:
            result = s.execute(
                update(Conversation)
                .where(
                    Conversation.id == conversation_id,
                    or_(Conversation.locked_until.is_(None), Conversation.locked_until <= now),
                )
                .values(locked_until=until)
            )
            return result.rowcount == 1

    def _release_turn(self, conversation_id: int, until: datetime) -> None:
        """Unlock the chat, but only if the lock is still this worker's."""
        with self._sessions.begin() as s:
            s.execute(
                update(Conversation)
                .where(Conversation.id == conversation_id, Conversation.locked_until == until)
                .values(locked_until=None)
            )

    # Answering

    def _answer_through(self, conversation_id: int, upto: int, deadline: datetime) -> None:
        """Answer every unanswered customer message up to this one, oldest first."""
        with self._sessions() as s:
            pending = list(
                s.scalars(
                    select(Message.id)
                    .where(
                        Message.conversation_id == conversation_id,
                        Message.sender == CUSTOMER,
                        Message.handled_at.is_(None),
                        Message.id <= upto,
                    )
                    .order_by(Message.id)
                )
            )
        for message_id in pending:
            self._answer(conversation_id, message_id, deadline)

    def _answer(self, conversation_id: int, message_id: int, deadline: datetime) -> None:
        snap = self._snapshot(conversation_id, message_id)
        if snap.state.step is Step.SAVING:
            # A result that is final by now is told first, then the new message is answered.
            self._collect(conversation_id, deadline, resend=True, reply_to=message_id)
            snap = self._snapshot(conversation_id, message_id)
        answer = self._look_again(snap, self._decide_for(snap, deadline), deadline)
        if self._save_answer(snap, answer):
            self._send_opt_out(snap.ndr_pk, deadline)
        elif answer.decision.saves:
            # The yes is committed by now. If something stopped it, the chat is not saving and nothing is sent.
            self._collect(conversation_id, deadline, resend=True, announce=True)

    def _snapshot(self, conversation_id: int, message_id: int) -> _Snapshot:
        with self._sessions() as s:
            conv = s.get(Conversation, conversation_id)
            ndr = s.get(Ndr, conv.ndr_pk)
            message = s.get(Message, message_id)
            count = s.scalar(
                select(func.count(Message.id)).where(
                    Message.conversation_id == conversation_id,
                    Message.sender == CUSTOMER,
                    Message.id <= message_id,
                )
            )
            return _Snapshot(
                conversation_id=conv.id,
                message_id=message.id,
                ndr_pk=ndr.id,
                account_id=ndr.account_id,
                awb=ndr.awb,
                brand=ndr.brand,
                customer_name=ndr.customer_name,
                customer_phone=ndr.customer_phone,
                address_line1=ndr.address_line1,
                ai_session_id=conv.ai_session_id,
                shipment_read_at=conv.shipment_read_at,
                state=_state_of(conv),
                language=Language(conv.language),
                text=message.text,
                customer_count=count or 0,
            )

    def _decide_for(self, snap: _Snapshot, deadline: datetime) -> _Answer:
        """Reads the message, asking the AI only when our own code cannot settle it, then decides."""
        now = self._clock.now()
        state = snap.state
        if _needs_no_reading(state):
            return _Answer(decide(state, Reading(), now), snap.language)
        if snap.customer_count > MAX_CUSTOMER_MESSAGES:
            return _Answer(_hand_over(state, "more than 30 customer messages"), snap.language)
        if len(snap.text) > MAX_CHARACTERS:
            return _Answer(Decision(state, (Reply(ReplyKey.TOO_LONG),)), snap.language)
        read = self._read(snap, deadline, now)
        language = _language_for(snap.text, read.understanding, snap.language)
        if read.understanding is not None and read.understanding.intent is Intent.OPT_OUT:
            return _Answer(Decision(state), language, read.understanding, opt_out=True)
        return _Answer(decide(state, read.reading, now), language, read.understanding)

    def _read(self, snap: _Snapshot, deadline: datetime, now: datetime) -> _Read:
        """Reads the parts of the message that our code can read, and sends the rest to the AI after masking."""
        text = snap.text
        signal = read_signal(text)
        if signal in (Signal.YES, Signal.NO) and snap.state.step is not Step.WAITING:
            return _Read(Reading(signal=signal))
        if not _has_words(text):
            return _Read(Reading())
        today = now.astimezone(IST).date()
        # A day or slot in the message is not the address part we asked for, so we don't read it as one.
        named = bool(read_days(text, today) or read_slots(text))
        address = read_address(text, None if named else snap.state.asked_for)
        days = frozenset(read_days(address.rest, today))
        slots = frozenset(read_slots(address.rest))
        if address.found:
            pincode_ok = self._pincode_ok(snap.account_id, address.pincode, now, deadline) if address.pincode else None
            return _Read(Reading(signal=signal, days=days, slots=slots, address=address, pincode_ok=pincode_ok))
        known = KnownDetails(name=snap.customer_name, phone=snap.customer_phone, address_line1=snap.address_line1)
        masked = mask(text, known)
        if masked is None:
            return _Read(Reading(signal=signal, days=days, slots=slots, address=address, address_unclear=True))
        understanding = self._understand(masked, snap, deadline)
        reading = Reading(signal=signal, days=days, slots=slots, address=address, understanding=understanding)
        return _Read(reading, understanding)

    def _pincode_ok(self, account_id: int, pincode: str, now: datetime, deadline: datetime) -> bool | None:
        """True if the TMS says the pincode is valid and serviceable. None if we could not check it in time."""
        limit = min(now + timedelta(seconds=PINCODE_SECONDS), deadline)
        try:
            info = self._client_for(account_id).check_pincode(pincode, deadline=limit)
        except TmsError:
            return None
        return info.valid and info.serviceable

    def _understand(self, masked: MaskedText, snap: _Snapshot, deadline: datetime) -> Understanding | None:
        """The AI's reading, or None when it is down. The agent then goes on with what our code read."""
        try:
            return self._ai.understand(
                masked,
                asked=_asked(snap.state),
                conversation_id=snap.conversation_id,
                session_id=snap.ai_session_id,
                deadline=deadline,
            )
        except AiUnavailable:
            return None

    def _look_again(self, snap: _Snapshot, answer: _Answer, deadline: datetime) -> _Answer:
        """Before we ask for a yes or save one, check that a shipment we read a while ago can still be changed."""
        asks = any(reply.key is ReplyKey.CONFIRM_QUESTION for reply in answer.decision.replies)
        if not (asks or answer.decision.saves) or self._clock.now() - snap.shipment_read_at <= SHIPMENT_FRESH_FOR:
            return answer
        shipment = self._saver.read_shipment(snap.account_id, snap.awb, deadline)
        if shipment is None:
            return answer
        with self._sessions.begin() as s:
            s.execute(
                update(Conversation)
                .where(Conversation.id == snap.conversation_id)
                .values(shipment_read_at=self._clock.now())
            )
        if shipment.opted_out:
            return replace(answer, opted_out_in_tms=True)
        if shipment.status != OPEN_STATUS:
            closed = _hand_over(answer.decision.state, "the shipment is no longer open")
            return replace(answer, decision=closed)
        return answer

    def _save_answer(self, snap: _Snapshot, answer: _Answer) -> bool:
        """Save the reply in one transaction, after looking again at the opt-outs, the control and any replacement.

        Returns True if the customer opted out, so the TMS opt-out can be sent after this transaction.
        """
        now = self._clock.now()
        with self._sessions.begin() as s:
            self._lock_conversation(s, snap.conversation_id)
            conv = s.get(Conversation, snap.conversation_id)
            message = s.get(Message, snap.message_id)
            ndr = s.get(Ndr, snap.ndr_pk)
            if self._opted_out(s, ndr):
                message.handled_at = now
                return False
            if answer.opt_out:
                self._opt_out(s, conv, ndr, message, now)
                return True
            if answer.opted_out_in_tms:
                self._mark_opted_out(s, conv, ndr, now)
                message.handled_at = now
                return False
            if not _may_speak(conv):
                message.handled_at = now
                return False
            self._apply(s, conv, ndr, message, snap, answer, now)
            return False

    def _apply(
        self,
        s: Session,
        conv: Conversation,
        ndr: Ndr,
        message: Message,
        snap: _Snapshot,
        answer: _Answer,
        now: datetime,
    ) -> None:
        """Store what one message led to. Runs inside the caller's transaction."""
        self._store(
            s,
            conv,
            ndr,
            snap.state,
            answer.decision,
            language=answer.language,
            understanding=answer.understanding,
            reply_to=message.id,
            now=now,
        )
        message.handled_at = now
        if answer.decision.saves:
            conv.confirmed_by = message.id
            booking = WriteAction.REATTEMPT in answer.decision.saves
            detail = _confirmation_detail(answer.decision.state.request) if booking else None
            record(s, ndr.id, CUSTOMER_CONFIRMED, detail, CUSTOMER, now)

    def _store(
        self,
        s: Session,
        conv: Conversation,
        ndr: Ndr,
        before: State,
        decision: Decision,
        *,
        language: Language,
        understanding: Understanding | None,
        reply_to: int,
        now: datetime,
    ) -> None:
        """Store the new state, the bot's reply and the timeline events. Runs inside the caller's transaction."""
        after = decision.state
        conv.step = after.step.value
        conv.request = after.request.model_dump(mode="json")
        conv.asked_for = after.asked_for.value if after.asked_for else None
        conv.unclear_count = after.unclear_count
        conv.outcome = after.outcome.value if after.outcome else None
        conv.desk_replied = after.desk_replied
        conv.language = language.value
        if after.step is Step.CLOSED:
            conv.closed_at = conv.closed_at or now
        else:
            conv.closed_at = None
        self._say(
            s,
            conv,
            brand=ndr.brand,
            language=language,
            reply_to=reply_to,
            replies=decision.replies,
            now=now,
        )
        for event, detail in _answer_events(before, understanding, decision):
            record(s, ndr.id, event, detail, BOT, now)

    # Saving to the TMS

    def _collect(
        self,
        conversation_id: int,
        deadline: datetime,
        *,
        resend: bool,
        announce: bool = False,
        reply_to: int | None = None,
    ) -> None:
        """If the chat is saving, make the writes and tell the customer the result once it is final.

        `announce` also tells them that we are still saving, which is said once, right after their yes.
        """
        agreement = self._agreement(conversation_id)
        if agreement is None:
            return
        results = self._saver.write(agreement, deadline, resend=resend, stopped=lambda: self._stopped(agreement.ndr_pk))
        link = None
        # The link is only read once it can be sent, because every request counts towards the rate limit.
        if is_final(results) and _switched_to_prepaid(results):
            link = self._saver.payment_link(agreement.account_id, agreement.awb, deadline)
        self._report_results(
            conversation_id,
            agreement,
            results,
            link,
            announce=announce,
            reply_to=reply_to or agreement.confirmed_by,
        )

    def _agreement(self, conversation_id: int) -> Agreement | None:
        """What a saving chat agreed to, or None if the chat is not saving."""
        with self._sessions() as s:
            conv = s.get(Conversation, conversation_id)
            if conv.step != Step.SAVING.value:
                return None
            ndr = s.get(Ndr, conv.ndr_pk)
            yes = s.get_one(Message, conv.confirmed_by)
            return Agreement(
                ndr_pk=ndr.id,
                account_id=ndr.account_id,
                awb=ndr.awb,
                request=RescueRequest.model_validate(conv.request),
                confirmed_by=yes.id,
                confirmed_at=yes.created_at,
            )

    def _stopped(self, ndr_pk: int) -> bool:
        """True once the customer has opted out, after which no further write is made."""
        with self._sessions() as s:
            return self._opted_out(s, s.get(Ndr, ndr_pk))

    def _report_results(
        self,
        conversation_id: int,
        agreement: Agreement,
        results: Sequence[SaveResult],
        link: str | None,
        *,
        announce: bool,
        reply_to: int,
    ) -> None:
        """Save what the TMS said and tell the customer, after looking again at the chat and the opt-outs.

        The step and the yes are checked under the row lock, so a result is reported only once.
        """
        now = self._clock.now()
        with self._sessions.begin() as s:
            self._lock_conversation(s, conversation_id)
            conv = s.get(Conversation, conversation_id)
            if conv.step != Step.SAVING.value or conv.confirmed_by != agreement.confirmed_by:
                return
            ndr = s.get(Ndr, conv.ndr_pk)
            before = _state_of(conv)
            decision = report(before, results, payment_link=link, now=now)
            if decision.state.step is Step.OPTED_OUT or self._opted_out(s, ndr):
                self._mark_opted_out(s, conv, ndr, now)
                return
            final = is_final(results)
            if not _may_speak(conv):
                if not final:
                    return
                # A person has taken over: the result is saved and the chat is closed, without a word.
                decision = replace(decision, state=replace(decision.state, step=Step.CLOSED), replies=())
            elif not final and not announce:
                return
            elif final and _switched_to_prepaid(results):
                conv.link_owed = link is None
            language = Language(conv.language)
            self._store(
                s, conv, ndr, before, decision, language=language, understanding=None, reply_to=reply_to, now=now
            )

    def _lock_conversation(self, s: Session, conversation_id: int) -> None:
        s.execute(update(Conversation).where(Conversation.id == conversation_id).values(id=Conversation.id))

    # Replies

    def _say(
        self,
        s: Session,
        conv: Conversation,
        *,
        brand: str,
        language: Language,
        reply_to: int | None,
        replies: Sequence[Reply],
        now: datetime,
    ) -> str | None:
        """The one place that writes a bot message. Its text is the replies in one language, joined by new lines.

        Must run inside the transaction that checked the opt-outs and who is in control.
        """
        if not replies:
            return None
        base: dict[str, object] = {
            "brand": brand,
            "desk_contact": self._desk_contact,
            "last_day": last_day(now),
        }
        texts = [render(language, reply.key, **(base | reply.values)) for reply in replies]
        text = "\n".join(texts)
        s.add(
            Message(
                conversation_id=conv.id,
                sender=BOT,
                text=text,
                template=",".join(reply.key.value for reply in replies),
                reply_to=reply_to,
                created_at=now,
            )
        )
        return text

    def _replies_to(self, message_id: int) -> list[str]:
        with self._sessions() as s:
            rows = s.scalars(
                select(Message.text).where(Message.reply_to == message_id, Message.sender == BOT).order_by(Message.id)
            )
            return list(rows)


def _clean(text: str) -> str:
    """Removes control characters and halves of characters, which the database refuses. New lines stay."""
    return "".join(char for char in text if char == "\n" or unicodedata.category(char) not in ("Cc", "Cs"))


def _has_words(text: str) -> bool:
    """True if there is a letter, a mark or a digit. Spaces, punctuation and signs don't count."""
    return any(unicodedata.category(char)[0] in "LMN" for char in text)


def _needs_no_reading(state: State) -> bool:
    """Chats with the desk, saving, opted out or stopped replying: the customer gets no new reading."""
    return state.step in (Step.SAVING, Step.WITH_DESK, Step.OPTED_OUT) or state.outcome is Outcome.STOPPED_REPLYING


def _opt_out_unsent() -> ColumnElement[bool]:
    """True for an opted-out chat whose customer's opt-out was never queued for the TMS."""
    stopped = select(TimelineEvent.ndr_pk).where(TimelineEvent.event == CUSTOMER_OPTED_OUT)
    queued = select(TmsWrite.ndr_pk).where(TmsWrite.action == WriteAction.OPT_OUT.value)
    return and_(
        Conversation.step == Step.OPTED_OUT.value,
        Conversation.ndr_pk.in_(stopped),
        Conversation.ndr_pk.not_in(queued),
    )


def _switched_to_prepaid(results: Sequence[SaveResult]) -> bool:
    return any(result.action is WriteAction.PREPAID and result.status is WriteStatus.CONFIRMED for result in results)


def _may_speak(conv: Conversation) -> bool:
    """False once a person has taken over, or a newer chat has replaced this one."""
    return conv.control == CONTROL_BOT and conv.replaced_at is None


def _hand_over(state: State, reason: str) -> Decision:
    """Send the chat to the desk without asking the AI. The reason never holds customer text."""
    handed = replace(state, step=Step.WITH_DESK, desk_replied=False)
    return Decision(handed, (Reply(ReplyKey.TO_DESK),), desk_reason=reason)


def _language_for(text: str, said: Understanding | None, current: Language) -> Language:
    """The script wins. Otherwise the AI's answer, for a message of more than one word, then our word list."""
    by_script = read_language(text)
    if by_script in (Language.HI, Language.TA):
        return by_script
    if said is not None and len(text.split()) > 1:
        # The AI says Hindi for Roman letters, which is Hinglish.
        return Language.HINGLISH if said.language is Language.HI else said.language
    return by_script or current


_PART_NAMES = {
    Ask.LINE1: "the house number and street",
    Ask.LANDMARK: "a landmark",
    Ask.PINCODE: "the pincode",
    Ask.CITY: "the city",
}


def _asked(state: State) -> str:
    """What we last asked, for the AI: a part's name, or what a yes would agree to. Never the address itself."""
    if state.asked_for in _PART_NAMES:
        return _PART_NAMES[state.asked_for]
    request = state.request
    if state.step is Step.CONFIRMING:
        names = {
            WriteAction.ADDRESS: "a new address",
            WriteAction.PREPAID: "online payment",
            WriteAction.REATTEMPT: _confirmation_detail(request),
            WriteAction.RTO: "a return",
        }
        return "to confirm " + " and ".join(names[action] for action in agreed_writes(request))
    if state.asked_for in (Ask.DAY, Ask.SLOT) or request.day is not None:
        return "the date and slot"
    return "nothing yet"


def _state_of(conv: Conversation) -> State:
    return State(
        step=Step(conv.step),
        request=RescueRequest.model_validate(conv.request),
        asked_for=Ask(conv.asked_for) if conv.asked_for else None,
        unclear_count=conv.unclear_count,
        outcome=Outcome(conv.outcome) if conv.outcome else None,
        desk_replied=conv.desk_replied,
    )


def _first_language(preferred: str | None, city: str | None) -> Language:
    """The customer's language if we speak it. Otherwise Tamil for Chennai and Coimbatore, English elsewhere."""
    for language in Language:
        if language.value == preferred:
            return language
    return Language.TA if city in TAMIL_CITIES else Language.EN


def _opening_for(reason: str, *, opted_out: bool, closed: bool) -> _Opening:
    if opted_out:
        return _Opening(Step.OPTED_OUT, None, None, None)
    if closed:
        return _Opening(Step.CLOSED, Outcome.ALREADY_ARRANGED, ReplyKey.ALREADY_ARRANGED, None)
    asked = Ask.LINE1 if reason == "ADDRESS_ISSUE" else None
    return _Opening(Step.WAITING, None, OPENINGS.get(reason, ReplyKey.OPENING_OTHER), asked)


def _answer_events(
    before: State, understanding: Understanding | None, decision: Decision
) -> list[tuple[str, str | None]]:
    """The timeline events for one answer. Each detail is a code or a date, never the customer's words."""
    events: list[tuple[str, str | None]] = []
    if understanding is not None:
        events.append((MESSAGE_UNDERSTOOD, _understood_detail(understanding)))
    after = decision.state
    if ReplyKey.CONFIRM_QUESTION in {reply.key for reply in decision.replies} and after.request.day is not None:
        events.append((CONFIRMATION_ASKED, _confirmation_detail(after.request)))
    if decision.desk_reason is not None:
        events.append((HANDED_TO_DESK, decision.desk_reason))
    if after.step is Step.CLOSED and (before.step is not Step.CLOSED or before.outcome != after.outcome):
        events.append((CONVERSATION_CLOSED, after.outcome.value if after.outcome else None))
    return events


def _understood_detail(understanding: Understanding) -> str:
    parts = [understanding.intent.value]
    if understanding.day is not None:
        parts.append(understanding.day.value)
    elif understanding.day_of_month is not None:
        parts.append(str(understanding.day_of_month))
    if understanding.slot is not None:
        parts.append(understanding.slot.value)
    return " ".join(parts)


def _confirmation_detail(request: RescueRequest) -> str:
    if request.day is None:
        return ""
    slot = f" {request.slot.value}" if request.slot else ""
    return f"{request.day.isoformat()}{slot}"
