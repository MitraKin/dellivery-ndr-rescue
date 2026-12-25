"""Write queue: save, send and check TMS changes."""

import logging
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import ColumnElement, func, or_, select, update
from sqlalchemy.orm import Session, sessionmaker

from app.clock import Clock
from app.db.models import Ndr, TmsWrite
from app.timeline import record
from app.tms.client import TmsClient
from app.tms.errors import UNKNOWN_CODE, TmsAuthError, TmsRejected, TmsUnavailable
from app.tms.schemas import Shipment

WRITE_REQUESTED = "WRITE_REQUESTED"
WRITE_SENT = "WRITE_SENT"
WRITE_CONFIRMED = "WRITE_CONFIRMED"
WRITE_REJECTED = "WRITE_REJECTED"
WRITE_DELAYED = "WRITE_DELAYED"
WRITE_NEEDS_DESK = "WRITE_NEEDS_DESK"
SYSTEM_ACTOR = "system"
# How much longer than the sending budget a claim lasts, so a live worker never loses its lock.
LOCK_MARGIN_SECONDS = 30
NEXT_TRY_AFTER = timedelta(seconds=60)

_log = logging.getLogger(__name__)


class WriteAction(StrEnum):
    """The kinds of change we can make to a shipment in the TMS."""

    REATTEMPT = "reattempt"
    ADDRESS = "address"
    PREPAID = "prepaid"
    RTO = "rto"
    OPT_OUT = "opt_out"


class WriteStatus(StrEnum):
    """Where a write is in its life, from saved to confirmed or refused."""

    PENDING = "pending"
    SENT = "sent"
    CONFIRMED = "confirmed"
    REJECTED = "rejected"
    NEEDS_DESK = "needs_desk"


class WriteSource(StrEnum):
    """Who asked for the write: our bot or a person on the ops desk."""

    BOT = "bot"
    DESK = "desk"


class Slot(StrEnum):
    """The delivery windows the TMS accepts."""

    MORNING = "morning"
    AFTERNOON = "afternoon"
    EVENING = "evening"


class AlreadyBooked(Exception):
    """A second automatic re-attempt was refused."""


class WriteBlocked(Exception):
    """The NDR is in a state that forbids this write."""


class _Payload(BaseModel):
    """Base for the details of one write. Unknown fields are refused, and text is trimmed."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, hide_input_in_errors=True)


class ReattemptPayload(_Payload):
    """A re-attempt date and slot. The date range is checked by the TMS, not here."""

    date: date
    slot: Slot


class AddressPayload(_Payload):
    """A new delivery address. The pincode must be six digits."""

    line1: str = Field(min_length=1)
    landmark: str = Field(min_length=1)
    city: str = Field(min_length=1)
    pincode: str = Field(pattern=r"^[0-9]{6}$")


class RtoPayload(_Payload):
    """The reason for returning the shipment."""

    reason: str = Field(min_length=1)


class NoFieldsPayload(_Payload):
    """Writes that carry no details."""


PAYLOAD_MODELS: dict[WriteAction, type[_Payload]] = {
    WriteAction.REATTEMPT: ReattemptPayload,
    WriteAction.ADDRESS: AddressPayload,
    WriteAction.RTO: RtoPayload,
    WriteAction.PREPAID: NoFieldsPayload,
    WriteAction.OPT_OUT: NoFieldsPayload,
}

# After one of these, nothing else may change: the courier would come twice or go somewhere else.
BOOKING_ACTIONS = (WriteAction.REATTEMPT, WriteAction.RTO)
ONE_PER_NDR = {WriteAction.RTO, WriteAction.PREPAID, WriteAction.OPT_OUT}
UNFINISHED = (WriteStatus.PENDING.value, WriteStatus.SENT.value)


@dataclass(frozen=True)
class _Claim:
    """A write this worker has locked, with everything needed to send it outside a transaction."""

    write_id: int
    account_id: int
    awb: str
    action: WriteAction
    details: dict[str, str]
    idempotency_key: str
    locked_until: datetime


class WriteQueue:
    """Saves each TMS write first, then sends it with its saved key until the TMS confirms it."""

    def __init__(
        self,
        sessions: sessionmaker[Session],
        client_for: Callable[[int], TmsClient],
        clock: Clock,
        *,
        budget_seconds: float = 45,
        desk_alert_seconds: float = 900,
    ) -> None:
        self._sessions = sessions
        self._client_for = client_for
        self._clock = clock
        self._budget_seconds = budget_seconds
        self._desk_alert_seconds = desk_alert_seconds

    def enqueue(
        self,
        ndr_pk: int,
        action: WriteAction,
        payload: dict,
        source: WriteSource = WriteSource.BOT,
        *,
        one_booking: bool = False,
    ) -> int:
        """Save a write with a new key and return its id. Returns an existing id if it already covers this change.

        `one_booking` refuses every change once the NDR has a booking or a return that the TMS has not refused.
        """
        details = _checked_payload(action, payload)
        with self._sessions.begin() as session:
            _lock_ndr(session, ndr_pk)
            live = list(
                session.scalars(
                    select(TmsWrite)
                    .where(TmsWrite.ndr_pk == ndr_pk, TmsWrite.status != WriteStatus.REJECTED.value)
                    .order_by(TmsWrite.id)
                )
            )
            # Only inside the NDR's lock can two people pressing at once be told apart.
            if one_booking and any(write.action in BOOKING_ACTIONS for write in live):
                raise AlreadyBooked("A booking or a return already exists for this NDR")
            covering_id = _existing_write_id(live, action, details, source)
            if covering_id is not None:
                return covering_id
            now = self._clock.now()
            write = TmsWrite(
                ndr_pk=ndr_pk,
                action=action.value,
                payload=details,
                source=source.value,
                idempotency_key=str(uuid.uuid4()),
                status=WriteStatus.PENDING.value,
                created_at=now,
                next_try_at=now,
            )
            session.add(write)
            session.flush()
            record(session, ndr_pk, WRITE_REQUESTED, _describe(action, details), source.value, now)
            return write.id

    def process(self, write_id: int, *, deadline: datetime | None = None) -> WriteStatus:
        """Send this write, and any unfinished older one for its NDR first. Returns where this write now stands.

        Without a deadline, the write gets the full sending budget. A caller with less time left passes its own.
        """
        if deadline is None:
            deadline = self._clock.now() + timedelta(seconds=self._budget_seconds)
        with self._sessions() as session:
            ndr_pk = _load_write(session, write_id).ndr_pk
        self._send_in_order(ndr_pk, deadline, up_to=write_id)
        return self._status(write_id)

    def process_due(self, max_writes: int = 20, budget_seconds: float = 120) -> int:
        """Scheduled work: send the writes that are due, within the time budget. Returns how many were finished."""
        stop_at = self._clock.now() + timedelta(seconds=budget_seconds)
        finished = 0
        for ndr_pk in self._due_ndrs():
            now = self._clock.now()
            if finished >= max_writes or now >= stop_at:
                break
            deadline = min(stop_at, now + timedelta(seconds=self._budget_seconds))
            finished += self._send_in_order(ndr_pk, deadline, limit=max_writes - finished)
        return finished

    def _due_ndrs(self) -> list[int]:
        """NDRs whose oldest unfinished write is due and free, longest due first.

        Only the oldest one counts, because later writes must wait for it. A write that fails moves to the
        back, so a few stuck shipments can't keep the others waiting on every run.
        """
        now = self._clock.now()
        oldest = select(func.min(TmsWrite.id)).where(TmsWrite.status.in_(UNFINISHED)).group_by(TmsWrite.ndr_pk)
        query = (
            select(TmsWrite.ndr_pk)
            .where(TmsWrite.id.in_(oldest), TmsWrite.next_try_at <= now, _is_free(now))
            .order_by(TmsWrite.next_try_at, TmsWrite.id)
        )
        with self._sessions() as session:
            return list(session.scalars(query))

    def _send_in_order(
        self, ndr_pk: int, deadline: datetime, *, up_to: int | None = None, limit: int | None = None
    ) -> int:
        """Send this NDR's unfinished writes, oldest first, until one stays unfinished. Returns how many finished."""
        query = select(TmsWrite.id).where(TmsWrite.ndr_pk == ndr_pk, TmsWrite.status.in_(UNFINISHED))
        if up_to is not None:
            query = query.where(TmsWrite.id <= up_to)
        with self._sessions() as session:
            write_ids = list(session.scalars(query.order_by(TmsWrite.id).limit(limit)))
        finished = 0
        for write_id in write_ids:
            if self._clock.now() >= deadline:
                break
            claim = self._claim(write_id)
            if claim is None:
                if self._status(write_id).value in UNFINISHED:
                    break  # another worker is sending it
                continue
            status = self._send(claim, deadline)
            if status.value in UNFINISHED:
                break
            finished += 1
        return finished

    def _claim(self, write_id: int) -> _Claim | None:
        """Lock one write for sending. None if it is finished or another worker has it."""
        with self._sessions.begin() as session:
            now = self._clock.now()
            locked_until = now + timedelta(seconds=self._budget_seconds + LOCK_MARGIN_SECONDS)
            result = session.execute(
                update(TmsWrite)
                .where(TmsWrite.id == write_id, TmsWrite.status.in_(UNFINISHED), _is_free(now))
                .values(status=WriteStatus.SENT.value, locked_until=locked_until)
            )
            if result.rowcount == 0:
                return None
            write = _load_write(session, write_id)
            ndr = session.get_one(Ndr, write.ndr_pk)
            action = WriteAction(write.action)
            record(session, write.ndr_pk, WRITE_SENT, _describe(action, write.payload), SYSTEM_ACTOR, now)
            return _Claim(
                write_id=write_id,
                account_id=ndr.account_id,
                awb=ndr.awb,
                action=action,
                details=write.payload,
                idempotency_key=write.idempotency_key,
                locked_until=locked_until,
            )

    def _send(self, claim: _Claim, deadline: datetime) -> WriteStatus:
        """Send a claimed write with its saved key, check the reply and save the result."""
        try:
            shipment = _call_tms(self._client_for(claim.account_id), claim, deadline)
        except TmsRejected as error:
            if error.code == UNKNOWN_CODE:
                # Not clearly a TMS refusal, and an earlier try may have been saved, so the result is unknown.
                return self._save_result(claim, WriteStatus.SENT)
            return self._save_result(claim, WriteStatus.REJECTED, error_code=error.code)
        except TmsUnavailable:
            # The result is unknown, so the write stays "sent" and keeps its key.
            return self._save_result(claim, WriteStatus.SENT)
        except TmsAuthError:
            return self._save_result(claim, WriteStatus.SENT, alert_desk=True)
        except Exception as error:  # noqa: BLE001 - one broken account or write must not stop the others
            # Only the type: the message or traceback could hold a key or customer data.
            _log.error("TMS write %d failed unexpectedly: %s", claim.write_id, type(error).__name__)
            return self._save_result(claim, WriteStatus.SENT, alert_desk=True)
        # A wrong reply is not a refusal: the change may have landed, so it must never be sent as a new write.
        status = WriteStatus.CONFIRMED if _reply_matches(claim, shipment) else WriteStatus.NEEDS_DESK
        return self._save_result(claim, status)

    def _save_result(
        self, claim: _Claim, status: WriteStatus, *, error_code: str | None = None, alert_desk: bool = False
    ) -> WriteStatus:
        """Save the outcome with its timeline events and release the lock, in one transaction."""
        with self._sessions.begin() as session:
            now = self._clock.now()
            # Matching our own lock means a worker that stalled past it can't overwrite a newer result.
            result = session.execute(
                update(TmsWrite)
                .where(TmsWrite.id == claim.write_id, TmsWrite.locked_until == claim.locked_until)
                .values(status=status.value, error_code=error_code, locked_until=None)
            )
            write = _load_write(session, claim.write_id)
            if result.rowcount == 0:
                return WriteStatus(write.status)
            events = self._events_for(write, status, now, alert_desk=alert_desk)
            detail = _describe(claim.action, claim.details)
            if error_code is not None:
                detail = f"{detail} {error_code}"
            for event in events:
                record(session, write.ndr_pk, event, detail, SYSTEM_ACTOR, now)
        if status is not WriteStatus.CONFIRMED:
            _log.warning("TMS write %d is now %s", claim.write_id, status.value)
        return status

    def _events_for(self, write: TmsWrite, status: WriteStatus, now: datetime, *, alert_desk: bool) -> list[str]:
        """The timeline events for this outcome. Marks the write so delay and desk events are added once."""
        if status is WriteStatus.CONFIRMED:
            return [WRITE_CONFIRMED]
        if status is WriteStatus.REJECTED:
            return [WRITE_REJECTED]
        if status is WriteStatus.NEEDS_DESK:
            write.desk_alerted_at = now
            return [WRITE_NEEDS_DESK]
        write.next_try_at = now + NEXT_TRY_AFTER
        events = []
        if write.delayed_at is None:
            write.delayed_at = now
            events.append(WRITE_DELAYED)
        overdue = now - write.created_at >= timedelta(seconds=self._desk_alert_seconds)
        if write.desk_alerted_at is None and (alert_desk or overdue):
            write.desk_alerted_at = now
            events.append(WRITE_NEEDS_DESK)
        return events

    def _status(self, write_id: int) -> WriteStatus:
        with self._sessions() as session:
            return WriteStatus(_load_write(session, write_id).status)


def _checked_payload(action: WriteAction, payload: dict) -> dict[str, str]:
    """Check the details for this action and return them in a clean, comparable form."""
    return PAYLOAD_MODELS[action].model_validate(payload).model_dump(mode="json")


def _lock_ndr(session: Session, ndr_pk: int) -> None:
    """Lock the NDR row. The UPDATE must be the first statement, so SQLite takes the write lock at once."""
    result = session.execute(update(Ndr).where(Ndr.id == ndr_pk).values(id=Ndr.id))
    if result.rowcount == 0:
        raise LookupError(f"No NDR with id {ndr_pk}")


def _load_write(session: Session, write_id: int) -> TmsWrite:
    write = session.get(TmsWrite, write_id)
    if write is None:
        raise LookupError(f"No TMS write with id {write_id}")
    return write


def _is_free(now: datetime) -> ColumnElement[bool]:
    """True for a write no worker holds. A crashed worker's lock runs out by itself."""
    return or_(TmsWrite.locked_until.is_(None), TmsWrite.locked_until <= now)


def _call_tms(client: TmsClient, claim: _Claim, deadline: datetime) -> Shipment:
    """Make the request for one write, built only from what was saved."""
    payload = PAYLOAD_MODELS[claim.action].model_validate(claim.details)
    options = {"idempotency_key": claim.idempotency_key, "deadline": deadline}
    match payload:
        case ReattemptPayload():
            return client.reattempt(claim.awb, payload.date, payload.slot.value, **options)
        case AddressPayload():
            return client.update_address(claim.awb, **payload.model_dump(), **options)
        case RtoPayload():
            return client.confirm_rto(claim.awb, payload.reason, **options)
    if claim.action is WriteAction.PREPAID:
        return client.switch_to_prepaid(claim.awb, **options)
    return client.opt_out(claim.awb, **options)


def _reply_matches(claim: _Claim, shipment: Shipment) -> bool:
    """True only if the reply is for our shipment and shows the change we asked for."""
    if shipment.awb != claim.awb:
        return False
    details = claim.details
    match claim.action:
        case WriteAction.REATTEMPT:
            booked = shipment.next_attempt
            return (
                shipment.status == "REATTEMPT_SCHEDULED"
                and booked is not None
                and (booked.date, booked.slot) == (details["date"], details["slot"])
            )
        case WriteAction.ADDRESS:
            return shipment.address.model_dump() == details
        case WriteAction.PREPAID:
            return shipment.payment_mode.startswith("PREPAID")
        case WriteAction.RTO:
            return shipment.status == "RTO_CONFIRMED"
        case WriteAction.OPT_OUT:
            return shipment.opted_out


def _existing_write_id(
    live: Sequence[TmsWrite], action: WriteAction, details: dict[str, str], source: WriteSource
) -> int | None:
    """Apply the rules in order. Returns the id of a write that already covers this, or None to save a new one."""
    actions = {write.action for write in live}
    if WriteAction.OPT_OUT in actions and action is not WriteAction.OPT_OUT:
        raise WriteBlocked("The customer has opted out")
    if WriteAction.RTO in actions and action in {WriteAction.REATTEMPT, WriteAction.ADDRESS, WriteAction.PREPAID}:
        raise WriteBlocked("The shipment has been returned")
    if action in ONE_PER_NDR:
        for write in live:
            if write.action == action:
                return write.id
    latest = next((write for write in reversed(live) if write.action == action), None)
    if latest is not None and latest.payload == details:
        return latest.id
    if source is WriteSource.BOT and action is WriteAction.REATTEMPT and WriteAction.REATTEMPT in actions:
        raise AlreadyBooked("A re-attempt is already booked for this NDR")
    return None


def _describe(action: WriteAction, details: dict[str, str]) -> str:
    """The timeline text for a write. Only the action and, for a re-attempt, its date and slot. Never an address."""
    if action is WriteAction.REATTEMPT:
        return f"{action.value} {details['date']} {details['slot']}"
    return action.value
