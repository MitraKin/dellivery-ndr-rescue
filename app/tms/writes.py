"""Write queue: save, send and check TMS changes."""

import uuid
from collections.abc import Callable, Sequence
from datetime import date
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from app.clock import Clock
from app.db.models import Ndr, TmsWrite
from app.timeline import record
from app.tms.client import TmsClient

WRITE_REQUESTED = "WRITE_REQUESTED"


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

ONE_PER_NDR = {WriteAction.RTO, WriteAction.PREPAID, WriteAction.OPT_OUT}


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

    def enqueue(self, ndr_pk: int, action: WriteAction, payload: dict, source: WriteSource = WriteSource.BOT) -> int:
        """Save a write with a new key and return its id. Returns an existing id if it already covers this change."""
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

    def process(self, write_id: int) -> WriteStatus:
        raise NotImplementedError

    def process_due(self, max_writes: int = 20, budget_seconds: float = 120) -> int:
        raise NotImplementedError


def _checked_payload(action: WriteAction, payload: dict) -> dict[str, str]:
    """Check the details for this action and return them in a clean, comparable form."""
    return PAYLOAD_MODELS[action].model_validate(payload).model_dump(mode="json")


def _lock_ndr(session: Session, ndr_pk: int) -> None:
    """Lock the NDR row. The UPDATE must be the first statement, so SQLite takes the write lock at once."""
    result = session.execute(update(Ndr).where(Ndr.id == ndr_pk).values(id=Ndr.id))
    if result.rowcount == 0:
        raise LookupError(f"No NDR with id {ndr_pk}")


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
