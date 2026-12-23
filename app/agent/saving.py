"""Making the writes for one agreed change, and collecting what the TMS said about each.

No conversation is changed here. The write queue saves each write before it sends it, and the queue and
the TMS are only called outside our own transactions.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.agent.decide import SaveResult
from app.agent.types import RescueRequest
from app.clock import Clock
from app.db.models import TmsWrite
from app.tms.client import TmsClient
from app.tms.errors import TmsError
from app.tms.schemas import Shipment
from app.tms.writes import AlreadyBooked, WriteAction, WriteBlocked, WriteQueue, WriteSource, WriteStatus

# A fixed sentence, so the customer's own words never reach the TMS.
RETURN_REASON = "The customer confirmed the return in the chat"
READ_TIME = timedelta(seconds=10)
UNFINISHED = (WriteStatus.PENDING, WriteStatus.SENT)


@dataclass(frozen=True)
class Agreement:
    """A change the customer said yes to, whose results we have not reported yet."""

    ndr_pk: int
    account_id: int
    awb: str
    request: RescueRequest
    # The customer's "yes" message, and when it arrived.
    confirmed_by: int
    confirmed_at: datetime


def agreed_writes(request: RescueRequest) -> tuple[WriteAction, ...]:
    """The writes for an agreed request, in the order the TMS needs them: address, payment, booking.

    A return is alone. This gives the same writes as the yes did, worked out again from the saved request.
    """
    if request.return_order:
        return (WriteAction.RTO,)
    parts = (request.line1, request.landmark, request.city, request.pincode)
    chosen = (
        (WriteAction.ADDRESS, request.address_wanted and None not in parts),
        (WriteAction.PREPAID, request.prepaid),
        (WriteAction.REATTEMPT, request.day is not None and request.slot is not None),
    )
    return tuple(action for action, ready in chosen if ready)


def is_final(results: Sequence[SaveResult]) -> bool:
    """True once no write is still on its way. Only the last one can be, because we stop there."""
    return not results or results[-1].status not in UNFINISHED


class Saver:
    """Sends agreed writes through the queue, and reads the shipment for what a write's result can't tell."""

    def __init__(
        self,
        *,
        sessions: sessionmaker[Session],
        clock: Clock,
        client_for: Callable[[int], TmsClient],
        queue: WriteQueue,
        tms_timeout_seconds: float,
    ) -> None:
        self._sessions = sessions
        self._clock = clock
        self._client_for = client_for
        self._queue = queue
        # A request that has started can run this long past its deadline, so every deadline ends this much earlier.
        self._overrun = timedelta(seconds=tms_timeout_seconds)

    def write(
        self, agreement: Agreement, deadline: datetime, *, resend: bool, stopped: Callable[[], bool]
    ) -> list[SaveResult]:
        """Make and send the writes in order, and stop at the first one that is not confirmed.

        `resend` also sends writes that were sent before, without a clear result. Once `stopped` says so,
        no further write is made.
        """
        results: list[SaveResult] = []
        for action in agreed_writes(agreement.request):
            result = self._write_one(agreement, action, deadline, resend=resend, stopped=stopped)
            if result is None:
                break
            results.append(result)
            if result.status is not WriteStatus.CONFIRMED:
                break
        return results

    def read_shipment(self, account_id: int, awb: str, deadline: datetime) -> Shipment | None:
        """The shipment as the TMS has it now, or None if it could not be read in time."""
        now = self._clock.now()
        limit = min(now + READ_TIME, deadline - self._overrun)
        if limit <= now:
            return None
        try:
            return self._client_for(account_id).get_shipment(awb, deadline=limit)
        except TmsError:
            return None

    def payment_link(self, account_id: int, awb: str, deadline: datetime) -> str | None:
        """The shipment's payment link. Only a secure one is passed on to a customer."""
        shipment = self.read_shipment(account_id, awb, deadline)
        link = shipment.payment_link if shipment else None
        return link if link and link.startswith("https://") else None

    def _write_one(
        self,
        agreement: Agreement,
        action: WriteAction,
        deadline: datetime,
        *,
        resend: bool,
        stopped: Callable[[], bool],
    ) -> SaveResult | None:
        """One write's result, making and sending it if needed. None if it may no longer be made."""
        write_id = self._made_for(agreement, action)
        if write_id is None:
            if stopped():
                return None
            try:
                write_id = self._queue.enqueue(agreement.ndr_pk, action, _payload(action, agreement.request))
            except (AlreadyBooked, WriteBlocked):
                return SaveResult(action, WriteStatus.NEEDS_DESK)
        result = self._result(write_id, action)
        if result.status is WriteStatus.PENDING or (resend and result.status is WriteStatus.SENT):
            self._queue.process(write_id, deadline=deadline - self._overrun)
            result = self._result(write_id, action)
        return result

    def _made_for(self, agreement: Agreement, action: WriteAction) -> int | None:
        """The write we already made for this yes.

        The queue's own check leaves out refused writes, so without this a refused change would be sent
        again as a new write after a crash.
        """
        with self._sessions() as s:
            return s.scalar(
                select(TmsWrite.id)
                .where(
                    TmsWrite.ndr_pk == agreement.ndr_pk,
                    TmsWrite.action == action.value,
                    TmsWrite.source == WriteSource.BOT.value,
                    TmsWrite.created_at >= agreement.confirmed_at,
                )
                .order_by(TmsWrite.id.desc())
                .limit(1)
            )

    def _result(self, write_id: int, action: WriteAction) -> SaveResult:
        with self._sessions() as s:
            write = s.get_one(TmsWrite, write_id)
            return SaveResult(action, WriteStatus(write.status), write.error_code)


def _payload(action: WriteAction, request: RescueRequest) -> dict[str, str | None]:
    """The details of one write, taken from the agreed request. The queue checks them."""
    if action is WriteAction.ADDRESS:
        return {
            "line1": request.line1,
            "landmark": request.landmark,
            "city": request.city,
            "pincode": request.pincode,
        }
    if action is WriteAction.REATTEMPT and request.day is not None and request.slot is not None:
        return {"date": request.day.isoformat(), "slot": request.slot.value}
    if action is WriteAction.RTO:
        return {"reason": RETURN_REASON}
    return {}
