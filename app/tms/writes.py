"""Write queue: save, send and check TMS changes."""

from collections.abc import Callable
from enum import StrEnum

from sqlalchemy.orm import Session, sessionmaker

from app.clock import Clock
from app.tms.client import TmsClient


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


class AlreadyBooked(Exception):
    """A second automatic re-attempt was refused."""


class WriteBlocked(Exception):
    """The NDR is in a state that forbids this write."""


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
        raise NotImplementedError

    def process(self, write_id: int) -> WriteStatus:
        raise NotImplementedError

    def process_due(self, max_writes: int = 20, budget_seconds: float = 120) -> int:
        raise NotImplementedError
