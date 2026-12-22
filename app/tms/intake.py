"""Load NDRs from the TMS."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy.orm import Session, sessionmaker

from app.clock import Clock
from app.tms.client import TmsClient


@dataclass
class SyncResult:
    """What one sync run did: NDRs saved, skipped, pages read, and whether all pages were read."""

    created: int
    skipped: int
    pages: int
    complete: bool


class NdrIntake:
    """Loads NDRs from the TMS into our database, one page at a time."""

    def __init__(
        self,
        sessions: sessionmaker[Session],
        client_for: Callable[[int], TmsClient],
        clock: Clock,
        *,
        max_pages: int = 10,
    ) -> None:
        self._sessions = sessions
        self._client_for = client_for
        self._clock = clock
        self._max_pages = max_pages

    def sync(self, account_id: int, *, deadline: datetime | None = None) -> SyncResult:
        raise NotImplementedError

    def ingest_awb(self, account_id: int, awb: str, *, deadline: datetime | None = None) -> bool:
        raise NotImplementedError
