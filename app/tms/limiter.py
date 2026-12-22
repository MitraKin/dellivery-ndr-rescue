"""Rate limiter for TMS requests."""

from datetime import datetime
from enum import Enum, auto

from sqlalchemy.orm import Session, sessionmaker

from app.clock import Clock


class Priority(Enum):
    """Order in which waiting TMS requests are served. Customer writes come first."""

    WRITE = auto()
    LOOKUP = auto()
    POLL = auto()


class RateLimiter:
    """Keeps each TMS key under its request limit. Its counts live in Postgres, not in memory."""

    def __init__(
        self,
        sessions: sessionmaker[Session],
        clock: Clock,
        *,
        limit: int = 30,
        window_seconds: int = 60,
        poll_limit: int = 20,
    ) -> None:
        self._sessions = sessions
        self._clock = clock
        self._limit = limit
        self._window_seconds = window_seconds
        self._poll_limit = poll_limit

    def acquire(self, account_id: int, priority: Priority, deadline: datetime | None = None) -> None:
        raise NotImplementedError

    def block(self, account_id: int, *, seconds: int) -> None:
        raise NotImplementedError
