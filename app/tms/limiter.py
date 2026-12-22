"""Rate limiter for TMS requests."""

from datetime import datetime, timedelta
from enum import Enum, auto

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session, sessionmaker

from app.clock import Clock
from app.db.models import RateHit, TmsAccount
from app.tms.errors import TmsUnavailable

MIN_WAIT = timedelta(milliseconds=1)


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
        self._window = timedelta(seconds=window_seconds)
        self._poll_limit = poll_limit

    def acquire(self, account_id: int, priority: Priority, deadline: datetime | None = None) -> None:
        """Wait until a request may be sent, or raise TmsUnavailable if that would pass the deadline."""
        while True:
            wait = self._try_once(account_id, priority)
            if wait is None:
                return
            if deadline is not None and self._clock.now() + wait > deadline:
                raise TmsUnavailable("The TMS rate limit would not clear before the deadline")
            self._clock.sleep(wait.total_seconds())

    def block(self, account_id: int, *, seconds: int) -> None:
        """Stop every request on this key for the given time, e.g. after a 429."""
        with self._sessions.begin() as session:
            account = _lock_account(session, account_id)
            until = self._clock.now() + timedelta(seconds=seconds)
            if account.blocked_until is None or until > account.blocked_until:
                account.blocked_until = until

    def _try_once(self, account_id: int, priority: Priority) -> timedelta | None:
        """One short transaction. Returns how long to wait, or None after saving a hit."""
        with self._sessions.begin() as session:
            account = _lock_account(session, account_id)
            now = self._clock.now()
            if account.blocked_until is not None and account.blocked_until > now:
                return account.blocked_until - now
            session.execute(delete(RateHit).where(RateHit.account_id == account_id, RateHit.at <= now - self._window))
            is_poll = priority is Priority.POLL
            waits = [self._wait_for_room(session, account_id, self._limit, now, polls_only=False)]
            if is_poll:
                waits.append(self._wait_for_room(session, account_id, self._poll_limit, now, polls_only=True))
            longest = max((wait for wait in waits if wait is not None), default=None)
            if longest is not None:
                return max(longest, MIN_WAIT)
            session.add(RateHit(account_id=account_id, at=now, is_poll=is_poll))
            return None

    def _wait_for_room(
        self, session: Session, account_id: int, limit: int, now: datetime, *, polls_only: bool
    ) -> timedelta | None:
        """None if fewer than `limit` hits are in the window, else the time until the oldest one leaves it."""
        query = select(RateHit.at).where(RateHit.account_id == account_id, RateHit.at > now - self._window)
        if polls_only:
            query = query.where(RateHit.is_poll.is_(True))
        oldest_hits = session.scalars(query.order_by(RateHit.at).limit(limit)).all()
        if len(oldest_hits) < limit:
            return None
        return oldest_hits[0] + self._window - now


def _lock_account(session: Session, account_id: int) -> TmsAccount:
    """Lock the account row. The UPDATE must be the first statement, so SQLite takes the write lock at once."""
    session.execute(update(TmsAccount).where(TmsAccount.id == account_id).values(id=TmsAccount.id))
    account = session.get(TmsAccount, account_id)
    if account is None:
        raise LookupError(f"No TMS account with id {account_id}")
    return account
