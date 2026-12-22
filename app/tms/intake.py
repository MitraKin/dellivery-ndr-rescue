"""Load NDRs from the TMS.

Each sync does two jobs. It finds NDRs that arrived since the last run, because new ones sit on the last page.
It also keeps reading the whole open list a few pages at a time, because NDRs that close move later ones to
earlier pages, so the full read has to be repeated now and then.
"""

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.clock import Clock
from app.db.models import Ndr, TmsAccount
from app.timeline import record
from app.tms.client import PAGE_SIZE, TmsClient
from app.tms.errors import TmsError
from app.tms.limiter import _lock_account
from app.tms.schemas import NdrEvent, NdrPage

NDR_RECEIVED = "NDR_RECEIVED"
SYSTEM_ACTOR = "system"
FULL_READ_RESTART_AFTER = timedelta(hours=24)

_log = logging.getLogger(__name__)


@dataclass
class SyncResult:
    """What one sync run did: NDRs saved, skipped, pages read, and whether all pages were read."""

    created: int
    skipped: int
    pages: int
    complete: bool


@dataclass(frozen=True)
class LoadedNdr:
    """An NDR we now hold: its database id, and whether the TMS still lists it as open."""

    ndr_pk: int
    is_open: bool


@dataclass
class _Run:
    """State of one sync run. Keeps every page read, so no page is read twice in one run."""

    account_id: int
    deadline: datetime | None
    pages: dict[int, NdrPage] = field(default_factory=dict)
    created: int = 0
    skipped: int = 0
    complete: bool = True

    def result(self) -> SyncResult:
        return SyncResult(created=self.created, skipped=self.skipped, pages=len(self.pages), complete=self.complete)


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
        """Find new NDRs, then move the full read on by up to max_pages pages."""
        client = self._client_for(account_id)
        now = self._clock.now()
        saved_page, saved_at = self._full_read_state(account_id)
        run = _Run(account_id=account_id, deadline=deadline)
        self._find_new(client, run, full_read_running=saved_page is not None)
        if run.complete:
            start = _full_read_start(saved_page, saved_at, now)
            if start is not None:
                self._continue_full_read(client, run, start)
        return run.result()

    def ingest_awb(self, account_id: int, awb: str, *, deadline: datetime | None = None) -> bool:
        """Load one NDR by its shipment number. Returns True only if it was not saved before."""
        event = self._client_for(account_id).get_ndr(awb, deadline=deadline)
        if event is None:
            return False
        return self._save(account_id, [event]) == 1

    def load(self, account_id: int, awb: str, *, deadline: datetime | None = None) -> LoadedNdr | None:
        """Read one NDR from the TMS, save it if it is new, and say whether it is still open.

        Returns None if the TMS has no NDR with this shipment number.
        """
        event = self._client_for(account_id).get_ndr(awb, deadline=deadline)
        if event is None:
            return None
        self._save(account_id, [event])
        with self._sessions() as session:
            ndr_pk = session.scalars(
                select(Ndr.id).where(Ndr.account_id == account_id, Ndr.ndr_id == event.ndr_id)
            ).one()
        return LoadedNdr(ndr_pk=ndr_pk, is_open=event.status == "open")

    def _find_new(self, client: TmsClient, run: _Run, *, full_read_running: bool) -> None:
        """Read page 1 for the total, then the last page. Read further back only when no full read is running."""
        first = self._read(client, run, 1)
        if first is None:
            return
        last_page = max(1, math.ceil(first[0].total / PAGE_SIZE))
        if full_read_running:
            if last_page not in run.pages:
                self._read(client, run, last_page)
            return
        self._read_backwards(client, run, last_page)

    def _read_backwards(self, client: TmsClient, run: _Run, last_page: int) -> None:
        """Read from the last page towards page 1 until a page holds an NDR we already know, or max_pages is reached."""
        reads, page_no = 0, last_page
        while page_no >= 1 and reads < self._max_pages:
            if page_no not in run.pages:
                result = self._read(client, run, page_no)
                if result is None:
                    return
                reads += 1
                page, created = result
                if created < len(page.data):
                    return
            page_no -= 1

    def _continue_full_read(self, client: TmsClient, run: _Run, start: int) -> None:
        """Read forward from start, one page number at a time.

        next_page only tells us whether more pages exist. A failure on the start page keeps the saved place.
        A later failure, or running out of budget, saves the place one page back, since closed NDRs may have
        moved some pages.
        """
        page_no, reads = start, 0
        while True:
            if page_no in run.pages:
                has_more = run.pages[page_no].next_page is not None
            else:
                if reads >= self._max_pages:
                    self._save_place(run.account_id, page_no)
                    return
                result = self._read(client, run, page_no)
                if result is None:
                    if page_no != start:
                        self._save_place(run.account_id, page_no)
                    return
                reads += 1
                has_more = result[0].next_page is not None
            if not has_more:
                self._mark_full_read_done(run.account_id)
                return
            page_no += 1

    def _read(self, client: TmsClient, run: _Run, page_no: int) -> tuple[NdrPage, int] | None:
        """Read and save one page. Returns the page and how many NDRs were new, or None if the TMS failed."""
        try:
            page = client.list_ndrs(page=page_no, deadline=run.deadline)
        except TmsError as error:
            _log.warning("Reading NDR page %d stopped: %s", page_no, type(error).__name__)
            run.complete = False
            return None
        run.pages[page_no] = page
        run.skipped += page.skipped
        created = self._save(run.account_id, page.data)
        run.created += created
        return page, created

    def _full_read_state(self, account_id: int) -> tuple[int | None, datetime | None]:
        with self._sessions() as session:
            account = session.get(TmsAccount, account_id)
            if account is None:
                raise LookupError(f"No TMS account with id {account_id}")
            return account.full_sync_page, account.full_sync_at

    def _save_place(self, account_id: int, page_no: int) -> None:
        """Remember where the full read stopped, one page back, so the next run re-reads that page."""
        with self._sessions.begin() as session:
            account = _lock_account(session, account_id)
            account.full_sync_page = max(1, page_no - 1)

    def _mark_full_read_done(self, account_id: int) -> None:
        with self._sessions.begin() as session:
            account = _lock_account(session, account_id)
            account.full_sync_page = None
            account.full_sync_at = self._clock.now()

    def _save(self, account_id: int, events: Sequence[NdrEvent]) -> int:
        """Save the events we have not seen before, in one short transaction. Returns how many were new."""
        if not events:
            return 0
        now = self._clock.now()
        with self._sessions.begin() as session:
            _lock_account(session, account_id)
            known = _known_ndr_ids(session, account_id, [event.ndr_id for event in events])
            created = 0
            for event in events:
                if event.ndr_id in known:
                    continue
                known.add(event.ndr_id)
                row = _ndr_row(account_id, event, now)
                session.add(row)
                session.flush()
                record(session, row.id, NDR_RECEIVED, None, SYSTEM_ACTOR, now)
                created += 1
        return created


def _full_read_start(saved_page: int | None, saved_at: datetime | None, now: datetime) -> int | None:
    """Page to continue the full read from. None means it is up to date and nothing needs reading."""
    if saved_page is not None:
        return saved_page
    if saved_at is not None and now - saved_at <= FULL_READ_RESTART_AFTER:
        return None
    return 1


def _known_ndr_ids(session: Session, account_id: int, ndr_ids: list[str]) -> set[str]:
    query = select(Ndr.ndr_id).where(Ndr.account_id == account_id, Ndr.ndr_id.in_(ndr_ids))
    return set(session.scalars(query).all())


def _ndr_row(account_id: int, event: NdrEvent, received_at: datetime) -> Ndr:
    return Ndr(
        account_id=account_id,
        ndr_id=event.ndr_id,
        awb=event.awb,
        brand=event.brand,
        reason_code=event.reason_code,
        courier_remark=event.courier_remark,
        attempt_no=event.attempt_no,
        attempted_at=event.attempted_at,
        payment_mode=event.payment_mode,
        cod_amount=event.cod_amount,
        customer_name=event.customer.name,
        customer_phone=event.customer.phone,
        preferred_language=event.customer.preferred_language,
        address_line1=event.address.line1,
        city=event.address.city,
        pincode=event.address.pincode,
        received_at=received_at,
    )
