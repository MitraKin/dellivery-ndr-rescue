"""Load NDRs from the TMS."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.clock import Clock
from app.db.models import Ndr
from app.timeline import record
from app.tms.client import TmsClient
from app.tms.limiter import _lock_account
from app.tms.schemas import NdrEvent

NDR_RECEIVED = "NDR_RECEIVED"
SYSTEM_ACTOR = "system"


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
        """Load one NDR by its shipment number. Returns True only if it was not saved before."""
        event = self._client_for(account_id).get_ndr(awb, deadline=deadline)
        if event is None:
            return False
        return self._save(account_id, [event]) == 1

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
