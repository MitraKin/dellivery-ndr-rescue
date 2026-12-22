"""Timeline recording."""

from datetime import datetime

from sqlalchemy.orm import Session

from app.db.models import TimelineEvent


def record(session: Session, ndr_pk: int, event: str, detail: str | None, actor: str, at: datetime) -> None:
    """Add one timeline row to the session, without committing."""
    session.add(TimelineEvent(ndr_pk=ndr_pk, event=event, detail=detail, actor=actor, at=at))
