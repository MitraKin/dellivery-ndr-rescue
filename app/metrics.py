"""The rescue figures for the console: who we contacted, what came of it, how long it took and the AI cost.

Everything is counted per shipment (one account and shipment number), never per chat. Only the database
is read, and messages are counted there, not loaded.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from statistics import median

from sqlalchemy import ColumnElement, Subquery, and_, func, or_, select
from sqlalchemy.orm import Session

from app.agent.chats import BOT, CUSTOMER
from app.agent.replies import ReplyKey
from app.clock import IST
from app.db.models import AiCall, Conversation, Message, Ndr, TimelineEvent
from app.llm.prices import UnknownModel, cost_in_rupees
from app.tms.writes import WRITE_CONFIRMED, WriteAction


@dataclass(frozen=True)
class Scope:
    """Which shipments to count. None or an empty text means all."""

    since: datetime | None
    brand: str = ""
    reason: str = ""
    language: str = ""


@dataclass(frozen=True)
class Figures:
    """The figures of one period. None means there is nothing to say, which is not the same as 0."""

    contacted: int
    replied: int
    resolved: int
    rescued: int
    minutes_from_failure: int | None
    minutes_from_message: int | None
    cost_per_rescue: Decimal | None


@dataclass(frozen=True)
class _Confirmation:
    """The last booking or return the TMS confirmed for one shipment."""

    booked: bool
    at: datetime
    failed_at: datetime | None
    messaged_at: datetime


def period_start(period: str, now: datetime) -> datetime | None:
    """Where "today" (from midnight in India), "7d" or "all" begins. None means there is no limit."""
    if period == "all":
        return None
    if period == "today":
        return now.astimezone(IST).replace(hour=0, minute=0, second=0, microsecond=0)
    return now - timedelta(days=7)


def figures(s: Session, scope: Scope) -> Figures:
    """Counts the shipments that our first message reached within the scope."""
    shipments = _contacted(scope)
    ndrs = _their_ndrs(shipments)
    contacted = s.scalar(select(func.count()).select_from(shipments)) or 0
    last = _last_confirmations(s, ndrs)
    rescued = [one for one in last if one.booked]
    return Figures(
        contacted=contacted,
        replied=_replied(s, ndrs),
        resolved=len(last),
        rescued=len(rescued),
        minutes_from_failure=_median_minutes([(one.failed_at, one.at) for one in rescued]),
        minutes_from_message=_median_minutes([(one.messaged_at, one.at) for one in rescued]),
        cost_per_rescue=_cost_per_rescue(s, ndrs, len(rescued)),
    )


def _contacted(scope: Scope) -> Subquery:
    """One row for each contacted shipment, with the time of the bot's first message to it."""
    first = (
        select(Ndr.account_id, Ndr.awb, func.min(Message.id).label("message_id"))
        .join(Conversation, Conversation.ndr_pk == Ndr.id)
        .join(Message, Message.conversation_id == Conversation.id)
        .where(Message.sender == BOT)
        .group_by(Ndr.account_id, Ndr.awb)
        .subquery()
    )
    query = (
        select(first.c.account_id, first.c.awb, Message.created_at.label("messaged_at"))
        .join(Message, Message.id == first.c.message_id)
        # Nothing was left to rescue when we first wrote, so it would only change the percentages.
        .where(Message.template != ReplyKey.ALREADY_ARRANGED.value)
    )
    if scope.since is not None:
        query = query.where(Message.created_at >= scope.since)
    if scope.brand or scope.reason or scope.language:
        query = query.where(_matches(scope, first))
    return query.subquery()


def _matches(scope: Scope, first: Subquery) -> ColumnElement[bool]:
    """True if a current chat of the shipment passes the filters."""
    query = (
        select(Conversation.id)
        .join(Ndr, Ndr.id == Conversation.ndr_pk)
        .where(Conversation.replaced_at.is_(None), Ndr.account_id == first.c.account_id, Ndr.awb == first.c.awb)
    )
    if scope.brand:
        query = query.where(Ndr.brand == scope.brand)
    if scope.reason:
        query = query.where(Ndr.reason_code == scope.reason)
    if scope.language:
        query = query.where(Conversation.language == scope.language)
    return query.correlate(first).exists()


def _their_ndrs(shipments: Subquery) -> Subquery:
    """Every failed delivery of the contacted shipments: one may have failed more than once."""
    same = and_(Ndr.account_id == shipments.c.account_id, Ndr.awb == shipments.c.awb)
    return (
        select(Ndr.id, Ndr.account_id, Ndr.awb, Ndr.attempted_at, shipments.c.messaged_at)
        .join(shipments, same)
        .subquery()
    )


def _replied(s: Session, ndrs: Subquery) -> int:
    """How many of the shipments have a message from the customer in any chat."""
    wrote = (
        select(ndrs.c.account_id, ndrs.c.awb)
        .join(Conversation, Conversation.ndr_pk == ndrs.c.id)
        .join(Message, Message.conversation_id == Conversation.id)
        .where(Message.sender == CUSTOMER)
        .distinct()
        .subquery()
    )
    return s.scalar(select(func.count()).select_from(wrote)) or 0


def _last_confirmations(s: Session, ndrs: Subquery) -> list[_Confirmation]:
    """The last confirmed booking or return of each shipment, whether the bot or the desk asked for it."""
    # The timeline text of a re-attempt is its action, date and slot. A return is the action alone.
    booking = TimelineEvent.detail.startswith(f"{WriteAction.REATTEMPT.value} ")
    query = (
        select(ndrs, TimelineEvent.at, TimelineEvent.detail)
        .join(TimelineEvent, TimelineEvent.ndr_pk == ndrs.c.id)
        .where(TimelineEvent.event == WRITE_CONFIRMED, or_(booking, TimelineEvent.detail == WriteAction.RTO.value))
        .order_by(TimelineEvent.at, TimelineEvent.id)
    )
    last = {
        (row.account_id, row.awb): _Confirmation(
            booked=row.detail != WriteAction.RTO.value,
            at=row.at,
            failed_at=row.attempted_at,
            messaged_at=row.messaged_at,
        )
        for row in s.execute(query)
    }
    return list(last.values())


def _median_minutes(spans: list[tuple[datetime | None, datetime]]) -> int | None:
    """The median of the spans in whole minutes. A span without a start is left out."""
    minutes = [(end - start).total_seconds() / 60 for start, end in spans if start is not None]
    return round(median(minutes)) if minutes else None


def _cost_per_rescue(s: Session, ndrs: Subquery, rescued: int) -> Decimal | None:
    """All AI calls of the contacted shipments, in rupees, shared by the rescues. A failed call has no tokens."""
    if not rescued:
        return None
    query = (
        select(AiCall.model, func.sum(AiCall.input_tokens), func.sum(AiCall.output_tokens))
        .join(Conversation, Conversation.id == AiCall.conversation_id)
        .join(ndrs, ndrs.c.id == Conversation.ndr_pk)
        .group_by(AiCall.model)
    )
    try:
        costs = [
            cost_in_rupees(model, tokens_in or 0, tokens_out or 0) for model, tokens_in, tokens_out in s.execute(query)
        ]
    except UnknownModel:
        return None
    return (sum(costs, Decimal()) / rescued).quantize(Decimal("0.01"))
