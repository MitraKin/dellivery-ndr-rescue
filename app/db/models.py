"""Database models for the NDR rescue app."""

from datetime import UTC, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    TypeDecorator,
    UniqueConstraint,
    text,
)
from sqlalchemy.engine import Dialect
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Base class for all ORM models."""


class UtcDateTime(TypeDecorator):
    """A date-time column that stores UTC and always returns timezone-aware values."""

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("UtcDateTime needs a time with a time zone")
        return value.astimezone(UTC).replace(tzinfo=None)

    def process_result_value(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        return value.replace(tzinfo=UTC)


class TmsAccount(Base):
    """A TMS API key (encrypted) and the sync state for it."""

    __tablename__ = "tms_accounts"

    id: Mapped[int] = mapped_column(primary_key=True)
    key_fingerprint: Mapped[str] = mapped_column(String(64), unique=True)
    encrypted_key: Mapped[str] = mapped_column(Text)
    base_url: Mapped[str] = mapped_column(String(500))
    blocked_until: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)
    full_sync_page: Mapped[int | None] = mapped_column(Integer, nullable=True)
    full_sync_at: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)


class RateHit(Base):
    """One TMS request, kept so the rate limiter can count recent ones."""

    __tablename__ = "rate_hits"

    id: Mapped[int] = mapped_column(primary_key=True)
    account_id: Mapped[int] = mapped_column(ForeignKey("tms_accounts.id"), index=True)
    at: Mapped[datetime] = mapped_column(UtcDateTime)
    is_poll: Mapped[bool] = mapped_column(Boolean, default=False)


class Ndr(Base):
    """A failed delivery we have loaded from the TMS."""

    __tablename__ = "ndrs"
    __table_args__ = (UniqueConstraint("account_id", "ndr_id", name="uq_ndrs_account_ndr"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    account_id: Mapped[int] = mapped_column(ForeignKey("tms_accounts.id"), index=True)
    ndr_id: Mapped[str] = mapped_column(String(100))
    awb: Mapped[str] = mapped_column(String(100))
    brand: Mapped[str] = mapped_column(String(200))
    reason_code: Mapped[str] = mapped_column(String(200))
    courier_remark: Mapped[str | None] = mapped_column(Text, nullable=True)
    attempt_no: Mapped[int] = mapped_column(Integer)
    attempted_at: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)
    payment_mode: Mapped[str] = mapped_column(String(100))
    cod_amount: Mapped[int] = mapped_column(Integer)
    customer_name: Mapped[str] = mapped_column(String(200))
    customer_phone: Mapped[str] = mapped_column(String(50))
    preferred_language: Mapped[str | None] = mapped_column(String(20), nullable=True)
    address_line1: Mapped[str | None] = mapped_column(Text, nullable=True)
    city: Mapped[str | None] = mapped_column(String(200), nullable=True)
    pincode: Mapped[str | None] = mapped_column(String(20), nullable=True)
    received_at: Mapped[datetime] = mapped_column(UtcDateTime)
    # Set once a chat was started by itself, or we decided not to start one, so it is looked at only once.
    outreach_done_at: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)


class TmsWrite(Base):
    """One write to the TMS, saved before it is sent so that a retry reuses its key."""

    __tablename__ = "tms_writes"
    __table_args__ = (
        Index(
            "uq_tms_writes_one_reattempt",
            "ndr_pk",
            unique=True,
            sqlite_where=text("action = 'reattempt' AND source = 'bot' AND status != 'rejected'"),
            postgresql_where=text("action = 'reattempt' AND source = 'bot' AND status != 'rejected'"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    ndr_pk: Mapped[int] = mapped_column(ForeignKey("ndrs.id"), index=True)
    action: Mapped[str] = mapped_column(String(20))
    payload: Mapped[dict] = mapped_column(JSON)
    source: Mapped[str] = mapped_column(String(20))
    idempotency_key: Mapped[str] = mapped_column(String(64), unique=True)
    status: Mapped[str] = mapped_column(String(20))
    error_code: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime)
    next_try_at: Mapped[datetime] = mapped_column(UtcDateTime)
    locked_until: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)
    delayed_at: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)
    desk_alerted_at: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)


class TimelineEvent(Base):
    """One entry in the history of an NDR, shown to the desk."""

    __tablename__ = "timeline_events"

    id: Mapped[int] = mapped_column(primary_key=True)
    ndr_pk: Mapped[int] = mapped_column(ForeignKey("ndrs.id"), index=True)
    event: Mapped[str] = mapped_column(String(100))
    detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    actor: Mapped[str] = mapped_column(String(20))
    at: Mapped[datetime] = mapped_column(UtcDateTime)


class Conversation(Base):
    """One chat about one NDR. Only one conversation per NDR is current; older ones are marked replaced."""

    __tablename__ = "conversations"
    __table_args__ = (
        Index(
            "uq_conversations_one_current",
            "ndr_pk",
            unique=True,
            sqlite_where=text("replaced_at IS NULL"),
            postgresql_where=text("replaced_at IS NULL"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    # Shown to the customer in the chat link. Never used with the AI, which gets ai_session_id.
    public_id: Mapped[str] = mapped_column(String(64), unique=True)
    ai_session_id: Mapped[str] = mapped_column(String(64))
    ndr_pk: Mapped[int] = mapped_column(ForeignKey("ndrs.id"), index=True)
    step: Mapped[str] = mapped_column(String(20))
    language: Mapped[str] = mapped_column(String(20))
    control: Mapped[str] = mapped_column(String(10))
    request: Mapped[dict] = mapped_column(JSON)
    asked_for: Mapped[str | None] = mapped_column(String(20), nullable=True)
    unclear_count: Mapped[int] = mapped_column(Integer)
    outcome: Mapped[str | None] = mapped_column(String(30), nullable=True)
    desk_replied: Mapped[bool] = mapped_column(Boolean)
    # The customer's "yes" message. Plain integer, not a foreign key, so the two tables can be created in order.
    confirmed_by: Mapped[int | None] = mapped_column(Integer, nullable=True)
    link_owed: Mapped[bool] = mapped_column(Boolean)
    shipment_read_at: Mapped[datetime] = mapped_column(UtcDateTime)
    locked_until: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)
    started_at: Mapped[datetime] = mapped_column(UtcDateTime)
    closed_at: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)
    replaced_at: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)
    # A silent customer gets one reminder, and after that the chat is marked for the desk.
    reminded_at: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)
    no_reply_at: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)


class Message(Base):
    """One message in a conversation, from the customer, the bot or the desk."""

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[int] = mapped_column(ForeignKey("conversations.id"), index=True)
    sender: Mapped[str] = mapped_column(String(10))
    text: Mapped[str] = mapped_column(Text)
    # The reply keys of a bot message, separated by commas. 300 characters allows several keys.
    template: Mapped[str | None] = mapped_column(String(300), nullable=True)
    # Plain integer, not a foreign key, for the same reason as confirmed_by.
    reply_to: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime)
    handled_at: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)


class OptOut(Base):
    """A customer who said STOP. The phone is kept only as a fingerprint."""

    __tablename__ = "opt_outs"
    __table_args__ = (UniqueConstraint("account_id", "phone_hash", name="uq_opt_outs_account_phone"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    account_id: Mapped[int] = mapped_column(ForeignKey("tms_accounts.id"))
    phone_hash: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(UtcDateTime)


class AiCall(Base):
    """What one AI call cost and how it ended. Never the text that was sent."""

    __tablename__ = "ai_calls"

    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[int] = mapped_column(ForeignKey("conversations.id"), index=True)
    model: Mapped[str] = mapped_column(String(100))
    input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    duration_ms: Mapped[int] = mapped_column(Integer)
    result: Mapped[str] = mapped_column(String(30))
    created_at: Mapped[datetime] = mapped_column(UtcDateTime)
