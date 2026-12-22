"""Create the five tables for Day 1.

Written by hand so it works on SQLite and PostgreSQL alike. It uses plain SQLAlchemy types only,
not the app's UtcDateTime, so later changes to the app code cannot change what this creates.
Times are stored as UTC in DateTime columns with no time zone, as the app expects.
"""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "tms_accounts",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("key_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("encrypted_key", sa.Text(), nullable=False),
        sa.Column("base_url", sa.String(length=500), nullable=False),
        sa.Column("blocked_until", sa.DateTime(), nullable=True),
        sa.Column("full_sync_page", sa.Integer(), nullable=True),
        sa.Column("full_sync_at", sa.DateTime(), nullable=True),
        sa.UniqueConstraint("key_fingerprint"),
    )

    op.create_table(
        "rate_hits",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("account_id", sa.Integer(), sa.ForeignKey("tms_accounts.id"), nullable=False),
        sa.Column("at", sa.DateTime(), nullable=False),
        sa.Column("is_poll", sa.Boolean(), nullable=False),
    )
    op.create_index("ix_rate_hits_account_id", "rate_hits", ["account_id"])

    op.create_table(
        "ndrs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("account_id", sa.Integer(), sa.ForeignKey("tms_accounts.id"), nullable=False),
        sa.Column("ndr_id", sa.String(length=100), nullable=False),
        sa.Column("awb", sa.String(length=100), nullable=False),
        sa.Column("brand", sa.String(length=200), nullable=False),
        sa.Column("reason_code", sa.String(length=200), nullable=False),
        sa.Column("courier_remark", sa.Text(), nullable=True),
        sa.Column("attempt_no", sa.Integer(), nullable=False),
        sa.Column("attempted_at", sa.DateTime(), nullable=True),
        sa.Column("payment_mode", sa.String(length=100), nullable=False),
        sa.Column("cod_amount", sa.Integer(), nullable=False),
        sa.Column("customer_name", sa.String(length=200), nullable=False),
        sa.Column("customer_phone", sa.String(length=50), nullable=False),
        sa.Column("preferred_language", sa.String(length=20), nullable=True),
        sa.Column("address_line1", sa.Text(), nullable=True),
        sa.Column("city", sa.String(length=200), nullable=True),
        sa.Column("pincode", sa.String(length=20), nullable=True),
        sa.Column("received_at", sa.DateTime(), nullable=False),
        sa.UniqueConstraint("account_id", "ndr_id", name="uq_ndrs_account_ndr"),
    )
    op.create_index("ix_ndrs_account_id", "ndrs", ["account_id"])

    op.create_table(
        "tms_writes",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("ndr_pk", sa.Integer(), sa.ForeignKey("ndrs.id"), nullable=False),
        sa.Column("action", sa.String(length=20), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("source", sa.String(length=20), nullable=False),
        sa.Column("idempotency_key", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("error_code", sa.String(length=100), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("next_try_at", sa.DateTime(), nullable=False),
        sa.Column("locked_until", sa.DateTime(), nullable=True),
        sa.Column("delayed_at", sa.DateTime(), nullable=True),
        sa.Column("desk_alerted_at", sa.DateTime(), nullable=True),
        sa.UniqueConstraint("idempotency_key"),
    )
    op.create_index("ix_tms_writes_ndr_pk", "tms_writes", ["ndr_pk"])
    # The final guard against double booking: at most one live bot re-attempt per NDR.
    # Both dialect clauses are needed, because each database reads only its own.
    op.create_index(
        "uq_tms_writes_one_reattempt",
        "tms_writes",
        ["ndr_pk"],
        unique=True,
        sqlite_where=sa.text("action = 'reattempt' AND source = 'bot' AND status != 'rejected'"),
        postgresql_where=sa.text("action = 'reattempt' AND source = 'bot' AND status != 'rejected'"),
    )

    op.create_table(
        "timeline_events",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("ndr_pk", sa.Integer(), sa.ForeignKey("ndrs.id"), nullable=False),
        sa.Column("event", sa.String(length=100), nullable=False),
        sa.Column("detail", sa.Text(), nullable=True),
        sa.Column("actor", sa.String(length=20), nullable=False),
        sa.Column("at", sa.DateTime(), nullable=False),
    )
    op.create_index("ix_timeline_events_ndr_pk", "timeline_events", ["ndr_pk"])


def downgrade() -> None:
    op.drop_index("ix_timeline_events_ndr_pk", table_name="timeline_events")
    op.drop_table("timeline_events")
    op.drop_index("uq_tms_writes_one_reattempt", table_name="tms_writes")
    op.drop_index("ix_tms_writes_ndr_pk", table_name="tms_writes")
    op.drop_table("tms_writes")
    op.drop_index("ix_ndrs_account_id", table_name="ndrs")
    op.drop_table("ndrs")
    op.drop_index("ix_rate_hits_account_id", table_name="rate_hits")
    op.drop_table("rate_hits")
    op.drop_table("tms_accounts")
