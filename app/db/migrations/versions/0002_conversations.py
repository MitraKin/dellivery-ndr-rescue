"""Add the tables for the chat agent: conversations, messages, opt-outs and AI calls.

Written by hand so it works on SQLite and PostgreSQL alike. It uses plain SQLAlchemy types only,
not the app's UtcDateTime. Times are stored as UTC in DateTime columns with no time zone, as the app expects.
"""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "conversations",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("public_id", sa.String(length=64), nullable=False),
        sa.Column("ai_session_id", sa.String(length=64), nullable=False),
        sa.Column("ndr_pk", sa.Integer(), sa.ForeignKey("ndrs.id"), nullable=False),
        sa.Column("step", sa.String(length=20), nullable=False),
        sa.Column("language", sa.String(length=20), nullable=False),
        sa.Column("control", sa.String(length=10), nullable=False),
        sa.Column("request", sa.JSON(), nullable=False),
        sa.Column("asked_for", sa.String(length=20), nullable=True),
        sa.Column("unclear_count", sa.Integer(), nullable=False),
        sa.Column("outcome", sa.String(length=30), nullable=True),
        sa.Column("desk_replied", sa.Boolean(), nullable=False),
        sa.Column("confirmed_by", sa.Integer(), nullable=True),
        sa.Column("link_owed", sa.Boolean(), nullable=False),
        sa.Column("shipment_read_at", sa.DateTime(), nullable=False),
        sa.Column("locked_until", sa.DateTime(), nullable=True),
        sa.Column("started_at", sa.DateTime(), nullable=False),
        sa.Column("closed_at", sa.DateTime(), nullable=True),
        sa.Column("replaced_at", sa.DateTime(), nullable=True),
        sa.UniqueConstraint("public_id"),
    )
    op.create_index("ix_conversations_ndr_pk", "conversations", ["ndr_pk"])
    # At most one current conversation per NDR. Older ones keep a replaced_at time.
    # Both dialect clauses are needed, because each database reads only its own.
    op.create_index(
        "uq_conversations_one_current",
        "conversations",
        ["ndr_pk"],
        unique=True,
        sqlite_where=sa.text("replaced_at IS NULL"),
        postgresql_where=sa.text("replaced_at IS NULL"),
    )

    op.create_table(
        "messages",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("conversation_id", sa.Integer(), sa.ForeignKey("conversations.id"), nullable=False),
        sa.Column("sender", sa.String(length=10), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("template", sa.String(length=300), nullable=True),
        sa.Column("reply_to", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("handled_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_messages_conversation_id", "messages", ["conversation_id"])

    op.create_table(
        "opt_outs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("account_id", sa.Integer(), sa.ForeignKey("tms_accounts.id"), nullable=False),
        sa.Column("phone_hash", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.UniqueConstraint("account_id", "phone_hash", name="uq_opt_outs_account_phone"),
    )

    op.create_table(
        "ai_calls",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("conversation_id", sa.Integer(), sa.ForeignKey("conversations.id"), nullable=False),
        sa.Column("model", sa.String(length=100), nullable=False),
        sa.Column("input_tokens", sa.Integer(), nullable=True),
        sa.Column("output_tokens", sa.Integer(), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=False),
        sa.Column("result", sa.String(length=30), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
    )
    op.create_index("ix_ai_calls_conversation_id", "ai_calls", ["conversation_id"])


def downgrade() -> None:
    op.drop_index("ix_ai_calls_conversation_id", table_name="ai_calls")
    op.drop_table("ai_calls")
    op.drop_table("opt_outs")
    op.drop_index("ix_messages_conversation_id", table_name="messages")
    op.drop_table("messages")
    op.drop_index("uq_conversations_one_current", table_name="conversations")
    op.drop_index("ix_conversations_ndr_pk", table_name="conversations")
    op.drop_table("conversations")
