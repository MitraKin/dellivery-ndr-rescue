"""Add the times for following up: the reminder, the silent customer and automatic chats.

All three are UTC times in DateTime columns with no time zone, as in 0002. They may be empty, so existing rows
stay as they are.
"""

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("conversations", sa.Column("reminded_at", sa.DateTime(), nullable=True))
    op.add_column("conversations", sa.Column("no_reply_at", sa.DateTime(), nullable=True))
    op.add_column("ndrs", sa.Column("outreach_done_at", sa.DateTime(), nullable=True))


def downgrade() -> None:
    op.drop_column("ndrs", "outreach_done_at")
    op.drop_column("conversations", "no_reply_at")
    op.drop_column("conversations", "reminded_at")
