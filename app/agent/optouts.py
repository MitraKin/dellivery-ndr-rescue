"""The opt-out list: customers who said STOP, kept as a keyed hash of their phone number, one list per TMS account.

The phone number itself is never stored. Only the hash is, so the list cannot be read back into numbers.
"""

from datetime import datetime

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from app.db.models import OptOut
from app.security import SecretBox

# Ten digits are enough to match "+91..." with "0..." for the same customer.
PHONE_DIGITS = 10


def phone_hash(box: SecretBox, phone: str) -> str:
    """The keyed hash of the last ten digits of a phone number."""
    digits = "".join(char for char in phone if char in "0123456789")[-PHONE_DIGITS:]
    return box.fingerprint(digits)


def is_opted_out(session: Session, account_id: int, hashed_phone: str) -> bool:
    """True if this customer has said STOP on this TMS account."""
    found = session.scalar(
        select(OptOut.id).where(OptOut.account_id == account_id, OptOut.phone_hash == hashed_phone).limit(1)
    )
    return found is not None


def add_opt_out(session: Session, account_id: int, hashed_phone: str, now: datetime) -> None:
    """Add the customer to the list. If they are already on it, nothing changes and the transaction goes on.

    Two STOPs from one customer can arrive at once, so the insert is "do nothing on conflict" rather than a
    check first. A failed insert would otherwise undo the rest of the transaction.
    """
    values = {"account_id": account_id, "phone_hash": hashed_phone, "created_at": now}
    dialect = session.get_bind().dialect.name
    if dialect == "postgresql":
        statement = postgresql_insert(OptOut).values(**values)
    elif dialect == "sqlite":
        statement = sqlite_insert(OptOut).values(**values)
    else:
        raise NotImplementedError(f"No opt-out insert for the {dialect} database")
    session.execute(statement.on_conflict_do_nothing(index_elements=["account_id", "phone_hash"]))
