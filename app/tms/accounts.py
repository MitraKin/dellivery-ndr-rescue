"""Account lookup and creation."""

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import TmsAccount
from app.security import SecretBox


def get_or_create_account(session: Session, box: SecretBox, api_key: str, base_url: str) -> TmsAccount:
    """Return the account for a key, creating and encrypting it on first use."""
    fingerprint = box.fingerprint(api_key)
    existing = session.scalars(select(TmsAccount).where(TmsAccount.key_fingerprint == fingerprint)).first()
    if existing is not None:
        return existing
    account = TmsAccount(
        key_fingerprint=fingerprint,
        encrypted_key=box.encrypt(api_key),
        base_url=base_url,
        full_sync_page=1,
    )
    try:
        with session.begin_nested():
            session.add(account)
            session.flush()
    except IntegrityError:
        return session.scalars(select(TmsAccount).where(TmsAccount.key_fingerprint == fingerprint)).one()
    return account
