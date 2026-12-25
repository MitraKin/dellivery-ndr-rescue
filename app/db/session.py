"""Database engine and session factory."""

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker


def make_engine(url: str) -> Engine:
    """Build an engine, hiding parameter values from database error messages.

    Google stops the app between requests, so the database may have closed a pooled connection while
    it waited. pool_pre_ping checks each connection before use and replaces a dead one.
    """
    connect_args: dict[str, object] = {}
    if url.startswith("sqlite"):
        connect_args = {"check_same_thread": False, "timeout": 30}
    elif url.startswith("postgresql"):
        # The Supabase Transaction pooler gives each transaction another connection, so a prepared
        # statement made on one connection would be lost. Turning them off keeps every query safe.
        connect_args = {"prepare_threshold": None}
    return create_engine(url, hide_parameters=True, connect_args=connect_args, pool_pre_ping=True)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Build a session factory whose objects survive commit without expiring."""
    return sessionmaker(bind=engine, expire_on_commit=False)
