"""Alembic environment: reads the database address from Settings, never from alembic.ini."""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import Connection

from app.config import Settings
from app.db.models import Base
from app.db.session import make_engine

config = context.config
if config.config_file_name is not None:
    # Show what each upgrade or downgrade does. Keep loggers that already exist.
    fileConfig(config.config_file_name, disable_existing_loggers=False)
target_metadata = Base.metadata


def run_offline(url: str) -> None:
    """Write the SQL to the screen without connecting to the database."""
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_online(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata, compare_type=True)
    with context.begin_transaction():
        context.run_migrations()


def main() -> None:
    # The URL is passed as an argument, not through alembic.ini, so a % sign in it is safe.
    url = Settings().database_url
    if context.is_offline_mode():
        run_offline(url)
        return
    engine = make_engine(url)
    try:
        with engine.connect() as connection:
            run_online(connection)
    finally:
        engine.dispose()


main()
