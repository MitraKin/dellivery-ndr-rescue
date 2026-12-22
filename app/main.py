"""FastAPI application entry point."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from app.api import cron, webhooks
from app.clock import Clock, SystemClock
from app.config import Settings
from app.db.models import TmsAccount
from app.db.session import make_engine, make_session_factory
from app.security import SecretBox
from app.tms.accounts import get_or_create_account
from app.tms.client import TmsClient
from app.tms.intake import NdrIntake
from app.tms.limiter import RateLimiter
from app.tms.writes import WriteQueue


def create_app(
    settings: Settings | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
    clock: Clock | None = None,
) -> FastAPI:
    """Build the app and wire its dependencies together."""
    if settings is None:
        settings = Settings()
    if clock is None:
        clock = SystemClock()
    # httpx logs every URL at INFO, and our URLs hold shipment numbers and pincodes.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # uvicorn logs every request path, and the webhook path holds its secret.
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

    engine = make_engine(settings.database_url)
    sessions = make_session_factory(engine)
    box = SecretBox(settings.app_secret.get_secret_value())
    limiter = RateLimiter(sessions, clock)

    def client_for(account_id: int) -> TmsClient:
        with sessions() as session:
            account = session.get(TmsAccount, account_id)
            if account is None:
                raise LookupError(f"No TMS account with id {account_id}")
            api_key = box.decrypt(account.encrypted_key)
            base_url = account.base_url
        return TmsClient(
            account_id=account_id,
            api_key=api_key,
            base_url=base_url,
            limiter=limiter,
            clock=clock,
            transport=transport,
            timeout_seconds=settings.tms_timeout_seconds,
        )

    def account_id() -> int:
        """The account for our TMS key. Created on first use, not at startup."""
        api_key = settings.tms_api_key.get_secret_value()
        with sessions.begin() as session:
            return get_or_create_account(session, box, api_key, settings.tms_base_url).id

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        engine.dispose()

    app = FastAPI(lifespan=lifespan)
    app.state.settings = settings
    app.state.clock = clock
    app.state.account_id = account_id
    app.state.write_queue = WriteQueue(
        sessions,
        client_for,
        clock,
        budget_seconds=settings.write_budget_seconds,
        desk_alert_seconds=settings.desk_alert_seconds,
    )
    app.state.intake = NdrIntake(sessions, client_for, clock)
    app.include_router(webhooks.router)
    app.include_router(cron.router)
    return app
