"""FastAPI application entry point."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.agent.engine import ConversationEngine
from app.api import chat, console, cron, webhooks
from app.api import eval as eval_hooks
from app.brands import load_brands
from app.clock import Clock, SystemClock
from app.config import Settings
from app.db.models import TmsAccount
from app.db.session import make_engine, make_session_factory
from app.llm.client import AiClient
from app.security import SecretBox
from app.tms.accounts import get_or_create_account
from app.tms.client import TmsClient
from app.tms.intake import NdrIntake
from app.tms.limiter import RateLimiter
from app.tms.writes import WriteQueue


def _to_console() -> RedirectResponse:
    """The main address leads to the console. Browsers keep a permanent redirect, so it is a 303."""
    return RedirectResponse("/console", status_code=303, headers=chat.HEADERS)


def create_app(
    settings: Settings | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
    ai_transport: httpx.BaseTransport | None = None,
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

    # Read first, so a mistake in a brand file stops the start before anything is opened.
    brands = load_brands(settings.brands_folder)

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

    def account_for(api_key: str) -> int:
        """The account for any TMS key, created on first use. Every TMS call uses the base URL from our settings."""
        with sessions.begin() as session:
            return get_or_create_account(session, box, api_key, settings.tms_base_url).id

    def account_id() -> int:
        """The account for our own TMS key. Created on first use, not at startup."""
        return account_for(settings.tms_api_key.get_secret_value())

    cmd_key = settings.cmd_api_key.get_secret_value() if settings.cmd_api_key is not None else None
    ai = AiClient(
        api_key=cmd_key,
        model=settings.cmd_model,
        base_url=settings.cmd_base_url,
        sessions=sessions,
        clock=clock,
        transport=ai_transport,
        timeout_seconds=settings.ai_timeout_seconds,
    )
    write_queue = WriteQueue(
        sessions,
        client_for,
        clock,
        budget_seconds=settings.write_budget_seconds,
        desk_alert_seconds=settings.desk_alert_seconds,
    )
    intake = NdrIntake(sessions, client_for, clock)
    conversations = ConversationEngine(
        sessions=sessions,
        clock=clock,
        box=box,
        client_for=client_for,
        intake=intake,
        queue=write_queue,
        ai=ai,
        desk_contact=settings.desk_contact,
        brands=brands,
        turn_budget_seconds=settings.turn_budget_seconds,
        tms_timeout_seconds=settings.tms_timeout_seconds,
        auto_start_hours=settings.auto_start_hours,
        reminder_minutes=settings.reminder_minutes,
        desk_minutes=settings.desk_minutes,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        engine.dispose()

    app = FastAPI(lifespan=lifespan)
    app.state.settings = settings
    app.state.clock = clock
    app.state.sessions = sessions
    app.state.client_for = client_for
    app.state.account_for = account_for
    app.state.account_id = account_id
    app.state.ai = ai
    app.state.write_queue = write_queue
    app.state.intake = intake
    app.state.engine = conversations
    app.include_router(webhooks.router)
    app.include_router(cron.router)
    app.include_router(eval_hooks.router)
    app.include_router(chat.router)
    app.include_router(console.router)
    # Not on the console's router: its login cookie is not sent to /, so its guard would refuse everyone.
    app.add_api_route("/", _to_console, methods=["GET"], include_in_schema=False)
    app.mount("/static", StaticFiles(directory=Path(__file__).parent / "web" / "static"))
    return app
