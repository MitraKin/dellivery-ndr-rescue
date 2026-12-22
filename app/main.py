"""FastAPI application entry point."""

import httpx
from fastapi import FastAPI

from app.clock import Clock
from app.config import Settings


def create_app(
    settings: Settings | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
    clock: Clock | None = None,
) -> FastAPI:
    """Build the app and wire its dependencies together."""
    raise NotImplementedError
