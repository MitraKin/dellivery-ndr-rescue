"""Command Code client: sends masked text, returns a checked answer. Times out after 10 seconds by default."""

from datetime import datetime

import httpx
from sqlalchemy.orm import Session, sessionmaker

from app.clock import Clock
from app.llm.masking import MaskedText
from app.llm.schemas import Understanding


class AiUnavailable(Exception):
    """The AI could not give a usable answer. The caller falls back to our own reading."""


class AiClient:
    """Calls the AI for one customer message at a time."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str,
        base_url: str,
        sessions: sessionmaker[Session],
        clock: Clock,
        transport: httpx.BaseTransport | None = None,
        timeout_seconds: float = 10,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url
        self._sessions = sessions
        self._clock = clock
        self._transport = transport
        self._timeout_seconds = timeout_seconds

    def understand(
        self,
        text: MaskedText,
        *,
        asked: str,
        conversation_id: int,
        session_id: str,
        deadline: datetime | None = None,
    ) -> Understanding:
        raise NotImplementedError
