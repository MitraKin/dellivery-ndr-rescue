"""Command Code client: sends masked text, returns a checked answer. Times out after 10 seconds by default.

Only the masked text and what we last asked go to the AI. The reply is read through one forced tool and
checked with Understanding. Every try is counted in ai_calls, but its text, the key and the reply never are.
"""

import logging
from dataclasses import dataclass
from datetime import datetime

import httpx
from pydantic import ValidationError
from sqlalchemy.orm import Session, sessionmaker

from app.clock import Clock
from app.db.models import AiCall
from app.llm.masking import MaskedText
from app.llm.schemas import TOOL_NAME, TOOL_SCHEMA, Understanding

logger = logging.getLogger(__name__)

TRIES = 2
MAX_TOKENS = 1000
ANTHROPIC_VERSION = "2023-06-01"
SYSTEM_PROMPT = (
    "You read one message from a customer whose cash-on-delivery parcel could not be delivered. "
    "You only work out what the customer means. You never write a reply, promise anything or decide anything.\n"
    "Answer by calling the record_reading tool once.\n"
    "Intents: reschedule (wants a day or slot), change_address (gives a new address), pay_online (has no cash, "
    "or wants to pay online), refuse_order (did not order it, or does not want it), discount_or_refund (asks for "
    "a discount, refund or free delivery), confirm (yes), deny (no), opt_out (asks us to stop messaging them), "
    "abuse (a complaint or an insult), delivery_question, off_topic, thanks, unclear (none of the above).\n"
    "Rules: for a day give the word, never a date: today, tomorrow, day_after_tomorrow, a weekday name or later. "
    "Use null when no day was said. 'kal' means tomorrow and 'parso' means day_after_tomorrow. "
    "day_of_month is the date number if one was given, else null. slot is morning, afternoon or evening, else null. "
    "'Stop wasting my time' is abuse. 'Stop messaging me' is opt_out. "
    "If a message has both anger and a clear request, report the request. "
    "language is the language the customer wrote in: en, hi, hinglish or ta.\n"
)


class AiUnavailable(Exception):
    """The AI could not give a usable answer. The caller falls back to our own reading."""


@dataclass(frozen=True)
class _Attempt:
    """What one try came to. The text it was given is not kept."""

    result: str
    found: Understanding | None
    input_tokens: int
    output_tokens: int
    duration_ms: int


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
        """Return the AI's checked reading of one masked message, or raise AiUnavailable."""
        if not isinstance(text, MaskedText):
            raise TypeError("only masked text may go to the AI")
        if self._api_key is None or not self._api_key.strip():
            raise AiUnavailable
        for _ in range(TRIES):
            if deadline is not None and self._clock.now() >= deadline:
                break
            attempt = self._try_once(
                text,
                asked=asked,
                session_id=session_id,
                timeout_seconds=self._seconds_for_try(deadline),
            )
            self._record(conversation_id, attempt)
            logger.info("AI call finished: %s", attempt.result)
            if attempt.found is not None:
                return attempt.found
        raise AiUnavailable

    def _seconds_for_try(self, deadline: datetime | None) -> float:
        """Ten seconds, or the time left before the deadline if that is less."""
        if deadline is None:
            return self._timeout_seconds
        left = (deadline - self._clock.now()).total_seconds()
        return min(self._timeout_seconds, left)

    def _try_once(
        self,
        text: MaskedText,
        *,
        asked: str,
        session_id: str,
        timeout_seconds: float,
    ) -> _Attempt:
        """Send the request once and check the reply. Network failures are reported, not raised."""
        started = self._clock.now()
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "x-cmd-zdr": "1",
            "CommandCode-Session-Id": session_id,
            "anthropic-version": ANTHROPIC_VERSION,
        }
        body = self._body(text, asked)
        try:
            with httpx.Client(transport=self._transport, timeout=timeout_seconds) as http:
                response = http.post(f"{self._base_url}/messages", headers=headers, json=body)
        except httpx.TimeoutException:
            return self._attempt("timeout", None, started)
        except httpx.HTTPError:
            return self._attempt("error", None, started)
        if response.status_code != 200:
            return self._attempt("error", None, started)
        return self._read(response, started)

    def _body(self, text: MaskedText, asked: str) -> dict[str, object]:
        return {
            "model": self._model,
            "max_tokens": MAX_TOKENS,
            "system": SYSTEM_PROMPT + f"What we last asked the customer: {asked}",
            "messages": [{"role": "user", "content": text.text}],
            "tools": [TOOL_SCHEMA],
            "tool_choice": {"type": "tool", "name": TOOL_NAME},
        }

    def _read(self, response: httpx.Response, started: datetime) -> _Attempt:
        """Check the reply. Anything that is not the forced tool answer, or fails the check, is invalid."""
        data = _json_object(response)
        if data is None:
            return self._attempt("invalid", None, started)
        input_tokens, output_tokens = _usage(data)
        found = _find_reading(data)
        result = "ok" if found is not None else "invalid"
        return self._attempt(result, found, started, input_tokens, output_tokens)

    def _attempt(
        self,
        result: str,
        found: Understanding | None,
        started: datetime,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> _Attempt:
        elapsed = self._clock.now() - started
        return _Attempt(
            result=result,
            found=found,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            duration_ms=int(elapsed.total_seconds() * 1000),
        )

    def _record(self, conversation_id: int, attempt: _Attempt) -> None:
        """Save one row for this try. Its own short transaction, never held during the request."""
        with self._sessions.begin() as session:
            session.add(
                AiCall(
                    conversation_id=conversation_id,
                    model=self._model,
                    input_tokens=attempt.input_tokens,
                    output_tokens=attempt.output_tokens,
                    duration_ms=attempt.duration_ms,
                    result=attempt.result,
                    created_at=self._clock.now(),
                )
            )


def _json_object(response: httpx.Response) -> dict[str, object] | None:
    try:
        data = response.json()
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _usage(data: dict[str, object]) -> tuple[int, int]:
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return 0, 0
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    return (
        input_tokens if isinstance(input_tokens, int) else 0,
        output_tokens if isinstance(output_tokens, int) else 0,
    )


def _find_reading(data: dict[str, object]) -> Understanding | None:
    """The input of our tool call, checked. The first block is not assumed to be it."""
    content = data.get("content")
    if not isinstance(content, list):
        return None
    for block in content:
        if isinstance(block, dict) and block.get("type") == "tool_use" and block.get("name") == TOOL_NAME:
            try:
                return Understanding.model_validate(block.get("input"))
            except ValidationError:
                return None
    return None
