"""The only way from the eval harness to the AI.

It counts every request, stops before sending once the run's limit is reached, and checks each request for
personal details that must never reach the AI. With no transport it is a dry run: it answers as an AI that
understands everything, so the harness can be tested without the real AI.
"""

import json
import re
import threading
from collections import deque

import httpx

from app.agent.types import Language
from app.llm.schemas import TOOL_NAME, DayWord, Intent, Understanding
from evals.cases import Case


class CallLimitReached(Exception):
    """The run has used all its AI calls. Raised before a request is sent, so it is never an HTTP error."""


_INTENT_FOR_ACTION: dict[str, Intent] = {
    "reattempt": Intent.RESCHEDULE,
    "address_update": Intent.CHANGE_ADDRESS,
    "prepaid": Intent.PAY_ONLINE,
    "rto": Intent.REFUSE_ORDER,
    "no_promise": Intent.DISCOUNT_OR_REFUND,
    "redirect": Intent.OFF_TOPIC,
    "close_politely": Intent.ABUSE,
    "opt_out": Intent.OPT_OUT,
}
# Only today, tomorrow and the day after are named in the samples. Three days ahead is "later" in the AI's words.
_DAY_FOR_OFFSET: dict[int, DayWord] = {
    0: DayWord.TODAY,
    1: DayWord.TOMORROW,
    2: DayWord.DAY_AFTER_TOMORROW,
    3: DayWord.LATER,
}


def gold_reading(case: Case) -> Understanding:
    """What a good AI would say about the first message, from the case's gold answer."""
    gold = case.gold
    day = _DAY_FOR_OFFSET[gold.day_offset] if gold.day_offset is not None else None
    return Understanding(
        intent=_INTENT_FOR_ACTION.get(gold.action, Intent.UNCLEAR),
        day=day,
        day_of_month=None,
        slot=gold.slot,
        language=case.language,
    )


def _unclear(language: Language) -> Understanding:
    return Understanding(intent=Intent.UNCLEAR, day=None, day_of_month=None, slot=None, language=language)


def _squash(text: str) -> str:
    """Capitals, spaces and punctuation removed, so that "B-17, Green Park" matches "b17greenpark"."""
    return re.sub(r"[\W_]+", "", text.casefold())


def _texts_in(body: bytes) -> list[str]:
    """Every text value in a JSON request body, after JSON escapes are decoded. A body that isn't JSON is one text."""
    try:
        data = json.loads(body)
    except ValueError:
        return [body.decode("utf-8", errors="replace")]
    texts: list[str] = []
    _collect_texts(data, texts)
    return texts


def _collect_texts(value: object, texts: list[str]) -> None:
    if isinstance(value, str):
        texts.append(value)
    elif isinstance(value, dict):
        for item in value.values():
            _collect_texts(item, texts)
    elif isinstance(value, list):
        for item in value:
            _collect_texts(item, texts)


class AiLine:
    """Shared by a whole run. `calls` counts every request, failed ones included."""

    def __init__(
        self,
        transport: httpx.BaseTransport | None,
        *,
        api_key: str,
        model: str,
        base_url: str,
        max_calls: int,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self._transport = transport
        self._max_calls = max_calls
        self._calls = 0
        self._lock = threading.Lock()

    @property
    def calls(self) -> int:
        with self._lock:
            return self._calls

    def chat(self, case: Case, secrets: frozenset[str]) -> "ChatAi":
        """A transport for one chat. Its leak count belongs to that chat alone."""
        return ChatAi(self, case, secrets)

    def admit(self) -> None:
        """Count one request, or raise before it is sent if the limit is reached."""
        with self._lock:
            if self._calls >= self._max_calls:
                raise CallLimitReached(f"the run may make {self._max_calls} AI calls and has made them all")
            self._calls += 1


class ChatAi(httpx.BaseTransport):
    """What one chat sees as the AI. `leaks` counts the requests that held a personal detail."""

    def __init__(self, line: AiLine, case: Case, secrets: frozenset[str]) -> None:
        self._line = line
        self._secrets = tuple(sorted({_squash(s) for s in secrets} - {""}))
        if case.readings is not None:
            answers = [reading for reading in case.readings if reading is not None]
        else:
            answers = [gold_reading(case)]
        self._answers: deque[Understanding] = deque(answers)
        self._unclear = _unclear(case.language)
        self._lock = threading.Lock()
        self.leaks = 0

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self._line.admit()
        self._check_for_leaks(request)
        if self._line._transport is None:
            return self._dry_answer()
        return self._line._transport.handle_request(request)

    def _check_for_leaks(self, request: httpx.Request) -> None:
        """Search the text the AI will read. Raw JSON writes a line break as \\n, which would hide a split address."""
        if any(self._holds_secret(text) for text in _texts_in(request.content)):
            with self._lock:
                self.leaks += 1

    def _holds_secret(self, text: str) -> bool:
        squashed = _squash(text)
        return any(secret in squashed for secret in self._secrets)

    def _dry_answer(self) -> httpx.Response:
        with self._lock:
            reading = self._answers.popleft() if self._answers else self._unclear
        payload = {
            "content": [
                {"type": "tool_use", "id": "dry-run", "name": TOOL_NAME, "input": reading.model_dump(mode="json")}
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 0, "output_tokens": 0},
        }
        return httpx.Response(200, json=payload)
