"""Eval hooks: the two endpoints the organisers' tests call. Only on when EVAL_HOOKS_ENABLED is true.

Request bodies are read and checked here, not by FastAPI, because its own 422 answer repeats the input,
and the input holds a TMS key.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import State

from app.agent.engine import ConversationNotFound, NdrNotFound, Started
from app.tms.errors import TmsAuthError, TmsError


def _require_hooks(request: Request) -> None:
    """Runs before the body is read, so a switched-off hook looks like no hook at all."""
    if not request.app.state.settings.eval_hooks_enabled:
        raise HTTPException(status_code=404)


router = APIRouter(prefix="/api/eval/conversations", dependencies=[Depends(_require_hooks)])

_NotBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
# The same length as the shipment number column in the database.
_MAX_AWB = 100
# The key goes into an HTTP header, which holds only visible ASCII. Anything else would crash the request.
_ApiKey = Annotated[str, StringConstraints(strip_whitespace=True, pattern=r"^[!-~]+$")]


class _StartBody(BaseModel):
    """What starts a conversation."""

    model_config = ConfigDict(strict=True)

    awb: _NotBlank
    tms_api_key: _ApiKey


class _MessageBody(BaseModel):
    """One customer message, which may be empty."""

    model_config = ConfigDict(strict=True)

    text: str


class _BotMessage(BaseModel):
    """One message from us, in the organisers' format."""

    text: str


class _StartReply(BaseModel):
    """The new conversation and its opening messages."""

    conversation_id: str
    messages: list[_BotMessage]


class _MessageReply(BaseModel):
    """Our replies to one customer message."""

    messages: list[_BotMessage]


@router.post("")
async def start_conversation(request: Request) -> _StartReply:
    """Open a chat for one shipment, using the TMS key in the body."""
    body = await _read(request, _StartBody)
    started = await run_in_threadpool(_start, request.app.state, body)
    return _StartReply(conversation_id=started.public_id, messages=_bot_messages(started.messages))


@router.post("/{conversation_id}/messages")
async def send_message(conversation_id: str, request: Request) -> _MessageReply:
    """Answer one customer message. Returns only after any TMS write has finished or run out of time."""
    body = await _read(request, _MessageBody)
    try:
        replies = await run_in_threadpool(request.app.state.engine.handle, conversation_id, body.text)
    except ConversationNotFound:
        raise HTTPException(status_code=404, detail="No such conversation") from None
    return _MessageReply(messages=_bot_messages(replies))


async def _read[Body: BaseModel](request: Request, model: type[Body]) -> Body:
    """The checked body. The error text is fixed, so it can never repeat what was sent."""
    try:
        return model.model_validate_json(await request.body())
    except ValidationError:
        raise HTTPException(status_code=422, detail="The body is missing a field or has a bad one") from None


def _start(state: State, body: _StartBody) -> Started:
    # Checked before the database or the TMS is asked. No real shipment number is this long, and
    # a longer one would fail later with a server error.
    if len(body.awb) > _MAX_AWB:
        raise HTTPException(status_code=404, detail="No such shipment")
    try:
        return state.engine.start(state.account_for(body.tms_api_key), body.awb)
    except NdrNotFound:
        raise HTTPException(status_code=404, detail="No such shipment") from None
    except TmsAuthError:
        raise HTTPException(status_code=401, detail="The TMS refused the key") from None
    except TmsError:
        raise HTTPException(status_code=503, detail="The TMS can't be used right now") from None


def _bot_messages(texts: list[str]) -> list[_BotMessage]:
    return [_BotMessage(text=text) for text in texts]
