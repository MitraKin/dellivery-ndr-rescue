"""Webhook that the TMS calls when a new NDR is created.

The body is used only to find the shipment number. Everything else is read from the TMS, because anyone
who knows the URL could send a false body.
"""

import hmac
import json
import logging
from datetime import timedelta

from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import State

from app.tms.errors import TmsError

router = APIRouter()
LOAD_DEADLINE = timedelta(seconds=8)
AWB_MAX_LENGTH = 100
_log = logging.getLogger(__name__)


@router.post("/api/webhooks/tms/{token}", status_code=202)
async def tms_webhook(token: str, request: Request) -> dict[str, str]:
    """Load the NDR named in the body. Answers 202 even if the TMS is down, because polling catches it later."""
    secret = request.app.state.settings.webhook_secret.get_secret_value()
    if not hmac.compare_digest(token.encode(), secret.encode()):
        raise HTTPException(status_code=404)
    awb = _awb_from(await request.body())
    if awb is None:
        raise HTTPException(status_code=400, detail="The body must name a shipment")
    await run_in_threadpool(_load_ndr, request.app.state, awb)
    return {"status": "accepted"}


def _awb_from(raw_body: bytes) -> str | None:
    """The shipment number from the top level, or else from "data" or "ndr". None if there is none."""
    try:
        body = json.loads(raw_body)
    except (ValueError, RecursionError):
        # Deeply nested JSON can exhaust the parser's recursion limit.
        return None
    if not isinstance(body, dict):
        return None
    for container in (body, body.get("data"), body.get("ndr")):
        if isinstance(container, dict) and "awb" in container:
            return _clean_awb(container["awb"])
    return None


def _clean_awb(value: object) -> str | None:
    """The trimmed shipment number, if it is 1 to 100 printable ASCII characters. None otherwise."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not 1 <= len(cleaned) <= AWB_MAX_LENGTH or not (cleaned.isascii() and cleaned.isprintable()):
        return None
    return cleaned


def _load_ndr(state: State, awb: str) -> None:
    deadline = state.clock.now() + LOAD_DEADLINE
    try:
        state.intake.ingest_awb(state.account_id(), awb, deadline=deadline)
    except TmsError as error:
        # Only the type is logged: the message could hold customer details.
        _log.warning("Webhook could not load an NDR now: %s", type(error).__name__)
