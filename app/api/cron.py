"""Scheduled work: finish the writes that are due, settle the chats waiting for them, then load new NDRs.

Called every few minutes by an outside scheduler. Each call is short and safe to run twice.
"""

import hmac
from datetime import timedelta

from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import State

router = APIRouter()
SYNC_DEADLINE = timedelta(seconds=60)


@router.post("/api/cron/tick")
async def tick(request: Request) -> dict[str, int]:
    """Send due writes first, because customers are waiting for them. Then load new NDRs."""
    secret = request.app.state.settings.cron_secret.get_secret_value()
    if not _bearer_matches(request.headers.get("authorization"), secret):
        raise HTTPException(status_code=401)
    return await run_in_threadpool(_tick, request.app.state)


def _bearer_matches(header: str | None, secret: str) -> bool:
    """Compare on bytes, because compare_digest refuses text with non-ASCII characters."""
    expected = f"Bearer {secret}".encode()
    return hmac.compare_digest((header or "").encode(), expected)


def _tick(state: State) -> dict[str, int]:
    writes_finished = state.write_queue.process_due()
    state.engine.settle()
    deadline = state.clock.now() + SYNC_DEADLINE
    result = state.intake.sync(state.account_id(), deadline=deadline)
    return {"writes_finished": writes_finished, "ndrs_created": result.created}
