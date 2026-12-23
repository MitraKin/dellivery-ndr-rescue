"""Scheduled work: finish the writes that are due, settle the chats waiting for them, follow up silent
customers, load new NDRs, then start chats for the new ones.

Called every few minutes by an outside scheduler. Each call is short and safe to run twice.
"""

import hmac
from datetime import timedelta

from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import State

router = APIRouter()
FOLLOW_UP_DEADLINE = timedelta(seconds=15)
SYNC_DEADLINE = timedelta(seconds=60)
START_DEADLINE = timedelta(seconds=30)
# Vercel stops a request after 300 seconds, so no part starts new work once the tick has run this long.
TICK_DEADLINE = timedelta(seconds=240)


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
    end = state.clock.now() + TICK_DEADLINE
    writes_finished = state.write_queue.process_due()
    state.engine.settle()
    state.engine.follow_up(min(state.clock.now() + FOLLOW_UP_DEADLINE, end))
    result = state.intake.sync(state.account_id(), deadline=min(state.clock.now() + SYNC_DEADLINE, end))
    if state.clock.now() < end:
        state.engine.start_due(state.account_id(), deadline=min(state.clock.now() + START_DEADLINE, end))
    return {"writes_finished": writes_finished, "ndrs_created": result.created}
