"""The rules of the conversation: what to say and what to save, given the state and the reading.

No database, TMS or AI is used here. The engine does those things around it.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime

from app.agent.address import AddressParts
from app.agent.readers import Signal
from app.agent.replies import ReplyKey
from app.agent.types import State
from app.llm.schemas import Understanding
from app.tms.writes import Slot, WriteAction, WriteStatus


@dataclass(frozen=True)
class Reading:
    """Everything we understood from one customer message, from our own readers and from the AI."""

    signal: Signal | None = None
    days: frozenset[date] = frozenset()
    slots: frozenset[Slot] = frozenset()
    address: AddressParts = field(default_factory=AddressParts)
    # None means we couldn't check the pincode.
    pincode_ok: bool | None = None
    address_unclear: bool = False
    understanding: Understanding | None = None


@dataclass(frozen=True)
class Reply:
    """One sentence to send: its key and the values to fill in."""

    key: ReplyKey
    values: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class SaveResult:
    """What the TMS said about one write, after the write queue has checked it."""

    action: WriteAction
    status: WriteStatus
    error_code: str | None = None


@dataclass(frozen=True)
class Decision:
    """What happens next: the new state, the sentences to send, the writes to save and the desk reason."""

    state: State
    replies: tuple[Reply, ...] = ()
    saves: tuple[WriteAction, ...] = ()
    desk_reason: str | None = None


def decide(state: State, reading: Reading, now: datetime) -> Decision:
    raise NotImplementedError


def report(state: State, results: Sequence[SaveResult], *, payment_link: str | None, now: datetime) -> Decision:
    raise NotImplementedError
