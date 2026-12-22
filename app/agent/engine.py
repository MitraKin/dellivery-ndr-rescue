"""The conversation engine: starts a chat, takes each customer message, and saves confirmed changes to the TMS."""

from collections.abc import Callable
from dataclasses import dataclass

from sqlalchemy.orm import Session, sessionmaker

from app.clock import Clock
from app.llm.client import AiClient
from app.security import SecretBox
from app.tms.client import TmsClient
from app.tms.intake import NdrIntake
from app.tms.writes import WriteQueue


class NdrNotFound(Exception):
    """The TMS has no NDR with this shipment number."""


class ConversationNotFound(Exception):
    """No conversation has this public id."""


@dataclass(frozen=True)
class Started:
    """A new conversation: its public id, and the opening messages the bot sent."""

    public_id: str
    messages: tuple[str, ...]


class ConversationEngine:
    """Runs one conversation at a time per NDR. Holds no state between calls; everything is in the database."""

    def __init__(
        self,
        *,
        sessions: sessionmaker[Session],
        clock: Clock,
        box: SecretBox,
        client_for: Callable[[int], TmsClient],
        intake: NdrIntake,
        queue: WriteQueue,
        ai: AiClient,
        desk_contact: str,
        turn_budget_seconds: float,
        tms_timeout_seconds: float,
    ) -> None:
        self._sessions = sessions
        self._clock = clock
        self._box = box
        self._client_for = client_for
        self._intake = intake
        self._queue = queue
        self._ai = ai
        self._desk_contact = desk_contact
        self._turn_budget_seconds = turn_budget_seconds
        self._tms_timeout_seconds = tms_timeout_seconds

    def start(self, account_id: int, awb: str) -> Started:
        raise NotImplementedError

    def handle(self, public_id: str, text: str) -> list[str]:
        """The bot's replies to this one customer message. Usually one, joined from its parts."""
        raise NotImplementedError

    def settle(self) -> int:
        """Scheduled work: report late TMS results and recover chats that a crash left half-done."""
        raise NotImplementedError
