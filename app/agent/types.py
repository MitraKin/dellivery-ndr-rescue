"""Shared types for the conversation agent: languages, steps, what we asked, and the request so far."""

from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from app.tms.writes import Slot


class Language(StrEnum):
    """The languages a customer can be spoken to in."""

    EN = "en"
    HI = "hi"
    HINGLISH = "hinglish"
    TA = "ta"


class Step(StrEnum):
    """Where a conversation is. Only OPTED_OUT is final. A chat closed after abuse or by the desk can open again."""

    WAITING = "waiting"
    COLLECTING = "collecting"
    CONFIRMING = "confirming"
    SAVING = "saving"
    WITH_DESK = "with_desk"
    CLOSED = "closed"
    OPTED_OUT = "opted_out"


class Ask(StrEnum):
    """The one thing we last asked the customer for."""

    DAY = "day"
    SLOT = "slot"
    LINE1 = "line1"
    LANDMARK = "landmark"
    PINCODE = "pincode"
    CITY = "city"


class Outcome(StrEnum):
    """How a conversation ended."""

    BOOKED = "booked"
    RETURNED = "returned"
    ABUSE = "abuse"
    STOPPED_REPLYING = "stopped_replying"
    ALREADY_ARRANGED = "already_arranged"
    CLOSED_BY_DESK = "closed_by_desk"


@dataclass(frozen=True)
class Allowed:
    """What the bot may arrange for a brand. New deliveries and STOP can't be limited."""

    online_payment: bool = True
    address_change: bool = True
    returns: bool = True


ALL_ALLOWED = Allowed()


class RescueRequest(BaseModel):
    """What the customer has asked for so far. It holds an address, so errors never show its input."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    address_wanted: bool = False
    line1: str | None = None
    landmark: str | None = None
    city: str | None = None
    pincode: str | None = None
    prepaid: bool = False
    return_order: bool = False
    day: date | None = None
    slot: Slot | None = None


@dataclass(frozen=True)
class State:
    """Everything the decision rules need to know about one conversation. Nothing else."""

    step: Step
    request: RescueRequest = field(default_factory=RescueRequest)
    city: str | None = None
    asked_for: Ask | None = None
    unclear_count: int = 0
    outcome: Outcome | None = None
    desk_replied: bool = False
