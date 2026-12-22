"""What the AI may answer. Its reply is checked against these models before anything uses it."""

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from app.agent.types import Language
from app.tms.writes import Slot


class Intent(StrEnum):
    """What the customer wants, as the AI reads it."""

    RESCHEDULE = "reschedule"
    CHANGE_ADDRESS = "change_address"
    PAY_ONLINE = "pay_online"
    REFUSE_ORDER = "refuse_order"
    DISCOUNT_OR_REFUND = "discount_or_refund"
    CONFIRM = "confirm"
    DENY = "deny"
    OPT_OUT = "opt_out"
    ABUSE = "abuse"
    DELIVERY_QUESTION = "delivery_question"
    OFF_TOPIC = "off_topic"
    THANKS = "thanks"
    UNCLEAR = "unclear"


class DayWord(StrEnum):
    """A day as the customer words it. Dates are worked out by our code, not by the AI."""

    TODAY = "today"
    TOMORROW = "tomorrow"
    DAY_AFTER_TOMORROW = "day_after_tomorrow"
    MONDAY = "monday"
    TUESDAY = "tuesday"
    WEDNESDAY = "wednesday"
    THURSDAY = "thursday"
    FRIDAY = "friday"
    SATURDAY = "saturday"
    SUNDAY = "sunday"
    LATER = "later"


class Understanding(BaseModel):
    """The AI's reading of one customer message.

    All five fields are required, but only day, day_of_month and slot may be null.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    intent: Intent
    day: DayWord | None
    day_of_month: Annotated[int, Field(ge=1, le=31)] | None
    slot: Slot | None
    language: Language
