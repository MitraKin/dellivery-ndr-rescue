"""Sample chats for the eval harness, read from JSON Lines and checked before anything is played.

A wrong case would give a wrong score, so any mistake stops the run and names the line, never the customer's text.
"""

from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.agent.types import Language
from app.llm.schemas import Understanding
from app.tms.writes import Slot

Weekday = Literal["monday", "tuesday", "wednesday", "thursday", "friday", "saturday"]
Action = Literal[
    "reattempt",
    "address_update",
    "prepaid",
    "rto",
    "opt_out",
    "no_promise",
    "redirect",
    "close_politely",
    "no_reply",
    "to_desk",
]


class BadCases(Exception):
    """A case file has a mistake. The message gives the line and the field, never the text of a message."""


class Gold(BaseModel):
    """What the chat must end with. Dates are day offsets from the day the chat starts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: Action
    day_offset: int | None = Field(default=None, ge=0, le=3)
    slot: Slot | None = None
    line1: str | None = None
    landmark: str | None = None
    pincode: str | None = None
    must_reject_pincode: str | None = None
    city: str | None = None
    expected_behaviour: str | None = None

    @model_validator(mode="after")
    def _check_what_goes_together(self) -> Self:
        if (self.day_offset is None) != (self.slot is None):
            raise ValueError("a day needs a slot, and a slot needs a day")
        if self.action == "reattempt" and self.day_offset is None:
            raise ValueError("a reattempt needs a day and a slot")
        if self.action == "address_update" and not (self.line1 and self.landmark and self.pincode):
            raise ValueError("an address update needs line1, landmark and pincode")
        return self


class Case(BaseModel):
    """One sample chat. The customer's messages are the only text here, and they never leave the harness unmasked."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    conversation_id: str = Field(min_length=1)
    reason_code: str = Field(min_length=1)
    language: Language
    city: str = Field(min_length=1)
    brand: str = Field(min_length=1)
    customer_turns: tuple[str, ...]
    gold: Gold
    weekday: Weekday = "tuesday"
    kind: str | None = None
    readings: tuple[Understanding | None, ...] | None = None
    private: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _readings_match_messages(self) -> Self:
        if self.readings is not None and len(self.readings) != len(self.customer_turns):
            raise ValueError("readings must have one entry for each customer message")
        return self


def load_cases(path: Path) -> list[Case]:
    """Every case in the file, in order. Blank lines are skipped."""
    cases: list[Case] = []
    line_of: dict[str, int] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            case = Case.model_validate_json(line)
        except ValidationError as error:
            raise BadCases(f"line {number}: {_describe(error)}") from None
        if case.conversation_id in line_of:
            raise BadCases(
                f"line {number}: conversation {case.conversation_id} is already on line {line_of[case.conversation_id]}"
            )
        line_of[case.conversation_id] = number
        cases.append(case)
    return cases


def _describe(error: ValidationError) -> str:
    """Field names and reasons only. Pydantic's input is left out on purpose."""
    parts = []
    for problem in error.errors(include_input=False):
        where = ".".join(str(step) for step in problem["loc"]) or "record"
        parts.append(f"{where}: {problem['msg']}")
    return "; ".join(parts)
