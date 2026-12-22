"""Reads short customer messages without the AI: yes, no, STOP, language, days and slots."""

from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum

from app.agent.types import Language
from app.llm.schemas import DayWord
from app.tms.writes import Slot


class Signal(StrEnum):
    """A one-word answer: yes, no, or STOP."""

    YES = "yes"
    NO = "no"
    STOP = "stop"


class DayProblem(StrEnum):
    """Why a day we were given was moved to another day."""

    SUNDAY = "sunday"
    TOO_FAR = "too_far"
    SLOT_OVER = "slot_over"


@dataclass(frozen=True)
class DayCheck:
    """A day that is always valid, and the problem that moved it, if any."""

    day: date
    problem: DayProblem | None = None


def read_signal(text: str) -> Signal | None:
    raise NotImplementedError


def read_language(text: str) -> Language | None:
    raise NotImplementedError


def read_days(text: str, today: date) -> set[date]:
    raise NotImplementedError


def read_slots(text: str) -> set[Slot]:
    raise NotImplementedError


def resolve_day(word: DayWord | None, day_of_month: int | None, today: date) -> date | None:
    raise NotImplementedError


def check_day(day: date, slot: Slot | None, now: datetime) -> DayCheck:
    raise NotImplementedError


def last_day(now: datetime) -> date:
    raise NotImplementedError
