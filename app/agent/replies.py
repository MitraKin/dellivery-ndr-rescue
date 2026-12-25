"""Every sentence the customer can read. Templates are in app/agent/templates/, one TOML file per language."""

import re
import tomllib
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from pathlib import Path

from app.agent.types import Language
from app.tms.writes import Slot


class ReplyKey(StrEnum):
    """One key per sentence. The same keys, with the same fields, must exist in every language."""

    OPENING_NOT_REACHABLE = "opening_not_reachable"
    OPENING_ADDRESS = "opening_address"
    OPENING_LATER = "opening_later"
    OPENING_REFUSED = "opening_refused"
    OPENING_NO_CASH = "opening_no_cash"
    OPENING_OTHER = "opening_other"
    ASK_DAY_AND_SLOT = "ask_day_and_slot"
    ASK_DAY = "ask_day"
    ASK_SLOT = "ask_slot"
    ASK_WHICH_DAY = "ask_which_day"
    ASK_LINE1 = "ask_line1"
    ASK_LANDMARK = "ask_landmark"
    ASK_PINCODE = "ask_pincode"
    ASK_CITY = "ask_city"
    PINCODE_LENGTH = "pincode_length"
    PINCODE_NOT_SERVED = "pincode_not_served"
    REASON_SUNDAY = "reason_sunday"
    REASON_TOO_FAR = "reason_too_far"
    REASON_SLOT_OVER = "reason_slot_over"
    OFFER_DAY = "offer_day"
    CONFIRM_BOOKING = "confirm_booking"
    CONFIRM_ADDRESS = "confirm_address"
    CONFIRM_PREPAID = "confirm_prepaid"
    CONFIRM_RETURN = "confirm_return"
    CONFIRM_QUESTION = "confirm_question"
    SAVED_BOOKING = "saved_booking"
    SAVED_ADDRESS = "saved_address"
    SAVED_PREPAID = "saved_prepaid"
    SAVED_PREPAID_NO_LINK = "saved_prepaid_no_link"
    PAYMENT_LINK = "payment_link"
    SAVED_RETURN = "saved_return"
    SLOT_REFUSED = "slot_refused"
    STILL_SAVING = "still_saving"
    ASK_CHANGE = "ask_change"
    NO_DISCOUNT = "no_discount"
    WHICH_ONE = "which_one"
    OFF_TOPIC = "off_topic"
    DELIVERY_QUESTION = "delivery_question"
    UNCLEAR = "unclear"
    WHAT_I_CAN_DO = "what_i_can_do"
    ABUSE = "abuse"
    ABUSE_FINAL = "abuse_final"
    OPTED_OUT = "opted_out"
    TO_DESK = "to_desk"
    DESK_HAS_IT = "desk_has_it"
    ALREADY_ARRANGED = "already_arranged"
    TOO_LONG = "too_long"
    THANKS = "thanks"
    REMINDER = "reminder"


@dataclass(frozen=True)
class Names:
    """Day, month and slot names in one language. Kept here so the server's language settings never matter."""

    weekdays: tuple[str, ...]  # Monday first, as date.weekday() counts
    months: tuple[str, ...]  # January first
    slots: dict[Slot, str]


_ENGLISH_DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_ENGLISH_MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_NAMES: dict[Language, Names] = {
    Language.EN: Names(
        _ENGLISH_DAYS,
        _ENGLISH_MONTHS,
        {Slot.MORNING: "morning", Slot.AFTERNOON: "afternoon", Slot.EVENING: "evening"},
    ),
    Language.HINGLISH: Names(
        _ENGLISH_DAYS,
        _ENGLISH_MONTHS,
        {Slot.MORNING: "subah", Slot.AFTERNOON: "dopahar", Slot.EVENING: "shaam"},
    ),
    Language.HI: Names(
        ("सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार"),
        (
            "जनवरी",
            "फ़रवरी",
            "मार्च",
            "अप्रैल",
            "मई",
            "जून",
            "जुलाई",
            "अगस्त",
            "सितंबर",
            "अक्टूबर",
            "नवंबर",
            "दिसंबर",
        ),
        {Slot.MORNING: "सुबह", Slot.AFTERNOON: "दोपहर", Slot.EVENING: "शाम"},
    ),
    Language.TA: Names(
        (
            "திங்கட்கிழமை",
            "செவ்வாய்க்கிழமை",
            "புதன்கிழமை",
            "வியாழக்கிழமை",
            "வெள்ளிக்கிழமை",
            "சனிக்கிழமை",
            "ஞாயிற்றுக்கிழமை",
        ),
        (
            "ஜனவரி",
            "பிப்ரவரி",
            "மார்ச்",
            "ஏப்ரல்",
            "மே",
            "ஜூன்",
            "ஜூலை",
            "ஆகஸ்ட்",
            "செப்டம்பர்",
            "அக்டோபர்",
            "நவம்பர்",
            "டிசம்பர்",
        ),
        {Slot.MORNING: "காலை", Slot.AFTERNOON: "மதியம்", Slot.EVENING: "மாலை"},
    ),
}

# Read once, when the module is imported. The path comes from this file, not from the working folder.
_TEMPLATE_DIR = Path(__file__).parent / "templates"
_TEMPLATES: dict[Language, dict[str, str]] = {
    language: tomllib.loads((_TEMPLATE_DIR / f"{language.value}.toml").read_text(encoding="utf-8"))
    for language in Language
}
_FIELD = re.compile(r"\{(\w+)\}")


def _format_day(day: date, names: Names) -> str:
    """For example 'Thursday, 24 December', written in the language's own names."""
    return f"{names.weekdays[day.weekday()]}, {day.day} {names.months[day.month - 1]}"


def _as_text(value: object, names: Names) -> str:
    """Dates and slots are written out in the customer's language. Anything else is inserted as typed."""
    if isinstance(value, date):
        return _format_day(value, names)
    if isinstance(value, Slot):
        return names.slots[value]
    return str(value)


def fields_of_own(sentence: str) -> frozenset[str]:
    """The fields a sentence has, such as date in "{date}"."""
    return frozenset(_FIELD.findall(sentence))


def fields_of(language: Language, key: ReplyKey) -> frozenset[str]:
    """The fields of our own sentence."""
    return fields_of_own(_TEMPLATES[language][key.value])


def render(language: Language, key: ReplyKey, own: str | None = None, /, **values: object) -> str:
    """The text of one reply in one language, with its fields filled in. KeyError if a field is missing.

    `own` is a brand's sentence that is used in place of ours.
    Fields are filled in one pass over the template, so a value that contains braces is inserted as typed.
    Extra values are ignored. None counts as missing, because it would otherwise be printed as "None".
    """
    names = _NAMES[language]
    template = own or _TEMPLATES[language][key.value]

    def fill(match: re.Match[str]) -> str:
        name = match.group(1)
        if values.get(name) is None:
            raise KeyError(name)
        return _as_text(values[name], names)

    return _FIELD.sub(fill, template)
