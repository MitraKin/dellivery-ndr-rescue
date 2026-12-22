"""Reads short customer messages without the AI: yes, no, STOP, language, days and slots.

Every rule here is plain code. The AI is asked only when these rules do not settle a message.
"""

import calendar
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from enum import StrEnum

from app.agent.text import plain
from app.agent.types import Language
from app.clock import IST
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


# The last moment each slot can still be booked for today. Keep these in one place.
SLOT_ENDS: dict[Slot, time] = {
    Slot.MORNING: time(12, 0),
    Slot.AFTERNOON: time(17, 0),
    Slot.EVENING: time(21, 0),
}
_LAST_END = max(SLOT_ENDS.values())
_SUNDAY = 6
_AHEAD_DAYS = 3
_LATER_DAYS = 4
_SEARCH_STEPS = 120


def _words(*words: str) -> frozenset[str]:
    """Clean words the same way as the customer's text, so that they can be compared."""
    return frozenset(plain(word) for word in words)


# A message is split at these marks. A stop word must sit in the same part as its message word.
_CLAUSE_BREAK = re.compile(r"[,.;:!?।|\n]")
_NEGATION_PAIRS = {("don", "t"), ("do", "not")}
_STOP_TOKENS = _words(
    "stop",
    "unsubscribe",
    "band",
    "mat",
    "मत",
    "बंद",
    "dont",
    "நிறுத்துங்கள்",
    "அனுப்பாதீர்கள்",
    "அனுப்பாதீங்க",
    "அனுப்பாதே",
)
_STOP_BEFORE = _words("stop", "dont")
_STOP_AFTER = _STOP_TOKENS - {plain("dont")}
_SUBJECTS = _words("you", "they", "he", "she", "we", "i")
_STOP_ALONE = _words("stop", "unsubscribe")
_STOP_PHRASE = ("stop", "bhejna", "band")
_MESSAGE_WORDS = _words(
    "message",
    "messages",
    "messaging",
    "texting",
    "msg",
    "sms",
    "contact",
    "मैसेज",
    "मेसेज",
    "संदेश",
    "மெசேஜ்",
)
# Words that may sit between a stop word and a message word.
_LINKS = _words("send", "sending", "me", "any", "more", "bhejna", "भेजना", "please", "pls")
_YES = _words(
    "yes",
    "yeah",
    "yep",
    "ok",
    "okay",
    "haan",
    "han",
    "ji",
    "हाँ",
    "हां",
    "जी",
    "सही",
    "sahi",
    "theek",
    "thik",
    "ठीक",
    "correct",
    "bilkul",
    "ஆம்",
    "ஆமாம்",
    "ஆமா",
    "சரி",
)
_NO = _words("no", "nahi", "nahin", "galat", "wrong", "नहीं", "नही", "இல்லை")
_FILLERS = _words("hai", "hain", "है", "हैं", "please", "bhaiya", "bhai", "ye", "yeh", "ji", "जी")


def read_signal(text: str) -> Signal | None:
    """Yes, no or STOP, but only when the whole message is one of these. Anything else is None."""
    if _is_stop(text):
        return Signal.STOP
    cleaned = plain(text).split()
    thumbs_up = "👍" in text
    thumbs_down = "👎" in text
    if _is_answer(cleaned, _YES, thumbs_up, thumbs_down):
        return Signal.YES
    if _is_answer(cleaned, _NO, thumbs_down, thumbs_up):
        return Signal.NO
    return None


def _clauses(text: str) -> list[list[str]]:
    """The words of each part of the message, split at punctuation. Negations become one word."""
    clauses: list[list[str]] = []
    for part in _CLAUSE_BREAK.split(text):
        tokens = plain(part).split()
        if tokens:
            clauses.append(_join_negations(tokens))
    return clauses


def _join_negations(tokens: list[str]) -> list[str]:
    """Turn "don t" and "do not" into the single word "dont"."""
    joined: list[str] = []
    for token in tokens:
        if joined and (joined[-1], token) in _NEGATION_PAIRS:
            joined[-1] = "dont"
        else:
            joined.append(token)
    return joined


def _is_stop(text: str) -> bool:
    """STOP is a stop word alone, or a stop word that belongs to a message word. Anger is not."""
    clauses = _clauses(text)
    words = [word for clause in clauses for word in clause]
    if any(word in _STOP_ALONE for word in words) and all(word in _STOP_ALONE or word in _LINKS for word in words):
        return True
    return any(_asks_to_stop(clause) for clause in clauses)


def _asks_to_stop(clause: list[str]) -> bool:
    """True if this part names a message word with a stop word before or after it, with only links between."""
    if any(clause[index : index + 3] == list(_STOP_PHRASE) for index in range(len(clause) - 2)):
        return True
    return any(
        _stop_before(clause, index) or _stop_after(clause, index) or _never_before(clause, index)
        for index, word in enumerate(clause)
        if word in _MESSAGE_WORDS
    )


def _never_before(clause: list[str], index: int) -> bool:
    """True if "never" comes right before this word. "You never send me messages" is not an order."""
    return index > 0 and clause[index - 1] == "never"


def _stop_before(clause: list[str], index: int) -> bool:
    """True if "stop" or "dont" comes before this word, with only link words between them.

    "They don't message me" is a complaint, so "don't" after a subject does not count.
    """
    position = index - 1
    while position >= 0 and clause[position] in _LINKS:
        position -= 1
    if position < 0:
        return False
    if clause[position] == "dont":
        return position == 0 or clause[position - 1] not in _SUBJECTS
    return clause[position] in _STOP_BEFORE


def _stop_after(clause: list[str], index: int) -> bool:
    """True if a stop word other than "dont" comes after this word, with only link words between them."""
    position = index + 1
    while position < len(clause) and clause[position] in _LINKS:
        position += 1
    return position < len(clause) and clause[position] in _STOP_AFTER


def _is_answer(tokens: list[str], answer: frozenset[str], emoji_for: bool, emoji_against: bool) -> bool:
    """True if every word is an answer word or a filler, with an answer word or the emoji for it."""
    if emoji_against:
        return False
    if not all(token in answer or token in _FILLERS for token in tokens):
        return False
    return emoji_for or any(token in answer for token in tokens)


# Only words that are clearly one language. "Address", "ok" and "yes" prove nothing.
_HINGLISH_WORDS = _words(
    "hai",
    "hain",
    "galat",
    "haan",
    "han",
    "nahi",
    "nahin",
    "kal",
    "parso",
    "parson",
    "aaj",
    "shaam",
    "sham",
    "subah",
    "bhaiya",
    "ji",
    "kya",
    "mat",
    "karo",
    "bhejo",
    "bhejna",
    "band",
    "ko",
    "mein",
    "hoon",
    "sahi",
    "chahiye",
    "bekaar",
    "kyun",
    "aana",
    "aao",
    "jao",
    "theek",
    "kab",
)
_ENGLISH_WORDS = _words("the", "is", "are", "it", "my", "i", "you", "was", "want", "wrong")


def read_language(text: str) -> Language | None:
    """The language, but only when the script or a common word makes it clear."""
    if _has_script(text, "\u0900", "\u097f"):
        return Language.HI
    if _has_script(text, "\u0b80", "\u0bff"):
        return Language.TA
    tokens = set(plain(text).split())
    if tokens & _HINGLISH_WORDS:
        return Language.HINGLISH
    if tokens & _ENGLISH_WORDS:
        return Language.EN
    return None


def _has_script(text: str, low: str, high: str) -> bool:
    """True if any character falls in this range of Unicode code points."""
    return any(low <= char <= high for char in text)


_DAY_WORDS: dict[DayWord, tuple[str, ...]] = {
    DayWord.TODAY: ("today", "aaj", "आज", "இன்று"),
    DayWord.TOMORROW: ("tomorrow", "kal", "कल", "நாளை", "நாளைக்கு"),
    DayWord.DAY_AFTER_TOMORROW: ("day after tomorrow", "parso", "parson", "परसों", "நாளை மறுநாள்"),
    DayWord.MONDAY: ("monday", "somvar", "somwar", "somvaar", "सोमवार", "திங்கள்", "திங்கட்கிழமை"),
    DayWord.TUESDAY: ("tuesday", "mangalvar", "mangalwar", "मंगलवार", "செவ்வாய்", "செவ்வாய்க்கிழமை"),
    DayWord.WEDNESDAY: ("wednesday", "budhvar", "budhwar", "बुधवार", "புதன்", "புதன்கிழமை"),
    DayWord.THURSDAY: ("thursday", "guruvar", "guruwar", "गुरुवार", "வியாழன்", "வியாழக்கிழமை"),
    DayWord.FRIDAY: ("friday", "shukravar", "shukrawar", "शुक्रवार", "வெள்ளி", "வெள்ளிக்கிழமை"),
    DayWord.SATURDAY: ("saturday", "shanivar", "shaniwar", "शनिवार", "சனி", "சனிக்கிழமை"),
    DayWord.SUNDAY: ("sunday", "raviwar", "ravivar", "रविवार", "ஞாயிறு", "ஞாயிற்றுக்கிழமை"),
}
_WEEKDAY_NUMBER: dict[DayWord, int] = {
    DayWord.MONDAY: 0,
    DayWord.TUESDAY: 1,
    DayWord.WEDNESDAY: 2,
    DayWord.THURSDAY: 3,
    DayWord.FRIDAY: 4,
    DayWord.SATURDAY: 5,
    DayWord.SUNDAY: _SUNDAY,
}
_OFFSETS: dict[DayWord, int] = {DayWord.TODAY: 0, DayWord.TOMORROW: 1, DayWord.DAY_AFTER_TOMORROW: 2}
# Longest phrase first, so "day after tomorrow" is found before "tomorrow".
_DAY_TERMS: list[tuple[tuple[str, ...], DayWord]] = sorted(
    ((tuple(plain(phrase).split()), word) for word, phrases in _DAY_WORDS.items() for phrase in phrases),
    key=lambda term: len(term[0]),
    reverse=True,
)
_MONTH_NUMBERS: dict[str, int] = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10, "october": 10,
    "nov": 11, "november": 11, "dec": 12, "december": 12,
    "जनवरी": 1, "फरवरी": 2, "मार्च": 3, "अप्रैल": 4, "मई": 5, "जून": 6, "जुलाई": 7,
    "अगस्त": 8, "सितंबर": 9, "सितम्बर": 9, "अक्टूबर": 10, "नवंबर": 11, "नवम्बर": 11,
    "दिसंबर": 12, "दिसम्बर": 12,
    "ஜனவரி": 1, "பிப்ரவரி": 2, "மார்ச்": 3, "ஏப்ரல்": 4, "மே": 5, "ஜூன்": 6, "ஜூலை": 7,
    "ஆகஸ்ட்": 8, "செப்டம்பர்": 9, "அக்டோபர்": 10, "நவம்பர்": 11, "டிசம்பர்": 12,
}  # fmt: skip
_MONTHS: dict[str, int] = {plain(name): number for name, number in _MONTH_NUMBERS.items()}
_DATE_MARKERS = _words("tarikh", "tarik", "तारीख", "तारिख", "தேதி")
_DAY_NUMBER = re.compile(r"(\d{1,2})(?:st|nd|rd|th)?")

_SLOT_WORDS: dict[Slot, frozenset[str]] = {
    Slot.MORNING: _words("morning", "subah", "सुबह", "காலை"),
    Slot.AFTERNOON: _words("afternoon", "dopahar", "दोपहर", "மதியம்"),
    Slot.EVENING: _words("evening", "shaam", "sham", "शाम", "மாலை", "night", "raat", "रात", "இரவு", "சாயங்காலம்"),
}
_CLOCK_MARKERS = _words("am", "pm", "baje", "बजे", "மணி")
_HOUR_WITH_AMPM = re.compile(r"(\d{1,2})(am|pm)")


def read_days(text: str, today: date) -> set[date]:
    """Every day the message names, as dates. A bare number is never a date."""
    tokens = plain(text).split()
    found = {_word_date(word, today) for word in _day_words(tokens)}
    return found | _dates(tokens, today)


def _find_and_blank(tokens: list[str], phrase: tuple[str, ...]) -> bool:
    """Blank out the first place the phrase appears, so that no other rule can use those words."""
    size = len(phrase)
    for start in range(len(tokens) - size + 1):
        if tuple(tokens[start : start + size]) == phrase:
            tokens[start : start + size] = [""] * size
            return True
    return False


def _day_words(tokens: list[str]) -> list[DayWord]:
    """Every relative day and weekday in the message, found longest phrase first."""
    found: list[DayWord] = []
    for phrase, word in _DAY_TERMS:
        while _find_and_blank(tokens, phrase):
            found.append(word)
    return found


def _dates(tokens: list[str], today: date) -> set[date]:
    """Dates written as "24 December", "December 24", "24th" with a month, or "24 tarikh"."""
    found: set[date] = set()
    for index in range(len(tokens)):
        candidate = _date_at(tokens, index, today)
        if candidate is not None:
            found.add(candidate)
    return found


def _date_at(tokens: list[str], index: int, today: date) -> date | None:
    """The date that starts at this word, if there is one."""
    following = tokens[index + 1] if index + 1 < len(tokens) else ""
    day = _day_number(tokens[index])
    if day is not None:
        if following in _MONTHS:
            return _next_date(day, _MONTHS[following], today)
        if following in _DATE_MARKERS:
            return _next_date(day, None, today)
    month_first_day = _day_number(following)
    if tokens[index] in _MONTHS and month_first_day is not None:
        return _next_date(month_first_day, _MONTHS[tokens[index]], today)
    return None


def _day_number(token: str) -> int | None:
    """A day of the month from "24" or "24th", or None if the token is not one."""
    match = _DAY_NUMBER.fullmatch(token)
    if match is None:
        return None
    number = int(match.group(1))
    return number if 1 <= number <= 31 else None


def _next_date(day: int, month: int | None, today: date) -> date | None:
    """The first date on or after today with this day of the month, and this month if one is given."""
    for step in range(_SEARCH_STEPS):
        if month is None:
            years, number = divmod(today.month - 1 + step, 12)
            year, number = today.year + years, number + 1
        else:
            year, number = today.year + step, month
        if day <= calendar.monthrange(year, number)[1]:
            candidate = date(year, number, day)
            if candidate >= today:
                return candidate
    return None


def read_slots(text: str) -> set[Slot]:
    """The slots the message names, in words or as a clock time. "Flat 5" is not a time."""
    tokens = plain(text).split()
    found = {slot for slot, words in _SLOT_WORDS.items() if not words.isdisjoint(tokens)}
    clock = {slot for index in range(len(tokens)) if (slot := _clock_slot(tokens, index)) is not None}
    return found | clock


def _clock_hour(tokens: list[str], index: int) -> tuple[int, bool, int] | None:
    """A clock time at this word: the hour (24-hour if am or pm was given), whether am or pm was given, and
    the index of its last word. None if this word does not start a time."""
    joined = _HOUR_WITH_AMPM.fullmatch(tokens[index])
    if joined is not None:
        return _twelve_hour(int(joined.group(1)), joined.group(2)), True, index
    if not tokens[index].isdecimal() or int(tokens[index]) > 23:
        return None
    marker = index + 1
    if marker < len(tokens) and len(tokens[marker]) == 2 and tokens[marker].isdecimal():
        marker += 1  # the minutes in "3:30 pm"
    if marker >= len(tokens) or tokens[marker] not in _CLOCK_MARKERS:
        return None
    if tokens[marker] in ("am", "pm"):
        return _twelve_hour(int(tokens[index]), tokens[marker]), True, marker
    return int(tokens[index]), False, marker


def _twelve_hour(hour: int, marker: str) -> int:
    """The 24-hour clock for an hour said with am or pm."""
    return hour % 12 + (12 if marker == "pm" else 0)


def _clock_slot(tokens: list[str], index: int) -> Slot | None:
    """The slot for a clock time such as "3:30 pm", "5pm", "8 baje" or "५ बजे". None if it is not a time."""
    parsed = _clock_hour(tokens, index)
    if parsed is None:
        return None
    hour, has_am_pm, last = parsed
    if not has_am_pm:
        beside = _slot_word_beside(tokens, index, last)
        if beside is not None:
            return beside  # "subah 7 baje" is morning, whatever the hour says
        if 1 <= hour <= 7:
            hour += 12  # without am or pm, 1 to 7 means after midday
    return _slot_for_hour(hour)


def _slot_word_beside(tokens: list[str], first: int, last: int) -> Slot | None:
    """The slot named by a word right before or right after the time, if there is one."""
    before = first - 1
    while before >= 0 and tokens[before] == "ko":  # "raat ko 8 baje"
        before -= 1
    neighbours = [tokens[before]] if before >= 0 else []
    if last + 1 < len(tokens):
        neighbours.append(tokens[last + 1])
    for neighbour in neighbours:
        for slot, words in _SLOT_WORDS.items():
            if neighbour in words:
                return slot
    return None


def _slot_for_hour(hour: int) -> Slot:
    """Before 12:00 is morning, 12:00 to 15:59 is afternoon, and later is evening."""
    if hour < 12:
        return Slot.MORNING
    if hour < 16:
        return Slot.AFTERNOON
    return Slot.EVENING


def resolve_day(word: DayWord | None, day_of_month: int | None, today: date) -> date | None:
    """The date the AI's answer means. A day of the month wins over the word."""
    if day_of_month is not None:
        return _next_date(day_of_month, None, today)
    if word is None:
        return None
    return _word_date(word, today)


def _word_date(word: DayWord, today: date) -> date:
    """The date a day word means, counted from today. "later" is always more than 3 days ahead, never a Sunday."""
    if word is DayWord.LATER:
        later = today + timedelta(days=_LATER_DAYS)
        return later + timedelta(days=1) if later.weekday() == _SUNDAY else later
    if word in _OFFSETS:
        return today + timedelta(days=_OFFSETS[word])
    return today + timedelta(days=(_WEEKDAY_NUMBER[word] - today.weekday()) % 7)


def check_day(day: date, slot: Slot | None, now: datetime) -> DayCheck:
    """Keep the day if we can book it, or else offer the nearest day we can. Works in Indian time."""
    local = now.astimezone(IST)
    today = local.date()
    if day < today or (day == today and not _slot_open(slot, local.time())):
        problem = DayProblem.SLOT_OVER
    elif day.weekday() == _SUNDAY:
        problem = DayProblem.SUNDAY
    elif (day - today).days > _AHEAD_DAYS:
        problem = DayProblem.TOO_FAR
    else:
        return DayCheck(day)
    # Ties go to the later day.
    nearest = min(_valid_days(slot, local), key=lambda valid: (abs((valid - day).days), -valid.toordinal()))
    return DayCheck(nearest, problem)


def _slot_open(slot: Slot | None, now: time) -> bool:
    """True if the slot has not ended yet. With no slot given, the last slot of the day counts."""
    return now < (SLOT_ENDS[slot] if slot is not None else _LAST_END)


def _valid_days(slot: Slot | None, local: datetime) -> list[date]:
    """The days we may offer: today if its slot is open, then up to 3 days ahead, never a Sunday."""
    first = 0 if _slot_open(slot, local.time()) else 1
    days = [local.date() + timedelta(days=n) for n in range(first, _AHEAD_DAYS + 1)]
    return [day for day in days if day.weekday() != _SUNDAY]


def last_day(now: datetime) -> date:
    """The last day we name to the customer: 3 days ahead, or the day before if that is a Sunday."""
    last = now.astimezone(IST).date() + timedelta(days=_AHEAD_DAYS)
    if last.weekday() == _SUNDAY:
        return last - timedelta(days=1)
    return last
