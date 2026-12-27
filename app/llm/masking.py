"""Removes personal details before any text goes to the AI. If unsure, the text is refused.

Every detail found is recorded as a span of the original text. The spans are merged and each one is
replaced by a single label, so a label never sits inside another label. Only text that is changed
by a span is replaced; the rest of the message is returned exactly as the customer wrote it.
"""

import re
from dataclasses import dataclass
from typing import NamedTuple

from app.agent.address import may_hold_address
from app.agent.text import ascii_digits, plain
from app.llm.places import find_places, ordinary_word_left


@dataclass(frozen=True)
class KnownDetails:
    """The personal details we already hold for this customer, to be removed from their text.

    address_expected is True when our last question was about the address, so a message is read as a place.
    """

    name: str
    phone: str
    address_line1: str | None
    address_expected: bool = False


@dataclass(frozen=True)
class MaskedText:
    """Text that has been checked and is safe to send to the AI. Only mask() makes one."""

    text: str


class _Hide(NamedTuple):
    """A part of the text to replace, with the label that replaces it."""

    start: int
    end: int
    label: str


LINK = re.compile(r"https?://\S+|www\.\S+")
# An email has a dot after the @. A UPI ID such as someone@okaxis does not, so it is matched second.
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
UPI = re.compile(r"[\w.-]+@\w+")
# Seven or more digits in any script, with up to three characters between two digits that are not
# letters or digits (spaces, dots, dashes, slashes, brackets, zero-width characters), and an optional +.
PHONE = re.compile(r"\+?\d(?:(?:[^\w]|_){0,3}\d){6,}")
PINCODE = re.compile(r"(?<!\d)\d{5,6}(?!\d)")
# A house number with a slash: "221/B" is a house, "24/12" may be a date. Checked on ASCII digits.
SLASH_LETTER = re.compile(r"(?<![\w/])\d+/[^\W\d_](?![\w/])")
SLASH_NUMBERS = re.compile(r"(?<![\w/])(\d+)/(\d+)(?![\w/])")
SMALL_LATIN = re.compile(r"[a-z]")

# Words after these phrases are the customer's name. Compared at the start of the word.
NAME_LEAD = re.compile(r"(?<![^\s.,;:!?])(?:my name is|mera naam|मेरा नाम|என் பெயர்)(?=\s)", re.IGNORECASE)
WORD_AFTER = re.compile(r"[ \t]*(\S+)")
MAX_LEAD_WORDS = 2
# Ordinary words that end a name, so "mera naam farhan hai" keeps "hai".
STOP_WORDS = frozenset(plain(word) for word in ("hai", "hain", "है", "हैं", "and", "aur", "और", "hoon", "main"))
PUNCTUATION = ".,;:!?।\"'()[]"

# Characters that may sit next to a name without making it part of a longer word.
EDGE = r"\s.,;:!?()\[\]\"'\-/।"
LETTERS = re.compile(r"[^\W\d_]+")
# Capitals in the middle of a sentence are names, except these: days, months and some known words.
KEEP_CAPITALS = frozenset(
    plain(word)
    for word in (
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
        "January", "February", "March", "April", "May", "June", "July", "August",
        "September", "October", "November", "December",
        "Jan", "Feb", "Mar", "Apr", "Jun", "Jul", "Aug", "Sep", "Sept", "Oct", "Nov", "Dec",
        "UPI", "COD", "OK", "I",
    )
)  # fmt: skip
SENTENCE_ENDS = (".", "!", "?", "।", "\n")
MIN_NAME_PART = 2
MIN_ADDRESS_PART = 3


def mask(text: str, known: KnownDetails) -> MaskedText | None:
    """Return the masked text, or None if it is not safe to send."""
    hidden = _contact_spans(text) + _address_spans(text, known.address_line1)
    partly_masked = _render(text, hidden)
    # Checked twice: the masked text catches an address left behind, and the original catches one
    # that a mask may have cut into, such as "flat 302" next to a pincode.
    if _needs_refusal(partly_masked) or _needs_refusal(text):
        return None
    hidden += _name_spans(text, known.name)
    places = find_places(text, known.address_expected)
    # With no ordinary word left, the message says nothing we can act on, so we ask for the address again.
    if places and not ordinary_word_left(text, [(h.start, h.end) for h in hidden] + places):
        return None
    hidden += [_Hide(start, end, "[ADDRESS]") for start, end in places]
    return MaskedText(_render(text, hidden))


def _needs_refusal(text: str) -> bool:
    """True if the text may still hold an address: an address phrase, or a house number with a slash."""
    return may_hold_address(text) or _has_house_slash(text)


def _has_house_slash(text: str) -> bool:
    """A number and one letter, such as 221/B, is a house. Two numbers are a house unless they read as day/month."""
    ascii_text = ascii_digits(text)
    if SLASH_LETTER.search(ascii_text):
        return True
    return any(not _is_day_and_month(m.group(1), m.group(2)) for m in SLASH_NUMBERS.finditer(ascii_text))


def _is_day_and_month(day: str, month: str) -> bool:
    """True for two short numbers that can be a day and a month, such as 24/12."""
    return len(day) <= 2 and len(month) <= 2 and 1 <= int(day) <= 31 and 1 <= int(month) <= 12


def _contact_spans(text: str) -> list[_Hide]:
    """Links, emails, UPI IDs, phone numbers and pincodes."""
    spans = [_Hide(m.start(), m.end(), "[LINK]") for m in LINK.finditer(text)]
    spans += [_Hide(m.start(), m.end(), "[EMAIL]") for m in EMAIL.finditer(text)]
    spans += [_Hide(m.start(), m.end(), "[UPI]") for m in UPI.finditer(text)]
    spans += [_Hide(m.start(), m.end(), "[PHONE]") for m in PHONE.finditer(text)]
    spans += [_Hide(m.start(), m.end(), "[PINCODE]") for m in PINCODE.finditer(text)]
    return spans


def _address_spans(text: str, address_line1: str | None) -> list[_Hide]:
    """Each long part of the address on file, ignoring capitals and punctuation."""
    spans: list[_Hide] = []
    for token in plain(address_line1 or "").split():
        if len(token) < MIN_ADDRESS_PART:
            continue
        pattern = "".join(r"\d" if ch.isdigit() else re.escape(ch) for ch in token)
        spans += [_Hide(m.start(), m.end(), "[ADDRESS]") for m in re.finditer(pattern, text, re.IGNORECASE)]
    return spans


def _name_spans(text: str, name: str) -> list[_Hide]:
    """The customer's own name, the words after 'my name is', and capitals inside a sentence."""
    return _known_name_spans(text, name) + _lead_in_spans(text) + _capital_spans(text)


def _known_name_spans(text: str, name: str) -> list[_Hide]:
    """Each word of the name on file, in any capitals, with the edges of a word required."""
    spans: list[_Hide] = []
    for word in plain(name).split():
        if len(word) < MIN_NAME_PART:
            continue
        pattern = rf"(?<![^{EDGE}]){re.escape(word)}(?![^{EDGE}])"
        spans += [_Hide(m.start(), m.end(), "[NAME]") for m in re.finditer(pattern, text, re.IGNORECASE)]
    return spans


def _lead_in_spans(text: str) -> list[_Hide]:
    """Up to two words after 'my name is' and similar. A stop word or a punctuation mark ends the name."""
    spans: list[_Hide] = []
    for lead in NAME_LEAD.finditer(text):
        pos = lead.end()
        for _ in range(MAX_LEAD_WORDS):
            found = WORD_AFTER.match(text, pos)
            if found is None:
                break
            token = found.group(1)
            core = token.rstrip(PUNCTUATION)
            if not core or plain(core) in STOP_WORDS:
                break
            start = found.start(1)
            pos = start + len(core)
            spans.append(_Hide(start, pos, "[NAME]"))
            if core != token:
                break
    return spans


def _capital_spans(text: str) -> list[_Hide]:
    """Words with a capital first letter inside a sentence, unless they are known words.

    A message with no small Latin letters is all capitals, so its capitals mean nothing and are kept.
    """
    if not SMALL_LATIN.search(text):
        return []
    spans: list[_Hide] = []
    for word in LETTERS.finditer(text):
        core = word.group()
        if len(core) < MIN_NAME_PART or not core[0].isupper():
            continue
        if plain(core) in KEEP_CAPITALS or _starts_sentence(text, word.start()):
            continue
        spans.append(_Hide(word.start(), word.end(), "[NAME]"))
    return spans


def _starts_sentence(text: str, start: int) -> bool:
    """True if nothing but spaces and quotes come before this position, or a sentence ends right before it."""
    before = text[:start].rstrip(" \t\"'")
    return before == "" or before.endswith(SENTENCE_ENDS)


def _render(text: str, spans: list[_Hide]) -> str:
    """Replace the spans with their labels. Overlapping spans become one, with the label of the first."""
    if not spans:
        return text
    merged: list[_Hide] = []
    for span in sorted(spans, key=lambda s: (s.start, -s.end)):
        if merged and span.start < merged[-1].end:
            merged[-1] = merged[-1]._replace(end=max(merged[-1].end, span.end))
        else:
            merged.append(span)
    pieces: list[str] = []
    cursor = 0
    for span in merged:
        pieces += [text[cursor : span.start], span.label]
        cursor = span.end
    pieces.append(text[cursor:])
    return "".join(pieces)
