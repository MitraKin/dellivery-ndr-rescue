"""Finds the places in a customer's message, so that their names are hidden before the AI is asked.

A message is about a place when it holds a place word, a word that ends like a place name, or when our
last question was about the address. In such a message every word that is not an ordinary word is hidden.
Nothing is recognised as a place by its look: only the ordinary words are known, and the rest is hidden.
The word lists are in app/llm/words and are read once, when this module is imported.
"""

import re
import tomllib
import unicodedata
from collections.abc import Sequence
from itertools import groupby
from pathlib import Path
from typing import NamedTuple

from app.agent.text import plain

_WORDS_DIR = Path(__file__).parent / "words"
_PLACE_FILE = tomllib.loads((_WORDS_DIR / "place_words.toml").read_text(encoding="utf-8"))
_ORDINARY_FILE = tomllib.loads((_WORDS_DIR / "ordinary_words.toml").read_text(encoding="utf-8"))

# Up to four digits, as a year, a day or an amount. A house number is longer or sits next to no unit.
NUMBER = re.compile(r"\d{1,4}")
# One or two digits joined to a unit or an ordinal, such as "5am" or "24th". The word is checked by the caller.
JOINED_TIME = re.compile(r"\d{1,2}(\D+)")


class _Word(NamedTuple):
    """A word of the text: where it sits, and its cleaned form for comparing."""

    start: int
    end: int
    key: str


def _is_tamil(word: str) -> bool:
    """True if the word is written in Tamil script."""
    return "\u0b80" <= word[0] <= "\u0bff"


def _words_in(value: str) -> tuple[str, ...]:
    """The words of a list in a word file, each cleaned with plain."""
    return tuple(plain(value).split())


PLACE_WORDS = frozenset(_words_in(_PLACE_FILE["words"]))
PLACE_PREFIXES = _words_in(_PLACE_FILE["tamil"])
PLACE_ENDINGS = _words_in(_PLACE_FILE["endings"])
NOT_A_PLACE_AFTER = frozenset(_words_in(_PLACE_FILE["not_a_place_after"]))
CAN_MEAN_HAVE = frozenset(_words_in(_PLACE_FILE["can_mean_have"]))
ORDINARY_WORDS = frozenset(_words_in(_ORDINARY_FILE["latin"]) + _words_in(_ORDINARY_FILE["hindi"]))
ORDINARY_PREFIXES = _words_in(_ORDINARY_FILE["tamil"])
UNIT_WORDS = frozenset(_words_in(_ORDINARY_FILE["units"]))
# Ordinal endings such as "24th". They count only when joined to digits, so they are not ordinary words.
ORDINALS = frozenset(_words_in(_ORDINARY_FILE["ordinals"]))
# A Tamil unit also counts at the start of a word, because Tamil words take endings. Only for numbers.
UNIT_PREFIXES = tuple(word for word in UNIT_WORDS if _is_tamil(word))


def find_places(text: str, address_expected: bool) -> list[tuple[int, int]]:
    """The spans of the text that name a place, to be hidden. Empty if the message is not about a place."""
    words = _words(text)
    if not address_expected and not any(_names_a_place(words, i) for i in range(len(words))):
        return []
    hidden = [i for i in range(len(words)) if not _is_kept(words, i)]
    return _join_neighbours(words, hidden)


def ordinary_word_left(text: str, hidden: Sequence[tuple[int, int]]) -> bool:
    """True if an ordinary word is left outside the hidden spans, so the rest of the message still says something."""
    return any(_is_ordinary(word.key) and not _inside(word, hidden) for word in _words(text))


def _words(text: str) -> list[_Word]:
    """The words of the text with their positions: runs of letters, marks, digits and invisible characters."""
    found: list[_Word] = []
    for is_word, run in groupby(enumerate(text), key=lambda item: _is_word_char(item[1])):
        if not is_word:
            continue
        positions = [pos for pos, _ in run]
        start, end = positions[0], positions[-1] + 1
        key = plain(text[start:end])
        if key:
            found.append(_Word(start, end, key))
    return found


def _is_word_char(ch: str) -> bool:
    """Letters, marks, digits and invisible format characters, which plain drops. Everything else separates words."""
    category = unicodedata.category(ch)
    return category[0] in "LMN" or category == "Cf"


def _names_a_place(words: list[_Word], i: int) -> bool:
    """True if this word is a place word, or ends like a place name."""
    return _is_place_word(words, i) or _ends_like_a_place(words[i].key)


def _is_place_word(words: list[_Word], i: int) -> bool:
    """A place word, or a Tamil word that begins with one.

    A word from can_mean_have right after a word from not_a_place_after means having, as in "mere paas cash
    nahi hai" ("I have no cash"), so it does not count. Every other place word still counts.
    """
    key = words[i].key
    if key.startswith(PLACE_PREFIXES):
        return True
    if key not in PLACE_WORDS:
        return False
    after_possessive = i > 0 and words[i - 1].key in NOT_A_PLACE_AFTER
    return not (after_possessive and key in CAN_MEAN_HAVE)


def _ends_like_a_place(key: str) -> bool:
    """A long word that ends like a place name, such as Ramnagar, and is not a place word itself."""
    if len(key) <= 5 or key in PLACE_WORDS or key.startswith(PLACE_PREFIXES):
        return False
    return key.endswith(PLACE_ENDINGS)


def _is_ordinary(key: str) -> bool:
    """An ordinary word, or a unit. Latin and Hindi words match whole, Tamil words at the start."""
    return key in ORDINARY_WORDS or key.startswith(ORDINARY_PREFIXES) or key in UNIT_WORDS


def _is_unit(key: str) -> bool:
    """A unit that a time, a date or an amount sits next to. Tamil units match at the start of a word."""
    return key in UNIT_WORDS or key.startswith(UNIT_PREFIXES)


def _is_kept(words: list[_Word], i: int) -> bool:
    """Place words and ordinary words stay, and so do numbers that are a time, a date or an amount."""
    key = words[i].key
    if _is_place_word(words, i) or _is_ordinary(key):
        return True
    return _is_time_or_amount(words, i)


def _is_time_or_amount(words: list[_Word], i: int) -> bool:
    """A number next to a unit, such as "5 baje", or digits joined to a unit or ordinal, such as "5am" or "24th"."""
    key = words[i].key
    joined = JOINED_TIME.fullmatch(key)
    if joined is not None:
        suffix = joined.group(1)
        return _is_unit(suffix) or suffix in ORDINALS
    if NUMBER.fullmatch(key) is None:
        return False
    neighbours = [words[j].key for j in (i - 1, i + 1) if 0 <= j < len(words)]
    return any(_is_unit(neighbour) for neighbour in neighbours)


def _join_neighbours(words: list[_Word], hidden: list[int]) -> list[tuple[int, int]]:
    """Hidden words that follow each other become one span, so they are replaced by one label."""
    spans: list[tuple[int, int]] = []
    previous = -2
    for i in hidden:
        word = words[i]
        if i == previous + 1:
            spans[-1] = (spans[-1][0], word.end)
        else:
            spans.append((word.start, word.end))
        previous = i
    return spans


def _inside(word: _Word, spans: Sequence[tuple[int, int]]) -> bool:
    """True if the word lies wholly inside one of the spans."""
    return any(start <= word.start and word.end <= end for start, end in spans)
