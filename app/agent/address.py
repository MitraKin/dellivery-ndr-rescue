"""Reads an address from a customer message: house and street, landmark, pincode and city.

The reader never guesses. A part it can't read is left as None, and the customer is asked again.
Digits are turned into ASCII first, because the TMS needs ASCII digits. A message is cut into
clauses at commas, new lines and sentence ends, so that a day or a request is not read as address.
An introduction such as 'My new address is' is cut from the first clause of an address only.
"""

import re
from dataclasses import dataclass
from typing import NamedTuple

from app.agent.text import ascii_digits, has_words, plain
from app.agent.types import Ask


@dataclass(frozen=True)
class AddressParts:
    """The parts of an address we found. None means not found. rest holds the words that aren't address."""

    line1: str | None = None
    landmark: str | None = None
    pincode: str | None = None
    bad_pincode: str | None = None
    city: str | None = None
    rest: str = ""

    @property
    def found(self) -> bool:
        """True if any part was read, including a pincode that is not six digits."""
        return any((self.line1, self.landmark, self.pincode, self.bad_pincode, self.city))


class _Pincode(NamedTuple):
    """A number that may be the pincode, with its place in the text."""

    start: int
    end: int
    digits: str
    valid: bool


class _Clause(NamedTuple):
    """A piece of the message between two commas or sentence ends. sentence counts the sentences before it."""

    start: int
    end: int
    sentence: int


class _Span(NamedTuple):
    """The address in the message: where it starts and ends, and the clauses in it."""

    start: int
    end: int
    clauses: list[_Clause]


CITY_BY_PREFIX = {
    "110": "Delhi",
    "226": "Lucknow",
    "302": "Jaipur",
    "400": "Mumbai",
    "411": "Pune",
    "500": "Hyderabad",
    "560": "Bengaluru",
    "600": "Chennai",
    "641": "Coimbatore",
    "800": "Patna",
}

NUMBER = re.compile(r"(?<!\d)(\d{3} \d{3}|\d+)(?!\d)")
# The word for pincode, with an optional "is" or "hai" before the number. Searched only in the text before a number.
PINCODE_WORD = re.compile(
    r"(?<![a-z])(?:pincode|pin code|pinkod|pin|पिनकोड|पिन कोड|पिन|பின்கோடு|பின் கோடு|பின்)\W*(?:(?:is|hai)\W*)?$",
    re.IGNORECASE,
)
# A dot after these short forms does not end a sentence, so 'St. Marys Road' stays whole.
ABBREVIATIONS = frozenset(
    {"st", "dr", "no", "rd", "mr", "mrs", "ms", "shri", "smt", "ltd", "nr", "opp", "flr", "blk", "lt", "col"}
)
# An introduction ends at its last linking word: 'My new address is', 'Naya pata:', 'Please deliver to'.
LINKING_WORDS = frozenset(plain(word) for word in ("address", "pata", "पता", "पते", "is", "hai", "है", "as", "to", "at"))
TAMIL_ADDRESS = plain("முகவரி")  # compared at the start of a word, because Tamil words take endings
WORD = re.compile(r"[^\s:\-]+")
LANDMARK_AFTER_WORD = re.compile(
    r"\b(?:near|nearby|opposite|landmark(?:\s+(?:is|hai)\b)?)(?:\s*:\s*|\s+)(.+)$", re.IGNORECASE
)
LANDMARK_BEFORE_WORD = re.compile(r"^(.*?)\s*(?:ke paas|के पास|அருகில்)$", re.IGNORECASE)
# A house code: B-17 or c-402 with a dash, b17 without a space, or B 17 with a capital letter and a space.
# A letter after a word character or a slash is not a house code, so "Rs500" and "/v1/rto" are left out.
# "I" is left out of the spaced form, because "I 5 baje" is a time.
HOUSE_CODE = re.compile(r"(?<![\w/])(?:[A-Za-z]{1,2}-\d{1,4}|[A-Za-z]\d{1,4}|[A-HJ-Z]\s\d{1,4})(?!\d)")
TIME_WORDS = frozenset({"baje", "baad", "tak", "बजे", "बाद", "तक"})

# Customer requests that are never an address part. Compared at the start of each word, so Tamil endings match.
REQUEST_STEMS = (
    "cancel", "refund", "discount", "online", "pay", "wapas", "vapas", "return",
    "वापस", "कैंसिल", "रद्द", "ऑनलाइन", "छूट", "ரத்து", "தள்ளுபடி", "ஆன்லைன", "திருப்பி",
)  # fmt: skip
NO_ANSWER = frozenset(plain(text) for text in ("yes", "haan", "pata nahi", "I don't know", "पता नहीं", "தெரியாது"))

ADDRESS_STEMS = frozenset(
    {
        "flat", "house", "plot", "door", "makaan", "makan", "gali", "street", "road", "lane", "nagar",
        "colony", "sector", "floor", "building", "apartment", "society", "cross", "block", "tower", "wing",
        "villa", "residency", "room", "apt", "sadak", "mohalla",
        "मकान", "गली", "फ्लैट", "फ़्लैट", "प्लॉट", "हाउस", "रोड", "लेन", "बिल्डिंग", "सोसाइटी", "कॉलोनी",
        "सेक्टर", "नगर", "मंजिल", "इमारत", "ब्लॉक", "सड़क", "अपार्टमेंट", "मोहल्ला",
        "வீடு", "வீட்டு", "தெரு", "சாலை", "நகர்", "காலனி", "மாடி", "கட்டிடம்", "பிளாட்", "பிளாக்",
    }
)  # fmt: skip
ADDRESS_PHRASES = ("h no", "ghar no", "घर नंबर")


def read_address(text: str, asked_for: Ask | None = None) -> AddressParts:
    """Reads the address parts in text. Reads nothing without a pincode or a part we asked for."""
    ascii_text = _normalise(text)
    pincode = _find_pincode(ascii_text, asked_for)
    if pincode is None:
        return _read_without_pincode(text, ascii_text, asked_for)
    return _read_with_pincode(ascii_text, pincode)


def city_for(pincode: str) -> str | None:
    """The city for the first three digits of a pincode, for the ten cities in the data. Otherwise None."""
    return CITY_BY_PREFIX.get(pincode[:3])


def may_hold_address(text: str) -> bool:
    """For masking. True when unsure, so that the text is not sent to the AI."""
    ascii_text = ascii_digits(text)
    tokens = plain(ascii_text).split()
    words = {stem for stem in ADDRESS_STEMS if any(token.startswith(stem) for token in tokens)}
    words |= {phrase for phrase in ADDRESS_PHRASES if has_words(" ".join(tokens), [phrase])}
    if words and re.search(r"\d", ascii_text):
        return True
    if len(words) >= 2:
        return True
    return HOUSE_CODE.search(ascii_text) is not None


def _normalise(text: str) -> str:
    """Digits to ASCII, and a new line to a comma. Positions in the result are used for the rest of the message."""
    return re.sub(r"\s*\n\s*", ", ", ascii_digits(text))


def _find_pincode(text: str, asked_for: Ask | None) -> _Pincode | None:
    """A six-digit number always wins. Otherwise the last number that is suspicious, such as a wrong pincode."""
    valid: _Pincode | None = None
    suspicious: _Pincode | None = None
    for match in NUMBER.finditer(text):
        digits = match.group().replace(" ", "")
        if len(digits) == 6:
            valid = _Pincode(match.start(), match.end(), digits, valid=True)
        elif _is_suspicious(digits, text[: match.start()], asked_for):
            suspicious = _Pincode(match.start(), match.end(), digits, valid=False)
    return valid or suspicious


def _is_suspicious(digits: str, before: str, asked_for: Ask | None) -> bool:
    """A number of the wrong length: 5 or 7 digits, or 3 to 9 after a pincode word or when we asked.
    A phone number has 10 digits, so it is never suspicious."""
    if len(digits) in (5, 7):
        return True
    if 3 <= len(digits) <= 9:
        return asked_for is Ask.PINCODE or PINCODE_WORD.search(before) is not None
    return False


def _read_with_pincode(ascii_text: str, pincode: _Pincode) -> AddressParts:
    """Reads the address before the pincode, and keeps the rest of the message."""
    word = PINCODE_WORD.search(ascii_text[: pincode.start])
    limit = word.start() if word else pincode.start
    span = _read_span(ascii_text, limit)
    start, end = (span.start, span.end) if span is not None else (limit, limit)
    line1, landmark = _address_parts(ascii_text, span.clauses) if span is not None else (None, None)
    rest = _join(ascii_text[:start], ascii_text[end:limit], ascii_text[pincode.end :])
    if pincode.valid:
        return AddressParts(line1=line1, landmark=landmark, pincode=pincode.digits, rest=rest)
    return AddressParts(line1=line1, landmark=landmark, bad_pincode=pincode.digits, rest=rest)


def _read_without_pincode(text: str, ascii_text: str, asked_for: Ask | None) -> AddressParts:
    """Reads only the part we asked for. A request or a no-answer is never an address part."""
    if asked_for is None or _is_request_or_no_answer(ascii_text):
        return AddressParts(rest=text)
    if asked_for is Ask.LANDMARK:
        return _read_landmark(text, ascii_text)
    if asked_for is Ask.LINE1:
        return _read_line1(text, ascii_text)
    if asked_for is Ask.CITY:
        return _read_city(text, ascii_text)
    return AddressParts(rest=text)


def _read_line1(text: str, ascii_text: str) -> AddressParts:
    """We asked for the house and street. The landmark is read too, if the customer gave one."""
    span = _read_span(ascii_text, len(ascii_text))
    if span is None:
        return AddressParts(rest=text)
    line1, landmark = _address_parts(ascii_text, span.clauses)
    if line1 is None and landmark is None:
        return AddressParts(rest=text)
    rest = _join(ascii_text[: span.start], ascii_text[span.end :])
    return AddressParts(line1=line1, landmark=landmark, rest=rest)


def _read_landmark(text: str, ascii_text: str) -> AddressParts:
    """We asked for a landmark: take the clause with 'near', 'landmark' or 'ke paas', or else the whole reply."""
    clauses = _clauses(ascii_text)
    if clauses:
        first = _without_introduction(ascii_text, clauses[0])
        # 'SBI ATM hai' ends in a linking word but introduces nothing, so it is not cut away.
        if ascii_text[first.start : first.end].strip(" ."):
            clauses[0] = first
    for clause in clauses:
        name, remainder = _take_landmark(ascii_text[clause.start : clause.end].strip(" ,."))
        if name is not None:
            rest = _join(ascii_text[: clause.start], remainder, ascii_text[clause.end :])
            return AddressParts(landmark=name, rest=rest)
    whole = ascii_text[clauses[0].start if clauses else 0 :].strip(" ,.")
    if _short_enough(whole):
        return AddressParts(landmark=whole)
    return AddressParts(rest=text)


def _read_city(text: str, ascii_text: str) -> AddressParts:
    """We asked for the city: the reply is the city, when it is a short name and has no digits."""
    whole = ascii_text.strip(" ,.")
    if _short_enough(whole) and not re.search(r"\d", whole):
        return AddressParts(city=whole)
    return AddressParts(rest=text)


def _read_span(text: str, limit: int) -> _Span | None:
    """The address before limit. It starts at the first clause with a house number or a landmark, and ends at
    the end of the last sentence that has one. Sentences before it, and a day sentence after it, are left out."""
    clauses = _clauses(text[:limit])
    strong = [index for index, clause in enumerate(clauses) if _is_strong(text[clause.start : clause.end])]
    if not strong:
        return None
    first = _with_building_before(text, clauses, strong[0])
    last_sentence = clauses[strong[-1]].sentence
    picked = [clause for clause in clauses[first:] if clause.sentence <= last_sentence]
    picked[0] = _without_introduction(text, picked[0])
    return _Span(picked[0].start, picked[-1].end, picked)


def _with_building_before(text: str, clauses: list[_Clause], first: int) -> int:
    """Moves the start back over building names in the same sentence, such as 'Shanti Apartments, Flat 302'.
    A part without an address word, such as 'Parso subah aana', is left out."""
    while first > 0 and clauses[first - 1].sentence == clauses[first].sentence:
        previous = text[clauses[first - 1].start : clauses[first - 1].end]
        if not _has_address_word(previous):
            break
        first -= 1
    return first


def _has_address_word(piece: str) -> bool:
    """True if a word of the piece starts with an address word."""
    return any(token.startswith(stem) for token in plain(piece).split() for stem in ADDRESS_STEMS)


def _without_introduction(text: str, clause: _Clause) -> _Clause:
    """Starts a clause after its introduction. Only for the first clause of an address, because cutting a
    later one could lose part of the address. Words from a house number or 'near' onwards are never cut."""
    piece = text[clause.start : clause.end]
    found = (pattern.search(piece) for pattern in (re.compile(r"\d"), HOUSE_CODE, LANDMARK_AFTER_WORD))
    stop = min((match.start() for match in found if match), default=len(piece))
    words = list(WORD.finditer(piece))
    names = [plain(word.group()) for word in words]
    ends = [word.end() for index, word in enumerate(words) if word.end() <= stop and _is_linking(names, index)]
    if not ends:
        return clause
    return clause._replace(start=clause.end - len(piece[ends[-1] :].lstrip(" :-")))


def _is_linking(words: list[str], index: int) -> bool:
    """True if this word can end an introduction. 'Next to' and 'At Post' are parts of an address."""
    word = words[index]
    if word == "to" and index > 0 and words[index - 1] in ("next", "close"):
        return False
    if word == "at" and words[index + 1 : index + 2] == ["post"]:
        return False
    return word in LINKING_WORDS or word.startswith(TAMIL_ADDRESS)


def _address_parts(text: str, clauses: list[_Clause]) -> tuple[str | None, str | None]:
    """Splits the address clauses into line1 and landmark. The landmark's clause is taken out of line1."""
    landmark: str | None = None
    kept: list[str] = []
    for clause in clauses:
        name, remainder = _take_landmark(text[clause.start : clause.end].strip(" ,."))
        landmark = landmark or name
        kept.append(remainder)
    return _clean_line1(", ".join(part for part in kept if part)), landmark


def _take_landmark(piece: str) -> tuple[str | None, str]:
    """Splits a landmark off a piece of text. Returns the landmark, or None, and the words that remain."""
    match = LANDMARK_AFTER_WORD.search(piece)
    if match is not None:
        name, before = match.group(1), piece[: match.start()]
    else:
        match = LANDMARK_BEFORE_WORD.match(piece)
        if match is None:
            return None, piece
        name, before = match.group(1), ""
    name = name.strip(" .")
    remainder = before.strip(" ,.")
    if not name or not _short_enough(name):
        return None, remainder
    return name, remainder


def _clauses(text: str) -> list[_Clause]:
    """Cuts text at commas and sentence ends. Each clause knows which sentence it belongs to."""
    cuts: list[tuple[int, bool]] = []
    for index, char in enumerate(text):
        if char == ",":
            cuts.append((index, False))
        elif _ends_sentence(text, index):
            cuts.append((index, True))
    clauses: list[_Clause] = []
    start = sentence = 0
    for index, new_sentence in [*cuts, (len(text), False)]:
        if text[start:index].strip():
            clauses.append(_Clause(start, index, sentence))
        if new_sentence:
            sentence += 1
        start = index + 1
    return clauses


def _ends_sentence(text: str, index: int) -> bool:
    """A full stop ends a sentence, except after a single letter or a short form such as 'St.' or 'No.'."""
    char = text[index]
    if char in "।!?":
        return True
    if char != ".":
        return False
    word = re.search(r"[A-Za-z]+$", text[:index])
    if word is None:
        return True
    return len(word.group()) > 1 and word.group().lower() not in ABBREVIATIONS


def _is_strong(piece: str) -> bool:
    """A house number or a landmark marks the start of an address. Words such as 'house' alone do not,
    because 'House no is missing' is not an address."""
    stripped = piece.strip()
    if any(token in TIME_WORDS for token in plain(stripped).split()):
        return False
    if LANDMARK_AFTER_WORD.search(stripped) or LANDMARK_BEFORE_WORD.match(stripped):
        return True
    return re.search(r"\d", stripped) is not None


def _is_request_or_no_answer(ascii_text: str) -> bool:
    """A clear request, or a reply that gives no answer. Only checked when the message has no pincode."""
    tokens = plain(ascii_text).split()
    if any(token.startswith(stem) for token in tokens for stem in REQUEST_STEMS):
        return True
    return plain(ascii_text.strip(" .!?")) in NO_ANSWER


def _short_enough(text: str) -> bool:
    """A landmark or city is a few words, never a question."""
    return "?" not in text and len(text.split()) <= 6


def _clean_line1(text: str) -> str | None:
    """Tidies the house and street. The TMS refuses a line shorter than 5 characters, and needs a digit."""
    cleaned = ", ".join(part.strip(" .") for part in text.split(",") if part.strip(" ."))
    if len(cleaned) >= 5 and re.search(r"\d", cleaned):
        return cleaned
    return None


def _join(*parts: str) -> str:
    """Joins the words of the message that are left, with single spaces."""
    return " ".join(cleaned for cleaned in (part.strip(" ,.") for part in parts) if cleaned)
