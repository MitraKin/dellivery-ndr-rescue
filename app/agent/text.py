"""Text helpers shared by the readers, the address reader and masking.

They work for Roman, Devanagari and Tamil script, and for digits in any script.
Python's \\b and \\w don't see Hindi and Tamil vowel signs as letters, so compare words with has_words.
"""

import unicodedata
from collections.abc import Iterable


def ascii_digits(text: str) -> str:
    """Turn decimal digits of any script into ASCII digits. Changes nothing else."""
    return "".join(str(unicodedata.decimal(ch)) if unicodedata.category(ch) == "Nd" else ch for ch in text)


def plain(text: str) -> str:
    """Clean text for comparing words.

    Applies Unicode NFC, ascii_digits and casefold. Drops invisible format characters. Turns everything
    except letters, digits and combining marks into spaces, then removes the extra spaces.
    """
    text = ascii_digits(unicodedata.normalize("NFC", text)).casefold()
    kept = []
    for ch in text:
        category = unicodedata.category(ch)
        if category == "Cf":
            continue
        kept.append(ch if category[0] in "LM" or category == "Nd" else " ")
    return " ".join("".join(kept).split())


def has_words(plain_text: str, words: Iterable[str]) -> bool:
    """True if any of these words, or phrases, appears in plain_text as whole words.

    plain_text must already be cleaned with plain. Each word is cleaned here. A word that is empty
    after cleaning is skipped, so it can never match.
    """
    padded = f" {plain_text} "
    for word in words:
        cleaned = plain(word)
        if cleaned and f" {cleaned} " in padded:
            return True
    return False
