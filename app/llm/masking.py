"""Removes personal details before any text goes to the AI. If unsure, the text is refused."""

from dataclasses import dataclass


@dataclass(frozen=True)
class KnownDetails:
    """The personal details we already hold for this customer, to be removed from their text."""

    name: str
    phone: str
    address_line1: str | None


@dataclass(frozen=True)
class MaskedText:
    """Text that has been checked and is safe to send to the AI. Only mask() makes one."""

    text: str


def mask(text: str, known: KnownDetails) -> MaskedText | None:
    """Return the masked text, or None if it is not safe to send."""
    raise NotImplementedError
