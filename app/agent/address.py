"""Reads an address from a customer message: house and street, landmark, pincode and city."""

from dataclasses import dataclass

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


def read_address(text: str, asked_for: Ask | None = None) -> AddressParts:
    raise NotImplementedError


def city_for(pincode: str) -> str | None:
    raise NotImplementedError


def may_hold_address(text: str) -> bool:
    """For masking. True when unsure, so that the text is not sent to the AI."""
    raise NotImplementedError
