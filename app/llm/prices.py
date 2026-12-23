"""What a call to the AI costs, in rupees."""

from decimal import Decimal

# Dollars per million tokens, in and out.
_DOLLARS_PER_MILLION: dict[str, tuple[Decimal, Decimal]] = {
    # $0.10 in, $0.50 out: commandcode.ai/models/claude-haiku-5-5, read on 23 Dec 2026.
    "claude-haiku-5-5": (Decimal("0.10"), Decimal("0.50")),
}
# RBI reference rate for 22 Dec 2026, from msei.in.
_RUPEES_PER_DOLLAR = Decimal("92.6505")
_MILLION = Decimal("1000000")


class UnknownModel(Exception):
    """We have no price for this model."""


def cost_in_rupees(model: str, input_tokens: int, output_tokens: int) -> Decimal:
    """The cost of these tokens, not rounded. UnknownModel if we have no price, because we never guess one."""
    if model not in _DOLLARS_PER_MILLION:
        raise UnknownModel(f"No price for the model {model}")
    price_in, price_out = _DOLLARS_PER_MILLION[model]
    dollars = (input_tokens * price_in + output_tokens * price_out) / _MILLION
    return dollars * _RUPEES_PER_DOLLAR
