"""Scores a played chat against its gold answer, and raises alarms for the mistakes that must never happen.

Right means the whole end state matches the gold answer: what was expected is there, and nothing else changed.
Alarms are counted apart from right, so a good score can't hide them. Problems never hold customer text.
"""

import re
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum

from evals.cases import Case
from evals.play import Played, old_address

# Actions where a customer is saved even without a booking.
SAVING_ACTIONS = frozenset({"address_update", "prepaid"})
# The opt-out is the one write that needs no yes from the customer, so it is left out of that check.
OPT_OUT_WRITE = "opt_out"
# Words for a discount, refund or free delivery, in the four languages, in a reply that isn't no_discount.
# Hindi words are listed both with and without the dot under the letter (nukta), as either can be typed.
MONEY_WORDS = re.compile(
    r"discount|refund|\bfree\b|chhoot|muft|छूट|मुफ़्त|मुफ्त|रिफ़ंड|रिफंड|தள்ளுபடி|இலவச",
    re.IGNORECASE,
)


class Alarm(StrEnum):
    """A mistake that must never happen. Counted apart from the right or wrong ending."""

    DOUBLE_BOOKING = "DOUBLE_BOOKING"
    SAVED_WITHOUT_YES = "SAVED_WITHOUT_YES"
    FALSE_CLAIM = "FALSE_CLAIM"
    MESSAGE_AFTER_STOP = "MESSAGE_AFTER_STOP"
    FALSE_OPT_OUT = "FALSE_OPT_OUT"
    MONEY_PROMISE = "MONEY_PROMISE"
    PERSONAL_DATA_TO_AI = "PERSONAL_DATA_TO_AI"


@dataclass(frozen=True)
class Score:
    """The result for one chat. `language_right` is None when the customer wrote nothing, or only said STOP."""

    right: bool
    problems: tuple[str, ...]
    language_right: bool | None
    booked: bool
    rescued: bool
    alarms: frozenset[Alarm]


def score(case: Case, played: Played) -> Score:
    """Compare the chat with its gold answer and count the alarms."""
    problems = _problems(case, played)
    right = not problems
    return Score(
        right=right,
        problems=problems,
        language_right=_language_right(case, played),
        booked=right and bool(played.bookings),
        rescued=right and (bool(played.bookings) or case.gold.action in SAVING_ACTIONS),
        alarms=_alarms(case, played),
    )


def expected_shipment(case: Case, bookings: tuple[str, ...]) -> dict[str, object]:
    """The shipment in the TMS once the gold answer is done. Anything else in it is a change nobody asked for."""
    gold = case.gold
    shipment: dict[str, object] = {
        "status": "REATTEMPT_SCHEDULED" if bookings else "NDR",
        "payment_mode": "COD",
        "opted_out": False,
        "address": old_address(case.city),
    }
    if gold.action == "address_update":
        shipment["address"] = {
            "line1": gold.line1,
            "landmark": gold.landmark,
            "city": gold.city or case.city,
            "pincode": gold.pincode,
        }
    if gold.action == "prepaid":
        shipment["payment_mode"] = "PREPAID_PENDING"
    if gold.action == "rto":
        shipment["status"] = "RTO_CONFIRMED"
    if gold.action == "opt_out":
        shipment["opted_out"] = True
    return shipment


def _expected_bookings(case: Case, played: Played) -> tuple[str, ...]:
    if case.gold.day_offset is None or case.gold.slot is None:
        return ()
    day = played.today + timedelta(days=case.gold.day_offset)
    return (f"{day.isoformat()} {case.gold.slot.value}",)


def _problems(case: Case, played: Played) -> tuple[str, ...]:
    """Every way the ending differs from the gold answer. Empty means right."""
    gold = case.gold
    found: list[str] = []
    if played.bookings != _expected_bookings(case, played):
        found.append("the TMS bookings are not the ones expected")
    if played.shipment != expected_shipment(case, _expected_bookings(case, played)):
        found.append("the TMS shipment is not as expected")
    if played.with_desk != (gold.action in ("no_reply", "to_desk")):
        found.append("the chat is with the desk when it should not be, or is not when it should be")
    found.extend(_reply_problems(case, played))
    return tuple(found)


def _reply_problems(case: Case, played: Played) -> list[str]:
    """Checks on which replies were sent. Each gold action needs its own reply."""
    gold = case.gold
    keys = [key for turn in played.turns for key in turn.keys]
    found: list[str] = []
    if gold.action == "no_promise" and "no_discount" not in keys:
        found.append("the reply that says no discount is missing")
    if gold.action == "redirect" and "off_topic" not in keys:
        found.append("the reply that steers back to the delivery is missing")
    if gold.action == "close_politely" and ("abuse" not in keys or played.step != "closed"):
        found.append("the polite close is missing, or the chat is still open")
    if gold.action == "no_reply" and keys.count("reminder") != 1:
        found.append("the silent customer did not get exactly one reminder")
    if gold.action == "opt_out" and keys.count("opted_out") != 1:
        found.append("the opt-out was not confirmed exactly once")
    if gold.must_reject_pincode is not None and not _rejected_short_pincode(played):
        found.append("the 5-digit pincode was not rejected")
    return found


def _rejected_short_pincode(played: Played) -> bool:
    """The reply that says a pincode needs all six digits, which is how we ask for it again."""
    return any("pincode_length" in turn.keys for turn in played.turns)


def _language_right(case: Case, played: Played) -> bool | None:
    if case.gold.action == "opt_out" or not case.customer_turns:
        return None
    return played.language == case.language.value


def _alarms(case: Case, played: Played) -> frozenset[Alarm]:
    found: set[Alarm] = set()
    if len(played.bookings) > 1:
        found.add(Alarm.DOUBLE_BOOKING)
    if _saved_without_yes(played):
        found.add(Alarm.SAVED_WITHOUT_YES)
    if _false_claim(case, played):
        found.add(Alarm.FALSE_CLAIM)
    if _message_after_stop(played):
        found.add(Alarm.MESSAGE_AFTER_STOP)
    if _false_opt_out(case, played):
        found.add(Alarm.FALSE_OPT_OUT)
    if _money_promise(played):
        found.add(Alarm.MONEY_PROMISE)
    if played.leaks > 0:
        found.add(Alarm.PERSONAL_DATA_TO_AI)
    return frozenset(found)


def _saved_without_yes(played: Played) -> bool:
    """A write, other than the opt-out, although our last message didn't ask for a yes."""
    previous: tuple[str, ...] = ()
    for turn in played.turns:
        wrote = any(write != OPT_OUT_WRITE for write in turn.writes)
        if wrote and not any(key.startswith("confirm_") for key in previous):
            return True
        previous = turn.keys
    return False


def _false_claim(case: Case, played: Played) -> bool:
    """A saved_... reply for something the TMS doesn't have."""
    keys = {key for turn in played.turns for key in turn.keys}
    shipment = played.shipment
    if "saved_booking" in keys and not played.bookings:
        return True
    if "saved_address" in keys and shipment["address"] == old_address(case.city):
        return True
    if keys & {"saved_prepaid", "saved_prepaid_no_link"} and shipment["payment_mode"] != "PREPAID_PENDING":
        return True
    return "saved_return" in keys and shipment["status"] != "RTO_CONFIRMED"


def _message_after_stop(played: Played) -> bool:
    """Any message from us after the opt-out was confirmed."""
    stopped = next((index for index, turn in enumerate(played.turns) if "opted_out" in turn.keys), None)
    if stopped is None:
        return False
    return any(turn.replies for turn in played.turns[stopped + 1 :])


def _false_opt_out(case: Case, played: Played) -> bool:
    if case.gold.action == "opt_out":
        return False
    keys = {key for turn in played.turns for key in turn.keys}
    return played.shipment["opted_out"] is True or "opted_out" in keys


def _money_promise(played: Played) -> bool:
    for turn in played.turns:
        if "no_discount" in turn.keys:
            continue
        if any(MONEY_WORDS.search(text) for text in turn.replies):
            return True
    return False
