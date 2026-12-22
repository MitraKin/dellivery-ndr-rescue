"""Every sentence the customer can read. Templates are in app/agent/templates/, one TOML file per language."""

from enum import StrEnum

from app.agent.types import Language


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


def render(language: Language, key: ReplyKey, **values: object) -> str:
    """The text of one reply in one language, with its fields filled in. KeyError if a field is missing."""
    raise NotImplementedError
