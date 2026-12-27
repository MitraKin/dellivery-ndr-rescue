"""The rules of the conversation: what to say and what to save, given the state and the reading.

No database, TMS or AI is used here. The engine does those things around it. Every rule is a plain
function of its inputs, so each one can be tested alone. Nothing here changes the state it is given.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime

from app.agent.address import AddressParts, city_for
from app.agent.readers import DayProblem, Signal, check_day, last_day, resolve_day
from app.agent.replies import ReplyKey
from app.agent.types import ALL_ALLOWED, Allowed, Ask, Outcome, RescueRequest, State, Step
from app.clock import IST
from app.llm.schemas import Intent, Understanding
from app.tms.writes import Slot, WriteAction, WriteStatus


@dataclass(frozen=True)
class Reading:
    """Everything we understood from one customer message, from our own readers and from the AI."""

    signal: Signal | None = None
    days: frozenset[date] = frozenset()
    slots: frozenset[Slot] = frozenset()
    address: AddressParts = field(default_factory=AddressParts)
    # None means we couldn't check the pincode.
    pincode_ok: bool | None = None
    address_unclear: bool = False
    understanding: Understanding | None = None


@dataclass(frozen=True)
class Reply:
    """One sentence to send: its key and the values to fill in."""

    key: ReplyKey
    values: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class SaveResult:
    """What the TMS said about one write, after the write queue has checked it."""

    action: WriteAction
    status: WriteStatus
    error_code: str | None = None


@dataclass(frozen=True)
class Decision:
    """What happens next: the new state, the sentences to send, the writes to save and the desk reason."""

    state: State
    replies: tuple[Reply, ...] = ()
    saves: tuple[WriteAction, ...] = ()
    desk_reason: str | None = None


@dataclass(frozen=True)
class _Merged:
    """The request after one reading, and what must happen before any question is asked."""

    request: RescueRequest
    # A pincode we must ask again for, with its reply.
    problem: Reply | None = None
    # Two days that could both be meant. Empty when the day is clear.
    ambiguous: tuple[date, ...] = ()


# Intents that ask for a change to the delivery. They cancel a return, and go to the desk after one.
_CHANGE_INTENTS = frozenset({Intent.RESCHEDULE, Intent.CHANGE_ADDRESS, Intent.PAY_ONLINE})
_REQUEST_INTENTS = _CHANGE_INTENTS | {Intent.REFUSE_ORDER}
# Messages that are answered with one sentence and then the next question.
_STEERS = {
    Intent.OFF_TOPIC: ReplyKey.OFF_TOPIC,
    Intent.DELIVERY_QUESTION: ReplyKey.DELIVERY_QUESTION,
    Intent.THANKS: ReplyKey.THANKS,
    Intent.DISCOUNT_OR_REFUND: ReplyKey.NO_DISCOUNT,
}
_REASON_KEYS = {
    DayProblem.SUNDAY: ReplyKey.REASON_SUNDAY,
    DayProblem.TOO_FAR: ReplyKey.REASON_TOO_FAR,
    DayProblem.SLOT_OVER: ReplyKey.REASON_SLOT_OVER,
}
_ASK_ADDRESS = {
    Ask.LINE1: ReplyKey.ASK_LINE1,
    Ask.LANDMARK: ReplyKey.ASK_LANDMARK,
    Ask.PINCODE: ReplyKey.ASK_PINCODE,
    Ask.CITY: ReplyKey.ASK_CITY,
}
_UNFINISHED = (WriteStatus.PENDING, WriteStatus.SENT)
# The TMS codes for refusals the customer can fix. Other refusals go to the desk.
_SLOT_CODES = frozenset({"BAD_DATE", "BAD_SLOT"})
_PINCODE_CODES = frozenset({"BAD_PINCODE", "NOT_SERVICEABLE"})
_BAD_ADDRESS_CODE = "BAD_ADDRESS"
_OPTED_OUT_CODE = "OPTED_OUT"
_ENDS = {WriteAction.REATTEMPT: Outcome.BOOKED, WriteAction.RTO: Outcome.RETURNED}
# The address parts we ask for one at a time. A reply that gives none of them twice goes to the desk.
_ADDRESS_PARTS = frozenset({Ask.LINE1, Ask.LANDMARK, Ask.PINCODE, Ask.CITY})
_NO_ANSWER_REASON = "address question not answered twice in a row"


def _edit(req: RescueRequest, **changes: object) -> RescueRequest:
    """A copy of the request with some parts changed. It is a pydantic model, so dataclasses.replace can't copy it."""
    return req.model_copy(update=changes)


def decide(state: State, reading: Reading, now: datetime, allowed: Allowed = ALL_ALLOWED) -> Decision:
    """The reply and the writes for one customer message, checking the rules in the order of the plan."""
    settled = _settled(state, reading)
    if settled is not None:
        return settled
    if state.step is Step.CLOSED:
        if state.outcome not in _REOPENS:
            return _after_end(state, reading)
        state = _reopen(state)
    if _intent(reading) is Intent.ABUSE:
        return _abuse(state)
    refused = _not_allowed(reading, allowed)
    if refused is not None:
        return _to_desk(state, f"{refused} is not allowed for this brand")
    if not _understood(reading):
        return _unclear(state, now, allowed)
    return _act(state, reading, now)


def report(state: State, results: Sequence[SaveResult], *, payment_link: str | None, now: datetime) -> Decision:
    """What the customer hears once the TMS has answered each write, in order, and the next question."""
    req = state.request
    replies: list[Reply] = []
    for result in results:
        if result.status in _UNFINISHED:
            return Decision(state, (Reply(ReplyKey.STILL_SAVING),))
        if result.status is WriteStatus.REJECTED and result.error_code == _OPTED_OUT_CODE:
            return Decision(replace(state, step=Step.OPTED_OUT))
        if result.status is WriteStatus.CONFIRMED:
            req, reply = _saved(req, result.action, payment_link)
            replies.append(reply)
            if result.action in _ENDS:
                return _ended(state, req, replies, result.action)
        elif _fixable(result):
            req, fix_reply = _refused_fix(req, result)
            if fix_reply is not None:
                replies.append(fix_reply)
            if result.error_code in _PINCODE_CODES:
                return Decision(
                    replace(state, request=req, step=Step.COLLECTING, asked_for=Ask.PINCODE, unclear_count=0),
                    tuple(replies),
                )
        else:
            return _to_desk_after(state, req, replies, result)
    req, more, asked, step = _next(req, now)
    return Decision(
        replace(state, request=req, asked_for=asked, step=step, unclear_count=0),
        (*replies, *more),
    )


def remind(state: State, now: datetime, allowed: Allowed = ALL_ALLOWED) -> Decision:
    """What the one reminder to a silent customer says. They have said nothing new, so nothing is saved."""
    if state.step is Step.WAITING:
        lead: tuple[Reply, ...] = (_choices(allowed),)
    elif state.step is Step.COLLECTING:
        # No question is open after a "no", and we don't ask again for a yes to what they refused.
        lead = (Reply(ReplyKey.ASK_CHANGE),) if state.asked_for is None else _next(state.request, now)[1]
    elif state.step is Step.CONFIRMING:
        # Time has passed, so the state takes the request we are about to repeat. A yes is to that one.
        req, lead, asked, step = _next(state.request, now)
        state = replace(state, request=req, asked_for=asked, step=step)
    else:
        return Decision(state)
    return Decision(state, (Reply(ReplyKey.REMINDER), *lead))


# Rules that come before any reading is looked at.


def _settled(state: State, reading: Reading) -> Decision | None:
    """The steps where the customer gets no new question: opted out, with the desk, saving, or silenced."""
    if state.step is Step.OPTED_OUT:
        return Decision(state)
    if state.step is Step.WITH_DESK:
        if state.desk_replied:
            return Decision(state)
        return Decision(replace(state, desk_replied=True), (Reply(ReplyKey.DESK_HAS_IT),))
    if state.step is Step.SAVING:
        return Decision(state, (Reply(ReplyKey.STILL_SAVING),))
    if state.outcome is Outcome.STOPPED_REPLYING:
        return Decision(state)
    if state.step is Step.CLOSED and state.outcome is Outcome.ABUSE and _intent(reading) is Intent.ABUSE:
        return Decision(replace(state, outcome=Outcome.STOPPED_REPLYING), (Reply(ReplyKey.ABUSE_FINAL),))
    return None


def _after_end(state: State, reading: Reading) -> Decision:
    """A closed chat: the desk for a change or a no, thanks for a yes, and nothing else is done."""
    if _is_change_after_end(reading):
        return _to_desk(state, "change asked after the end")
    if _is_yes(reading) or _intent(reading) is Intent.THANKS:
        return Decision(state, (Reply(ReplyKey.THANKS),))
    return Decision(state, (Reply(ReplyKey.ALREADY_ARRANGED),))


def _is_change_after_end(reading: Reading) -> bool:
    """A request to change the delivery. An address never goes to the AI, so we read it ourselves.

    Without the AI, a day or slot from our own reader counts too. With the AI, a day that only
    answers a question, such as "kal aayega na?", is not a change.
    """
    intent = _intent(reading)
    if intent in _REQUEST_INTENTS or _is_no(reading):
        return True
    if reading.address.found or reading.address_unclear:
        return True
    return reading.understanding is None and bool(reading.days or reading.slots)


_REOPENS = (Outcome.ABUSE, Outcome.CLOSED_BY_DESK)


def _reopen(state: State) -> State:
    """A message after abuse, or after the desk closed the chat, starts it again with an empty request."""
    return replace(state, step=Step.WAITING, request=RescueRequest(), asked_for=None, outcome=None)


def _abuse(state: State) -> Decision:
    """Abuse closes the chat politely, with our contact. A second abusive message in a row ends our replies."""
    closed = replace(state, step=Step.CLOSED, outcome=Outcome.ABUSE, asked_for=None)
    return Decision(closed, (Reply(ReplyKey.ABUSE),))


def _understood(reading: Reading) -> bool:
    """True if the AI or our own readers found anything in the message."""
    intent = _intent(reading)
    return bool(
        _is_yes(reading)
        or _is_no(reading)
        or intent not in (None, Intent.UNCLEAR)
        or reading.days
        or reading.slots
        or reading.address.found
        or reading.address_unclear
    )


def _unclear(state: State, now: datetime, allowed: Allowed) -> Decision:
    """Nothing understood. One reply that we did not follow; the second one in a row goes to the desk."""
    if state.unclear_count >= 1:
        return _to_desk(state, "two unclear replies in a row")
    state = replace(state, unclear_count=state.unclear_count + 1)
    if state.step is Step.WAITING:
        return Decision(state, (Reply(ReplyKey.UNCLEAR), _choices(allowed)))
    req, more, asked, step = _next(state.request, now)
    return Decision(
        replace(state, request=req, asked_for=asked, step=step),
        (Reply(ReplyKey.UNCLEAR), *more),
    )


def _to_desk(state: State, reason: str) -> Decision:
    """Hand the chat to the desk. The reason goes into the timeline, so it never holds customer text."""
    handed = replace(state, step=Step.WITH_DESK, desk_replied=False)
    return Decision(handed, (Reply(ReplyKey.TO_DESK),), desk_reason=reason)


# What a brand limits.


def _not_allowed(reading: Reading, allowed: Allowed) -> str | None:
    """The name of what the customer asks for and the brand doesn't allow, or None.

    An address our readers could not make out counts too, or we would go on to ask for it.
    """
    intent = _intent(reading)
    address = intent is Intent.CHANGE_ADDRESS or reading.address.found or reading.address_unclear
    if address and not allowed.address_change:
        return "address change"
    if intent is Intent.PAY_ONLINE and not allowed.online_payment:
        return "online payment"
    if intent is Intent.REFUSE_ORDER and not allowed.returns:
        return "return"
    return None


def _choices(allowed: Allowed) -> Reply:
    """What the customer can do. A brand with a limit only gets asked for a day, so nothing else is offered."""
    return Reply(ReplyKey.WHAT_I_CAN_DO if allowed == ALL_ALLOWED else ReplyKey.ASK_DAY_AND_SLOT)


# Acting on a message that was understood.


def _act(state: State, reading: Reading, now: datetime) -> Decision:
    """Adds what the customer said to the request, then saves it on a yes or asks the next question."""
    intent = _intent(reading)
    if intent in _STEERS:
        return _steer(state, reading, now)
    refused = _Merged(RescueRequest(return_order=True))
    merged = refused if intent is Intent.REFUSE_ORDER else _merge(state, reading, now)
    if merged.problem is not None:
        problem_state = replace(
            state, request=merged.request, step=Step.COLLECTING, asked_for=Ask.PINCODE, unclear_count=0
        )
        return Decision(problem_state, (merged.problem,))
    if merged.ambiguous:
        return _ask_which_day(state, merged, now)
    req = merged.request
    if state.step is Step.CONFIRMING and req == state.request:
        if _is_yes(reading) and not _day_moved(req, now):
            saved = _save(state, req)
            if saved is not None:
                return saved
        if _is_no(reading):
            return _no(state, req, now)
    decision = _continue(replace(state, request=req), now)
    if state.asked_for in _ADDRESS_PARTS and req == state.request:
        return _unanswered(state, decision)
    return decision


def _unanswered(state: State, decision: Decision) -> Decision:
    """We asked for a part of the address and the message gave nothing new.

    The first time we ask again. The second time in a row goes to the desk.
    The count is unclear_count, the same one _unclear uses, so both kinds of stuck reply add up.
    """
    if state.unclear_count >= 1:
        return _to_desk(state, _NO_ANSWER_REASON)
    return replace(decision, state=replace(decision.state, unclear_count=1))


def _steer(state: State, reading: Reading, now: datetime) -> Decision:
    """Thanks, off topic, a delivery question or a discount. The day and slot in the message are still kept.

    Nothing is saved here: a steer is never a yes. An unclear day is asked about first (rule 10).
    """
    intent = _intent(reading)
    merged = _merge_schedule(state, reading, now)
    if merged.ambiguous:
        return _ask_which_day(state, merged, now)
    if intent is Intent.DISCOUNT_OR_REFUND and state.step is not Step.CONFIRMING and merged.request == state.request:
        return Decision(replace(state, unclear_count=0), (Reply(ReplyKey.NO_DISCOUNT), Reply(ReplyKey.WHICH_ONE)))
    kept = replace(state, request=merged.request)
    return _continue(kept, now, (Reply(_STEERS[intent]),))


def _no(state: State, req: RescueRequest, now: datetime) -> Decision:
    """A no to the repeated request. A return is dropped, and we ask for a day again."""
    if req.return_order:
        return _continue(replace(state, request=RescueRequest()), now)
    asking = replace(state, step=Step.COLLECTING, asked_for=None, unclear_count=0)
    return Decision(asking, (Reply(ReplyKey.ASK_CHANGE),))


def _save(state: State, req: RescueRequest) -> Decision | None:
    """A yes to exactly what was repeated: save it, in order, and wait for the TMS."""
    saves = _saves(req)
    if not saves:
        return None
    saving = replace(state, request=req, step=Step.SAVING, asked_for=None, unclear_count=0)
    return Decision(saving, saves=saves)


def _ask_which_day(state: State, merged: _Merged, now: datetime) -> Decision:
    """The day is unclear. Ask which of two days is meant, or the day in general if there are more."""
    days = merged.ambiguous
    if len(days) == 2:
        reply = Reply(ReplyKey.ASK_WHICH_DAY, {"date_1": days[0], "date_2": days[1]})
    else:
        reply = Reply(ReplyKey.ASK_DAY, {"last_day": last_day(now)})
    asking = replace(state, request=merged.request, step=Step.COLLECTING, asked_for=Ask.DAY, unclear_count=0)
    return Decision(asking, (reply,))


def _continue(state: State, now: datetime, lead: tuple[Reply, ...] = ()) -> Decision:
    """Moves on from the state's request: the next question, or the repeat that asks for a yes."""
    req, replies, asked, step = _next(state.request, now)
    moved = replace(state, request=req, asked_for=asked, step=step, unclear_count=0)
    return Decision(moved, (*lead, *replies))


# Adding a reading to the request.


def _merge(state: State, reading: Reading, now: datetime) -> _Merged:
    """Adds the day, slot and address we were given. A new day, address or payment cancels a return."""
    intent = _intent(reading)
    scheduled = _merge_schedule(state, reading, now)
    req, problem = _merge_address(scheduled.request, reading, intent)
    if intent is Intent.PAY_ONLINE:
        req = _edit(req, prepaid=True)
    req = _cancel_return(state.request, req, intent)
    return _Merged(req, problem, scheduled.ambiguous)


def _merge_schedule(state: State, reading: Reading, now: datetime) -> _Merged:
    """Adds the day and slot we were given. An unclear day is left empty and reported as ambiguous."""
    req, ambiguous = _merge_day(state.request, reading, now)
    req = _merge_slot(req, reading)
    req = _cancel_return(state.request, req, _intent(reading))
    return _Merged(req, ambiguous=ambiguous)


def _cancel_return(before: RescueRequest, after: RescueRequest, intent: Intent | None) -> RescueRequest:
    """A return is cancelled by a change of day, address or payment, or by asking for one."""
    if before.return_order and (intent in _CHANGE_INTENTS or after != before):
        return _edit(after, return_order=False)
    return after


def _merge_day(req: RescueRequest, reading: Reading, now: datetime) -> tuple[RescueRequest, tuple[date, ...]]:
    """The AI's day, or ours when the AI gave none. Two candidate days make the day unclear."""
    ours = reading.days
    ai_day = _ai_day(reading, now)
    if ai_day is None:
        if len(ours) == 1 and (reading.understanding is None or _is_yes(reading)):
            return _edit(req, day=next(iter(ours))), ()
        if reading.understanding is None and len(ours) > 1:
            return _edit(req, day=None), tuple(sorted(ours))
        return req, ()
    if len(ours) == 1 and ai_day not in ours:
        return _edit(req, day=None), tuple(sorted({ai_day, *ours}))
    return _edit(req, day=ai_day), ()


def _merge_slot(req: RescueRequest, reading: Reading) -> RescueRequest:
    """The AI's slot, or ours when the AI gave none. If both name a slot and they differ, the slot is left empty."""
    ai_slot = reading.understanding.slot if reading.understanding else None
    our_slot = next(iter(reading.slots)) if len(reading.slots) == 1 else None
    if ai_slot is not None and our_slot is not None and ai_slot != our_slot:
        return _edit(req, slot=None)
    chosen = ai_slot or our_slot
    if chosen is None:
        return req
    return _edit(req, slot=chosen)


def _merge_address(req: RescueRequest, reading: Reading, intent: Intent | None) -> tuple[RescueRequest, Reply | None]:
    """Adds the parts we read. A bad pincode is asked again; a pincode we don't serve is dropped."""
    parts = reading.address
    says_wrong = not parts.found and (intent is Intent.CHANGE_ADDRESS or reading.address_unclear)
    if not parts.found and not says_wrong:
        return req, None
    req = _edit(req, address_wanted=True)
    if says_wrong and _missing_address(req) is None:
        req = _edit(req, line1=None, landmark=None, city=None, pincode=None)
    req = _edit(
        req, line1=parts.line1 or req.line1, landmark=parts.landmark or req.landmark, city=parts.city or req.city
    )
    if parts.bad_pincode:
        cleared = _edit(req, pincode=None, city=None)
        return cleared, Reply(ReplyKey.PINCODE_LENGTH, {"pincode": parts.bad_pincode})
    if parts.pincode and reading.pincode_ok is False:
        cleared = _edit(req, pincode=None, city=None)
        return cleared, Reply(ReplyKey.PINCODE_NOT_SERVED, {"pincode": parts.pincode})
    if parts.pincode:
        # The city always follows the new pincode. Never keep the old one.
        req = _edit(req, pincode=parts.pincode, city=parts.city or city_for(parts.pincode))
    return req, None


# The next question, and the repeat that asks for a yes.


def _next(req: RescueRequest, now: datetime) -> tuple[RescueRequest, tuple[Reply, ...], Ask | None, Step]:
    """What to say next for this request, with the request as it should be from now on."""
    if req.return_order:
        return req, (Reply(ReplyKey.CONFIRM_RETURN), Reply(ReplyKey.CONFIRM_QUESTION)), None, Step.CONFIRMING
    missing = _missing_address(req) if req.address_wanted else None
    if missing is not None:
        return req, (Reply(_ASK_ADDRESS[missing]),), missing, Step.COLLECTING
    lead, req = _checked_day(req, now)
    if any(_ready(req)):
        return req, (*lead, *_repeat(req)), None, Step.CONFIRMING
    question, asked = _question(req, now)
    return req, (*lead, question), asked, Step.COLLECTING


def _checked_day(req: RescueRequest, now: datetime) -> tuple[tuple[Reply, ...], RescueRequest]:
    """Moves a day we cannot book to the nearest one we can, and says why."""
    if req.day is None:
        return (), req
    check = check_day(req.day, req.slot, now)
    if check.problem is None:
        return (), req
    replies = [Reply(_REASON_KEYS[check.problem], {"last_day": last_day(now)})]
    if req.slot is None:
        replies.append(Reply(ReplyKey.OFFER_DAY, {"date": check.day}))
    return tuple(replies), _edit(req, day=check.day)


def _question(req: RescueRequest, now: datetime) -> tuple[Reply, Ask]:
    """The one question for what is missing: the day, the slot, or both."""
    if req.day is None:
        key = ReplyKey.ASK_DAY_AND_SLOT if req.slot is None else ReplyKey.ASK_DAY
        return Reply(key, {"last_day": last_day(now)}), Ask.DAY
    return Reply(ReplyKey.ASK_SLOT, {"date": req.day}), Ask.SLOT


def _repeat(req: RescueRequest) -> tuple[Reply, ...]:
    """Repeats everything that can be saved, then asks for a yes."""
    address, prepaid, booking = _ready(req)
    replies: list[Reply] = []
    if address:
        values = {"line1": req.line1, "landmark": req.landmark, "city": req.city, "pincode": req.pincode}
        replies.append(Reply(ReplyKey.CONFIRM_ADDRESS, values))
    if prepaid:
        replies.append(Reply(ReplyKey.CONFIRM_PREPAID))
    if booking:
        replies.append(Reply(ReplyKey.CONFIRM_BOOKING, {"date": req.day, "slot": req.slot}))
    replies.append(Reply(ReplyKey.CONFIRM_QUESTION))
    return tuple(replies)


def _ready(req: RescueRequest) -> tuple[bool, bool, bool]:
    """Which parts can be saved now: a complete address, a switch to online payment, and a day with a slot."""
    address = req.address_wanted and _missing_address(req) is None
    return address, req.prepaid, req.day is not None and req.slot is not None


def _saves(req: RescueRequest) -> tuple[WriteAction, ...]:
    """The writes for a yes, in the order the TMS needs them: address, payment, then booking. A return is alone."""
    if req.return_order:
        return (WriteAction.RTO,)
    address, prepaid, booking = _ready(req)
    chosen = ((WriteAction.ADDRESS, address), (WriteAction.PREPAID, prepaid), (WriteAction.REATTEMPT, booking))
    return tuple(action for action, ready in chosen if ready)


def _missing_address(req: RescueRequest) -> Ask | None:
    """The first part of the address we still need, in the order we ask for them."""
    for ask, value in (
        (Ask.LINE1, req.line1),
        (Ask.LANDMARK, req.landmark),
        (Ask.PINCODE, req.pincode),
        (Ask.CITY, req.city),
    ):
        if value is None:
            return ask
    return None


def _day_moved(req: RescueRequest, now: datetime) -> bool:
    """True if the day can no longer be booked, because time has passed since the customer's day was read."""
    return req.day is not None and check_day(req.day, req.slot, now).problem is not None


# Results from the TMS.


def _saved(req: RescueRequest, action: WriteAction, payment_link: str | None) -> tuple[RescueRequest, Reply]:
    """What the customer hears for one confirmed write, and the request without that part."""
    if action is WriteAction.ADDRESS:
        cleared = _edit(req, address_wanted=False, line1=None, landmark=None, city=None, pincode=None)
        return cleared, Reply(ReplyKey.SAVED_ADDRESS)
    if action is WriteAction.PREPAID:
        if payment_link:
            return _edit(req, prepaid=False), Reply(ReplyKey.SAVED_PREPAID, {"link": payment_link})
        return _edit(req, prepaid=False), Reply(ReplyKey.SAVED_PREPAID_NO_LINK)
    if action is WriteAction.REATTEMPT:
        booked = Reply(ReplyKey.SAVED_BOOKING, {"date": req.day, "slot": req.slot})
        return _edit(req, day=None, slot=None), booked
    return RescueRequest(), Reply(ReplyKey.SAVED_RETURN)


def _fixable(result: SaveResult) -> bool:
    """True for a refusal the customer can put right by sending the detail again."""
    if result.status is not WriteStatus.REJECTED:
        return False
    if result.action is WriteAction.REATTEMPT:
        return result.error_code in _SLOT_CODES
    if result.action is WriteAction.ADDRESS:
        return result.error_code in _PINCODE_CODES or result.error_code == _BAD_ADDRESS_CODE
    return False


def _refused_fix(req: RescueRequest, result: SaveResult) -> tuple[RescueRequest, Reply | None]:
    """Clears the part the TMS refused, and says so where the customer needs to hear it."""
    if result.action is WriteAction.REATTEMPT:
        return _edit(req, day=None, slot=None), Reply(ReplyKey.SLOT_REFUSED)
    if result.error_code == _BAD_ADDRESS_CODE:
        return _edit(req, line1=None), None
    refused = Reply(ReplyKey.PINCODE_NOT_SERVED, {"pincode": req.pincode})
    return _edit(req, pincode=None, city=None), refused


def _ended(state: State, req: RescueRequest, replies: list[Reply], action: WriteAction) -> Decision:
    """A confirmed booking or return closes the chat."""
    closed = replace(state, request=req, step=Step.CLOSED, outcome=_ENDS[action], asked_for=None, unclear_count=0)
    return Decision(closed, tuple(replies))


def _to_desk_after(state: State, req: RescueRequest, replies: list[Reply], result: SaveResult) -> Decision:
    """A refusal or result we cannot fix ourselves. Say what was saved, then hand over."""
    replies.append(Reply(ReplyKey.TO_DESK))
    handed = replace(state, request=req, step=Step.WITH_DESK, desk_replied=False)
    reason = f"{result.action.value} not saved: {result.status.value}"
    return Decision(handed, tuple(replies), desk_reason=reason)


# Reading helpers.


def _intent(reading: Reading) -> Intent | None:
    """What the AI thinks the customer wants, or None if the AI did not answer."""
    return reading.understanding.intent if reading.understanding else None


def _is_yes(reading: Reading) -> bool:
    """A yes from our reader, or the AI's confirm."""
    return reading.signal is Signal.YES or _intent(reading) is Intent.CONFIRM


def _is_no(reading: Reading) -> bool:
    """A no from our reader, or the AI's deny."""
    return reading.signal is Signal.NO or _intent(reading) is Intent.DENY


def _ai_day(reading: Reading, now: datetime) -> date | None:
    """The day the AI named, worked out from today in India. None if it named no day."""
    understanding = reading.understanding
    if understanding is None:
        return None
    return resolve_day(understanding.day, understanding.day_of_month, now.astimezone(IST).date())
