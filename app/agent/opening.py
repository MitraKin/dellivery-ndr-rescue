"""Opens a new chat for an NDR: its first state, its language and its first message."""

import secrets
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent.chats import BOT, CONTROL_BOT, CONVERSATION_CLOSED, CONVERSATION_STARTED
from app.agent.decide import Reply
from app.agent.optouts import is_opted_out, phone_hash
from app.agent.replies import ReplyKey
from app.agent.speaker import Speaker
from app.agent.types import Allowed, Ask, Language, Outcome, RescueRequest, Step
from app.brands import Brands
from app.db.models import Conversation, Ndr, TmsWrite
from app.security import SecretBox
from app.timeline import record
from app.tms.writes import WriteAction, WriteStatus

TAMIL_CITIES = frozenset({"Chennai", "Coimbatore"})
ARRANGEMENTS = (WriteAction.REATTEMPT.value, WriteAction.RTO.value)
OPENINGS = {
    "CUSTOMER_NOT_REACHABLE": ReplyKey.OPENING_NOT_REACHABLE,
    "ADDRESS_ISSUE": ReplyKey.OPENING_ADDRESS,
    "FUTURE_DELIVERY_REQUESTED": ReplyKey.OPENING_LATER,
    "CUSTOMER_REFUSED": ReplyKey.OPENING_REFUSED,
    "COD_NOT_READY": ReplyKey.OPENING_NO_CASH,
}


@dataclass(frozen=True)
class Started:
    """A new conversation: its public id, and the opening messages the bot sent (none if nothing was sent)."""

    public_id: str
    messages: list[str]


@dataclass(frozen=True)
class _Opening:
    """The first state of a new chat, and the first message if there is one."""

    step: Step
    outcome: Outcome | None
    key: ReplyKey | None
    asked: Ask | None


class Opener:
    """Opens chats. Works inside the caller's transaction, which must already hold the NDR's row lock."""

    def __init__(self, *, box: SecretBox, speaker: Speaker, brands: Brands) -> None:
        self._box = box
        self._speaker = speaker
        self._brands = brands

    def open_chat(self, s: Session, ndr_pk: int, account_id: int, is_open: bool, now: datetime) -> Started:
        """Replace the current chat, if any, and open a new one with its first message."""
        ndr = s.get(Ndr, ndr_pk)
        for old in s.scalars(
            select(Conversation).where(Conversation.ndr_pk == ndr_pk, Conversation.replaced_at.is_(None))
        ):
            old.replaced_at = now
        s.flush()
        opted_out = is_opted_out(s, account_id, phone_hash(self._box, ndr.customer_phone))
        closed = not opted_out and (not is_open or self._arranged(s, ndr_pk))
        brand = self._brands.get(ndr.brand)
        opening = _opening_for(ndr.reason_code, brand.allowed, opted_out=opted_out, closed=closed)
        language = brand.language(_first_language(ndr.preferred_language, ndr.city))
        conv = Conversation(
            public_id=secrets.token_urlsafe(24),
            ai_session_id=secrets.token_urlsafe(24),
            ndr_pk=ndr_pk,
            step=opening.step.value,
            language=language.value,
            control=CONTROL_BOT,
            request=RescueRequest().model_dump(mode="json"),
            asked_for=opening.asked.value if opening.asked else None,
            unclear_count=0,
            outcome=opening.outcome.value if opening.outcome else None,
            desk_replied=False,
            link_owed=False,
            shipment_read_at=now,
            started_at=now,
            closed_at=now if closed else None,
        )
        s.add(conv)
        s.flush()
        record(s, ndr_pk, CONVERSATION_STARTED, ndr.reason_code, BOT, now)
        if closed:
            record(s, ndr_pk, CONVERSATION_CLOSED, Outcome.ALREADY_ARRANGED.value, BOT, now)
        replies = (Reply(opening.key),) if opening.key else ()
        text = self._speaker.say(s, conv, brand=ndr.brand, language=language, reply_to=None, replies=replies, now=now)
        return Started(conv.public_id, [] if text is None else [text])

    def _arranged(self, s: Session, ndr_pk: int) -> bool:
        """True if a re-attempt or a return was asked for and has not been refused."""
        found = s.scalar(
            select(TmsWrite.id)
            .where(
                TmsWrite.ndr_pk == ndr_pk,
                TmsWrite.action.in_(ARRANGEMENTS),
                TmsWrite.status != WriteStatus.REJECTED.value,
            )
            .limit(1)
        )
        return found is not None


def _first_language(preferred: str | None, city: str | None) -> Language:
    """The customer's language if we speak it. Otherwise Tamil for Chennai and Coimbatore, English elsewhere."""
    for language in Language:
        if language.value == preferred:
            return language
    return Language.TA if city in TAMIL_CITIES else Language.EN


def _opening_for(reason: str, allowed: Allowed, *, opted_out: bool, closed: bool) -> _Opening:
    if opted_out:
        return _Opening(Step.OPTED_OUT, None, None, None)
    if closed:
        return _Opening(Step.CLOSED, Outcome.ALREADY_ARRANGED, ReplyKey.ALREADY_ARRANGED, None)
    offered = {
        "ADDRESS_ISSUE": allowed.address_change,
        "CUSTOMER_REFUSED": allowed.returns,
        "COD_NOT_READY": allowed.online_payment,
    }
    if not offered.get(reason, True):
        return _Opening(Step.WAITING, None, ReplyKey.OPENING_OTHER, None)
    asked = Ask.LINE1 if reason == "ADDRESS_ISSUE" else None
    return _Opening(Step.WAITING, None, OPENINGS.get(reason, ReplyKey.OPENING_OTHER), asked)
