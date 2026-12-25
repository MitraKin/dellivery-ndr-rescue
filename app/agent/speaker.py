"""Writes what the bot says."""

from collections.abc import Sequence
from datetime import datetime

from sqlalchemy.orm import Session

from app.agent.chats import BOT
from app.agent.decide import Reply
from app.agent.readers import last_day
from app.agent.types import Language
from app.brands import Brands
from app.db.models import Conversation, Message


class Speaker:
    """The only code that writes a bot message. Every sentence comes from a template."""

    def __init__(self, desk_contact: str, brands: Brands) -> None:
        self._desk_contact = desk_contact
        self._brands = brands

    def say(
        self,
        s: Session,
        conv: Conversation,
        *,
        brand: str,
        language: Language,
        reply_to: int | None,
        replies: Sequence[Reply],
        now: datetime,
    ) -> str | None:
        """Save one bot message: the replies in one language, joined by new lines. None if there are none.

        Must run inside the transaction that checked the opt-outs and who is in control.
        """
        if not replies:
            return None
        base: dict[str, object] = {
            "brand": brand,
            "desk_contact": self._desk_contact,
            "last_day": last_day(now),
        }
        wording = self._brands.get(brand)
        texts = [wording.render(language, reply.key, **(base | reply.values)) for reply in replies]
        text = "\n".join(texts)
        s.add(
            Message(
                conversation_id=conv.id,
                sender=BOT,
                text=text,
                template=",".join(reply.key.value for reply in replies),
                reply_to=reply_to,
                created_at=now,
            )
        )
        return text
