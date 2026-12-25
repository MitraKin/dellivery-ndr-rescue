"""What every part that touches a chat needs: who is who, the timeline event names and the chat's own row."""

from sqlalchemy import update
from sqlalchemy.orm import Session

from app.agent.types import Ask, Outcome, RescueRequest, State, Step
from app.db.models import Conversation

CUSTOMER = "customer"
BOT = "bot"
CONTROL_BOT = "bot"
CONTROL_DESK = "desk"
# The sender of a message a person on the desk wrote.
DESK = "desk"

# Timeline events. The details hold intent, day, slot, date, outcome or a desk reason, never text.
CONVERSATION_STARTED = "CONVERSATION_STARTED"
MESSAGE_UNDERSTOOD = "MESSAGE_UNDERSTOOD"
CONFIRMATION_ASKED = "CONFIRMATION_ASKED"
CUSTOMER_CONFIRMED = "CUSTOMER_CONFIRMED"
HANDED_TO_DESK = "HANDED_TO_DESK"
CONVERSATION_CLOSED = "CONVERSATION_CLOSED"
CUSTOMER_OPTED_OUT = "CUSTOMER_OPTED_OUT"
REMINDER_SENT = "REMINDER_SENT"
TAKEN_OVER = "TAKEN_OVER"
HANDED_BACK = "HANDED_BACK"


def may_speak(conv: Conversation) -> bool:
    """False once a person has taken over, or a newer chat has replaced this one."""
    return conv.control == CONTROL_BOT and conv.replaced_at is None


def state_of(conv: Conversation) -> State:
    """Where the chat stands, as the rules see it."""
    return State(
        step=Step(conv.step),
        request=RescueRequest.model_validate(conv.request),
        asked_for=Ask(conv.asked_for) if conv.asked_for else None,
        unclear_count=conv.unclear_count,
        outcome=Outcome(conv.outcome) if conv.outcome else None,
        desk_replied=conv.desk_replied,
    )


def lock_chat(s: Session, conversation_id: int) -> None:
    """Lock the chat's row until the transaction ends. It must be the transaction's first statement."""
    s.execute(update(Conversation).where(Conversation.id == conversation_id).values(id=Conversation.id))
