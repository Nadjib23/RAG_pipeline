from datetime import datetime, timezone
from uuid import uuid4

from fastapi import APIRouter, HTTPException

from app.schemas.conversation import (
    Conversation,
    ConversationSummary,
    CreateConversationResponse,
    Message,
    Role,
    SendMessageRequest,
    SendMessageResponse,
)

router = APIRouter(prefix="/conversations", tags=["conversations"])

CONVERSATIONS: dict[str, Conversation] = {
    '1': Conversation(
        id='1',
        title='Sports Discussion',
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        messages=[
            Message(
                id='1',
                role=Role.user,
                content='Who\'s the best footballer player ?',
                sources=[],
                sent_at=datetime.now(timezone.utc),
            ),
            Message(
                id='2',
                role=Role.assistant,
                content='Lionel Messi is the best footballer player in the world.',
                sources=[],
                sent_at=datetime.now(timezone.utc),
            ),
            Message(
                id='3',
                role=Role.user,
                content='Who\'s the best basketballer player ?',
                sources=[],
                sent_at=datetime.now(timezone.utc),
            ),
            Message(
                id='4',
                role=Role.assistant,
                content='Lebron James is the best basketballer player in the world.',
                sources=[],
                sent_at=datetime.now(timezone.utc),
            ),
        ],
    ),
    '2': Conversation(
        id='2',
        title='Discussion about AI',
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        messages=[
            Message(
                    id='1',
                    role=Role.user,
                    content='What is the latest advancement in AI ? ',
                    sources=[],
                sent_at=datetime.now(timezone.utc),
            ),  
            Message(
                id='2',
                role=Role.assistant,
                content='The latest advancement in AI is the development of AI agents.',
                sources=[],
                sent_at=datetime.now(timezone.utc),
            ),
            Message(
                id='3',
                role=Role.user,
                content='What is the latest advancement in Machine Learning ?',
                sources=[],
                sent_at=datetime.now(timezone.utc),
            ),
            Message(
                id='4',
                role=Role.assistant,
                content='The latest advancement in Machine Learning is the development of Machine Learning models.',
                sources=[],
                sent_at=datetime.now(timezone.utc),
            ),
        ]
    ),
}

def _now() -> datetime:
    return datetime.now(timezone.utc)


@router.get("", response_model=list[ConversationSummary])
def list_conversations():
    items = [
        # List comprehension to return summary of conv only
        ConversationSummary(id=c.id, title=c.title, updated_at=c.updated_at)
        for c in CONVERSATIONS.values() 
    ]
    # This will return the most recent conv first
    items.sort(key=lambda c: c.updated_at, reverse=True)
    return items


@router.post("", response_model=CreateConversationResponse)
def create_conversation():
    now = _now()
    conv = Conversation(
        id=str(uuid4()),
        title="New chat",
        created_at=now,
        updated_at=now,
        messages=[],
    )
    CONVERSATIONS[conv.id] = conv
    return CreateConversationResponse(
        id=conv.id,
        title=conv.title,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
    )


@router.get("/{conversation_id}", response_model=Conversation)
def get_conversation(conversation_id: str):
    conv = CONVERSATIONS.get(conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


@router.post("/{conversation_id}/messages", response_model=SendMessageResponse)
def send_message(conversation_id: str, body: SendMessageRequest):
    conv = CONVERSATIONS.get(conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")

    user_msg = Message(
        id=str(uuid4()),
        role=Role.user,
        content=body.content,
        sources=[],
        sent_at=_now(),
    )
    assistant_msg = Message(
        id=str(uuid4()),
        role=Role.assistant,
        content=f"Echo: {body.content}",  # AI answer with rag pipeline
        sources=[],
        sent_at=_now(),
    )

    conv.messages.extend([user_msg, assistant_msg])
    if conv.title == "New chat":
        conv.title = body.content.strip()[:60] or "New chat"
    conv.updated_at = assistant_msg.sent_at

    return SendMessageResponse(
        conversation_id=conv.id,
        message=assistant_msg,
    )