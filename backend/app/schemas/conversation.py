from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class Role(str, Enum):
    user = "user"
    assistant = "assistant"


class Source(BaseModel):
    document_id: str
    filename: str
    snippet: str = ""


class Message(BaseModel):
    id: str
    role: Role
    content: str
    sources: list[Source] = []
    sent_at: datetime


class Conversation(BaseModel):
    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    messages: list[Message] = []


class ConversationSummary(BaseModel):
    id: str
    title: str
    updated_at: datetime


class CreateConversationResponse(BaseModel):
    id: str
    title: str
    created_at: datetime
    updated_at: datetime


class SendMessageRequest(BaseModel):
    content: str = Field(min_length=1)


class SendMessageResponse(BaseModel):
    conversation_id: str
    message: Message  # assistant reply only