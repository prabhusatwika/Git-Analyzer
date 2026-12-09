from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

# Transport bounds only. Step 1 accepts history and does not use it for retrieval.
MAX_CHAT_HISTORY_TURNS = 8
MAX_CHAT_TURN_CHARS = 2000
MAX_CONVERSATION_ID_CHARS = 128


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_CHAT_TURN_CHARS)

    @field_validator("content")
    @classmethod
    def content_must_contain_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Chat turn content must not be empty.")
        return stripped


class ChatRequest(BaseModel):
    repository_name: str | None = None
    question: str
    repository_id: str | None = None
    conversation_id: str | None = None
    history: list[ChatTurn] = Field(default_factory=list, max_length=MAX_CHAT_HISTORY_TURNS)

    @field_validator("conversation_id", mode="before")
    @classmethod
    def normalize_conversation_id(cls, value: object) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("conversation_id must be a string.")
        stripped = value.strip()
        if not stripped:
            return None
        if len(stripped) > MAX_CONVERSATION_ID_CHARS:
            raise ValueError(
                f"conversation_id must be at most {MAX_CONVERSATION_ID_CHARS} characters."
            )
        return stripped

    @field_validator("history", mode="before")
    @classmethod
    def default_missing_history(cls, value: object) -> object:
        if value is None:
            return []
        return value


class Source(BaseModel):
    file_path: str
    language: str


class SourceDetail(BaseModel):
    file_path: str
    language: str
    line_range: str | None = None
    verification_status: str | None = None
    cited: bool | None = None


class ArchitectureEntity(BaseModel):
    entity_type: str
    name: str
    file_path: str | None = None
    details: str | None = None


class ChatResponse(BaseModel):
    answer: str
    context_used: int
    sources: list[Source]
    source_details: list[SourceDetail] | None = None
    completion_status: str | None = None
    citation_status: str | None = None
    citation_summary: dict[str, int] | None = None
    profile_evidence: list[str] | None = None
    profile_evidence_status: str | None = None
    architecture_evidence: list[Source] | None = None
    architecture_context_used: bool = False
    architecture_entities: list[ArchitectureEntity] = Field(default_factory=list)
