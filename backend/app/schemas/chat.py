from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    repository_name: str | None = None
    question: str
    repository_id: str | None = None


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
