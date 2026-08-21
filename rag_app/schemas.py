from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class DocumentStatus(StrEnum):
    DRAFT = "DRAFT"
    PUBLISHED = "PUBLISHED"
    ARCHIVED = "ARCHIVED"
    FAILED = "FAILED"


class SourceDocument(BaseModel):
    title: str
    source_name: str
    content: str
    document_type: str = "POLICY"
    version: str = "1.0"
    shop_id: str = "default"
    effective_from: datetime | None = None
    effective_to: datetime | None = None


class TextChunk(BaseModel):
    content: str
    chunk_index: int
    section_title: str | None = None
    metadata: dict = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    chunk_id: int
    document_id: int
    content: str
    distance: float
    citation_id: str
    document_title: str
    source_name: str
    version: str
    section_title: str | None = None


class Citation(BaseModel):
    citation_id: str
    chunk_id: int
    document_title: str
    source_name: str
    version: str
    section_title: str | None = None


class RagAnswer(BaseModel):
    answer: str
    has_answer: bool
    citations: list[Citation] = Field(default_factory=list)
    handoff_required: bool = False


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    shop_id: str = "default"


class IngestResponse(BaseModel):
    document_id: int
    chunk_count: int
    status: DocumentStatus
