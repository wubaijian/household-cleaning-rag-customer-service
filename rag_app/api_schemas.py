"""Public HTTP contracts for the RAG customer-service API."""

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class CitationResponse(BaseModel):
    section_id: str
    document_title: str
    section_title: str | None = None


class ChatResponse(BaseModel):
    answer: str
    model: str
    handoff_required: bool
    citations: list[CitationResponse]


class HealthResponse(BaseModel):
    status: str


class ErrorResponse(BaseModel):
    code: str
    message: str
    user_message: str
    retryable: bool
    request_id: str
