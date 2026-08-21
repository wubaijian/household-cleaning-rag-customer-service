from datetime import datetime, timezone

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlmodel import Field, SQLModel

from rag_app.config import get_settings
from rag_app.schemas import DocumentStatus


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class KnowledgeDocument(SQLModel, table=True):
    __tablename__ = "rag_documents"
    __table_args__ = (
        UniqueConstraint("shop_id", "source_name", "version", name="uq_rag_document_version"),
    )

    id: int | None = Field(default=None, primary_key=True)
    shop_id: str = Field(default="default", index=True, max_length=64)
    title: str = Field(max_length=255)
    source_name: str = Field(index=True, max_length=255)
    document_type: str = Field(default="POLICY", index=True, max_length=64)
    version: str = Field(default="1.0", max_length=64)
    status: str = Field(
        default=DocumentStatus.DRAFT.value,
        sa_column=Column(String(32), index=True, nullable=False),
    )
    checksum: str = Field(index=True, max_length=64)
    effective_from: datetime | None = None
    effective_to: datetime | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class KnowledgeChunk(SQLModel, table=True):
    __tablename__ = "rag_chunks"
    __table_args__ = (
        Index(
            "ix_rag_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
            postgresql_with={"m": 16, "ef_construction": 64},
        ),
        UniqueConstraint("document_id", "chunk_index", name="uq_rag_document_chunk"),
    )

    id: int | None = Field(default=None, primary_key=True)
    document_id: int = Field(foreign_key="rag_documents.id", index=True, ondelete="CASCADE")
    shop_id: str = Field(default="default", index=True, max_length=64)
    chunk_index: int
    section_title: str | None = Field(default=None, max_length=255)
    content: str = Field(sa_column=Column(Text, nullable=False))
    chunk_metadata: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    embedding_model: str = Field(max_length=128)
    embedding: list[float] = Field(
        sa_column=Column(Vector(get_settings().embedding_dimension), nullable=False)
    )
    is_active: bool = Field(default=True, index=True)
    created_at: datetime = Field(default_factory=utc_now)


class KnowledgeParentChunk(SQLModel, table=True):
    """Lossless canonical section used to expand retrieval context."""

    __tablename__ = "rag_parent_chunks"

    parent_chunk_id: str = Field(primary_key=True, max_length=160)
    document_key: str = Field(index=True, max_length=128)
    section_id: str = Field(unique=True, index=True, max_length=128)
    shop_id: str = Field(index=True, max_length=64)
    document_title: str = Field(max_length=255)
    section_title: str = Field(max_length=255)
    knowledge_type: str = Field(index=True, max_length=64)
    product_category: str = Field(index=True, max_length=64)
    content: str = Field(sa_column=Column(Text, nullable=False))
    metadata_json: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    content_sha256: str = Field(index=True, max_length=64)
    is_active: bool = Field(default=True, sa_column=Column(Boolean, index=True, nullable=False))
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class KnowledgeChildChunk(SQLModel, table=True):
    """Small searchable unit; its vector always points back to a parent chunk."""

    __tablename__ = "rag_child_chunks"
    __table_args__ = (
        Index(
            "ix_rag_child_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
            postgresql_with={"m": 16, "ef_construction": 64},
        ),
    )

    child_chunk_id: str = Field(primary_key=True, max_length=180)
    parent_chunk_id: str = Field(
        sa_column=Column(
            String(160),
            ForeignKey("rag_parent_chunks.parent_chunk_id", ondelete="CASCADE"),
            index=True,
            nullable=False,
        )
    )
    child_index: int = Field(sa_column=Column(Integer, nullable=False))
    document_key: str = Field(index=True, max_length=128)
    section_id: str = Field(index=True, max_length=128)
    shop_id: str = Field(index=True, max_length=64)
    content: str = Field(sa_column=Column(Text, nullable=False))
    retrieval_text: str = Field(sa_column=Column(Text, nullable=False))
    chunk_strategy: str = Field(max_length=64)
    metadata_json: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    content_sha256: str = Field(index=True, max_length=64)
    embedding_input_sha256: str = Field(index=True, max_length=64)
    embedding_provider: str = Field(max_length=64)
    embedding_model: str = Field(max_length=128)
    embedding_dimension: int
    embedding: list[float] = Field(
        sa_column=Column(Vector(get_settings().embedding_dimension), nullable=False)
    )
    is_active: bool = Field(default=True, sa_column=Column(Boolean, index=True, nullable=False))
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
