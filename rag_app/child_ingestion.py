"""Generate and persist child vectors in restart-safe batches."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from rag_app.config import RagSettings
from rag_app.embeddings import EmbeddingProvider
from rag_app.models import KnowledgeChildChunk, utc_now


@dataclass(frozen=True)
class ChildIngestResult:
    source_count: int
    embedded: int
    skipped: int
    batch_count: int


def embedding_input_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _child_values(row: dict, vector: list[float], settings: RagSettings) -> dict:
    stored_keys = {
        "child_chunk_id",
        "parent_chunk_id",
        "child_index",
        "document_id",
        "section_id",
        "shop_id",
        "content",
        "retrieval_text",
        "chunk_strategy",
        "content_sha256",
    }
    return {
        "child_chunk_id": row["child_chunk_id"],
        "parent_chunk_id": row["parent_chunk_id"],
        "child_index": row["child_index"],
        "document_key": row["document_id"],
        "section_id": row["section_id"],
        "shop_id": row["shop_id"],
        "content": row["content"],
        "retrieval_text": row["retrieval_text"],
        "chunk_strategy": row["chunk_strategy"],
        "metadata_json": {key: value for key, value in row.items() if key not in stored_keys},
        "content_sha256": row["content_sha256"],
        "embedding_input_sha256": embedding_input_sha256(row["retrieval_text"]),
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
        "embedding_dimension": settings.embedding_dimension,
        "embedding": vector,
        "is_active": True,
    }


def _is_current(row: dict, existing: KnowledgeChildChunk, settings: RagSettings) -> bool:
    return (
        existing.embedding_input_sha256 == embedding_input_sha256(row["retrieval_text"])
        and existing.embedding_provider == settings.embedding_provider
        and existing.embedding_model == settings.embedding_model
        and existing.embedding_dimension == settings.embedding_dimension
        and existing.is_active
    )


async def ingest_child_embeddings(
    children: list[dict],
    session: AsyncSession,
    embeddings: EmbeddingProvider,
    settings: RagSettings,
) -> ChildIngestResult:
    existing_rows = (await session.execute(select(KnowledgeChildChunk))).scalars().all()
    existing = {row.child_chunk_id: row for row in existing_rows}
    pending = [row for row in children if row["child_chunk_id"] not in existing or not _is_current(row, existing[row["child_chunk_id"]], settings)]
    skipped = len(children) - len(pending)
    completed_batches = 0
    embedded = 0

    for offset in range(0, len(pending), settings.embedding_batch_size):
        batch = pending[offset : offset + settings.embedding_batch_size]
        vectors = await embeddings.embed_documents([row["retrieval_text"] for row in batch])
        if len(vectors) != len(batch):
            raise ValueError("Embedding count does not match child count")
        now = utc_now()
        for row, vector in zip(batch, vectors, strict=True):
            values = _child_values(row, vector, settings)
            statement = insert(KnowledgeChildChunk).values(**values, created_at=now, updated_at=now)
            update_values = {key: value for key, value in values.items() if key != "child_chunk_id"}
            update_values["updated_at"] = now
            await session.execute(
                statement.on_conflict_do_update(
                    index_elements=[KnowledgeChildChunk.child_chunk_id],
                    set_=update_values,
                )
            )
        # Commit every successful API batch so a later failure can resume safely.
        await session.commit()
        completed_batches += 1
        embedded += len(batch)
        print(f"已完成向量批次 {completed_batches}：本批 {len(batch)} 条，累计 {embedded}/{len(pending)} 条")

    return ChildIngestResult(
        source_count=len(children),
        embedded=embedded,
        skipped=skipped,
        batch_count=completed_batches,
    )
