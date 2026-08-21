"""Call the configured embedding API and persist child vectors to pgvector."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from sqlalchemy import func, select, text

from rag_app.child_ingestion import embedding_input_sha256, ingest_child_embeddings
from rag_app.chunk_corpus import load_chunk_corpus
from rag_app.config import RagSettings
from rag_app.database import engine, session_factory
from rag_app.embeddings import OpenAICompatibleEmbeddings
from rag_app.models import KnowledgeChildChunk

WORKSPACE = Path(__file__).resolve().parents[1]
CHUNK_DIR = WORKSPACE / "knowledge_base" / "chunks"


async def ensure_schema() -> None:
    async with engine.begin() as connection:
        await connection.execute(
            text(
                "ALTER TABLE rag_child_chunks "
                "ADD COLUMN IF NOT EXISTS embedding_input_sha256 VARCHAR(64)"
            )
        )
        await connection.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_rag_child_chunks_embedding_input_sha256 "
                "ON rag_child_chunks (embedding_input_sha256)"
            )
        )


async def run() -> None:
    settings = RagSettings()
    corpus = load_chunk_corpus(CHUNK_DIR)
    await ensure_schema()
    provider = OpenAICompatibleEmbeddings(settings)
    async with session_factory() as session:
        result = await ingest_child_embeddings(corpus.children, session, provider, settings)
        active_count = await session.scalar(
            select(func.count()).select_from(KnowledgeChildChunk).where(KnowledgeChildChunk.is_active.is_(True))
        )
        wrong_dimension_count = await session.scalar(
            select(func.count())
            .select_from(KnowledgeChildChunk)
            .where(KnowledgeChildChunk.embedding_dimension != settings.embedding_dimension)
        )
        database_rows = (
            await session.execute(
                select(
                    KnowledgeChildChunk.child_chunk_id,
                    KnowledgeChildChunk.embedding_input_sha256,
                    KnowledgeChildChunk.parent_chunk_id,
                ).where(KnowledgeChildChunk.is_active.is_(True))
            )
        ).all()

    source_hashes = {
        row["child_chunk_id"]: embedding_input_sha256(row["retrieval_text"])
        for row in corpus.children
    }
    database_hashes = {row.child_chunk_id: row.embedding_input_sha256 for row in database_rows}
    parent_links = {row.parent_chunk_id for row in database_rows}
    report = {
        "status": "PASS"
        if active_count == len(corpus.children)
        and source_hashes == database_hashes
        and wrong_dimension_count == 0
        else "FAIL",
        "provider": settings.embedding_provider,
        "model": settings.embedding_model,
        "dimension": settings.embedding_dimension,
        "source_child_count": len(corpus.children),
        "active_database_child_count": active_count,
        "embedded_this_run": result.embedded,
        "skipped_as_current": result.skipped,
        "api_batches_this_run": result.batch_count,
        "unique_parent_links": len(parent_links),
        "wrong_dimension_count": wrong_dimension_count,
        "all_embedding_input_hashes_match": source_hashes == database_hashes,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(run())
