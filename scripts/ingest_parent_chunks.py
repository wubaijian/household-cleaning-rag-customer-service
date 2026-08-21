"""Create pgvector tables and ingest lossless parent chunks without embeddings."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from sqlalchemy import func, select, text

from rag_app.chunk_corpus import load_chunk_corpus
from rag_app.corpus_ingestion import ingest_parents
from rag_app.database import initialize_database, session_factory
from rag_app.models import KnowledgeChildChunk, KnowledgeParentChunk

WORKSPACE = Path(__file__).resolve().parents[1]
CHUNK_DIR = WORKSPACE / "knowledge_base" / "chunks"


async def run() -> None:
    corpus = load_chunk_corpus(CHUNK_DIR)
    await initialize_database()
    async with session_factory() as session:
        ingest_result = await ingest_parents(corpus, session)
        active_parent_count = await session.scalar(
            select(func.count()).select_from(KnowledgeParentChunk).where(KnowledgeParentChunk.is_active.is_(True))
        )
        child_count = await session.scalar(select(func.count()).select_from(KnowledgeChildChunk))
        vector_version = await session.scalar(text("SELECT extversion FROM pg_extension WHERE extname = 'vector'"))
        database_hashes = dict(
            (
                await session.execute(
                    select(KnowledgeParentChunk.parent_chunk_id, KnowledgeParentChunk.content_sha256).where(
                        KnowledgeParentChunk.is_active.is_(True)
                    )
                )
            ).all()
        )

    source_hashes = {row["parent_chunk_id"]: row["content_sha256"] for row in corpus.parents}
    hashes_match = source_hashes == database_hashes
    report = {
        "status": "PASS" if active_parent_count == len(corpus.parents) and hashes_match else "FAIL",
        "external_api_called": False,
        "pgvector_version": vector_version,
        "source_parent_count": len(corpus.parents),
        "active_database_parent_count": active_parent_count,
        "database_child_count": child_count,
        "inserted": ingest_result.inserted,
        "updated": ingest_result.updated,
        "unchanged": ingest_result.unchanged,
        "deactivated": ingest_result.deactivated,
        "all_parent_hashes_match": hashes_match,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(run())
