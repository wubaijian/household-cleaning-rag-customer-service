"""Persist the prepared parent corpus before any paid embedding call is made."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from rag_app.chunk_corpus import ChunkCorpus
from rag_app.models import KnowledgeParentChunk, utc_now


@dataclass(frozen=True)
class ParentIngestResult:
    source_count: int
    inserted: int
    updated: int
    unchanged: int
    deactivated: int


def _parent_values(row: dict) -> dict:
    stored_keys = {
        "parent_chunk_id",
        "document_id",
        "section_id",
        "shop_id",
        "document_title",
        "section_title",
        "knowledge_type",
        "product_category",
        "content",
        "content_sha256",
    }
    return {
        "parent_chunk_id": row["parent_chunk_id"],
        "document_key": row["document_id"],
        "section_id": row["section_id"],
        "shop_id": row["shop_id"],
        "document_title": row["document_title"],
        "section_title": row["section_title"],
        "knowledge_type": row["knowledge_type"],
        "product_category": row["product_category"],
        "content": row["content"],
        "metadata_json": {key: value for key, value in row.items() if key not in stored_keys},
        "content_sha256": row["content_sha256"],
        "is_active": True,
    }


async def ingest_parents(corpus: ChunkCorpus, session: AsyncSession) -> ParentIngestResult:
    existing_rows = (
        await session.execute(
            select(
                KnowledgeParentChunk.parent_chunk_id,
                KnowledgeParentChunk.content_sha256,
                KnowledgeParentChunk.is_active,
            )
        )
    ).all()
    existing = {row.parent_chunk_id: row for row in existing_rows}
    source_ids = {row["parent_chunk_id"] for row in corpus.parents}
    inserted = sum(row["parent_chunk_id"] not in existing for row in corpus.parents)
    updated = sum(
        row["parent_chunk_id"] in existing
        and (
            existing[row["parent_chunk_id"]].content_sha256 != row["content_sha256"]
            or not existing[row["parent_chunk_id"]].is_active
        )
        for row in corpus.parents
    )
    unchanged = len(corpus.parents) - inserted - updated

    now = utc_now()
    for row in corpus.parents:
        values = _parent_values(row)
        statement = insert(KnowledgeParentChunk).values(**values, created_at=now, updated_at=now)
        update_values = {
            key: value
            for key, value in values.items()
            if key not in {"parent_chunk_id"}
        }
        update_values["updated_at"] = now
        await session.execute(
            statement.on_conflict_do_update(
                index_elements=[KnowledgeParentChunk.parent_chunk_id],
                set_=update_values,
            )
        )

    stale_ids = set(existing) - source_ids
    deactivated = 0
    if stale_ids:
        stale_parents = (
            await session.execute(
                select(KnowledgeParentChunk).where(
                    KnowledgeParentChunk.parent_chunk_id.in_(stale_ids),
                    KnowledgeParentChunk.is_active.is_(True),
                )
            )
        ).scalars()
        for parent in stale_parents:
            parent.is_active = False
            parent.updated_at = now
            deactivated += 1

    await session.commit()
    return ParentIngestResult(
        source_count=len(corpus.parents),
        inserted=inserted,
        updated=updated,
        unchanged=unchanged,
        deactivated=deactivated,
    )
