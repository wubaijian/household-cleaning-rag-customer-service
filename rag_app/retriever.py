"""Vector retrieval with parent expansion and citation metadata."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from rag_app.config import RagSettings
from rag_app.embeddings import EmbeddingProvider
from rag_app.models import KnowledgeChildChunk, KnowledgeParentChunk


@dataclass(frozen=True)
class SearchResult:
    rank: int
    distance: float
    child_chunk_id: str
    parent_chunk_id: str
    document_title: str
    section_title: str
    section_id: str
    knowledge_type: str
    product_category: str
    content: str
    risk_level: str | None
    requires_handoff: bool


class VectorRetriever:
    def __init__(self, settings: RagSettings, embeddings: EmbeddingProvider):
        self.settings = settings
        self.embeddings = embeddings

    async def search(
        self,
        question: str,
        session: AsyncSession,
        *,
        product_category: str | None = None,
        top_k: int | None = None,
        candidate_k: int | None = None,
        max_distance: float | None = None,
    ) -> list[SearchResult]:
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty")

        result_limit = top_k or self.settings.retrieval_top_k
        candidate_limit = candidate_k or self.settings.retrieval_candidate_k
        distance_limit = self.settings.max_cosine_distance if max_distance is None else max_distance
        if result_limit <= 0 or candidate_limit < result_limit:
            raise ValueError("candidate_k must be greater than or equal to top_k")

        query_vector = await self.embeddings.embed_query(question)
        return await self.search_by_vector(
            query_vector,
            session,
            product_category=product_category,
            top_k=result_limit,
            candidate_k=candidate_limit,
            max_distance=distance_limit,
        )

    async def search_by_vector(
        self,
        query_vector: list[float],
        session: AsyncSession,
        *,
        product_category: str | None = None,
        top_k: int | None = None,
        candidate_k: int | None = None,
        max_distance: float | None = None,
    ) -> list[SearchResult]:
        result_limit = top_k or self.settings.retrieval_top_k
        candidate_limit = candidate_k or self.settings.retrieval_candidate_k
        distance_limit = self.settings.max_cosine_distance if max_distance is None else max_distance
        if len(query_vector) != self.settings.embedding_dimension:
            raise ValueError("Query vector dimension does not match the configured dimension")
        if result_limit <= 0 or candidate_limit < result_limit:
            raise ValueError("candidate_k must be greater than or equal to top_k")

        distance = KnowledgeChildChunk.embedding.cosine_distance(query_vector).label("distance")
        statement = (
            select(KnowledgeChildChunk, KnowledgeParentChunk, distance)
            .join(
                KnowledgeParentChunk,
                KnowledgeParentChunk.parent_chunk_id == KnowledgeChildChunk.parent_chunk_id,
            )
            .where(
                KnowledgeChildChunk.is_active.is_(True),
                KnowledgeParentChunk.is_active.is_(True),
            )
            .order_by(distance)
            .limit(candidate_limit)
        )
        if product_category:
            statement = statement.where(KnowledgeParentChunk.product_category == product_category)

        rows = (await session.execute(statement)).all()
        results: list[SearchResult] = []
        seen_parents: set[str] = set()
        for child, parent, row_distance in rows:
            numeric_distance = float(row_distance)
            if numeric_distance > distance_limit or parent.parent_chunk_id in seen_parents:
                continue
            seen_parents.add(parent.parent_chunk_id)
            metadata = parent.metadata_json or {}
            results.append(
                SearchResult(
                    rank=len(results) + 1,
                    distance=numeric_distance,
                    child_chunk_id=child.child_chunk_id,
                    parent_chunk_id=parent.parent_chunk_id,
                    document_title=parent.document_title,
                    section_title=parent.section_title,
                    section_id=parent.section_id,
                    knowledge_type=parent.knowledge_type,
                    product_category=parent.product_category,
                    content=parent.content,
                    risk_level=metadata.get("risk_level"),
                    requires_handoff=bool(metadata.get("requires_handoff", False)),
                )
            )
            if len(results) >= result_limit:
                break
        return results
