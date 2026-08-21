import hashlib
from collections.abc import Sequence

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from rag_app.config import RagSettings
from rag_app.embeddings import EmbeddingProvider
from rag_app.models import KnowledgeChunk, KnowledgeDocument
from rag_app.schemas import DocumentStatus, IngestResponse, SourceDocument, TextChunk
from rag_app.splitter import split_document


class IngestionService:
    def __init__(self, settings: RagSettings, embeddings: EmbeddingProvider, batch_size: int = 50):
        self.settings = settings
        self.embeddings = embeddings
        self.batch_size = batch_size

    async def ingest(self, source: SourceDocument, session: AsyncSession) -> IngestResponse:
        chunks = split_document(
            source,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            raise ValueError("Document produced no chunks")

        checksum = hashlib.sha256(source.content.encode("utf-8")).hexdigest()
        existing = (
            await session.execute(
                select(KnowledgeDocument).where(
                    KnowledgeDocument.shop_id == source.shop_id,
                    KnowledgeDocument.source_name == source.source_name,
                    KnowledgeDocument.version == source.version,
                )
            )
        ).scalar_one_or_none()

        if existing:
            document = existing
            document.title = source.title
            document.checksum = checksum
            document.status = DocumentStatus.DRAFT.value
            await session.execute(delete(KnowledgeChunk).where(KnowledgeChunk.document_id == document.id))
        else:
            document = KnowledgeDocument(
                shop_id=source.shop_id,
                title=source.title,
                source_name=source.source_name,
                document_type=source.document_type,
                version=source.version,
                checksum=checksum,
                effective_from=source.effective_from,
                effective_to=source.effective_to,
            )
            session.add(document)
            await session.flush()

        try:
            await self._store_chunks(document, chunks, session)
            document.status = DocumentStatus.PUBLISHED.value
            await session.commit()
        except Exception:
            await session.rollback()
            raise

        return IngestResponse(
            document_id=document.id,
            chunk_count=len(chunks),
            status=DocumentStatus.PUBLISHED,
        )

    async def _store_chunks(
        self,
        document: KnowledgeDocument,
        chunks: Sequence[TextChunk],
        session: AsyncSession,
    ) -> None:
        for offset in range(0, len(chunks), self.batch_size):
            batch = chunks[offset : offset + self.batch_size]
            vectors = await self.embeddings.embed_documents([chunk.content for chunk in batch])
            if len(vectors) != len(batch):
                raise ValueError("Embedding count does not match chunk count")
            session.add_all(
                [
                    KnowledgeChunk(
                        document_id=document.id,
                        shop_id=document.shop_id,
                        chunk_index=chunk.chunk_index,
                        section_title=chunk.section_title,
                        content=chunk.content,
                        chunk_metadata=chunk.metadata,
                        embedding_model=self.settings.embedding_model,
                        embedding=vector,
                    )
                    for chunk, vector in zip(batch, vectors, strict=True)
                ]
            )
            await session.flush()
