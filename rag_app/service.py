"""Application service that exposes the existing retrieval-generation pipeline."""

from __future__ import annotations

from typing import Protocol

from rag_app.config import RagSettings
from rag_app.database import session_factory
from rag_app.embeddings import OpenAICompatibleEmbeddings
from rag_app.generator import GeneratedAnswer, OpenAICompatibleGenerator
from rag_app.retriever import VectorRetriever


class AnswerService(Protocol):
    async def answer(self, question: str) -> GeneratedAnswer: ...


class RagAnswerService:
    def __init__(self, settings: RagSettings):
        self.retriever = VectorRetriever(settings, OpenAICompatibleEmbeddings(settings))
        self.generator = OpenAICompatibleGenerator(settings)

    async def answer(self, question: str) -> GeneratedAnswer:
        async with session_factory() as session:
            results = await self.retriever.search(question, session)
        return await self.generator.generate(question, results)
