from collections.abc import Sequence
from typing import Protocol

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from rag_app.config import RagSettings


class EmbeddingProvider(Protocol):
    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class OpenAICompatibleEmbeddings:
    def __init__(self, settings: RagSettings):
        self.base_url = settings.openai_base_url.rstrip("/")
        self.api_key = settings.openai_api_key
        self.model = settings.embedding_model
        self.dimension = settings.embedding_dimension

    def _validate_configuration(self) -> None:
        if not self.api_key:
            raise ValueError("RAG_OPENAI_API_KEY is not configured")
        if self.dimension <= 0:
            raise ValueError("RAG_EMBEDDING_DIMENSION must be positive")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)
    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        self._validate_configuration()
        if any(not text.strip() for text in texts):
            raise ValueError("Embedding input cannot contain empty text")
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                f"{self.base_url}/embeddings",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "input": list(texts),
                    "dimensions": self.dimension,
                },
            )
            response.raise_for_status()
            rows = sorted(response.json()["data"], key=lambda row: row["index"])
            vectors = [row["embedding"] for row in rows]
            if len(vectors) != len(texts):
                raise ValueError("Embedding API returned an unexpected vector count")
            if any(len(vector) != self.dimension for vector in vectors):
                raise ValueError("Embedding API returned an unexpected vector dimension")
            return vectors

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_documents([text]))[0]
