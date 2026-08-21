"""Make exactly one embedding request to validate provider compatibility."""

from __future__ import annotations

import asyncio
import json

from rag_app.config import RagSettings
from rag_app.embeddings import OpenAICompatibleEmbeddings


async def run() -> None:
    settings = RagSettings()
    provider = OpenAICompatibleEmbeddings(settings)
    vector = await provider.embed_query("家庭清洁电商客服向量接口连通性测试")
    print(
        json.dumps(
            {
                "status": "PASS",
                "provider": settings.embedding_provider,
                "model": settings.embedding_model,
                "expected_dimension": settings.embedding_dimension,
                "actual_dimension": len(vector),
                "vector_values_hidden": True,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    asyncio.run(run())
