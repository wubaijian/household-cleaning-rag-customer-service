"""Offline preflight for the embedding corpus; never calls an external API."""

from __future__ import annotations

import json
from pathlib import Path

from rag_app.chunk_corpus import batches, load_chunk_corpus
from rag_app.config import RagSettings

WORKSPACE = Path(__file__).resolve().parents[1]
CHUNK_DIR = WORKSPACE / "knowledge_base" / "chunks"


def main() -> None:
    settings = RagSettings()
    corpus = load_chunk_corpus(CHUNK_DIR)
    batch_list = list(batches(corpus.children, settings.embedding_batch_size))
    result = {
        "status": "PASS",
        "external_api_called": False,
        "provider": settings.embedding_provider,
        "base_url": settings.openai_base_url,
        "model": settings.embedding_model,
        "dimension": settings.embedding_dimension,
        "parent_chunks": len(corpus.parents),
        "child_chunks_to_embed": len(corpus.children),
        "batch_size": settings.embedding_batch_size,
        "batch_count": len(batch_list),
        "last_batch_size": len(batch_list[-1]) if batch_list else 0,
        "empty_retrieval_texts": sum(not text.strip() for text in corpus.embedding_texts),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
