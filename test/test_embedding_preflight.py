from pathlib import Path

import pytest

from rag_app.chunk_corpus import batches, load_chunk_corpus
from rag_app.config import RagSettings
from rag_app.embeddings import OpenAICompatibleEmbeddings

WORKSPACE = Path(__file__).resolve().parents[2]


def test_chunk_corpus_is_ready_for_embedding():
    corpus = load_chunk_corpus(WORKSPACE / "资料" / "chunks")
    assert len(corpus.parents) == 131
    assert len(corpus.children) == 131
    assert len(corpus.embedding_texts) == 131
    assert all(text.startswith("文档：") for text in corpus.embedding_texts)


def test_embedding_batches_are_bounded_and_lossless():
    corpus = load_chunk_corpus(WORKSPACE / "资料" / "chunks")
    grouped = list(batches(corpus.children, 10))
    assert len(grouped) == 14
    assert len(grouped[-1]) == 1
    assert [row for group in grouped for row in group] == corpus.children


@pytest.mark.asyncio
async def test_missing_api_key_fails_before_network_call():
    settings = RagSettings(openai_api_key="")
    provider = OpenAICompatibleEmbeddings(settings)
    with pytest.raises(ValueError, match="RAG_OPENAI_API_KEY"):
        await provider.embed_documents(["测试文本"])
