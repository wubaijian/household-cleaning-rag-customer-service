from pathlib import Path

from rag_app.child_ingestion import _child_values, embedding_input_sha256
from rag_app.chunk_corpus import load_chunk_corpus
from rag_app.config import RagSettings

WORKSPACE = Path(__file__).resolve().parents[2]


def test_child_values_keep_parent_link_and_embedding_identity():
    child = load_chunk_corpus(WORKSPACE / "资料" / "chunks").children[0]
    settings = RagSettings(openai_api_key="not-used")
    vector = [0.0] * settings.embedding_dimension
    values = _child_values(child, vector, settings)
    assert values["child_chunk_id"] == child["child_chunk_id"]
    assert values["parent_chunk_id"] == child["parent_chunk_id"]
    assert values["embedding_input_sha256"] == embedding_input_sha256(child["retrieval_text"])
    assert values["embedding_dimension"] == 1024
    assert len(values["embedding"]) == 1024
