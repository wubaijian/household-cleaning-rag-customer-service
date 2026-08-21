from pathlib import Path

from rag_app.chunk_corpus import load_chunk_corpus
from rag_app.corpus_ingestion import _parent_values

WORKSPACE = Path(__file__).resolve().parents[2]


def test_parent_values_preserve_identity_content_and_metadata():
    corpus = load_chunk_corpus(WORKSPACE / "资料" / "chunks")
    source = corpus.parents[0]
    values = _parent_values(source)
    assert values["parent_chunk_id"] == source["parent_chunk_id"]
    assert values["document_key"] == source["document_id"]
    assert values["content"] == source["content"]
    assert values["content_sha256"] == source["content_sha256"]
    assert values["metadata_json"]["source_path"] == source["source_path"]
    assert values["is_active"] is True
