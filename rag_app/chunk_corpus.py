"""Load and validate the parent/child chunk artifacts prepared for embedding."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ChunkCorpus:
    parents: list[dict]
    children: list[dict]

    @property
    def embedding_texts(self) -> list[str]:
        return [child["retrieval_text"] for child in self.children]


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_chunk_corpus(chunk_dir: Path) -> ChunkCorpus:
    parents = _read_jsonl(chunk_dir / "parent_chunks.jsonl")
    children = _read_jsonl(chunk_dir / "child_chunks.jsonl")
    parent_ids = [row["parent_chunk_id"] for row in parents]
    child_ids = [row["child_chunk_id"] for row in children]
    if len(parent_ids) != len(set(parent_ids)):
        raise ValueError("Duplicate parent chunk IDs")
    if len(child_ids) != len(set(child_ids)):
        raise ValueError("Duplicate child chunk IDs")
    parent_id_set = set(parent_ids)
    orphan_ids = [row["child_chunk_id"] for row in children if row["parent_chunk_id"] not in parent_id_set]
    if orphan_ids:
        raise ValueError(f"Child chunks without parents: {orphan_ids[:5]}")
    if any(not row["retrieval_text"].strip() for row in children):
        raise ValueError("Empty retrieval text")
    return ChunkCorpus(parents=parents, children=children)


def batches(rows: list, batch_size: int):
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    for offset in range(0, len(rows), batch_size):
        yield rows[offset : offset + batch_size]
