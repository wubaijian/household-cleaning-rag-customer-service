"""Build deterministic parent/child chunks from the cleaned knowledge corpus.

The cleaned corpus is treated as immutable input. Every canonical H2 section is
kept losslessly as a parent chunk. Smaller child chunks are created for retrieval
using a strategy selected from the document's knowledge type.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[1]
KNOWLEDGE_ROOT = WORKSPACE / "knowledge_base"
INPUT_PATH = KNOWLEDGE_ROOT / "cleaned" / "cleaned_documents.jsonl"
OUTPUT_DIR = KNOWLEDGE_ROOT / "chunks"
PARENT_PATH = OUTPUT_DIR / "parent_chunks.jsonl"
CHILD_PATH = OUTPUT_DIR / "child_chunks.jsonl"
REPORT_PATH = OUTPUT_DIR / "chunking_report.json"

TARGET_CHARS = 450
MAX_CHARS = 700
MIN_CHARS = 100

POLICY_TYPES = {
    "RETURN_POLICY",
    "REFUND_POLICY",
    "SHIPPING_POLICY",
    "INVOICE_POLICY",
    "FULFILLMENT_POLICY",
    "WARRANTY_POLICY",
    "CATEGORY_RETURN_POLICY",
}


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def strategy_for(knowledge_type: str) -> str:
    if knowledge_type in POLICY_TYPES:
        return "policy_rule_then_recursive"
    if knowledge_type == "TROUBLESHOOTING_GUIDE":
        return "troubleshooting_scenario_then_recursive"
    if knowledge_type == "SAFETY_GUIDE":
        return "safety_rule_preserving"
    if knowledge_type in {"PRODUCT_MANUAL", "SIZE_GUIDE", "COMPATIBILITY_GUIDE"}:
        return "structured_section_then_recursive"
    return "recursive_fallback"


def split_long_unit(text: str, limit: int = MAX_CHARS) -> list[str]:
    """Recursively split a long paragraph without cutting a sentence if possible."""
    text = text.strip()
    if len(text) <= limit:
        return [text] if text else []

    for separator in ("\n", "。", "；", "！", "？", "，"):
        pieces = [piece.strip() for piece in text.split(separator)]
        pieces = [piece + separator for piece in pieces[:-1]] + pieces[-1:]
        pieces = [piece.strip() for piece in pieces if piece.strip()]
        if len(pieces) > 1 and max(map(len, pieces)) < len(text):
            result: list[str] = []
            for piece in pieces:
                result.extend(split_long_unit(piece, limit))
            return result

    return [text[index : index + limit] for index in range(0, len(text), limit)]


def semantic_units(text: str) -> list[str]:
    """Use paragraphs/list groups as boundaries before recursive splitting."""
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    units: list[str] = []
    for paragraph in paragraphs:
        units.extend(split_long_unit(paragraph))
    return units


def pack_units(units: list[str]) -> list[str]:
    """Pack adjacent semantic units while retaining their exact order and text."""
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for unit in units:
        added = len(unit) + (2 if current else 0)
        if current and current_len + added > MAX_CHARS:
            chunks.append("\n\n".join(current))
            current = []
            current_len = 0
        current.append(unit)
        current_len += len(unit) + (2 if len(current) > 1 else 0)
        if current_len >= TARGET_CHARS:
            chunks.append("\n\n".join(current))
            current = []
            current_len = 0
    if current:
        tail = "\n\n".join(current)
        if chunks and len(tail) < MIN_CHARS and len(chunks[-1]) + 2 + len(tail) <= MAX_CHARS:
            chunks[-1] += "\n\n" + tail
        else:
            chunks.append(tail)
    return chunks


def child_contents(content: str, strategy: str) -> list[str]:
    # A canonical section is already the ideal unit when it is reasonably sized.
    # Safety rules receive a larger allowance so condition/action pairs stay intact.
    keep_limit = 900 if strategy == "safety_rule_preserving" else MAX_CHARS
    if len(content) <= keep_limit:
        return [content]
    return pack_units(semantic_units(content))


def common_metadata(document: dict, section: dict) -> dict:
    keys = (
        "document_id",
        "document_title",
        "knowledge_type",
        "product_category",
        "version",
        "status",
        "effective_from",
        "shop_id",
        "is_mock_data",
        "source_path",
    )
    metadata = {key: document[key] for key in keys}
    metadata.update(
        {
            "section_id": section["section_id"],
            "section_index": section["section_index"],
            "section_title": section["section_title"],
            "related_rules": section["related_rules"],
        }
    )
    for key in ("risk_level", "requires_handoff", "medical_review_status"):
        if key in document:
            metadata[key] = document[key]
    return metadata


def write_jsonl(path: Path, rows: list[dict]) -> None:
    text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")


def main() -> None:
    documents = [json.loads(line) for line in INPUT_PATH.read_text(encoding="utf-8").splitlines() if line]
    parents: list[dict] = []
    children: list[dict] = []
    strategy_counts: Counter[str] = Counter()

    for document in documents:
        strategy = strategy_for(document["knowledge_type"])
        for section in document["sections"]:
            metadata = common_metadata(document, section)
            parent_id = f"parent::{section['section_id']}"
            parent = {
                "parent_chunk_id": parent_id,
                "content": section["content"],
                "content_sha256": section["content_sha256"],
                "char_count": len(section["content"]),
                "tables": section["tables"],
                "assets": section["assets"],
                **metadata,
            }
            parents.append(parent)

            parts = child_contents(section["content"], strategy)
            strategy_counts[strategy] += len(parts)
            for index, content in enumerate(parts, start=1):
                child_id = f"child::{section['section_id']}::{index:02d}"
                context_prefix = (
                    f"文档：{document['document_title']}\n"
                    f"章节：{section['section_title']}\n"
                    f"商品类别：{document['product_category']}\n"
                )
                children.append(
                    {
                        "child_chunk_id": child_id,
                        "parent_chunk_id": parent_id,
                        "child_index": index,
                        "chunk_strategy": strategy,
                        "content": content,
                        "retrieval_text": context_prefix + content,
                        "content_sha256": sha256(content),
                        "char_count": len(content),
                        "tables": section["tables"] if len(parts) == 1 else [],
                        **metadata,
                    }
                )

    parent_ids = [row["parent_chunk_id"] for row in parents]
    child_ids = [row["child_chunk_id"] for row in children]
    section_hashes = {section["section_id"]: section["content_sha256"] for doc in documents for section in doc["sections"]}
    parent_hashes = {row["section_id"]: row["content_sha256"] for row in parents}
    parent_id_set = set(parent_ids)
    errors: list[str] = []
    if len(parent_ids) != len(set(parent_ids)):
        errors.append("duplicate parent_chunk_id")
    if len(child_ids) != len(set(child_ids)):
        errors.append("duplicate child_chunk_id")
    if section_hashes != parent_hashes:
        errors.append("parent content differs from cleaned section")
    if any(row["parent_chunk_id"] not in parent_id_set for row in children):
        errors.append("orphan child chunk")
    if any(not row["content"].strip() for row in children):
        errors.append("empty child chunk")
    if any(row["char_count"] > MAX_CHARS for row in children if row["chunk_strategy"] != "safety_rule_preserving"):
        errors.append("non-safety child exceeds maximum length")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(PARENT_PATH, parents)
    write_jsonl(CHILD_PATH, children)
    report = {
        "status": "PASS" if not errors else "FAIL",
        "input_path": str(INPUT_PATH.relative_to(WORKSPACE)),
        "configuration": {
            "target_chars": TARGET_CHARS,
            "max_chars": MAX_CHARS,
            "min_chars": MIN_CHARS,
            "safety_keep_limit": 900,
            "overlap": 0,
            "retrieval_context_injected_separately": True,
        },
        "counts": {
            "documents": len(documents),
            "parent_chunks": len(parents),
            "child_chunks": len(children),
            "parent_child_links": len(children),
            "parents_with_multiple_children": sum(
                count > 1 for count in Counter(row["parent_chunk_id"] for row in children).values()
            ),
        },
        "strategy_child_counts": dict(sorted(strategy_counts.items())),
        "child_size_chars": {
            "min": min(row["char_count"] for row in children),
            "max": max(row["char_count"] for row in children),
            "average": round(sum(row["char_count"] for row in children) / len(children), 2),
        },
        "checks": {
            "unique_parent_ids": len(parent_ids) == len(set(parent_ids)),
            "unique_child_ids": len(child_ids) == len(set(child_ids)),
            "lossless_parent_copy": section_hashes == parent_hashes,
            "all_children_have_parent": all(row["parent_chunk_id"] in parent_id_set for row in children),
            "no_empty_children": all(row["content"].strip() for row in children),
        },
        "errors": errors,
        "outputs": [str(PARENT_PATH.relative_to(WORKSPACE)), str(CHILD_PATH.relative_to(WORKSPACE))],
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
