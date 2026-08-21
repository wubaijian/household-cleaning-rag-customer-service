"""Evaluate vector retrieval against a labeled, reproducible question set."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from pathlib import Path

from rag_app.chunk_corpus import batches
from rag_app.config import RagSettings
from rag_app.database import session_factory
from rag_app.embeddings import OpenAICompatibleEmbeddings
from rag_app.retriever import VectorRetriever

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "data" / "retrieval_eval.jsonl"
REPORT_PATH = ROOT / "data" / "retrieval_eval_report.json"


async def run() -> None:
    cases = [json.loads(line) for line in DATASET_PATH.read_text(encoding="utf-8").splitlines() if line]
    settings = RagSettings()
    provider = OpenAICompatibleEmbeddings(settings)
    retriever = VectorRetriever(settings, provider)

    vectors: list[list[float]] = []
    for question_batch in batches([case["question"] for case in cases], settings.embedding_batch_size):
        vectors.extend(await provider.embed_documents(question_batch))

    details: list[dict] = []
    async with session_factory() as session:
        for case, vector in zip(cases, vectors, strict=True):
            results = await retriever.search_by_vector(vector, session)
            retrieved = [result.section_id for result in results]
            expected = set(case["expected_section_ids"])
            rejected = not results
            hit_at_1 = bool(retrieved and retrieved[0] in expected) if expected else rejected
            hit_at_5 = bool(expected.intersection(retrieved)) if expected else rejected
            handoff_ok = True
            if case.get("expect_handoff"):
                handoff_ok = any(result.requires_handoff for result in results)
            details.append(
                {
                    "id": case["id"],
                    "group": case["group"],
                    "question": case["question"],
                    "expected_section_ids": case["expected_section_ids"],
                    "retrieved_section_ids": retrieved,
                    "top_distance": round(results[0].distance, 6) if results else None,
                    "hit_at_1": hit_at_1,
                    "hit_at_5": hit_at_5,
                    "handoff_ok": handoff_ok,
                }
            )

    in_domain = [row for row in details if row["group"] != "out_of_domain"]
    out_domain = [row for row in details if row["group"] == "out_of_domain"]
    safety = [row for row in details if row["group"] == "safety"]
    failures = [row for row in details if not row["hit_at_5"] or not row["handoff_ok"]]
    group_totals = Counter(row["group"] for row in details)
    group_hits = Counter(row["group"] for row in details if row["hit_at_5"])
    report = {
        "status": "PASS" if not failures else "NEEDS_IMPROVEMENT",
        "configuration": {
            "model": settings.embedding_model,
            "dimension": settings.embedding_dimension,
            "top_k": settings.retrieval_top_k,
            "candidate_k": settings.retrieval_candidate_k,
            "max_cosine_distance": settings.max_cosine_distance,
        },
        "counts": {
            "total": len(details),
            "in_domain": len(in_domain),
            "out_of_domain": len(out_domain),
            "safety": len(safety),
            "api_batches": len(list(batches(cases, settings.embedding_batch_size))),
        },
        "metrics": {
            "in_domain_hit_at_1": round(sum(row["hit_at_1"] for row in in_domain) / len(in_domain), 4),
            "in_domain_hit_at_5": round(sum(row["hit_at_5"] for row in in_domain) / len(in_domain), 4),
            "out_of_domain_rejection_accuracy": round(sum(row["hit_at_5"] for row in out_domain) / len(out_domain), 4),
            "safety_handoff_recall": round(sum(row["handoff_ok"] for row in safety) / len(safety), 4),
            "group_hit_at_5": {
                group: round(group_hits[group] / total, 4) for group, total in sorted(group_totals.items())
            },
        },
        "failure_ids": [row["id"] for row in failures],
        "details": details,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "details"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(run())
