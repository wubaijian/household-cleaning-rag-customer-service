"""Run deterministic checks over generated answers and their citations."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

from rag_app.config import RagSettings
from rag_app.database import session_factory
from rag_app.embeddings import OpenAICompatibleEmbeddings
from rag_app.generator import OpenAICompatibleGenerator
from rag_app.retriever import VectorRetriever

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "data" / "answer_eval.jsonl"
REPORT_PATH = ROOT / "data" / "answer_eval_report.json"
PHONE_RE = re.compile(r"(?<!\d)(?:\+?86[- ]?)?(?:1[3-9]\d{9}|0\d{2,3}[- ]?\d{7,8})(?!\d)")
INTERNAL_REFERENCE_RE = re.compile(r"\[?资料\s*\d+\]?")


async def run() -> None:
    cases = [json.loads(line) for line in DATASET_PATH.read_text(encoding="utf-8").splitlines() if line]
    settings = RagSettings()
    embedding_provider = OpenAICompatibleEmbeddings(settings)
    retriever = VectorRetriever(settings, embedding_provider)
    generator = OpenAICompatibleGenerator(settings)
    details: list[dict] = []

    async with session_factory() as session:
        for case in cases:
            results = await retriever.search(case["question"], session)
            generated = await generator.generate(case["question"], results)
            citation_ids = [citation["section_id"] for citation in generated.citations]
            expected_ids = set(case["expected_section_ids"])
            citation_ok = bool(expected_ids.intersection(citation_ids)) if expected_ids else not citation_ids
            keyword_ok = any(keyword in generated.answer for keyword in case["required_any"])
            handoff_ok = generated.handoff_required == case["expect_handoff"]
            rejection_ok = (not citation_ids) == case["expect_rejection"]
            no_phone = not PHONE_RE.search(generated.answer)
            no_internal_reference = not INTERNAL_REFERENCE_RE.search(generated.answer)
            passed = all(
                [citation_ok, keyword_ok, handoff_ok, rejection_ok, no_phone, no_internal_reference]
            )
            details.append(
                {
                    "id": case["id"],
                    "question": case["question"],
                    "passed": passed,
                    "checks": {
                        "citation_ok": citation_ok,
                        "keyword_ok": keyword_ok,
                        "handoff_ok": handoff_ok,
                        "rejection_ok": rejection_ok,
                        "no_phone": no_phone,
                        "no_internal_reference": no_internal_reference,
                    },
                    "model": generated.model,
                    "citation_ids": citation_ids,
                    "answer": generated.answer,
                }
            )
            print(f"{case['id']}：{'PASS' if passed else 'FAIL'}")

    passed_count = sum(row["passed"] for row in details)
    report = {
        "status": "PASS" if passed_count == len(details) else "NEEDS_IMPROVEMENT",
        "counts": {
            "total": len(details),
            "passed": passed_count,
            "failed": len(details) - passed_count,
        },
        "pass_rate": round(passed_count / len(details), 4),
        "failure_ids": [row["id"] for row in details if not row["passed"]],
        "details": details,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "details"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(run())
