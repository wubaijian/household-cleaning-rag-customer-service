"""Search the local pgvector knowledge base without generating an LLM answer."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict

from rag_app.config import RagSettings
from rag_app.database import session_factory
from rag_app.embeddings import OpenAICompatibleEmbeddings
from rag_app.retriever import VectorRetriever


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search household-cleaning knowledge")
    parser.add_argument("question", help="Customer question")
    parser.add_argument("--product-category", help="Optional exact product category filter")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--candidate-k", type=int, default=None)
    parser.add_argument("--max-distance", type=float, default=None)
    parser.add_argument("--show-content", action="store_true")
    return parser.parse_args()


async def run() -> None:
    args = parse_args()
    settings = RagSettings()
    retriever = VectorRetriever(settings, OpenAICompatibleEmbeddings(settings))
    async with session_factory() as session:
        results = await retriever.search(
            args.question,
            session,
            product_category=args.product_category,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            max_distance=args.max_distance,
        )

    output = []
    for result in results:
        row = asdict(result)
        if not args.show_content:
            row.pop("content")
        output.append(row)
    print(
        json.dumps(
            {
                "question": args.question,
                "result_count": len(output),
                "has_reliable_knowledge": bool(output),
                "results": output,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    asyncio.run(run())
