"""Retrieve grounded knowledge and generate a cited customer-service answer."""

from __future__ import annotations

import argparse
import asyncio

from rag_app.config import RagSettings
from rag_app.database import session_factory
from rag_app.embeddings import OpenAICompatibleEmbeddings
from rag_app.generator import OpenAICompatibleGenerator, answer_as_json
from rag_app.retriever import VectorRetriever


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Answer with retrieved household-cleaning knowledge")
    parser.add_argument("question")
    return parser.parse_args()


async def run() -> None:
    args = parse_args()
    settings = RagSettings()
    retriever = VectorRetriever(settings, OpenAICompatibleEmbeddings(settings))
    async with session_factory() as session:
        results = await retriever.search(args.question, session)
    answer = await OpenAICompatibleGenerator(settings).generate(args.question, results)
    print(answer_as_json(answer))


if __name__ == "__main__":
    asyncio.run(run())
