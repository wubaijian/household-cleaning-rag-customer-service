from rag_app.config import RagSettings
from rag_app.retriever import VectorRetriever


class FakeEmbeddings:
    async def embed_documents(self, texts):
        return [[0.0] * 1024 for _ in texts]

    async def embed_query(self, text):
        return [0.0] * 1024


def test_retriever_uses_configured_defaults():
    settings = RagSettings(openai_api_key="not-used")
    retriever = VectorRetriever(settings, FakeEmbeddings())
    assert retriever.settings.retrieval_candidate_k == 10
    assert retriever.settings.retrieval_top_k == 5
    assert retriever.settings.max_cosine_distance == 0.5
