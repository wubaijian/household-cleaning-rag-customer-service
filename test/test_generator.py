import pytest

from rag_app.config import RagSettings
from rag_app.generator import OpenAICompatibleGenerator
from rag_app.retriever import SearchResult


@pytest.mark.asyncio
async def test_generator_does_not_call_llm_without_retrieval_results():
    settings = RagSettings(openai_api_key="not-used")
    result = await OpenAICompatibleGenerator(settings).generate("今天天气怎么样？", [])
    assert "没有找到" in result.answer
    assert result.citations == []
    assert result.handoff_required is False


@pytest.mark.asyncio
async def test_high_risk_answer_uses_controlled_template_without_llm():
    settings = RagSettings(openai_api_key="not-used")
    safety_result = SearchResult(
        rank=1,
        distance=0.1,
        child_chunk_id="child::SAFE::01",
        parent_chunk_id="parent::SAFE",
        document_title="安全须知",
        section_title="紧急处理",
        section_id="SAFE-S01",
        knowledge_type="SAFETY_GUIDE",
        product_category="MULTIPLE",
        content="安全内容",
        risk_level="HIGH",
        requires_handoff=True,
    )
    result = await OpenAICompatibleGenerator(settings).generate("发生危险怎么办？", [safety_result])
    assert result.model == "controlled-safety-template"
    assert result.handoff_required is True
    assert result.citations[0]["section_id"] == "SAFE-S01"
