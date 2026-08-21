"""Grounded customer-service answer generation with explicit citations."""

from __future__ import annotations

import json
from dataclasses import dataclass

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from rag_app.config import RagSettings
from rag_app.retriever import SearchResult

SYSTEM_PROMPT = """你是家庭清洁电商客服助手。
必须遵守以下规则：
1. 只能依据提供的知识库资料回答，不得补充资料中没有的政策、时效、金额或承诺。
2. 先直接回答用户问题，再简要说明条件和建议的下一步操作。
3. 不以阻止退款为目标；可以先提供排查、补发、换货等方案，但必须尊重用户合法退货退款选择。
4. 如果资料包含高风险安全事件，先给出立即行动建议，并明确建议联系专业急救/医疗机构和人工客服。
5. 如果资料不足，明确说无法确认，并说明还需要什么信息。
6. 严禁补充资料中没有的电话号码、观察时长、用量、医疗判断和清理步骤。
7. 不要在正文中出现“资料1”“[资料1]”或条款编号；引用由系统另行添加。
8. 使用简洁、礼貌、容易理解的中文。"""


@dataclass(frozen=True)
class GeneratedAnswer:
    answer: str
    model: str
    citations: list[dict]
    handoff_required: bool


class OpenAICompatibleGenerator:
    def __init__(self, settings: RagSettings):
        self.settings = settings

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)
    async def generate(self, question: str, results: list[SearchResult]) -> GeneratedAnswer:
        if not self.settings.openai_api_key:
            raise ValueError("RAG_OPENAI_API_KEY is not configured")
        if not results:
            return GeneratedAnswer(
                answer="抱歉，当前知识库中没有找到足够可靠的相关资料。请补充商品名称和具体问题，或联系人工客服。",
                model=self.settings.llm_model,
                citations=[],
                handoff_required=False,
            )

        handoff_required = any(result.requires_handoff for result in results)
        # In high-risk cases, exclude ordinary manuals/policies so weaker or
        # unreviewed instructions cannot dilute the dedicated safety guidance.
        used_results = (
            [result for result in results if result.requires_handoff or result.risk_level == "HIGH"]
            if handoff_required
            else results
        )
        if handoff_required:
            return GeneratedAnswer(
                answer=(
                    "这属于高风险安全事件。请立即停止使用并远离危险源，不要继续尝试操作。"
                    "如果已经发生误食、吸入、眼睛或皮肤接触、身体不适，或者设备出现发热、冒烟等情况，"
                    "请立即联系当地急救、中毒咨询或医疗机构，并严格按照专业人员的指导处理。"
                    "不要自行尝试中和、催吐、服药、拆机或再次通电。"
                    "请同时联系人工客服；仅在不会增加风险的前提下，保留商品包装和相关信息。"
                ),
                model="controlled-safety-template",
                citations=[
                    {
                        "section_id": result.section_id,
                        "document_title": result.document_title,
                        "section_title": result.section_title,
                    }
                    for result in used_results
                ],
                handoff_required=True,
            )
        contexts = []
        for index, result in enumerate(used_results, start=1):
            contexts.append(
                f"[资料{index}]\n"
                f"文档：{result.document_title}\n"
                f"章节：{result.section_title}\n"
                f"条款ID：{result.section_id}\n"
                f"风险等级：{result.risk_level or '普通'}\n"
                f"内容：{result.content}"
            )
        user_prompt = f"用户问题：{question}\n\n知识库资料：\n" + "\n\n".join(contexts)
        payload = {
            "model": self.settings.llm_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.1,
            "max_tokens": 700,
        }
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                f"{self.settings.openai_base_url.rstrip('/')}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.settings.openai_api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            response.raise_for_status()
            body = response.json()
        answer = body["choices"][0]["message"]["content"].strip()
        if not answer:
            raise ValueError("LLM returned an empty answer")
        citations = [
            {
                "section_id": result.section_id,
                "document_title": result.document_title,
                "section_title": result.section_title,
            }
            for result in used_results
        ]
        return GeneratedAnswer(
            answer=answer,
            model=self.settings.llm_model,
            citations=citations,
            handoff_required=handoff_required,
        )


def answer_as_json(answer: GeneratedAnswer) -> str:
    return json.dumps(
        {
            "answer": answer.answer,
            "model": answer.model,
            "handoff_required": answer.handoff_required,
            "citations": answer.citations,
        },
        ensure_ascii=False,
        indent=2,
    )
