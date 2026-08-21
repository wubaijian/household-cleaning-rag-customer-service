from fastapi.testclient import TestClient

from rag_app.api import create_app
from rag_app.generator import GeneratedAnswer


class StubAnswerService:
    def __init__(self, result: GeneratedAnswer | None = None, error: Exception | None = None):
        self.result = result
        self.error = error
        self.questions: list[str] = []

    async def answer(self, question: str) -> GeneratedAnswer:
        self.questions.append(question)
        if self.error:
            raise self.error
        assert self.result is not None
        return self.result


def sample_answer() -> GeneratedAnswer:
    return GeneratedAnswer(
        answer="已使用的拖把需根据商品状态和质量问题判断。",
        model="test-model",
        handoff_required=False,
        citations=[
            {
                "section_id": "MOP-RETURN-POLICY-S03",
                "document_title": "拖把退换政策",
                "section_title": "使用后退货",
            }
        ],
    )


def test_health_endpoint():
    with TestClient(create_app(StubAnswerService(result=sample_answer()))) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers["x-request-id"]


def test_chat_returns_answer_and_citations():
    service = StubAnswerService(result=sample_answer())
    with TestClient(create_app(service)) as client:
        response = client.post("/api/chat", json={"question": "  拖把用过后能退吗？  "})
    assert response.status_code == 200
    assert service.questions == ["拖把用过后能退吗？"]
    assert response.json()["citations"][0]["section_id"] == "MOP-RETURN-POLICY-S03"
    assert response.json()["handoff_required"] is False


def test_chat_rejects_blank_question_without_calling_service():
    service = StubAnswerService(result=sample_answer())
    with TestClient(create_app(service)) as client:
        response = client.post("/api/chat", json={"question": "   "})
    assert response.status_code == 400
    assert response.json()["code"] == "INVALID_QUESTION"
    assert service.questions == []


def test_chat_hides_internal_error_details():
    service = StubAnswerService(error=RuntimeError("secret database detail"))
    with TestClient(create_app(service)) as client:
        response = client.post("/api/chat", json={"question": "退款多久到账？"})
    assert response.status_code == 500
    body = response.json()
    assert body["code"] == "INTERNAL_ERROR"
    assert body["retryable"] is True
    assert "secret database detail" not in response.text
    assert body["request_id"] == response.headers["x-request-id"]
