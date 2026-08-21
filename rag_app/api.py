"""FastAPI entry point for the household-cleaning RAG service."""

from __future__ import annotations

import logging
from uuid import uuid4

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from rag_app.api_schemas import ChatRequest, ChatResponse, ErrorResponse, HealthResponse
from rag_app.config import RagSettings
from rag_app.service import AnswerService, RagAnswerService

logger = logging.getLogger(__name__)


def error_response(
    *, request_id: str, status_code: int, code: str, message: str, user_message: str, retryable: bool
) -> JSONResponse:
    payload = ErrorResponse(
        code=code,
        message=message,
        user_message=user_message,
        retryable=retryable,
        request_id=request_id,
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump())


def create_app(answer_service: AnswerService | None = None) -> FastAPI:
    application = FastAPI(title="Household Cleaning Customer Service RAG", version="1.0.0")
    application.state.answer_service = answer_service or RagAnswerService(RagSettings())

    @application.middleware("http")
    async def attach_request_id(request: Request, call_next):
        request.state.request_id = request.headers.get("x-request-id") or str(uuid4())
        response = await call_next(request)
        response.headers["x-request-id"] = request.state.request_id
        return response

    @application.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, _error: RequestValidationError):
        return error_response(
            request_id=request.state.request_id,
            status_code=400,
            code="INVALID_QUESTION",
            message="The chat request is invalid.",
            user_message="请输入 1至2000 个字符的问题。",
            retryable=False,
        )

    @application.get("/api/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @application.post(
        "/api/chat",
        response_model=ChatResponse,
        responses={400: {"model": ErrorResponse}, 502: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    )
    async def chat(payload: ChatRequest, request: Request):
        service: AnswerService = request.app.state.answer_service
        try:
            answer = await service.answer(payload.question)
        except httpx.HTTPError:
            logger.exception("Model provider request failed; request_id=%s", request.state.request_id)
            return error_response(
                request_id=request.state.request_id,
                status_code=502,
                code="MODEL_SERVICE_ERROR",
                message="The model service request failed.",
                user_message="AI 服务暂时不可用，请稍后重新尝试。",
                retryable=True,
            )
        except (SQLAlchemyError, OSError):
            logger.exception("Knowledge service failed; request_id=%s", request.state.request_id)
            return error_response(
                request_id=request.state.request_id,
                status_code=503,
                code="KNOWLEDGE_SERVICE_UNAVAILABLE",
                message="The knowledge service is unavailable.",
                user_message="知识库暂时不可用，请稍后重新尝试。",
                retryable=True,
            )
        except Exception:
            logger.exception("Unexpected chat failure; request_id=%s", request.state.request_id)
            return error_response(
                request_id=request.state.request_id,
                status_code=500,
                code="INTERNAL_ERROR",
                message="An unexpected error occurred.",
                user_message="本次回答未能完成，请稍后重新尝试。",
                retryable=True,
            )
        return ChatResponse(
            answer=answer.answer,
            model=answer.model,
            handoff_required=answer.handoff_required,
            citations=answer.citations,
        )

    return application


app = create_app()
