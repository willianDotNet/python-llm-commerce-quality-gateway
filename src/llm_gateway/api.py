"""FastAPI entrypoint for Gateway Varejo Orion."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Response, status
from prometheus_client import CONTENT_TYPE_LATEST
from pydantic import BaseModel, ConfigDict, Field
from redis.asyncio import Redis

from llm_gateway.evaluator import GatewayEvaluator
from llm_gateway.gateway import CommerceQualityGateway, UnknownProviderError, build_default_gateway
from llm_gateway.providers import ProviderExecutionError
from llm_gateway.resilience import CircuitBreakerOpenError, ResponseCache
from llm_gateway.schemas import (
    EvalGatePolicy,
    EvalMetricsSummary,
    GatewayInferenceRequest,
    GatewayInferenceResponse,
    RegressionReport,
)
from llm_gateway.security import PromptInjectionError
from llm_gateway.storage import GatewayStorage


class EvalRunRequest(BaseModel):
    """Request payload for running the evaluation suite on one candidate."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(default="local-quality-v2")
    prompt_version: str = Field(default="v2")
    policy: EvalGatePolicy | None = None


class EvalCompareRequest(BaseModel):
    """Request payload for comparing baseline and candidate against release gates."""

    model_config = ConfigDict(extra="forbid")

    baseline_provider: str = Field(default="local-fast-v1")
    baseline_prompt_version: str = Field(default="v1")
    candidate_provider: str = Field(default="local-quality-v2")
    candidate_prompt_version: str = Field(default="v2")
    policy: EvalGatePolicy | None = None


def create_app(gateway: CommerceQualityGateway | None = None) -> FastAPI:
    """Create configured FastAPI application for Gateway Varejo Orion."""
    redis_client: Redis | None = None
    storage: GatewayStorage | None = None

    if gateway is None:
        db_url = os.getenv("ORION_DATABASE_URL", "sqlite+aiosqlite:///./orion_gateway.db")
        storage = GatewayStorage(database_url=db_url)
        redis_url = os.getenv("ORION_REDIS_URL")
        if redis_url:
            redis_client = Redis.from_url(redis_url)
        cache = ResponseCache(
            ttl_s=int(os.getenv("ORION_CACHE_TTL_S", "300")),
            redis_client=redis_client,
        )
        active_gateway = build_default_gateway(storage=storage, cache=cache)
    else:
        active_gateway = gateway
        storage = gateway.storage

    evaluator = GatewayEvaluator(active_gateway)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if storage is not None:
            await storage.init_db()
        try:
            yield
        finally:
            if storage is not None:
                await storage.close()
            if redis_client is not None:
                await redis_client.aclose()

    app = FastAPI(
        title="Gateway Varejo Orion - LLM Commerce Quality Gateway",
        version="0.1.0",
        description=(
            "AI Inference Gateway with strict Pydantic contracts, PII redaction, "
            "prompt-injection defense, circuit breakers, and release gates."
        ),
        lifespan=lifespan,
    )
    app.state.gateway = active_gateway
    app.state.evaluator = evaluator

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "gateway-varejo-orion",
            "default_provider": active_gateway.settings.default_provider,
            "fallback_provider": active_gateway.settings.fallback_provider,
            "providers": sorted(active_gateway.providers.keys()),
        }

    @app.get("/metrics")
    async def metrics() -> Response:
        payload = active_gateway.observability.render_prometheus_metrics()
        return Response(content=payload, media_type=CONTENT_TYPE_LATEST)

    @app.post("/api/v1/infer", response_model=GatewayInferenceResponse)
    async def infer(request: GatewayInferenceRequest) -> GatewayInferenceResponse:
        try:
            return await active_gateway.infer(request)
        except PromptInjectionError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "PROMPT_INJECTION_BLOCKED", "message": str(exc)},
            ) from exc
        except UnknownProviderError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "UNKNOWN_PROVIDER", "message": str(exc)},
            ) from exc
        except (CircuitBreakerOpenError, ProviderExecutionError, TimeoutError) as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"code": "PROVIDER_UNAVAILABLE", "message": str(exc)},
            ) from exc

    @app.post("/api/v1/eval/run", response_model=EvalMetricsSummary)
    async def run_eval(request: EvalRunRequest) -> EvalMetricsSummary:
        try:
            return await evaluator.evaluate(
                provider=request.provider,
                prompt_version=request.prompt_version,
                policy=request.policy,
            )
        except UnknownProviderError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "UNKNOWN_PROVIDER", "message": str(exc)},
            ) from exc

    @app.post("/api/v1/eval/compare", response_model=RegressionReport)
    async def compare_eval(request: EvalCompareRequest) -> RegressionReport:
        try:
            return await evaluator.compare_and_gate(
                baseline_provider=request.baseline_provider,
                baseline_prompt_version=request.baseline_prompt_version,
                candidate_provider=request.candidate_provider,
                candidate_prompt_version=request.candidate_prompt_version,
                policy=request.policy,
            )
        except UnknownProviderError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "UNKNOWN_PROVIDER", "message": str(exc)},
            ) from exc

    @app.get("/api/v1/circuit-breakers")
    async def circuit_breakers() -> dict[str, Any]:
        return {"circuit_breakers": active_gateway.circuit_breaker_snapshots()}

    return app


app = create_app()
