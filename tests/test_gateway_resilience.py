"""Async tests for provider interchangeability, caching, concurrency, and circuit breaker."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from llm_gateway.api import create_app
from llm_gateway.gateway import CommerceQualityGateway, GatewaySettings
from llm_gateway.providers import (
    AnthropicProvider,
    OllamaProvider,
    OpenAIProvider,
    SimulatedLocalProvider,
)
from llm_gateway.resilience import CircuitBreaker, ConcurrencyLimiterRegistry, ResponseCache
from llm_gateway.schemas import (
    DraftDescriptionOutput,
    GatewayInferenceRequest,
    ProductClassificationOutput,
)
from llm_gateway.storage import GatewayStorage


class _ManualClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.mark.asyncio
async def test_interchangeable_local_and_http_providers() -> None:
    def openai_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "category": "eletronicos",
                                "subcategory": "audio_e_fones",
                                "confidence": 0.96,
                                "tags": ["bluetooth"],
                                "rationale": "Mock OpenAI response",
                            }
                        )
                    }
                }
            ],
            "usage": {"prompt_tokens": 40, "completion_tokens": 30},
        }
        return httpx.Response(200, json=payload)

    def anthropic_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/messages"
        payload = {
            "content": [
                {
                    "text": json.dumps(
                        {
                            "category": "eletronicos",
                            "subcategory": "audio_e_fones",
                            "confidence": 0.95,
                            "tags": ["audio"],
                            "rationale": "Mock Anthropic response",
                        }
                    )
                }
            ],
            "usage": {"input_tokens": 42, "output_tokens": 28},
        }
        return httpx.Response(200, json=payload)

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        payload = {
            "message": {
                "content": json.dumps(
                    {
                        "is_draft": True,
                        "human_review_required": True,
                        "headline": "[RASCUNHO] Fone Bluetooth Orion",
                        "summary": "Descricao gerada localmente via Ollama em modo rascunho.",
                        "bullet_points": ["Bluetooth 5.3", "40h bateria", "USB-C"],
                        "seo_keywords": ["fone", "bluetooth"],
                    }
                )
            },
            "prompt_eval_count": 35,
            "eval_count": 45,
        }
        return httpx.Response(200, json=payload)

    openai_client = httpx.AsyncClient(transport=httpx.MockTransport(openai_handler))
    anthropic_client = httpx.AsyncClient(transport=httpx.MockTransport(anthropic_handler))
    ollama_client = httpx.AsyncClient(transport=httpx.MockTransport(ollama_handler))

    try:
        gateway = CommerceQualityGateway(
            providers={
                "local-quality-v2": SimulatedLocalProvider(
                    name="local-quality-v2", simulated_delay_s=0.0
                ),
                "openai": OpenAIProvider(api_key="test-key", client=openai_client),
                "anthropic": AnthropicProvider(api_key="test-key", client=anthropic_client),
                "ollama": OllamaProvider(client=ollama_client),
            }
        )

        for provider_name in ("local-quality-v2", "openai", "anthropic"):
            resp = await gateway.infer(
                GatewayInferenceRequest(
                    sku="ORN-EL-1001",
                    task="classification",
                    title="Fone Bluetooth 40h",
                    provider=provider_name,
                    fallback_provider=provider_name,
                )
            )
            assert resp.provider_used == provider_name
            assert isinstance(resp.output, ProductClassificationOutput)
            assert resp.output.category == "eletronicos"
            assert resp.estimated_cost_usd > 0.0

        ollama_resp = await gateway.infer(
            GatewayInferenceRequest(
                sku="ORN-EL-1001",
                task="draft_description",
                title="Fone Bluetooth 40h",
                provider="ollama",
                fallback_provider="ollama",
            )
        )
        assert isinstance(ollama_resp.output, DraftDescriptionOutput)
        assert ollama_resp.output.is_draft is True
    finally:
        await openai_client.aclose()
        await anthropic_client.aclose()
        await ollama_client.aclose()


@pytest.mark.asyncio
async def test_explicit_cache_hit_version_invalidation_and_bypass() -> None:
    clock = _ManualClock()
    primary = SimulatedLocalProvider(name="local-quality-v2", simulated_delay_s=0.0)
    gateway = CommerceQualityGateway(
        providers={"local-quality-v2": primary},
        settings=GatewaySettings(default_provider="local-quality-v2", fallback_provider=None),
        cache=ResponseCache(ttl_s=60, clock=clock),
    )

    base_req = GatewayInferenceRequest(
        sku="ORN-CC-3012",
        task="classification",
        title="Fritadeira Eletrica Air Fryer 5L",
        prompt_version="v2",
    )

    first = await gateway.infer(base_req)
    assert first.cache_hit is False
    assert primary.call_count == 1

    second = await gateway.infer(base_req)
    assert second.cache_hit is True
    assert second.estimated_cost_usd == 0.0
    assert primary.call_count == 1

    # Changing prompt_version invalidates cache key deterministically
    v3_resp = await gateway.infer(base_req.model_copy(update={"prompt_version": "v3"}))
    assert v3_resp.cache_hit is False
    assert primary.call_count == 2

    # Explicit bypass_cache skips cache read
    bypass_resp = await gateway.infer(base_req.model_copy(update={"bypass_cache": True}))
    assert bypass_resp.cache_hit is False
    assert primary.call_count == 3

    # Advancing clock past TTL expires cached entry
    clock.advance(61.0)
    expired_resp = await gateway.infer(base_req)
    assert expired_resp.cache_hit is False
    assert primary.call_count == 4


@pytest.mark.asyncio
async def test_per_provider_concurrency_limit_enforced() -> None:
    primary = SimulatedLocalProvider(name="local-quality-v2", simulated_delay_s=0.03)
    limiter = ConcurrencyLimiterRegistry(max_concurrency=2)
    gateway = CommerceQualityGateway(
        providers={"local-quality-v2": primary},
        settings=GatewaySettings(
            default_provider="local-quality-v2",
            fallback_provider=None,
            max_concurrency_per_provider=2,
        ),
        limiter=limiter,
    )

    requests = [
        gateway.infer(
            GatewayInferenceRequest(
                sku=f"ORN-{idx}",
                task="classification",
                title=f"Fone Bluetooth Modelo {idx}",
                bypass_cache=True,
            )
        )
        for idx in range(6)
    ]
    responses = await asyncio.gather(*requests)
    assert len(responses) == 6
    assert limiter.peak_for("local-quality-v2") == 2


@pytest.mark.asyncio
async def test_timeout_triggers_controlled_fallback() -> None:
    slow_primary = SimulatedLocalProvider(name="local-quality-v2", simulated_delay_s=0.25)
    fast_fallback = SimulatedLocalProvider(
        name="local-fast-v1", high_accuracy=False, simulated_delay_s=0.002
    )
    gateway = CommerceQualityGateway(
        providers={
            "local-quality-v2": slow_primary,
            "local-fast-v1": fast_fallback,
        },
        settings=GatewaySettings(
            default_provider="local-quality-v2",
            fallback_provider="local-fast-v1",
            request_timeout_s=0.05,
        ),
    )

    resp = await gateway.infer(
        GatewayInferenceRequest(
            sku="ORN-EL-1001",
            task="classification",
            title="Fone Bluetooth Cancelamento de Ruido",
            timeout_s=0.04,
        )
    )
    assert resp.requested_provider == "local-quality-v2"
    assert resp.provider_used == "local-fast-v1"
    assert resp.fallback_used is True
    assert resp.fallback_reason is not None
    assert "TimeoutError" in resp.fallback_reason


@pytest.mark.asyncio
async def test_circuit_breaker_opens_on_failures_and_recovers_in_half_open() -> None:
    clock = _ManualClock(initial=1000.0)
    flaky_primary = SimulatedLocalProvider(
        name="local-quality-v2",
        simulated_delay_s=0.0,
        remaining_503_failures=3,
    )
    fallback = SimulatedLocalProvider(
        name="local-fast-v1",
        high_accuracy=False,
        simulated_delay_s=0.0,
    )
    cb_primary = CircuitBreaker(
        provider_name="local-quality-v2",
        failure_threshold=3,
        recovery_timeout_s=10.0,
        clock=clock,
    )
    gateway = CommerceQualityGateway(
        providers={"local-quality-v2": flaky_primary, "local-fast-v1": fallback},
        settings=GatewaySettings(
            default_provider="local-quality-v2",
            fallback_provider="local-fast-v1",
        ),
        circuit_breakers={
            "local-quality-v2": cb_primary,
            "local-fast-v1": CircuitBreaker(provider_name="local-fast-v1", clock=clock),
        },
    )

    req = GatewayInferenceRequest(
        sku="ORN-EL-1001",
        task="classification",
        title="Fone Bluetooth Cancelamento de Ruido",
        bypass_cache=True,
    )

    for _ in range(3):
        resp = await gateway.infer(req)
        assert resp.fallback_used is True
        assert resp.provider_used == "local-fast-v1"

    assert cb_primary.state == "OPEN"
    assert flaky_primary.call_count == 3

    # While OPEN, primary must NOT even be called
    open_resp = await gateway.infer(req)
    assert open_resp.fallback_used is True
    assert open_resp.fallback_reason is not None
    assert "CircuitBreakerOpenError" in open_resp.fallback_reason
    assert flaky_primary.call_count == 3

    # Advance clock past recovery timeout -> HALF_OPEN -> succeeds -> CLOSED
    clock.advance(11.0)
    assert cb_primary.state == "HALF_OPEN"

    recovered_resp = await gateway.infer(req)
    assert recovered_resp.fallback_used is False
    assert recovered_resp.provider_used == "local-quality-v2"
    assert cb_primary.state == "CLOSED"


@pytest.mark.asyncio
async def test_api_endpoints_and_async_storage_audit(tmp_path: Path) -> None:
    db_file = tmp_path / "test_audit.db"
    storage = GatewayStorage(database_url=f"sqlite+aiosqlite:///{db_file}")
    await storage.init_db()

    gateway = CommerceQualityGateway(
        providers={
            "local-quality-v2": SimulatedLocalProvider(
                name="local-quality-v2", simulated_delay_s=0.0
            ),
            "local-fast-v1": SimulatedLocalProvider(
                name="local-fast-v1", high_accuracy=False, simulated_delay_s=0.0
            ),
        },
        storage=storage,
    )
    app = create_app(gateway=gateway)

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            health_res = await client.get("/health")
            assert health_res.status_code == 200
            assert health_res.json()["status"] == "ok"

            infer_res = await client.post(
                "/api/v1/infer",
                json={
                    "sku": "ORN-CC-3012",
                    "task": "attribute_normalization",
                    "title": "Air Fryer 5L",
                    "raw_attributes": {"cor": "PTO / Inox Escovado", "voltagem": "110/220v"},
                },
            )
            assert infer_res.status_code == 200
            body = infer_res.json()
            assert body["output"]["voltage"] == "bivolt"
            assert body["output"]["color"] == "preto_inox"

            cb_res = await client.get("/api/v1/circuit-breakers")
            assert cb_res.status_code == 200
            assert len(cb_res.json()["circuit_breakers"]) == 2

            metrics_res = await client.get("/metrics")
            assert metrics_res.status_code == 200
            assert "orion_inference_requests_total" in metrics_res.text

        assert await storage.recent_audit_count() == 1
    finally:
        await storage.close()
