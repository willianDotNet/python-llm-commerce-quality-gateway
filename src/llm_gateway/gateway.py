"""Core AI Gateway orchestration for Gateway Varejo Orion."""

from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from llm_gateway.observability import GatewayObservability
from llm_gateway.providers import (
    AnthropicProvider,
    BaseModelProvider,
    OllamaProvider,
    OpenAIProvider,
    ProviderExecutionError,
    ProviderResult,
    SimulatedLocalProvider,
)
from llm_gateway.resilience import (
    CircuitBreaker,
    CircuitBreakerOpenError,
    ConcurrencyLimiterRegistry,
    ResponseCache,
    run_with_timeout,
)
from llm_gateway.schemas import (
    AttributeNormalizationOutput,
    DraftDescriptionOutput,
    GatewayInferenceRequest,
    GatewayInferenceResponse,
    ProductClassificationOutput,
    StructuredOutput,
    TaskType,
    TokenUsage,
)
from llm_gateway.security import PiiRedactor, PromptInjectionDetector, PromptInjectionError
from llm_gateway.storage import GatewayStorage


class UnknownProviderError(KeyError):
    """Raised when a requested model provider is not registered in the gateway."""


@dataclass(frozen=True)
class GatewaySettings:
    """Runtime settings for Gateway Varejo Orion."""

    default_provider: str = "local-quality-v2"
    fallback_provider: str | None = "local-fast-v1"
    request_timeout_s: float = 2.0
    max_concurrency_per_provider: int = 8
    cb_failure_threshold: int = 3
    cb_recovery_timeout_s: float = 15.0
    cache_ttl_s: int = 300


def validate_structured_output(task: TaskType, raw_output: dict[str, Any]) -> StructuredOutput:
    """Validate raw provider JSON against the strict Pydantic contract for the task."""
    if task == "classification":
        return ProductClassificationOutput.model_validate(raw_output)
    if task == "attribute_normalization":
        return AttributeNormalizationOutput.model_validate(raw_output)
    return DraftDescriptionOutput.model_validate(raw_output)


class CommerceQualityGateway:
    """Orchestrates security, cache, resilience, structured validation, and fallback."""

    def __init__(
        self,
        *,
        providers: dict[str, BaseModelProvider],
        settings: GatewaySettings | None = None,
        cache: ResponseCache | None = None,
        limiter: ConcurrencyLimiterRegistry | None = None,
        circuit_breakers: dict[str, CircuitBreaker] | None = None,
        pii_redactor: PiiRedactor | None = None,
        injection_detector: PromptInjectionDetector | None = None,
        observability: GatewayObservability | None = None,
        storage: GatewayStorage | None = None,
    ) -> None:
        self.settings = settings or GatewaySettings()
        self.providers = dict(providers)
        self.cache = cache or ResponseCache(ttl_s=self.settings.cache_ttl_s)
        self.limiter = limiter or ConcurrencyLimiterRegistry(
            max_concurrency=self.settings.max_concurrency_per_provider
        )
        self.circuit_breakers: dict[str, CircuitBreaker] = circuit_breakers or {}
        for name in self.providers:
            self.circuit_breakers.setdefault(
                name,
                CircuitBreaker(
                    provider_name=name,
                    failure_threshold=self.settings.cb_failure_threshold,
                    recovery_timeout_s=self.settings.cb_recovery_timeout_s,
                ),
            )
        self.pii_redactor = pii_redactor or PiiRedactor()
        self.injection_detector = injection_detector or PromptInjectionDetector()
        self.observability = observability or GatewayObservability()
        self.storage = storage

    def register_provider(self, provider: BaseModelProvider) -> None:
        """Register or replace a provider and ensure it has a circuit breaker."""
        self.providers[provider.name] = provider
        self.circuit_breakers.setdefault(
            provider.name,
            CircuitBreaker(
                provider_name=provider.name,
                failure_threshold=self.settings.cb_failure_threshold,
                recovery_timeout_s=self.settings.cb_recovery_timeout_s,
            ),
        )

    def get_provider(self, name: str) -> BaseModelProvider:
        if name not in self.providers:
            raise UnknownProviderError(f"Provider '{name}' is not registered.")
        return self.providers[name]

    def get_circuit_breaker(self, name: str) -> CircuitBreaker:
        if name not in self.circuit_breakers:
            raise UnknownProviderError(f"Circuit breaker for '{name}' does not exist.")
        return self.circuit_breakers[name]

    def circuit_breaker_snapshots(self) -> list[dict[str, Any]]:
        """Return diagnostic snapshots of all registered circuit breakers."""
        return [cb.snapshot() for cb in self.circuit_breakers.values()]

    async def infer(self, request: GatewayInferenceRequest) -> GatewayInferenceResponse:
        """Execute full guarded inference pipeline."""
        start = time.perf_counter()
        requested_provider = request.provider or self.settings.default_provider
        fallback_provider = (
            request.fallback_provider
            if request.fallback_provider is not None
            else self.settings.fallback_provider
        )
        primary_obj = self.get_provider(requested_provider)

        with self.observability.trace_inference(
            sku=request.sku,
            task=request.task,
            requested_provider=requested_provider,
        ):
            try:
                self.injection_detector.inspect_payload(request.title, request.raw_attributes)
            except PromptInjectionError:
                self.observability.record_security_block("prompt_injection")
                raise

            sanitized_title, sanitized_attrs, pii_fields = self.pii_redactor.redact_payload(
                request.title, request.raw_attributes
            )

            cache_key = self.cache.build_key(
                provider=requested_provider,
                model_version=primary_obj.model_version,
                prompt_version=request.prompt_version,
                task=request.task,
                title=sanitized_title,
                raw_attributes=sanitized_attrs,
            )

            if not request.bypass_cache:
                cached = await self.cache.get(cache_key)
                if cached is not None:
                    validated_cached = validate_structured_output(request.task, cached["output"])
                    latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
                    usage = TokenUsage.model_validate(cached["token_usage"])
                    response = GatewayInferenceResponse(
                        request_id=str(uuid.uuid4()),
                        sku=request.sku,
                        task=request.task,
                        requested_provider=requested_provider,
                        provider_used=requested_provider,
                        model_version=str(cached["model_version"]),
                        prompt_version=request.prompt_version,
                        output=validated_cached,
                        latency_ms=latency_ms,
                        estimated_cost_usd=0.0,
                        token_usage=usage,
                        cache_hit=True,
                        fallback_used=False,
                        fallback_reason=None,
                        pii_redacted_fields=pii_fields,
                        redacted_title=sanitized_title,
                    )
                    self.observability.record_inference(
                        task=request.task,
                        provider_used=requested_provider,
                        cache_hit=True,
                        fallback_used=False,
                        latency_ms=latency_ms,
                        estimated_cost_usd=0.0,
                    )
                    if self.storage is not None:
                        await self.storage.log_inference(response)
                    return response

            timeout_s = request.timeout_s or self.settings.request_timeout_s
            fallback_used = False
            fallback_reason: str | None = None
            provider_used = requested_provider

            try:
                provider_result, validated_output = await self._invoke_with_resilience(
                    provider_name=requested_provider,
                    request=request,
                    sanitized_title=sanitized_title,
                    sanitized_attrs=sanitized_attrs,
                    timeout_s=timeout_s,
                )
            except (
                CircuitBreakerOpenError,
                TimeoutError,
                ProviderExecutionError,
                ValidationError,
            ) as exc:
                if not fallback_provider or fallback_provider == requested_provider:
                    raise
                fallback_used = True
                fallback_reason = f"{type(exc).__name__}: {exc}"
                provider_used = fallback_provider
                provider_result, validated_output = await self._invoke_with_resilience(
                    provider_name=fallback_provider,
                    request=request,
                    sanitized_title=sanitized_title,
                    sanitized_attrs=sanitized_attrs,
                    timeout_s=timeout_s,
                )

            token_usage = TokenUsage(
                input_tokens=provider_result.input_tokens,
                output_tokens=provider_result.output_tokens,
                total_tokens=provider_result.input_tokens + provider_result.output_tokens,
            )

            if not fallback_used:
                await self.cache.set(
                    cache_key,
                    {
                        "output": validated_output.model_dump(mode="json"),
                        "model_version": provider_result.model_version,
                        "token_usage": token_usage.model_dump(mode="json"),
                    },
                )

            latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
            response = GatewayInferenceResponse(
                request_id=str(uuid.uuid4()),
                sku=request.sku,
                task=request.task,
                requested_provider=requested_provider,
                provider_used=provider_used,
                model_version=provider_result.model_version,
                prompt_version=request.prompt_version,
                output=validated_output,
                latency_ms=latency_ms,
                estimated_cost_usd=provider_result.estimated_cost_usd,
                token_usage=token_usage,
                cache_hit=False,
                fallback_used=fallback_used,
                fallback_reason=fallback_reason,
                pii_redacted_fields=pii_fields,
                redacted_title=sanitized_title,
            )
            self.observability.record_inference(
                task=request.task,
                provider_used=provider_used,
                cache_hit=False,
                fallback_used=fallback_used,
                latency_ms=latency_ms,
                estimated_cost_usd=provider_result.estimated_cost_usd,
            )
            if self.storage is not None:
                await self.storage.log_inference(response)
            return response

    async def _invoke_with_resilience(
        self,
        *,
        provider_name: str,
        request: GatewayInferenceRequest,
        sanitized_title: str,
        sanitized_attrs: dict[str, str],
        timeout_s: float,
    ) -> tuple[ProviderResult, StructuredOutput]:
        provider = self.get_provider(provider_name)
        cb = self.get_circuit_breaker(provider_name)
        if not cb.allow_request():
            raise CircuitBreakerOpenError(provider_name)

        async def _call() -> ProviderResult:
            return await run_with_timeout(
                provider.generate(
                    task=request.task,
                    sku=request.sku,
                    title=sanitized_title,
                    raw_attributes=sanitized_attrs,
                    prompt_version=request.prompt_version,
                ),
                timeout_s=timeout_s,
            )

        try:
            result = await self.limiter.run(provider_name, _call)
            validated = validate_structured_output(request.task, result.raw_output)
        except (TimeoutError, ProviderExecutionError, ValidationError):
            cb.record_failure()
            raise

        cb.record_success()
        return result, validated


def build_default_gateway(
    *,
    storage: GatewayStorage | None = None,
    cache: ResponseCache | None = None,
) -> CommerceQualityGateway:
    """Construct Gateway Varejo Orion with local simulated providers and optional remote ones."""
    settings = GatewaySettings(
        default_provider=os.getenv("ORION_DEFAULT_PROVIDER", "local-quality-v2"),
        fallback_provider=os.getenv("ORION_FALLBACK_PROVIDER", "local-fast-v1") or None,
        request_timeout_s=float(os.getenv("ORION_REQUEST_TIMEOUT_S", "2.0")),
        max_concurrency_per_provider=int(os.getenv("ORION_MAX_CONCURRENCY_PER_PROVIDER", "8")),
        cb_failure_threshold=int(os.getenv("ORION_CB_FAILURE_THRESHOLD", "3")),
        cb_recovery_timeout_s=float(os.getenv("ORION_CB_RECOVERY_TIMEOUT_S", "15.0")),
        cache_ttl_s=int(os.getenv("ORION_CACHE_TTL_S", "300")),
    )

    providers: dict[str, BaseModelProvider] = {
        "local-quality-v2": SimulatedLocalProvider(
            name="local-quality-v2",
            model_version="orion-local-2.0",
            high_accuracy=True,
            simulated_delay_s=0.008,
            input_cost_per_1k_usd=0.0004,
            output_cost_per_1k_usd=0.0008,
        ),
        "local-fast-v1": SimulatedLocalProvider(
            name="local-fast-v1",
            model_version="orion-local-1.0",
            high_accuracy=False,
            simulated_delay_s=0.003,
            input_cost_per_1k_usd=0.0001,
            output_cost_per_1k_usd=0.0002,
        ),
        "local-regression-candidate": SimulatedLocalProvider(
            name="local-regression-candidate",
            model_version="orion-candidate-bad",
            high_accuracy=False,
            simulated_delay_s=0.005,
            input_cost_per_1k_usd=0.0030,
            output_cost_per_1k_usd=0.0060,
            degrade_quality=True,
        ),
    }

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        providers["openai"] = OpenAIProvider(
            api_key=openai_key,
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    if anthropic_key:
        providers["anthropic"] = AnthropicProvider(
            api_key=anthropic_key,
            base_url=os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1"),
        )
    ollama_url = os.getenv("OLLAMA_BASE_URL")
    if ollama_url:
        providers["ollama"] = OllamaProvider(base_url=ollama_url)

    return CommerceQualityGateway(
        providers=providers,
        settings=settings,
        cache=cache,
        storage=storage,
    )
