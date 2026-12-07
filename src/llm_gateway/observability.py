"""OpenTelemetry tracing/metrics and Prometheus instrumentation."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import Span
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest


class GatewayObservability:
    """Encapsulates OpenTelemetry Tracer/Meter and Prometheus metrics."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()

        tracer_provider = TracerProvider()
        self.tracer = tracer_provider.get_tracer("orion.llm_gateway")

        meter_provider = MeterProvider()
        self.meter = meter_provider.get_meter("orion.llm_gateway")
        self.otel_request_counter = self.meter.create_counter(
            name="orion_gateway_requests",
            description="Total gateway inference requests",
        )
        self.otel_latency_hist = self.meter.create_histogram(
            name="orion_gateway_latency_ms",
            description="Gateway inference latency in milliseconds",
        )

        self.prom_requests = Counter(
            "orion_inference_requests_total",
            "Total AI inference requests handled by Gateway Varejo Orion",
            labelnames=("task", "provider_used", "cache_hit", "fallback_used"),
            registry=self.registry,
        )
        self.prom_blocked = Counter(
            "orion_security_blocked_total",
            "Total requests blocked by security guardrails",
            labelnames=("reason",),
            registry=self.registry,
        )
        self.prom_cost_usd = Counter(
            "orion_estimated_cost_usd_total",
            "Accumulated estimated USD cost across inference requests",
            labelnames=("provider_used",),
            registry=self.registry,
        )
        self.prom_latency_ms = Histogram(
            "orion_inference_latency_ms",
            "Inference latency distribution in milliseconds",
            labelnames=("task", "provider_used"),
            buckets=(5.0, 15.0, 30.0, 60.0, 120.0, 250.0, 500.0, 1000.0, 2500.0),
            registry=self.registry,
        )

    @contextmanager
    def trace_inference(self, sku: str, task: str, requested_provider: str) -> Iterator[Span]:
        """Create an OpenTelemetry span for an inference request."""
        with self.tracer.start_as_current_span("gateway.infer") as span:
            span.set_attribute("orion.sku", sku)
            span.set_attribute("orion.task", task)
            span.set_attribute("orion.requested_provider", requested_provider)
            yield span

    def record_inference(
        self,
        *,
        task: str,
        provider_used: str,
        cache_hit: bool,
        fallback_used: bool,
        latency_ms: float,
        estimated_cost_usd: float,
    ) -> None:
        """Record inference telemetry across OpenTelemetry and Prometheus."""
        attrs = {
            "task": task,
            "provider_used": provider_used,
            "cache_hit": str(cache_hit).lower(),
            "fallback_used": str(fallback_used).lower(),
        }
        self.otel_request_counter.add(1, attributes=attrs)
        self.otel_latency_hist.record(
            latency_ms,
            attributes={"task": task, "provider": provider_used},
        )

        self.prom_requests.labels(
            task=task,
            provider_used=provider_used,
            cache_hit=str(cache_hit).lower(),
            fallback_used=str(fallback_used).lower(),
        ).inc()
        self.prom_latency_ms.labels(task=task, provider_used=provider_used).observe(latency_ms)
        if not cache_hit:
            self.prom_cost_usd.labels(provider_used=provider_used).inc(estimated_cost_usd)

    def record_security_block(self, reason: str) -> None:
        """Increment security block counter."""
        self.prom_blocked.labels(reason=reason).inc()

    def render_prometheus_metrics(self) -> bytes:
        """Export Prometheus exposition payload."""
        return generate_latest(self.registry)


def get_global_tracer() -> trace.Tracer:
    """Return active global OpenTelemetry tracer."""
    return trace.get_tracer("orion.llm_gateway")


def get_global_meter() -> metrics.Meter:
    """Return active global OpenTelemetry meter."""
    return metrics.get_meter("orion.llm_gateway")
