# Project Evolution (MVP -> Production)

## Phase 1: MVP (Implemented)
- Async FastAPI API with strict Pydantic v2 contracts (`classification`, `attribute_normalization`, `draft_description`).
- Two swappable local providers (`local-quality-v2`, `local-fast-v1`) plus HTTP adapters for OpenAI, Anthropic, and Ollama.
- Initial set of catalog cases and automated validation tests.

## Phase 2: Reliability, Security, and Gates (Implemented)
- Versioned synthetic dataset (`samples/eval_dataset_v1.json`) covering functional tasks, PII, and *prompt injection*.
- `PiiRedactor` (email, CPF, phone, card) and `PromptInjectionDetector`.
- `ResponseCache` (optional Redis + in-memory TTL with `prompt_version` invalidation and `bypass_cache`), per-provider concurrency semaphore, strict timeout, `CircuitBreaker` (`CLOSED -> OPEN -> HALF_OPEN`), and controlled fallback.
- Observability with OpenTelemetry + Prometheus (`/metrics`), async auditing in PostgreSQL/SQLite, and **Release Gates** comparison report (`/api/v1/eval/compare`).

## Phase 3: Recommended Next Steps
- **LLM-as-a-Judge Evaluation + Human Sampling:** Complement exact attribute accuracy with semantic rubrics for long-form commercial descriptions.
- **Dynamic Routing (Canary / Shadow Traffic):** Mirror 5% of real traffic in shadow mode to evaluate new models before enabling the promotion gate.
- **Real OTLP Export:** Connect OpenTelemetry `TracerProvider` and `MeterProvider` to an OTLP Collector (Grafana Tempo / Jaeger / Datadog).
- **Per-Tenant / Category Budgets:** Daily token and USD limits per marketplace seller.
