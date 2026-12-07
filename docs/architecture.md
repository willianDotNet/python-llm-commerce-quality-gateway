# Architecture — Gateway Varejo Órion

**Gateway Varejo Órion** centralizes AI inference calls for e-commerce catalog workflows (taxonomic classification, attribute normalization, and commercial draft generation), enforcing security guardrails, typed contracts, resilience, and continuous evaluation before any prompt or model change reaches production.

## Inference and Resilience Flow

```mermaid
flowchart TD
    A["Client / FastAPI POST /api/v1/infer"] --> B["PromptInjectionDetector"]
    B -->|Threat detected| X["HTTP 400 PROMPT_INJECTION_BLOCKED"]
    B -->|Clean| C["PiiRedactor (Email, CPF, Phone, Card)"]
    C --> D{"bypass_cache == false?"}
    D -->|Yes| E{"Cache Hit (Redis / In-Memory TTL)?"}
    E -->|Hit| R1["GatewayInferenceResponse (cost=0, cache_hit=true)"]
    E -->|Miss| F{"CircuitBreaker.allow_request()"}
    D -->|No| F
    F -->|OPEN| FB["Controlled Fallback (local-fast-v1)"]
    F -->|CLOSED / HALF_OPEN| G["ConcurrencyLimiter (asyncio.Semaphore)"]
    G --> H["Strict Timeout (asyncio.wait_for)"]
    H --> I["Provider Adapter (Local / OpenAI / Anthropic / Ollama)"]
    I -->|Error / Timeout / Invalid Schema| CB["CircuitBreaker.record_failure()"]
    CB --> FB
    I -->|Success| J["Pydantic v2 Validation (is_draft=True required)"]
    J --> K["Cache Set + OpenTelemetry + Prometheus + Audit Log"]
    K --> R2["GatewayInferenceResponse"]
```

## Circuit Breaker State Machine

```mermaid
stateDiagram-v2
    [*] --> CLOSED
    CLOSED --> OPEN: "failure_count >= failure_threshold (503 / Timeout / SchemaError)"
    OPEN --> HALF_OPEN: "elapsed >= recovery_timeout_s"
    HALF_OPEN --> CLOSED: "Probe call succeeded"
    HALF_OPEN --> OPEN: "Probe call failed"
```

## Main Components

- [`schemas.py`](../src/llm_gateway/schemas.py): Pydantic v2 contracts with `extra="forbid"` and mandatory `is_draft: Literal[True]` for commercial descriptions.
- [`security.py`](../src/llm_gateway/security.py): `PromptInjectionDetector` and `PiiRedactor` executed before any external call or cache write.
- [`resilience.py`](../src/llm_gateway/resilience.py): `CircuitBreaker`, `ConcurrencyLimiterRegistry`, `run_with_timeout`, and `ResponseCache` keyed by `prompt_version` and `model_version`.
- [`providers.py`](../src/llm_gateway/providers.py): `BaseModelProvider` interface with async `httpx.AsyncClient` adapters (`OpenAIProvider`, `AnthropicProvider`, `OllamaProvider`) and deterministic local providers (`local-quality-v2`, `local-fast-v1`, `local-regression-candidate`).
- [`evaluator.py`](../src/llm_gateway/evaluator.py): Evaluation suite on `samples/eval_dataset_v1.json` with objective **Release Gates** verification and Markdown/JSON comparison report generation.
- [`storage.py`](../src/llm_gateway/storage.py): Async persistence via SQLAlchemy 2 (PostgreSQL `asyncpg` in production / SQLite `aiosqlite` as local fallback).
- [`observability.py`](../src/llm_gateway/observability.py): OpenTelemetry spans and metrics + Prometheus exposure at `/metrics`.
