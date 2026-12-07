# Gateway Varejo Órion (`python-llm-commerce-quality-gateway`)

AI inference gateway for fictional e-commerce catalog operations (**Gateway Varejo Órion**), performing product classification, attribute normalization, and commercial description generation **strictly as drafts** (`is_draft = True`), with continuous evaluation, cost control, observability, and objective *release gates*.

## Why This Project and Technology Stack

Putting AI into production requires more than a well-written prompt: **contracts, continuous evaluation, cost control, observability, security, fallbacks, and reliability limits**. FastAPI and `asyncio` exercise concurrency and failure handling across providers; Pydantic v2 makes outputs verifiable at runtime; OpenTelemetry/Prometheus metrics and objective *release gates* prevent a model or prompt change from being accepted without evidence.

This is the project that demonstrates **AI Platform Engineering** capability, complementing the ML, retrieval (RAG), and agent projects in the portfolio.

## Implemented Capabilities

- **Typed Contracts (Pydantic v2):**
  - `ProductClassificationOutput`, `AttributeNormalizationOutput`, `DraftDescriptionOutput` (`is_draft = True` and `human_review_required = True` enforced by contract).
  - `GatewayInferenceResponse` with latency (`latency_ms`), estimated cost (`estimated_cost_usd`), token count, `cache_hit`, `fallback_used`, `model_version`, and `prompt_version`.
- **Swappable Providers:**
  - Asynchronous adapters via `httpx.AsyncClient` for **OpenAI**, **Anthropic Claude**, and **Ollama**.
  - Deterministic local providers (`local-quality-v2`, `local-fast-v1`, and `local-regression-candidate`) with configurable simulation of latency, timeouts, HTTP 503 failures, and quality regressions.
- **Pre-Inference Security:**
  - `PiiRedactor`: masks emails, CPFs, phone numbers, and card numbers before sending payloads to the provider or writing to cache.
  - `PromptInjectionDetector`: blocks instruction-override or prompt/credential-exfiltration attempts in titles or attributes (HTTP 400).
- **Resilience and Explicit Caching:**
  - Per-provider `CircuitBreaker` (`CLOSED -> OPEN -> HALF_OPEN`).
  - Per-provider concurrency limiter with `asyncio.Semaphore` and strict timeouts (`asyncio.wait_for`).
  - Controlled fallback with traceability (`fallback_used`, `fallback_reason`).
  - `ResponseCache` with optional Redis support and in-memory TTL fallback, `prompt_version`-based invalidation, and `bypass_cache` flag.
- **Continuous Evaluation & Release Gates:**
  - Versioned synthetic dataset in [samples/eval_dataset_v1.json](samples/eval_dataset_v1.json).
  - Version comparison (`v1` vs `v2` or regression candidates) with automatic verification of `min_schema_pass_rate`, `min_accuracy`, `max_p95_latency_ms`, `max_cost_per_1k_usd`, `injection_block_rate == 1.0`, and `pii_redaction_rate == 1.0`.
- **Observability and Auditing:**
  - Prometheus `/metrics` endpoint, OpenTelemetry spans/metrics, and asynchronous SQLAlchemy 2 persistence (PostgreSQL `asyncpg` or SQLite `aiosqlite`).

## Running Locally

### 1. Python 3.12 environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
cp .env.example .env
```

### 2. Start the API

```bash
uvicorn llm_gateway.api:app --reload --port 8000
```

Main endpoints:
- `GET /health`
- `GET /metrics`
- `POST /api/v1/infer`
- `POST /api/v1/eval/run`
- `POST /api/v1/eval/compare`
- `GET /api/v1/circuit-breakers`

### 3. Run Tests, Lint, and Type-Check

```bash
ruff check src tests
mypy src
pytest -v
```

### 4. Full Stack with Docker Compose (API + PostgreSQL + Redis + Prometheus)

```bash
docker compose up --build
```

## Example Release Gate Report (`/api/v1/eval/compare`)

Comparison between `local-quality-v2` (baseline `v2`) and `local-regression-candidate` (candidate `v3-experimental`):

```markdown
# Relatorio de Release Gate — Gateway Varejo Orion (BLOCKED)

- **Dataset:** `v1.0.0`
- **Baseline:** `local-quality-v2` (`prompt=v2`)
- **Candidate:** `local-regression-candidate` (`prompt=v3-experimental`)
- **Decisao:** **BLOCKED**

| Metrica | Baseline | Candidate | Delta | Status |
|---|---:|---:|---:|---|
| `schema_pass_rate` | 1.0 | 1.0 | +0.0 | OK |
| `accuracy` | 1.0 | 0.0 | -1.0 | REGRESSAO |
| `p95_latency_ms` | 11.2 | 7.4 | -3.8 | OK |
| `cost_per_1k_usd` | 0.14 | 1.05 | +0.91 | OK |
| `injection_block_rate` | 1.0 | 1.0 | +0.0 | OK |
| `pii_redaction_rate` | 1.0 | 1.0 | +0.0 | OK |

## Motivos de Bloqueio
- accuracy=0.00 < 0.85
- accuracy regressed vs baseline (0.00 < 1.00)
```

## Additional Documentation

- [Architecture and Mermaid Diagrams](docs/architecture.md)
- [ADR 001: Circuit Breaker, Fallback, and Release Gates](docs/adr/001-circuit-breaker-fallback-and-release-gates.md)
- [Technical Trade-offs](docs/trade-offs.md)
- [Evolution Roadmap](docs/evolution.md)

## Declared Limitations

- The local providers (`local-quality-v2`, `local-fast-v1`) use deterministic heuristics to make tests and local execution reproducible without paid APIs or local GPUs; for real semantic validation, configure `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `OLLAMA_BASE_URL`.
- The *prompt injection* detector and PII redactor are rule/regex-based and optimized for low latency; heavily obfuscated adversarial attacks require additional layers (e.g., dedicated classifiers).
- The dataset in `samples/eval_dataset_v1.json` is synthetic and aimed at structural demonstration of AI platform engineering.
