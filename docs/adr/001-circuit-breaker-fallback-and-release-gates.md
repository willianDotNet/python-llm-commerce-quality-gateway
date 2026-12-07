# ADR 001: Circuit Breaker, Judicious Fallback, and Objective Release Gates

- **Status:** Accepted
- **Context:** AI applications in e-commerce catalogs suffer from variable latency, transient unavailability (HTTP 503 / timeouts), accidental leakage of personal data present in supplier notes, *prompt injection* attacks in product titles, and silent regressions when prompts or models are swapped.

## Decision

1. **Circuit Breaker + Semaphore + Timeout per Provider:**
   Each registered provider has its own `CircuitBreaker` (`CLOSED -> OPEN -> HALF_OPEN`), max-concurrency `asyncio.Semaphore`, and `asyncio.wait_for`. This prevents slowness in one external provider from exhausting the API worker pool.
2. **Judicious (and Never Silent) Fallback:**
   When the primary provider fails due to timeout, HTTP 5xx, open circuit breaker, or invalid JSON output, the gateway triggers the fallback provider (`local-fast-v1`), but explicitly records `fallback_used=True` and `fallback_reason` in the response and audit logs — and **does not write** the fallback result under the primary provider's cache key.
3. **Strict Security Blocking and Mandatory Drafts:**
   *Prompt injection* is blocked with HTTP 400 before reaching any provider. PII (email, CPF, phone, card) is masked before sending. Commercial descriptions have `is_draft: Literal[True]` validated by Pydantic to guarantee human review.
4. **Release Gates as Promotion Criteria:**
   No new prompt or model version is promoted without passing `EvalGatePolicy` thresholds: `schema_pass_rate`, `accuracy`, `p95_latency_ms`, `cost_per_1k_usd`, `injection_block_rate == 1.0`, and `pii_redaction_rate == 1.0`.

## Consequences

- **Positive:** Protection against cascading failures, full auditability of cost/latency/fallback, and deterministic prevention of quality or security regressions.
- **Negative:** Increases initial configuration complexity and requires ongoing maintenance of the versioned dataset (`samples/eval_dataset_v1.json`) to reflect new catalog edge cases.
