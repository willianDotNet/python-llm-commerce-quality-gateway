# Technical Trade-offs — Gateway Varejo Órion

| Decision | Alternative Considered | Benefit Chosen | Assumed Cost / Limitation |
|---|---|---|---|
| **Deterministic local providers + `httpx` adapters** | Couple tests and development solely to the OpenAI/Anthropic API | 100% reproducible, fast, free local execution testable without external keys | Simulated provider quality uses deterministic heuristics and does not replace validation with real LLMs in staging |
| **Rule/regex Prompt-Injection detection before LLM** | Use a second LLM as a classifier ("LLM Guard") | Sub-millisecond latency, zero cost, and `injection_block_rate == 1.0` for known patterns | Novel or obfuscated semantic attacks may require evolving toward dedicated classifiers |
| **Cache key including `prompt_version` and `model_version`** | Cache only by `sku` or `title` | Automatic, safe invalidation when evolving prompts/models without serving stale responses | Cache hit rate temporarily drops right after a prompt version bump |
| **Fallback not written to primary's cache key** | Store fallback response under the same key | Prevents transient degradation from freezing lower-quality responses in cache | While the circuit is open, calls continue routing to fallback until `HALF_OPEN` recovers |
| **Async SQLAlchemy 2 with SQLite fallback** | Require running PostgreSQL even for unit tests | Enables immediate `pytest` and local dev while keeping the same ORM for `asyncpg` | PostgreSQL-specific features (e.g., partitioning or indexed JSONB) are not exercised in SQLite mode |
