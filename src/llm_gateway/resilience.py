"""Resilience primitives: Circuit Breaker, Concurrency Limiter, Timeouts, and Cache."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from redis.asyncio import Redis

CircuitState = Literal["CLOSED", "OPEN", "HALF_OPEN"]


class CircuitBreakerOpenError(RuntimeError):
    """Raised when a provider circuit breaker is open and blocks execution."""

    def __init__(self, provider: str) -> None:
        self.provider = provider
        super().__init__(f"Circuit breaker is OPEN for provider '{provider}'.")


class CircuitBreaker:
    """Explicit CLOSED -> OPEN -> HALF_OPEN state machine per provider."""

    def __init__(
        self,
        provider_name: str,
        failure_threshold: int = 3,
        recovery_timeout_s: float = 15.0,
        half_open_max_calls: int = 1,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        self.provider_name = provider_name
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self.half_open_max_calls = half_open_max_calls
        self._clock = clock

        self._state: CircuitState = "CLOSED"
        self._failure_count = 0
        self._success_count = 0
        self._opened_at: float | None = None
        self._half_open_in_flight = 0

    @property
    def state(self) -> CircuitState:
        """Current circuit breaker state, promoting OPEN -> HALF_OPEN when cooldown expires."""
        if (
            self._state == "OPEN"
            and self._opened_at is not None
            and (self._clock() - self._opened_at) >= self.recovery_timeout_s
        ):
            self._state = "HALF_OPEN"
            self._half_open_in_flight = 0
        return self._state

    def allow_request(self) -> bool:
        """Return whether a call is permitted under the current circuit state."""
        current = self.state
        if current == "CLOSED":
            return True
        if current == "OPEN":
            return False
        if self._half_open_in_flight < self.half_open_max_calls:
            self._half_open_in_flight += 1
            return True
        return False

    def record_success(self) -> None:
        """Record a successful invocation, closing the circuit if half-open."""
        self._failure_count = 0
        self._success_count += 1
        if self._state == "HALF_OPEN":
            self._state = "CLOSED"
            self._opened_at = None
            self._half_open_in_flight = 0

    def record_failure(self) -> None:
        """Record a failed invocation, opening the circuit when threshold is reached."""
        self._failure_count += 1
        if self._state == "HALF_OPEN" or self._failure_count >= self.failure_threshold:
            self._state = "OPEN"
            self._opened_at = self._clock()
            self._half_open_in_flight = 0

    def reset(self) -> None:
        """Reset circuit breaker state back to CLOSED."""
        self._state = "CLOSED"
        self._failure_count = 0
        self._opened_at = None
        self._half_open_in_flight = 0

    def snapshot(self) -> dict[str, Any]:
        """Return serializable diagnostic state for observability endpoints."""
        return {
            "provider": self.provider_name,
            "state": self.state,
            "failure_count": self._failure_count,
            "success_count": self._success_count,
            "failure_threshold": self.failure_threshold,
            "recovery_timeout_s": self.recovery_timeout_s,
        }


class ConcurrencyLimiterRegistry:
    """Per-provider asyncio.Semaphore limiter with peak concurrency tracking."""

    def __init__(self, max_concurrency: int = 8) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self.max_concurrency = max_concurrency
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        self._in_flight: dict[str, int] = {}
        self._peak_in_flight: dict[str, int] = {}

    def get_semaphore(self, provider: str) -> asyncio.Semaphore:
        if provider not in self._semaphores:
            self._semaphores[provider] = asyncio.Semaphore(self.max_concurrency)
            self._in_flight[provider] = 0
            self._peak_in_flight[provider] = 0
        return self._semaphores[provider]

    async def run[T](self, provider: str, fn: Callable[[], Awaitable[T]]) -> T:
        """Execute an awaitable under the provider's concurrency semaphore."""
        sem = self.get_semaphore(provider)
        async with sem:
            self._in_flight[provider] += 1
            if self._in_flight[provider] > self._peak_in_flight[provider]:
                self._peak_in_flight[provider] = self._in_flight[provider]
            try:
                return await fn()
            finally:
                self._in_flight[provider] -= 1

    def peak_for(self, provider: str) -> int:
        """Return maximum observed concurrent executions for a provider."""
        return self._peak_in_flight.get(provider, 0)


async def run_with_timeout[T](awaitable: Awaitable[T], timeout_s: float) -> T:
    """Enforce a strict timeout around an async provider operation."""
    return await asyncio.wait_for(awaitable, timeout=timeout_s)


@dataclass
class _CacheEntry:
    payload: str
    expires_at: float


class ResponseCache:
    """Explicit TTL cache with prompt_version-aware keys and optional Redis backend."""

    def __init__(
        self,
        ttl_s: int = 300,
        redis_client: Redis | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.ttl_s = ttl_s
        self._redis = redis_client
        self._clock = clock
        self._memory: dict[str, _CacheEntry] = {}

    @staticmethod
    def build_key(
        *,
        provider: str,
        model_version: str,
        prompt_version: str,
        task: str,
        title: str,
        raw_attributes: dict[str, str],
    ) -> str:
        """Build deterministic cache key incorporating provider, model, and prompt version."""
        canonical = json.dumps(
            {
                "provider": provider,
                "model_version": model_version,
                "prompt_version": prompt_version,
                "task": task,
                "title": title,
                "raw_attributes": raw_attributes,
            },
            sort_keys=True,
            ensure_ascii=True,
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return f"orion:infer:{provider}:{prompt_version}:{digest}"

    async def get(self, key: str) -> dict[str, Any] | None:
        """Fetch cached payload if present and unexpired."""
        if self._redis is not None:
            raw_redis = await self._redis.get(key)
            if raw_redis is not None:
                decoded = (
                    raw_redis.decode("utf-8") if isinstance(raw_redis, bytes) else str(raw_redis)
                )
                loaded = json.loads(decoded)
                return loaded if isinstance(loaded, dict) else None
            return None

        entry = self._memory.get(key)
        if entry is None:
            return None
        if self._clock() >= entry.expires_at:
            self._memory.pop(key, None)
            return None
        loaded = json.loads(entry.payload)
        return loaded if isinstance(loaded, dict) else None

    async def set(self, key: str, value: dict[str, Any]) -> None:
        """Store serialized payload with configured TTL."""
        serialized = json.dumps(value, ensure_ascii=True)
        if self._redis is not None:
            await self._redis.set(key, serialized, ex=self.ttl_s)
            return
        self._memory[key] = _CacheEntry(
            payload=serialized,
            expires_at=self._clock() + self.ttl_s,
        )

    def clear_memory(self) -> None:
        """Clear in-memory cache entries."""
        self._memory.clear()
