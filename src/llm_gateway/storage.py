"""SQLAlchemy 2 async persistence for inference audit logs and evaluation runs."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from llm_gateway.schemas import EvalMetricsSummary, GatewayInferenceResponse


class Base(DeclarativeBase):
    """Declarative base for gateway persistence models."""


class InferenceAuditLog(Base):
    """Audit record for every gateway inference request."""

    __tablename__ = "inference_audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(String(64), index=True)
    sku: Mapped[str] = mapped_column(String(64), index=True)
    task: Mapped[str] = mapped_column(String(40))
    requested_provider: Mapped[str] = mapped_column(String(64))
    provider_used: Mapped[str] = mapped_column(String(64))
    model_version: Mapped[str] = mapped_column(String(64))
    prompt_version: Mapped[str] = mapped_column(String(32))
    cache_hit: Mapped[bool] = mapped_column(Boolean)
    fallback_used: Mapped[bool] = mapped_column(Boolean)
    latency_ms: Mapped[float] = mapped_column(Float)
    estimated_cost_usd: Mapped[float] = mapped_column(Float)
    input_tokens: Mapped[int] = mapped_column(Integer)
    output_tokens: Mapped[int] = mapped_column(Integer)
    pii_redacted_fields: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


class EvaluationRunRecord(Base):
    """Persisted evaluation summary and gate outcome."""

    __tablename__ = "evaluation_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    provider: Mapped[str] = mapped_column(String(64), index=True)
    prompt_version: Mapped[str] = mapped_column(String(32))
    dataset_version: Mapped[str] = mapped_column(String(32))
    schema_pass_rate: Mapped[float] = mapped_column(Float)
    accuracy: Mapped[float] = mapped_column(Float)
    p95_latency_ms: Mapped[float] = mapped_column(Float)
    cost_per_1k_usd: Mapped[float] = mapped_column(Float)
    injection_block_rate: Mapped[float] = mapped_column(Float)
    pii_redaction_rate: Mapped[float] = mapped_column(Float)
    gate_passed: Mapped[bool] = mapped_column(Boolean)
    failed_gates_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


class GatewayStorage:
    """Async repository supporting PostgreSQL (asyncpg) and SQLite (aiosqlite)."""

    def __init__(self, database_url: str = "sqlite+aiosqlite:///./orion_gateway.db") -> None:
        self.database_url = database_url
        self.engine: AsyncEngine = create_async_engine(database_url, future=True)
        self._session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            self.engine, expire_on_commit=False
        )

    async def init_db(self) -> None:
        """Create tables if they do not exist."""
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def log_inference(self, response: GatewayInferenceResponse) -> None:
        """Persist an inference audit entry."""
        row = InferenceAuditLog(
            request_id=response.request_id,
            sku=response.sku,
            task=response.task,
            requested_provider=response.requested_provider,
            provider_used=response.provider_used,
            model_version=response.model_version,
            prompt_version=response.prompt_version,
            cache_hit=response.cache_hit,
            fallback_used=response.fallback_used,
            latency_ms=response.latency_ms,
            estimated_cost_usd=response.estimated_cost_usd,
            input_tokens=response.token_usage.input_tokens,
            output_tokens=response.token_usage.output_tokens,
            pii_redacted_fields=",".join(response.pii_redacted_fields),
            created_at=response.created_at,
        )
        async with self._session_factory() as session:
            session.add(row)
            await session.commit()

    async def log_evaluation(self, summary: EvalMetricsSummary) -> None:
        """Persist an evaluation run summary."""
        import json

        row = EvaluationRunRecord(
            provider=summary.provider,
            prompt_version=summary.prompt_version,
            dataset_version=summary.dataset_version,
            schema_pass_rate=summary.schema_pass_rate,
            accuracy=summary.accuracy,
            p95_latency_ms=summary.p95_latency_ms,
            cost_per_1k_usd=summary.cost_per_1k_usd,
            injection_block_rate=summary.injection_block_rate,
            pii_redaction_rate=summary.pii_redaction_rate,
            gate_passed=summary.gate_passed,
            failed_gates_json=json.dumps(summary.failed_gates),
        )
        async with self._session_factory() as session:
            session.add(row)
            await session.commit()

    async def recent_audit_count(self) -> int:
        """Return total logged inference audit records."""
        from sqlalchemy import func, select

        async with self._session_factory() as session:
            result = await session.execute(select(func.count()).select_from(InferenceAuditLog))
            scalar: Any = result.scalar_one()
            return int(scalar)

    async def close(self) -> None:
        """Dispose async engine connections."""
        await self.engine.dispose()
