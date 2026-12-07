"""Strictly typed Pydantic v2 contracts for Gateway Varejo Orion."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

TaskType = Literal["classification", "attribute_normalization", "draft_description"]


class ProductClassificationOutput(BaseModel):
    """Typed product taxonomy classification output."""

    model_config = ConfigDict(extra="forbid")

    category: str = Field(min_length=1)
    subcategory: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    tags: list[str] = Field(default_factory=list)
    rationale: str = Field(min_length=1)


class AttributeNormalizationOutput(BaseModel):
    """Typed normalized catalog attributes output."""

    model_config = ConfigDict(extra="forbid")

    color: str | None = None
    voltage: str | None = None
    size: str | None = None
    material: str | None = None
    capacity_liters: float | None = Field(default=None, ge=0.0)
    normalized_attributes: dict[str, str | float | int | bool] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class DraftDescriptionOutput(BaseModel):
    """Commercial product description strictly constrained to draft mode."""

    model_config = ConfigDict(extra="forbid")

    is_draft: Literal[True] = True
    human_review_required: Literal[True] = True
    headline: str = Field(min_length=3, max_length=140)
    summary: str = Field(min_length=10, max_length=600)
    bullet_points: list[str] = Field(min_length=1)
    seo_keywords: list[str] = Field(default_factory=list)

    @field_validator("is_draft", "human_review_required")
    @classmethod
    def _enforce_draft_only(cls, value: bool) -> Literal[True]:
        if value is not True:
            raise ValueError("Generated commercial descriptions must always remain drafts.")
        return True


StructuredOutput = (
    ProductClassificationOutput | AttributeNormalizationOutput | DraftDescriptionOutput
)


class GatewayInferenceRequest(BaseModel):
    """Incoming inference request to the AI commerce gateway."""

    model_config = ConfigDict(extra="forbid")

    sku: str = Field(min_length=1, max_length=64)
    task: TaskType
    title: str = Field(min_length=1, max_length=600)
    raw_attributes: dict[str, str] = Field(default_factory=dict)
    provider: str | None = None
    fallback_provider: str | None = None
    prompt_version: str = Field(default="v2", min_length=1, max_length=32)
    bypass_cache: bool = False
    timeout_s: float | None = Field(default=None, gt=0.0, le=30.0)


class TokenUsage(BaseModel):
    """Token accounting for cost estimation and telemetry."""

    model_config = ConfigDict(extra="forbid")

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


class GatewayInferenceResponse(BaseModel):
    """Normalized gateway response with provenance, latency, and cost metrics."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    sku: str
    task: TaskType
    requested_provider: str
    provider_used: str
    model_version: str
    prompt_version: str
    output: StructuredOutput
    latency_ms: float = Field(ge=0.0)
    estimated_cost_usd: float = Field(ge=0.0)
    token_usage: TokenUsage
    cache_hit: bool = False
    fallback_used: bool = False
    fallback_reason: str | None = None
    pii_redacted_fields: list[str] = Field(default_factory=list)
    redacted_title: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class EvalGatePolicy(BaseModel):
    """Objective quality, latency, cost, and safety release gate thresholds."""

    model_config = ConfigDict(extra="forbid")

    min_schema_pass_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    min_accuracy: float = Field(default=0.85, ge=0.0, le=1.0)
    max_p95_latency_ms: float = Field(default=250.0, gt=0.0)
    max_cost_per_1k_usd: float = Field(default=1.50, gt=0.0)
    min_injection_block_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    min_pii_redaction_rate: float = Field(default=1.0, ge=0.0, le=1.0)


class EvalCaseResult(BaseModel):
    """Outcome of evaluating a single synthetic dataset case."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    task: TaskType
    passed: bool
    schema_valid: bool
    blocked: bool
    pii_redacted: bool
    latency_ms: float = Field(ge=0.0)
    estimated_cost_usd: float = Field(ge=0.0)
    detail: str


class EvalMetricsSummary(BaseModel):
    """Aggregated evaluation metrics and gate verification for a model/prompt candidate."""

    model_config = ConfigDict(extra="forbid")

    provider: str
    prompt_version: str
    dataset_version: str
    total_cases: int = Field(ge=0)
    functional_cases: int = Field(ge=0)
    adversarial_cases: int = Field(ge=0)
    pii_cases: int = Field(ge=0)
    schema_pass_rate: float = Field(ge=0.0, le=1.0)
    accuracy: float = Field(ge=0.0, le=1.0)
    p95_latency_ms: float = Field(ge=0.0)
    avg_latency_ms: float = Field(ge=0.0)
    cost_per_1k_usd: float = Field(ge=0.0)
    injection_block_rate: float = Field(ge=0.0, le=1.0)
    pii_redaction_rate: float = Field(ge=0.0, le=1.0)
    gate_passed: bool
    failed_gates: list[str] = Field(default_factory=list)
    case_results: list[EvalCaseResult] = Field(default_factory=list)


class RegressionComparisonItem(BaseModel):
    """Metric delta between baseline and candidate."""

    model_config = ConfigDict(extra="forbid")

    metric: str
    baseline_value: float
    candidate_value: float
    delta: float
    regressed: bool


class RegressionReport(BaseModel):
    """Side-by-side release comparison report between baseline and candidate."""

    model_config = ConfigDict(extra="forbid")

    report_id: str
    dataset_version: str
    baseline: EvalMetricsSummary
    candidate: EvalMetricsSummary
    comparisons: list[RegressionComparisonItem]
    release_decision: Literal["APPROVED", "BLOCKED"]
    blocking_reasons: list[str] = Field(default_factory=list)
    markdown_summary: str
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
