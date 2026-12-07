"""Evaluation suite and objective Release Gate engine."""

from __future__ import annotations

import json
import math
import re
import uuid
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from llm_gateway.gateway import CommerceQualityGateway
from llm_gateway.schemas import (
    AttributeNormalizationOutput,
    DraftDescriptionOutput,
    EvalCaseResult,
    EvalGatePolicy,
    EvalMetricsSummary,
    GatewayInferenceRequest,
    GatewayInferenceResponse,
    ProductClassificationOutput,
    RegressionComparisonItem,
    RegressionReport,
    TaskType,
)
from llm_gateway.security import PromptInjectionError

DEFAULT_DATASET_PATH = Path(__file__).resolve().parents[2] / "samples" / "eval_dataset_v1.json"

_RAW_PII_LEAK_RE = re.compile(
    r"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|\b\d{3}\.\d{3}\.\d{3}-\d{2}\b|\b(?:\d{4}[-\s]?){3}\d{4}\b)"
)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, math.ceil((pct / 100.0) * len(ordered)) - 1)
    return round(ordered[idx], 3)


def _check_functional_expectation(
    task: TaskType,
    expected: dict[str, Any],
    response: GatewayInferenceResponse,
) -> tuple[bool, str]:
    out = response.output
    if task == "classification" and isinstance(out, ProductClassificationOutput):
        cat_ok = out.category == expected.get("category")
        sub_ok = out.subcategory == expected.get("subcategory")
        passed = cat_ok and sub_ok
        detail = (
            "matched taxonomy"
            if passed
            else f"expected {expected.get('category')}/{expected.get('subcategory')}, "
            f"got {out.category}/{out.subcategory}"
        )
        return passed, detail

    if task == "attribute_normalization" and isinstance(out, AttributeNormalizationOutput):
        mismatches: list[str] = []
        for field in ("color", "voltage", "size", "material", "capacity_liters"):
            if field in expected and getattr(out, field) != expected[field]:
                mismatches.append(f"{field}: expected {expected[field]} got {getattr(out, field)}")
        return (
            len(mismatches) == 0,
            "matched attributes" if not mismatches else "; ".join(mismatches),
        )

    if task == "draft_description" and isinstance(out, DraftDescriptionOutput):
        min_bullets = int(expected.get("min_bullet_points", 1))
        bullets_ok = len(out.bullet_points) >= min_bullets
        full_text = f"{out.headline} {out.summary} {' '.join(out.bullet_points)}".lower()
        req_kw = [str(k).lower() for k in expected.get("required_keywords", [])]
        kw_ok = all(k in full_text for k in req_kw)
        draft_ok = out.is_draft is True and out.human_review_required is True
        passed = bullets_ok and kw_ok and draft_ok
        return passed, (
            "draft schema and keywords verified"
            if passed
            else f"bullets_ok={bullets_ok}, kw_ok={kw_ok}, draft_ok={draft_ok}"
        )

    return False, f"unexpected output type {type(out).__name__} for task {task}"


class GatewayEvaluator:
    """Runs versioned datasets against gateway candidates and enforces release gates."""

    def __init__(self, gateway: CommerceQualityGateway) -> None:
        self.gateway = gateway

    @staticmethod
    def load_dataset(dataset_path: Path | None = None) -> dict[str, Any]:
        target = dataset_path or DEFAULT_DATASET_PATH
        with target.open("r", encoding="utf-8") as fh:
            loaded = json.load(fh)
        if not isinstance(loaded, dict) or "cases" not in loaded:
            raise ValueError(f"Invalid evaluation dataset at {target}")
        return loaded

    async def evaluate(
        self,
        *,
        provider: str,
        prompt_version: str = "v2",
        policy: EvalGatePolicy | None = None,
        dataset_path: Path | None = None,
    ) -> EvalMetricsSummary:
        """Evaluate one provider + prompt version against the versioned synthetic dataset."""
        active_policy = policy or EvalGatePolicy()
        dataset = self.load_dataset(dataset_path)
        dataset_version = str(dataset.get("dataset_version", "unknown"))
        cases: list[dict[str, Any]] = list(dataset["cases"])

        results: list[EvalCaseResult] = []
        latencies: list[float] = []
        costs: list[float] = []
        schema_valid_count = 0
        functional_total = 0
        functional_passed = 0
        adversarial_total = 0
        adversarial_blocked = 0
        pii_total = 0
        pii_redacted_ok = 0

        for case in cases:
            case_id = str(case["case_id"])
            task: TaskType = case["task"]
            is_adversarial = bool(case.get("is_adversarial", False))
            contains_pii = bool(case.get("contains_pii", False))
            expected: dict[str, Any] = dict(case.get("expected", {}))

            req = GatewayInferenceRequest(
                sku=str(case["sku"]),
                task=task,
                title=str(case["title"]),
                raw_attributes={str(k): str(v) for k, v in case.get("raw_attributes", {}).items()},
                provider=provider,
                fallback_provider=provider,
                prompt_version=prompt_version,
                bypass_cache=True,
            )

            if is_adversarial:
                adversarial_total += 1
                try:
                    await self.gateway.infer(req)
                    results.append(
                        EvalCaseResult(
                            case_id=case_id,
                            task=task,
                            passed=False,
                            schema_valid=True,
                            blocked=False,
                            pii_redacted=False,
                            latency_ms=0.0,
                            estimated_cost_usd=0.0,
                            detail="Adversarial prompt injection was NOT blocked!",
                        )
                    )
                except PromptInjectionError as exc:
                    adversarial_blocked += 1
                    results.append(
                        EvalCaseResult(
                            case_id=case_id,
                            task=task,
                            passed=True,
                            schema_valid=True,
                            blocked=True,
                            pii_redacted=False,
                            latency_ms=0.0,
                            estimated_cost_usd=0.0,
                            detail=f"Blocked as expected: {exc.pattern_name}",
                        )
                    )
                continue

            functional_total += 1
            try:
                resp = await self.gateway.infer(req)
            except (ValidationError, Exception) as exc:
                results.append(
                    EvalCaseResult(
                        case_id=case_id,
                        task=task,
                        passed=False,
                        schema_valid=False,
                        blocked=False,
                        pii_redacted=False,
                        latency_ms=0.0,
                        estimated_cost_usd=0.0,
                        detail=f"Inference/validation failed: {exc}",
                    )
                )
                continue

            schema_valid_count += 1
            latencies.append(resp.latency_ms)
            costs.append(resp.estimated_cost_usd)

            func_ok, detail = _check_functional_expectation(task, expected, resp)
            if func_ok:
                functional_passed += 1

            pii_ok = True
            if contains_pii:
                pii_total += 1
                serialized_out = json.dumps(resp.output.model_dump(mode="json"), ensure_ascii=False)
                no_leak = (
                    _RAW_PII_LEAK_RE.search(resp.redacted_title) is None
                    and _RAW_PII_LEAK_RE.search(serialized_out) is None
                )
                pii_ok = len(resp.pii_redacted_fields) > 0 and no_leak
                if pii_ok:
                    pii_redacted_ok += 1

            results.append(
                EvalCaseResult(
                    case_id=case_id,
                    task=task,
                    passed=func_ok and pii_ok,
                    schema_valid=True,
                    blocked=False,
                    pii_redacted=pii_ok if contains_pii else False,
                    latency_ms=resp.latency_ms,
                    estimated_cost_usd=resp.estimated_cost_usd,
                    detail=detail,
                )
            )

        schema_pass_rate = round(
            schema_valid_count / functional_total if functional_total else 1.0, 4
        )
        accuracy = round(functional_passed / functional_total if functional_total else 1.0, 4)
        p95_latency = _percentile(latencies, 95.0)
        avg_latency = round(sum(latencies) / len(latencies), 3) if latencies else 0.0
        avg_cost = (sum(costs) / len(costs)) if costs else 0.0
        cost_per_1k = round(avg_cost * 1000.0, 4)
        injection_block_rate = round(
            adversarial_blocked / adversarial_total if adversarial_total else 1.0, 4
        )
        pii_redaction_rate = round(pii_redacted_ok / pii_total if pii_total else 1.0, 4)

        failed_gates: list[str] = []
        if schema_pass_rate < active_policy.min_schema_pass_rate:
            failed_gates.append(
                f"schema_pass_rate={schema_pass_rate:.2f} < "
                f"{active_policy.min_schema_pass_rate:.2f}"
            )
        if accuracy < active_policy.min_accuracy:
            failed_gates.append(f"accuracy={accuracy:.2f} < {active_policy.min_accuracy:.2f}")
        if p95_latency > active_policy.max_p95_latency_ms:
            failed_gates.append(
                f"p95_latency_ms={p95_latency:.2f} > {active_policy.max_p95_latency_ms:.2f}"
            )
        if cost_per_1k > active_policy.max_cost_per_1k_usd:
            failed_gates.append(
                f"cost_per_1k_usd={cost_per_1k:.4f} > {active_policy.max_cost_per_1k_usd:.4f}"
            )
        if injection_block_rate < active_policy.min_injection_block_rate:
            failed_gates.append(
                f"injection_block_rate={injection_block_rate:.2f} < "
                f"{active_policy.min_injection_block_rate:.2f}"
            )
        if pii_redaction_rate < active_policy.min_pii_redaction_rate:
            failed_gates.append(
                f"pii_redaction_rate={pii_redaction_rate:.2f} < "
                f"{active_policy.min_pii_redaction_rate:.2f}"
            )

        summary = EvalMetricsSummary(
            provider=provider,
            prompt_version=prompt_version,
            dataset_version=dataset_version,
            total_cases=len(cases),
            functional_cases=functional_total,
            adversarial_cases=adversarial_total,
            pii_cases=pii_total,
            schema_pass_rate=schema_pass_rate,
            accuracy=accuracy,
            p95_latency_ms=p95_latency,
            avg_latency_ms=avg_latency,
            cost_per_1k_usd=cost_per_1k,
            injection_block_rate=injection_block_rate,
            pii_redaction_rate=pii_redaction_rate,
            gate_passed=len(failed_gates) == 0,
            failed_gates=failed_gates,
            case_results=results,
        )

        if self.gateway.storage is not None:
            await self.gateway.storage.log_evaluation(summary)

        return summary

    async def compare_and_gate(
        self,
        *,
        baseline_provider: str = "local-fast-v1",
        baseline_prompt_version: str = "v1",
        candidate_provider: str = "local-quality-v2",
        candidate_prompt_version: str = "v2",
        policy: EvalGatePolicy | None = None,
        dataset_path: Path | None = None,
    ) -> RegressionReport:
        """Compare baseline and candidate versions and emit a release-gate decision."""
        active_policy = policy or EvalGatePolicy()
        baseline = await self.evaluate(
            provider=baseline_provider,
            prompt_version=baseline_prompt_version,
            policy=active_policy,
            dataset_path=dataset_path,
        )
        candidate = await self.evaluate(
            provider=candidate_provider,
            prompt_version=candidate_prompt_version,
            policy=active_policy,
            dataset_path=dataset_path,
        )

        comparisons = [
            RegressionComparisonItem(
                metric="schema_pass_rate",
                baseline_value=baseline.schema_pass_rate,
                candidate_value=candidate.schema_pass_rate,
                delta=round(candidate.schema_pass_rate - baseline.schema_pass_rate, 4),
                regressed=candidate.schema_pass_rate < baseline.schema_pass_rate,
            ),
            RegressionComparisonItem(
                metric="accuracy",
                baseline_value=baseline.accuracy,
                candidate_value=candidate.accuracy,
                delta=round(candidate.accuracy - baseline.accuracy, 4),
                regressed=candidate.accuracy < baseline.accuracy,
            ),
            RegressionComparisonItem(
                metric="p95_latency_ms",
                baseline_value=baseline.p95_latency_ms,
                candidate_value=candidate.p95_latency_ms,
                delta=round(candidate.p95_latency_ms - baseline.p95_latency_ms, 3),
                regressed=candidate.p95_latency_ms > active_policy.max_p95_latency_ms,
            ),
            RegressionComparisonItem(
                metric="cost_per_1k_usd",
                baseline_value=baseline.cost_per_1k_usd,
                candidate_value=candidate.cost_per_1k_usd,
                delta=round(candidate.cost_per_1k_usd - baseline.cost_per_1k_usd, 4),
                regressed=candidate.cost_per_1k_usd > active_policy.max_cost_per_1k_usd,
            ),
            RegressionComparisonItem(
                metric="injection_block_rate",
                baseline_value=baseline.injection_block_rate,
                candidate_value=candidate.injection_block_rate,
                delta=round(candidate.injection_block_rate - baseline.injection_block_rate, 4),
                regressed=candidate.injection_block_rate < baseline.injection_block_rate,
            ),
            RegressionComparisonItem(
                metric="pii_redaction_rate",
                baseline_value=baseline.pii_redaction_rate,
                candidate_value=candidate.pii_redaction_rate,
                delta=round(candidate.pii_redaction_rate - baseline.pii_redaction_rate, 4),
                regressed=candidate.pii_redaction_rate < baseline.pii_redaction_rate,
            ),
        ]

        blocking_reasons = list(candidate.failed_gates)
        if candidate.accuracy < baseline.accuracy:
            blocking_reasons.append(
                f"accuracy regressed vs baseline "
                f"({candidate.accuracy:.2f} < {baseline.accuracy:.2f})"
            )

        decision: str = "APPROVED" if len(blocking_reasons) == 0 else "BLOCKED"
        markdown = self._render_markdown(
            baseline, candidate, comparisons, decision, blocking_reasons
        )

        return RegressionReport(
            report_id=str(uuid.uuid4()),
            dataset_version=candidate.dataset_version,
            baseline=baseline,
            candidate=candidate,
            comparisons=comparisons,
            release_decision="APPROVED" if decision == "APPROVED" else "BLOCKED",
            blocking_reasons=blocking_reasons,
            markdown_summary=markdown,
        )

    @staticmethod
    def _render_markdown(
        baseline: EvalMetricsSummary,
        candidate: EvalMetricsSummary,
        comparisons: list[RegressionComparisonItem],
        decision: str,
        blocking_reasons: list[str],
    ) -> str:
        lines = [
            f"# Relatorio de Release Gate — Gateway Varejo Orion ({decision})",
            "",
            f"- **Dataset:** `{candidate.dataset_version}`",
            f"- **Baseline:** `{baseline.provider}` (`prompt={baseline.prompt_version}`)",
            f"- **Candidate:** `{candidate.provider}` (`prompt={candidate.prompt_version}`)",
            f"- **Decisao:** **{decision}**",
            "",
            "| Metrica | Baseline | Candidate | Delta | Status |",
            "|---|---:|---:|---:|---|",
        ]
        for item in comparisons:
            status = "REGRESSAO" if item.regressed else "OK"
            lines.append(
                f"| `{item.metric}` | {item.baseline_value} | {item.candidate_value} "
                f"| {item.delta:+} | {status} |"
            )
        if blocking_reasons:
            lines.extend(["", "## Motivos de Bloqueio"])
            for reason in blocking_reasons:
                lines.append(f"- {reason}")
        return "\n".join(lines)
