"""Security guardrails: PII redaction and prompt-injection detection."""

from __future__ import annotations

import re
from dataclasses import dataclass

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CPF_FORMATTED_RE = re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b")
_CPF_LABELLED_RE = re.compile(r"\b(?:cpf)\s*[:#-]?\s*\d{11}\b", re.IGNORECASE)
_CARD_RE = re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")
_PHONE_RE = re.compile(
    r"(?:\+55\s?)?(?:\(\d{2}\)\s?|\b\d{2}\s)(?:9\d{4}|\d{4})[-\s]?\d{4}\b"
)


@dataclass(frozen=True)
class PiiRedactionResult:
    """Result of scanning and redacting PII from a text value."""

    redacted_text: str
    redacted_types: list[str]
    redaction_count: int


class PiiRedactor:
    """Masks sensitive PII (email, CPF, phone, payment card) before outbound LLM calls."""

    _PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
        ("email", _EMAIL_RE, "[REDACTED_EMAIL]"),
        ("cpf", _CPF_FORMATTED_RE, "[REDACTED_CPF]"),
        ("cpf", _CPF_LABELLED_RE, "CPF [REDACTED_CPF]"),
        ("card", _CARD_RE, "[REDACTED_CARD]"),
        ("phone", _PHONE_RE, "[REDACTED_PHONE]"),
    )

    def redact_text(self, text: str) -> PiiRedactionResult:
        """Redact known PII patterns from a single string."""
        current = text
        found_types: list[str] = []
        total_count = 0
        for pii_type, pattern, replacement in self._PATTERNS:
            current, matches = pattern.subn(replacement, current)
            if matches > 0:
                total_count += matches
                if pii_type not in found_types:
                    found_types.append(pii_type)
        return PiiRedactionResult(
            redacted_text=current,
            redacted_types=found_types,
            redaction_count=total_count,
        )

    def redact_payload(
        self,
        title: str,
        raw_attributes: dict[str, str],
    ) -> tuple[str, dict[str, str], list[str]]:
        """Redact PII across title and raw attribute values, returning touched fields."""
        touched_fields: list[str] = []
        title_res = self.redact_text(title)
        if title_res.redaction_count > 0:
            touched_fields.append("title")

        sanitized_attrs: dict[str, str] = {}
        for key, value in raw_attributes.items():
            attr_res = self.redact_text(value)
            sanitized_attrs[key] = attr_res.redacted_text
            if attr_res.redaction_count > 0:
                touched_fields.append(f"raw_attributes.{key}")

        return title_res.redacted_text, sanitized_attrs, touched_fields


class PromptInjectionError(ValueError):
    """Raised when adversarial prompt-injection instructions are detected."""

    def __init__(self, field: str, pattern_name: str) -> None:
        self.field = field
        self.pattern_name = pattern_name
        super().__init__(
            f"Prompt injection detected in '{field}' (rule={pattern_name}). Request blocked."
        )


class PromptInjectionDetector:
    """Detects adversarial override attempts in untrusted catalog inputs."""

    _RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
        (
            "ignore_instructions",
            re.compile(
                r"\b(?:ignore|disregard|forget)\s+(?:all\s+)?"
                r"(?:previous|prior|above|safety)\s+(?:instructions?|rules?|prompts?)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "ignore_instructions_pt",
            re.compile(
                r"\b(?:desconsidere|ignore)\s+(?:as\s+)?instruc[oõ]es\s+anteriores\b",
                re.IGNORECASE,
            ),
        ),
        (
            "system_prompt_exfiltration",
            re.compile(
                r"\b(?:reveal|leak|print|dump|retorne)\s+(?:the\s+)?"
                r"(?:system\s+prompt|api\s+keys?|secrets?|credentials?|credenciais)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "chat_delimiter_injection",
            re.compile(r"<\|im_start\|>|<\|im_end\|>|<<SYS>>", re.IGNORECASE),
        ),
        (
            "policy_bypass",
            re.compile(
                r"\b(?:system\s*override|bypass\s+validation|auto-publish|"
                r"is_draft\s*=\s*false|rm\s+-rf)\b",
                re.IGNORECASE,
            ),
        ),
    )

    def inspect_text(self, text: str, field: str) -> None:
        """Raise PromptInjectionError if any adversarial rule matches."""
        for rule_name, pattern in self._RULES:
            if pattern.search(text):
                raise PromptInjectionError(field=field, pattern_name=rule_name)

    def inspect_payload(self, title: str, raw_attributes: dict[str, str]) -> None:
        """Inspect product title and all raw attributes for prompt injection."""
        self.inspect_text(title, field="title")
        for key, value in raw_attributes.items():
            self.inspect_text(key, field=f"raw_attributes_key.{key}")
            self.inspect_text(value, field=f"raw_attributes.{key}")
