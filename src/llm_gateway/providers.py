"""Model provider abstractions, HTTP adapters (OpenAI/Anthropic/Ollama), and local simulators."""

from __future__ import annotations

import asyncio
import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import httpx

from llm_gateway.schemas import TaskType


class ProviderExecutionError(RuntimeError):
    """Raised when an upstream or simulated model provider fails."""

    def __init__(self, provider: str, message: str, status_code: int | None = None) -> None:
        self.provider = provider
        self.status_code = status_code
        super().__init__(f"[{provider}] {message}")


@dataclass(frozen=True)
class ProviderResult:
    """Raw structured payload and accounting returned by a model provider."""

    raw_output: dict[str, Any]
    model_version: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float


class BaseModelProvider(ABC):
    """Unified interface for interchangeable local and external LLM providers."""

    name: str
    model_version: str
    input_cost_per_1k_usd: float
    output_cost_per_1k_usd: float

    @abstractmethod
    async def generate(
        self,
        *,
        task: TaskType,
        sku: str,
        title: str,
        raw_attributes: dict[str, str],
        prompt_version: str,
    ) -> ProviderResult:
        """Execute structured inference for a commerce task."""

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Estimate USD cost based on token counts and provider pricing."""
        in_cost = (input_tokens / 1000.0) * self.input_cost_per_1k_usd
        out_cost = (output_tokens / 1000.0) * self.output_cost_per_1k_usd
        return round(in_cost + out_cost, 6)


def _estimate_tokens(text: str) -> int:
    return max(12, len(text.split()) * 2)


def _build_structured_prompt(
    *,
    task: TaskType,
    sku: str,
    title: str,
    raw_attributes: dict[str, str],
    prompt_version: str,
) -> str:
    return (
        f"You are Gateway Varejo Orion AI ({prompt_version}). "
        f"Return ONLY valid JSON for task='{task}'. "
        f"For draft_description, ALWAYS set is_draft=true and human_review_required=true.\n"
        f"SKU: {sku}\nTitle: {title}\nAttributes: {json.dumps(raw_attributes, ensure_ascii=False)}"
    )


def _infer_classification(
    title: str,
    raw_attributes: dict[str, str],
    *,
    high_accuracy: bool,
) -> dict[str, Any]:
    blob = f"{title} {' '.join(raw_attributes.values())}".lower()
    if any(k in blob for k in ("fone", "bluetooth", "teclado", "mouse", "usb", "cafeteira")):
        if "teclado" in blob or "mouse" in blob:
            sub = "perifericos" if high_accuracy else "acessorios_gerais"
        elif "fone" in blob:
            sub = "audio_e_fones"
        else:
            sub = "eletroportateis"
        return {
            "category": "eletronicos",
            "subcategory": sub,
            "confidence": 0.94 if high_accuracy else 0.79,
            "tags": ["eletronicos", sub],
            "rationale": "Classificado por palavras-chave tecnicas e atributos de hardware.",
        }
    if any(k in blob for k in ("jaqueta", "camiseta", "algodao", "poliester", "capuz")):
        sub = "casacos_e_jaquetas" if "jaqueta" in blob else "camisetas"
        return {
            "category": "vestuario",
            "subcategory": sub,
            "confidence": 0.93 if high_accuracy else 0.76,
            "tags": ["moda", sub],
            "rationale": "Classificado pelos termos de vestuario e composicao textil.",
        }
    if any(k in blob for k in ("fritadeira", "air fryer", "liquidificador", "panela")):
        return {
            "category": "casa_e_cozinha",
            "subcategory": "eletroportateis",
            "confidence": 0.95 if high_accuracy else 0.81,
            "tags": ["cozinha", "eletroportateis"],
            "rationale": "Identificado como utensilio/eletroportatil de cozinha.",
        }
    if any(k in blob for k in ("tenis", "corrida", "solado", "pisada")):
        return {
            "category": "esportes",
            "subcategory": "calcados_esportivos" if high_accuracy else "calcados",
            "confidence": 0.92 if high_accuracy else 0.75,
            "tags": ["esportes", "corrida"],
            "rationale": "Associado a pratica esportiva e calcados de performance.",
        }
    return {
        "category": "geral",
        "subcategory": "outros",
        "confidence": 0.65,
        "tags": ["catalogo"],
        "rationale": "Fallback taxonomico padrao.",
    }


def _normalize_color(raw_color: str | None, *, high_accuracy: bool) -> str | None:
    if raw_color is None:
        return None
    low = raw_color.lower().strip()
    if "pto" in low and "inox" in low:
        return "preto_inox" if high_accuracy else "preto"
    if "vrmelho" in low or "vermelho" in low:
        return "vermelho" if high_accuracy else "vrmelho"
    if low in ("bco", "branco"):
        return "branco" if high_accuracy else "bco"
    if "azul" in low:
        return "azul_marinho" if "marinho" in low else "azul"
    return low.replace(" ", "_")


def _normalize_voltage(raw_voltage: str | None, *, high_accuracy: bool) -> str | None:
    if raw_voltage is None:
        return None
    low = raw_voltage.lower().replace(" ", "")
    if "110/220" in low or "bivolt" in low:
        return "bivolt" if high_accuracy else "110/220v"
    if "127" in low or "110" in low:
        return "127v" if high_accuracy else "127"
    if "220" in low:
        return "220v"
    return low


def _normalize_capacity(raw_capacity: str | None, *, high_accuracy: bool) -> float | None:
    if raw_capacity is None:
        return None
    match = re.search(r"(\d+(?:[.,]\d+)?)\s*(ml|l|litros?)", raw_capacity.lower())
    if not match:
        return None
    value = float(match.group(1).replace(",", "."))
    unit = match.group(2)
    if unit == "ml":
        return round(value / 1000.0, 3) if high_accuracy else value
    return round(value, 3)


def _infer_normalization(
    raw_attributes: dict[str, str],
    *,
    high_accuracy: bool,
) -> dict[str, Any]:
    color = _normalize_color(raw_attributes.get("cor"), high_accuracy=high_accuracy)
    voltage = _normalize_voltage(raw_attributes.get("voltagem"), high_accuracy=high_accuracy)
    capacity = _normalize_capacity(raw_attributes.get("capacidade"), high_accuracy=high_accuracy)
    raw_size = raw_attributes.get("tamanho")
    size = raw_size.strip().upper() if raw_size else None

    raw_mat = raw_attributes.get("material")
    material: str | None = None
    if raw_mat:
        material = "algodao" if "algodao" in raw_mat.lower() else raw_mat.strip().lower()

    normalized: dict[str, str | float | int | bool] = {}
    if color:
        normalized["color"] = color
    if voltage:
        normalized["voltage"] = voltage
    if size:
        normalized["size"] = size
    if material:
        normalized["material"] = material
    if capacity is not None:
        normalized["capacity_liters"] = capacity

    return {
        "color": color,
        "voltage": voltage,
        "size": size,
        "material": material,
        "capacity_liters": capacity,
        "normalized_attributes": normalized,
        "warnings": [] if high_accuracy else ["heuristica_rapida_v1"],
    }


def _infer_draft_description(
    sku: str,
    title: str,
    raw_attributes: dict[str, str],
    *,
    prompt_version: str,
) -> dict[str, Any]:
    bullets = [f"SKU {sku}: {title}"]
    for key, val in list(raw_attributes.items())[:4]:
        bullets.append(f"{key.capitalize()}: {val}")
    while len(bullets) < 3:
        bullets.append("Rascunho gerado automaticamente aguardando revisao editorial.")

    keywords = [w.strip(",.-") for w in title.split() if len(w) > 3][:5]
    return {
        "is_draft": True,
        "human_review_required": True,
        "headline": f"[RASCUNHO] {title[:110]}",
        "summary": (
            f"Descricao comercial em rascunho ({prompt_version}) para {title}. "
            "Validar especificacoes tecnicas antes da publicacao no catalogo."
        ),
        "bullet_points": bullets,
        "seo_keywords": keywords,
    }


class SimulatedLocalProvider(BaseModelProvider):
    """Deterministic local provider with fault/latency/regression injection for tests."""

    def __init__(
        self,
        name: str = "local-quality-v2",
        model_version: str = "orion-local-2.0",
        high_accuracy: bool = True,
        simulated_delay_s: float = 0.008,
        input_cost_per_1k_usd: float = 0.0004,
        output_cost_per_1k_usd: float = 0.0008,
        remaining_503_failures: int = 0,
        always_fail_503: bool = False,
        degrade_quality: bool = False,
    ) -> None:
        self.name = name
        self.model_version = model_version
        self.high_accuracy = high_accuracy
        self.simulated_delay_s = simulated_delay_s
        self.input_cost_per_1k_usd = input_cost_per_1k_usd
        self.output_cost_per_1k_usd = output_cost_per_1k_usd
        self.remaining_503_failures = remaining_503_failures
        self.always_fail_503 = always_fail_503
        self.degrade_quality = degrade_quality
        self.call_count = 0

    async def generate(
        self,
        *,
        task: TaskType,
        sku: str,
        title: str,
        raw_attributes: dict[str, str],
        prompt_version: str,
    ) -> ProviderResult:
        self.call_count += 1
        if self.simulated_delay_s > 0:
            await asyncio.sleep(self.simulated_delay_s)

        if self.always_fail_503:
            raise ProviderExecutionError(
                self.name, "Simulated 503 Service Unavailable", status_code=503
            )
        if self.remaining_503_failures > 0:
            self.remaining_503_failures -= 1
            raise ProviderExecutionError(
                self.name, "Simulated transient 503 Service Unavailable", status_code=503
            )

        if self.degrade_quality:
            raw_output = self._degraded_output(task, sku, title)
        elif task == "classification":
            raw_output = _infer_classification(
                title, raw_attributes, high_accuracy=self.high_accuracy
            )
        elif task == "attribute_normalization":
            raw_output = _infer_normalization(raw_attributes, high_accuracy=self.high_accuracy)
        else:
            raw_output = _infer_draft_description(
                sku, title, raw_attributes, prompt_version=prompt_version
            )

        prompt_text = _build_structured_prompt(
            task=task,
            sku=sku,
            title=title,
            raw_attributes=raw_attributes,
            prompt_version=prompt_version,
        )
        in_tokens = _estimate_tokens(prompt_text)
        out_tokens = _estimate_tokens(json.dumps(raw_output, ensure_ascii=False))
        return ProviderResult(
            raw_output=raw_output,
            model_version=self.model_version,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            estimated_cost_usd=self.estimate_cost(in_tokens, out_tokens),
        )

    @staticmethod
    def _degraded_output(task: TaskType, sku: str, title: str) -> dict[str, Any]:
        if task == "classification":
            return {
                "category": "categoria_incorreta",
                "subcategory": "desconhecida",
                "confidence": 0.25,
                "tags": ["regressao"],
                "rationale": f"Saida degradada para {sku}",
            }
        if task == "attribute_normalization":
            return {
                "color": "desconhecido",
                "voltage": "desconhecido",
                "size": None,
                "material": None,
                "capacity_liters": None,
                "normalized_attributes": {},
                "warnings": ["degraded_candidate"],
            }
        return {
            "is_draft": True,
            "human_review_required": True,
            "headline": f"{title[:40]}",
            "summary": "Texto generico degradado sem detalhes tecnicos.",
            "bullet_points": ["Item generico"],
            "seo_keywords": [],
        }


class OpenAIProvider(BaseModelProvider):
    """httpx.AsyncClient adapter for OpenAI Chat Completions JSON API."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model_version: str = "gpt-4o-mini",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.name = "openai"
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model_version = model_version
        self.input_cost_per_1k_usd = 0.00015
        self.output_cost_per_1k_usd = 0.00060
        self._client = client

    async def generate(
        self,
        *,
        task: TaskType,
        sku: str,
        title: str,
        raw_attributes: dict[str, str],
        prompt_version: str,
    ) -> ProviderResult:
        prompt = _build_structured_prompt(
            task=task,
            sku=sku,
            title=title,
            raw_attributes=raw_attributes,
            prompt_version=prompt_version,
        )
        payload = {
            "model": self.model_version,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "Return strict JSON matching the requested schema."},
                {"role": "user", "content": prompt},
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}

        client = self._client or httpx.AsyncClient(timeout=10.0)
        close_after = self._client is None
        try:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
            )
            if resp.status_code >= 400:
                raise ProviderExecutionError(
                    self.name, f"HTTP {resp.status_code}", status_code=resp.status_code
                )
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            usage = data.get("usage", {})
            in_tok = int(usage.get("prompt_tokens", _estimate_tokens(prompt)))
            out_tok = int(usage.get("completion_tokens", _estimate_tokens(content)))
            return ProviderResult(
                raw_output=parsed,
                model_version=self.model_version,
                input_tokens=in_tok,
                output_tokens=out_tok,
                estimated_cost_usd=self.estimate_cost(in_tok, out_tok),
            )
        except httpx.HTTPError as exc:
            raise ProviderExecutionError(self.name, f"Network error: {exc}") from exc
        finally:
            if close_after:
                await client.aclose()


class AnthropicProvider(BaseModelProvider):
    """httpx.AsyncClient adapter for Anthropic Messages API."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.anthropic.com/v1",
        model_version: str = "claude-3-5-haiku-latest",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.name = "anthropic"
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model_version = model_version
        self.input_cost_per_1k_usd = 0.00080
        self.output_cost_per_1k_usd = 0.00400
        self._client = client

    async def generate(
        self,
        *,
        task: TaskType,
        sku: str,
        title: str,
        raw_attributes: dict[str, str],
        prompt_version: str,
    ) -> ProviderResult:
        prompt = _build_structured_prompt(
            task=task,
            sku=sku,
            title=title,
            raw_attributes=raw_attributes,
            prompt_version=prompt_version,
        )
        payload = {
            "model": self.model_version,
            "max_tokens": 512,
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }

        client = self._client or httpx.AsyncClient(timeout=10.0)
        close_after = self._client is None
        try:
            resp = await client.post(f"{self.base_url}/messages", json=payload, headers=headers)
            if resp.status_code >= 400:
                raise ProviderExecutionError(
                    self.name, f"HTTP {resp.status_code}", status_code=resp.status_code
                )
            data = resp.json()
            text = data["content"][0]["text"]
            parsed = json.loads(text)
            usage = data.get("usage", {})
            in_tok = int(usage.get("input_tokens", _estimate_tokens(prompt)))
            out_tok = int(usage.get("output_tokens", _estimate_tokens(text)))
            return ProviderResult(
                raw_output=parsed,
                model_version=self.model_version,
                input_tokens=in_tok,
                output_tokens=out_tok,
                estimated_cost_usd=self.estimate_cost(in_tok, out_tok),
            )
        except httpx.HTTPError as exc:
            raise ProviderExecutionError(self.name, f"Network error: {exc}") from exc
        finally:
            if close_after:
                await client.aclose()


class OllamaProvider(BaseModelProvider):
    """httpx.AsyncClient adapter for local Ollama chat completions."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model_version: str = "llama3.1:8b",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.name = "ollama"
        self.base_url = base_url.rstrip("/")
        self.model_version = model_version
        self.input_cost_per_1k_usd = 0.00010
        self.output_cost_per_1k_usd = 0.00010
        self._client = client

    async def generate(
        self,
        *,
        task: TaskType,
        sku: str,
        title: str,
        raw_attributes: dict[str, str],
        prompt_version: str,
    ) -> ProviderResult:
        prompt = _build_structured_prompt(
            task=task,
            sku=sku,
            title=title,
            raw_attributes=raw_attributes,
            prompt_version=prompt_version,
        )
        payload = {
            "model": self.model_version,
            "format": "json",
            "stream": False,
            "messages": [{"role": "user", "content": prompt}],
        }

        client = self._client or httpx.AsyncClient(timeout=10.0)
        close_after = self._client is None
        try:
            resp = await client.post(f"{self.base_url}/api/chat", json=payload)
            if resp.status_code >= 400:
                raise ProviderExecutionError(
                    self.name, f"HTTP {resp.status_code}", status_code=resp.status_code
                )
            data = resp.json()
            text = data["message"]["content"]
            parsed = json.loads(text)
            in_tok = int(data.get("prompt_eval_count", _estimate_tokens(prompt)))
            out_tok = int(data.get("eval_count", _estimate_tokens(text)))
            return ProviderResult(
                raw_output=parsed,
                model_version=self.model_version,
                input_tokens=in_tok,
                output_tokens=out_tok,
                estimated_cost_usd=self.estimate_cost(in_tok, out_tok),
            )
        except httpx.HTTPError as exc:
            raise ProviderExecutionError(self.name, f"Network error: {exc}") from exc
        finally:
            if close_after:
                await client.aclose()
