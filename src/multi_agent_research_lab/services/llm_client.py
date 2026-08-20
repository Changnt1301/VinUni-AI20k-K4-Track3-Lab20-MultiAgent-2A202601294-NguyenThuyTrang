"""LLM client abstraction.

Production note: agents should depend on this interface instead of importing an SDK directly.

Two implementations are provided:

- ``OpenAIChatLLMClient``: real provider call, used when ``OPENAI_API_KEY`` is configured.
- ``OfflineHeuristicLLMClient``: deterministic, zero-cost, no-network fallback used otherwise
  (and in CI/tests). It performs extractive compression of the supplied prompt instead of
  free-form generation, which keeps it grounded in whatever context the caller provided
  (no hallucinated facts) at the cost of fluency. This mirrors a common production pattern:
  keep a safe, cheap fallback path when the primary model provider is unavailable.

Both implementations share the same ``LLMClient`` contract so agents and tests can swap them
freely (see ``get_llm_client``).
"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from multi_agent_research_lab.core.config import Settings, get_settings
from multi_agent_research_lab.core.errors import AgentExecutionError

logger = logging.getLogger(__name__)

# Very approximate USD price per 1K tokens (input, output). Unknown models fall back to None
# so BenchmarkMetrics.estimated_cost_usd is left unset rather than silently wrong.
_PRICING_PER_1K_USD: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.00015, 0.0006),
    "gpt-4o": (0.0025, 0.01),
    "gpt-4.1-mini": (0.0004, 0.0016),
}


@dataclass(frozen=True)
class LLMResponse:
    content: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None


class LLMClient(ABC):
    """Provider-agnostic LLM client contract."""

    @abstractmethod
    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Return a model completion for the given prompts."""


_WORD_BUDGET_PATTERN = re.compile(r"(\d{2,4})[\s-]*word", re.IGNORECASE)
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")
_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9']+")

_ROLE_BUDGETS = {
    "analyst": 220,
    "writer": 420,
    "no-evidence": 120,
    "single-agent": 350,
    "critic": 150,
}
_ROLE_LEAD_INS = {
    "analyst": "Key findings extracted from the supplied research notes:",
    "writer": "Synthesized answer grounded in the supplied research and analysis:",
    "no-evidence": "No sources were retrieved for this query, so no substantive answer can be "
    "produced. Note (not grounded in any evidence):",
    "single-agent": "Direct answer based on the supplied context:",
    "critic": "Review notes:",
}


def _detect_role(system_prompt: str) -> str:
    lowered = system_prompt.lower()
    # Check the no-evidence writer fallback before the generic "writer" match: it also contains
    # the word "writer", but must not claim to be "grounded in research" like a normal answer.
    if "no sources could be retrieved" in lowered:
        return "no-evidence"
    for role in ("analyst", "writer", "critic"):
        if role in lowered:
            return role
    return "single-agent"


def _word_budget(system_prompt: str, user_prompt: str, role: str) -> int:
    match = _WORD_BUDGET_PATTERN.search(system_prompt) or _WORD_BUDGET_PATTERN.search(user_prompt)
    if match:
        return int(match.group(1))
    return _ROLE_BUDGETS.get(role, 300)


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_PATTERN.findall(text)]


class OfflineHeuristicLLMClient(LLMClient):
    """Deterministic, offline, zero-cost fallback.

    Extractively compresses ``user_prompt`` by scoring sentences against the keywords present
    in ``system_prompt`` (the task instruction) and returning the top-scoring sentences, in
    their original order, up to an approximate word budget. This never invents facts that were
    not already present in the prompt.
    """

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        role = _detect_role(system_prompt)
        budget = _word_budget(system_prompt, user_prompt, role)

        sentences = [s.strip() for s in _SENTENCE_SPLIT_PATTERN.split(user_prompt) if s.strip()]
        if not sentences:
            content = f"{_ROLE_LEAD_INS.get(role, '')} (no context supplied)".strip()
            return LLMResponse(
                content=content,
                input_tokens=len(user_prompt) // 4,
                output_tokens=len(content) // 4,
                cost_usd=0.0,
            )

        keywords = set(_tokenize(system_prompt))
        scored: list[tuple[int, float, str]] = []
        for idx, sentence in enumerate(sentences):
            tokens = _tokenize(sentence)
            if not tokens:
                continue
            overlap = sum(1 for tok in tokens if tok in keywords)
            # Favor informative sentences: keyword overlap, then presence of digits (data points),
            # then a mild bias toward earlier sentences (usually the most salient in these notes).
            score = overlap * 2 + (1 if any(ch.isdigit() for ch in sentence) else 0)
            score -= idx * 0.01
            scored.append((idx, score, sentence))

        scored.sort(key=lambda item: item[1], reverse=True)

        selected: list[tuple[int, str]] = []
        word_count = 0
        for idx, _score, sentence in scored:
            words = len(sentence.split())
            if selected and word_count + words > budget:
                continue
            selected.append((idx, sentence))
            word_count += words
            if word_count >= budget:
                break
        if not selected:
            selected = [(0, sentences[0])]

        selected.sort(key=lambda item: item[0])
        body = " ".join(sentence for _idx, sentence in selected)
        lead_in = _ROLE_LEAD_INS.get(role, "")
        content = f"{lead_in}\n\n{body}" if lead_in else body

        return LLMResponse(
            content=content,
            input_tokens=len(user_prompt) // 4,
            output_tokens=len(content) // 4,
            cost_usd=0.0,
        )


class OpenAIChatLLMClient(LLMClient):
    """Real OpenAI-backed implementation, used only when an API key is configured."""

    def __init__(self, api_key: str, model: str, timeout_seconds: int = 60) -> None:
        self._api_key = api_key
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._client: object | None = None

    def _get_client(self) -> object:
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover - exercised only without extras
                raise AgentExecutionError(
                    "openai package not installed. Install with `pip install -e '.[llm]'` "
                    "or unset OPENAI_API_KEY to use the offline fallback client."
                ) from exc
            self._client = OpenAI(api_key=self._api_key, timeout=self._timeout_seconds)
        return self._client

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(Exception),
    )
    def _call(self, system_prompt: str, user_prompt: str):  # type: ignore[no-untyped-def]
        client = self._get_client()
        return client.chat.completions.create(  # type: ignore[attr-defined]
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        try:
            response = self._call(system_prompt, user_prompt)
        except Exception as exc:  # noqa: BLE001 - convert any provider failure into a domain error
            logger.exception("OpenAI completion failed after retries")
            raise AgentExecutionError(f"LLM call failed after retries: {exc}") from exc

        choice = response.choices[0]
        content = choice.message.content or ""
        usage = getattr(response, "usage", None)
        input_tokens = getattr(usage, "prompt_tokens", None)
        output_tokens = getattr(usage, "completion_tokens", None)

        cost_usd = None
        pricing = _PRICING_PER_1K_USD.get(self._model)
        if pricing and input_tokens is not None and output_tokens is not None:
            in_price, out_price = pricing
            cost_usd = (input_tokens / 1000) * in_price + (output_tokens / 1000) * out_price

        return LLMResponse(
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
        )


def get_llm_client(settings: Settings | None = None) -> LLMClient:
    """Factory: real OpenAI client when a key is configured, offline fallback otherwise."""

    settings = settings or get_settings()
    if settings.openai_api_key:
        return OpenAIChatLLMClient(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            timeout_seconds=settings.timeout_seconds,
        )
    logger.info("OPENAI_API_KEY not set; using OfflineHeuristicLLMClient (deterministic, $0 cost).")
    return OfflineHeuristicLLMClient()
