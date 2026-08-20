"""Benchmark utilities for single-agent vs multi-agent runs."""

from __future__ import annotations

import re
import statistics
from collections.abc import Callable
from time import perf_counter

from multi_agent_research_lab.core.schemas import BenchmarkMetrics, ResearchQuery
from multi_agent_research_lab.core.state import ResearchState

Runner = Callable[[str], ResearchState]

_CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def compute_citation_coverage(state: ResearchState) -> float:
    """Fraction of `state.sources` referenced via an in-range [n] marker in `final_answer`.

    Returns 0.0 (not None) when there is nothing to cite or nothing was written, so it can be
    averaged directly across runs without special-casing missing values.
    """

    if not state.sources or not state.final_answer:
        return 0.0
    cited = {int(m) for m in _CITATION_PATTERN.findall(state.final_answer)}
    valid = {i for i in cited if 1 <= i <= len(state.sources)}
    return len(valid) / len(state.sources)


def compute_quality_score(state: ResearchState) -> float:
    """Deterministic proxy for quality (0-10).

    This is a cheap automated signal for fast local iteration, NOT a replacement for the human
    peer review in docs/peer_review_rubric.md -- it cannot judge factual correctness or writing
    quality, only structural health: did it answer, is it grounded in cited sources, is the
    length reasonable, did anything error out along the way.
    """

    if not state.final_answer:
        return 0.0

    score = 4.0 if not state.errors else 2.0
    score += compute_citation_coverage(state) * 4.0

    word_count = len(state.final_answer.split())
    if 150 <= word_count <= 900:
        score += 2.0
    elif word_count > 0:
        score += 1.0

    return round(min(score, 10.0), 2)


def estimate_cost_usd(state: ResearchState) -> float | None:
    """Sum the per-call `cost_usd` recorded by agents in `AgentResult.metadata`, if any."""

    costs = [
        result.metadata.get("cost_usd")
        for result in state.agent_results
        if result.metadata.get("cost_usd") is not None
    ]
    if not costs:
        return None
    return round(sum(costs), 6)


def run_benchmark(
    run_name: str, query: str, runner: Runner
) -> tuple[ResearchState, BenchmarkMetrics]:
    """Run `runner(query)` once and score latency, cost, quality, citation, and failure."""

    started = perf_counter()
    try:
        state = runner(query)
    except Exception as exc:  # noqa: BLE001 - a benchmark run must never crash the suite
        latency = perf_counter() - started
        # Pad here too: a runner can fail precisely *because* the query was invalid, and the
        # placeholder must not raise a second, masking error while trying to report the first.
        safe_query = query if len(query) >= 5 else query.ljust(5, ".")
        placeholder = ResearchState(request=ResearchQuery(query=safe_query))
        placeholder.errors.append(f"benchmark: runner raised {exc!r}")
        metrics = BenchmarkMetrics(
            run_name=run_name,
            latency_seconds=latency,
            failure_rate=1.0,
            notes=f"runner raised {exc!r}",
        )
        return placeholder, metrics

    latency = perf_counter() - started
    failed = state.final_answer is None

    metrics = BenchmarkMetrics(
        run_name=run_name,
        latency_seconds=latency,
        estimated_cost_usd=estimate_cost_usd(state),
        quality_score=compute_quality_score(state),
        citation_coverage=compute_citation_coverage(state),
        failure_rate=1.0 if failed else 0.0,
        notes="; ".join(state.errors[-2:]) if state.errors else "",
    )
    return state, metrics


def summarize_runs(run_name: str, per_run_metrics: list[BenchmarkMetrics]) -> BenchmarkMetrics:
    """Aggregate repeated runs of one configuration (e.g. across several benchmark queries)."""

    if not per_run_metrics:
        raise ValueError("summarize_runs requires at least one metrics entry")

    def _avg(values: list[float | None]) -> float | None:
        clean = [v for v in values if v is not None]
        return round(statistics.mean(clean), 4) if clean else None

    return BenchmarkMetrics(
        run_name=run_name,
        latency_seconds=round(statistics.median(m.latency_seconds for m in per_run_metrics), 4),
        estimated_cost_usd=_avg([m.estimated_cost_usd for m in per_run_metrics]),
        quality_score=_avg([m.quality_score for m in per_run_metrics]),
        citation_coverage=_avg([m.citation_coverage for m in per_run_metrics]),
        failure_rate=_avg([m.failure_rate for m in per_run_metrics]),
        notes=f"aggregated over {len(per_run_metrics)} queries",
    )
