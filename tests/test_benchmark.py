from multi_agent_research_lab.core.schemas import BenchmarkMetrics, ResearchQuery, SourceDocument
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.evaluation.benchmark import (
    compute_citation_coverage,
    compute_quality_score,
    run_benchmark,
    summarize_runs,
)


def _state(final_answer: str | None, sources: list[SourceDocument]) -> ResearchState:
    state = ResearchState(request=ResearchQuery(query="test query"))
    state.sources = sources
    state.final_answer = final_answer
    return state


def test_citation_coverage_counts_distinct_in_range_markers() -> None:
    docs = [SourceDocument(title=f"D{i}", snippet="s") for i in range(1, 4)]
    state = _state("cites [1] and [1] again and [2]", docs)
    assert compute_citation_coverage(state) == 2 / 3


def test_citation_coverage_ignores_out_of_range_markers() -> None:
    docs = [SourceDocument(title="D1", snippet="s")]
    state = _state("cites [1] and bogus [9]", docs)
    assert compute_citation_coverage(state) == 1.0


def test_citation_coverage_zero_when_no_sources_or_no_answer() -> None:
    assert compute_citation_coverage(_state(None, [])) == 0.0
    assert compute_citation_coverage(_state("answer", [])) == 0.0


def test_quality_score_zero_without_final_answer() -> None:
    assert compute_quality_score(_state(None, [])) == 0.0


def test_quality_score_rewards_citations_and_penalizes_errors() -> None:
    docs = [SourceDocument(title="D1", snippet="s")]
    good = _state("A well cited answer [1] " + "word " * 150, docs)
    bad = _state("uncited", docs)
    bad.errors.append("something failed")
    assert compute_quality_score(good) > compute_quality_score(bad)


def test_run_benchmark_captures_runner_exception_as_failure() -> None:
    def _boom(query: str) -> ResearchState:
        raise RuntimeError("provider down")

    state, metrics = run_benchmark("crashy", "a query that is long enough", _boom)
    assert metrics.failure_rate == 1.0
    assert state.errors


def test_summarize_runs_uses_median_latency_and_mean_rates() -> None:
    metrics = [
        BenchmarkMetrics(run_name="r", latency_seconds=1.0, quality_score=8.0, failure_rate=0.0),
        BenchmarkMetrics(run_name="r", latency_seconds=3.0, quality_score=6.0, failure_rate=1.0),
    ]
    summary = summarize_runs("r", metrics)
    assert summary.latency_seconds == 2.0
    assert summary.quality_score == 7.0
    assert summary.failure_rate == 0.5
