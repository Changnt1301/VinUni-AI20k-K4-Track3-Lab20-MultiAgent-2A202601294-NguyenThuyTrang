"""End-to-end multi-agent workflow tests, using the real offline clients (no network, no API key
required) so these run the same way in CI as on a student's machine.
"""

from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.schemas import ResearchQuery
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.graph.workflow import MultiAgentWorkflow


def test_workflow_completes_for_on_corpus_query() -> None:
    state = ResearchState(request=ResearchQuery(query="Explain multi-agent systems"))
    result = MultiAgentWorkflow().run(state)

    assert result.final_answer is not None
    assert result.sources
    assert result.analysis_notes is not None
    assert result.route_history[:3] == ["researcher", "analyst", "writer"]
    assert "[1]" in result.final_answer


def test_workflow_degrades_gracefully_for_off_corpus_query(monkeypatch) -> None:
    """No matching offline topic -> researcher keeps failing -> supervisor forces the workflow
    forward to a degraded, honest writer answer, and the run still terminates."""

    monkeypatch.setenv("MAX_ITERATIONS", "6")
    monkeypatch.setenv("MAX_RETRIES_PER_STEP", "2")
    get_settings.cache_clear()
    try:
        state = ResearchState(
            request=ResearchQuery(query="Research GraphRAG state-of-the-art and summarize it")
        )
        result = MultiAgentWorkflow().run(state)

        assert result.final_answer is not None
        assert result.sources == []
        assert any("exceeded retry budget" in e or "no offline sources" in e for e in result.errors)
        assert len(result.route_history) <= get_settings().max_iterations
    finally:
        get_settings.cache_clear()
