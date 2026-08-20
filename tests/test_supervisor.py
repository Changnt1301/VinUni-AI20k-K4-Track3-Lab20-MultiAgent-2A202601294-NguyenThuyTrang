"""Unit tests for the supervisor routing policy.

Replaces the old skeleton guard test (test_agents_todo.py) now that SupervisorAgent is
implemented, per the NOTE(student) in that file's docstring.
"""

from multi_agent_research_lab.agents.supervisor import SupervisorAgent
from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.schemas import (
    AgentName,
    AgentResult,
    ResearchQuery,
    SourceDocument,
)
from multi_agent_research_lab.core.state import ResearchState


def _state(**overrides) -> ResearchState:
    state = ResearchState(request=ResearchQuery(query="Explain multi-agent systems"))
    for key, value in overrides.items():
        setattr(state, key, value)
    return state


def test_routes_to_researcher_when_no_sources() -> None:
    state = _state()
    SupervisorAgent().run(state)
    assert state.route_history == ["researcher"]
    assert state.iteration == 1


def test_routes_to_analyst_when_sources_but_no_analysis() -> None:
    state = _state(sources=[SourceDocument(title="t", snippet="s")])
    SupervisorAgent().run(state)
    assert state.route_history == ["analyst"]


def test_routes_to_writer_when_analysis_but_no_final_answer() -> None:
    state = _state(sources=[SourceDocument(title="t", snippet="s")], analysis_notes="notes")
    SupervisorAgent().run(state)
    assert state.route_history == ["writer"]


def test_routes_to_critic_then_done_when_enabled(monkeypatch) -> None:
    get_settings.cache_clear()
    monkeypatch.setenv("ENABLE_CRITIC", "true")
    get_settings.cache_clear()
    try:
        state = _state(
            sources=[SourceDocument(title="t", snippet="s")],
            analysis_notes="notes",
            final_answer="answer [1]",
        )
        SupervisorAgent().run(state)
        assert state.route_history == ["critic"]

        state.agent_results.append(AgentResult(agent=AgentName.CRITIC, content="ok"))
        SupervisorAgent().run(state)
        assert state.route_history == ["critic", "done"]
    finally:
        get_settings.cache_clear()


def test_max_iterations_guardrail_forces_done(monkeypatch) -> None:
    monkeypatch.setenv("MAX_ITERATIONS", "2")
    get_settings.cache_clear()
    try:
        state = _state()
        state.iteration = 2
        SupervisorAgent().run(state)
        assert state.route_history == ["done"]
        assert any("max_iterations" in e for e in state.errors)
    finally:
        get_settings.cache_clear()


def test_retry_budget_forces_researcher_forward_to_writer(monkeypatch) -> None:
    monkeypatch.setenv("MAX_RETRIES_PER_STEP", "2")
    get_settings.cache_clear()
    try:
        state = _state()
        state.route_history = ["researcher", "researcher"]
        state.iteration = 2
        SupervisorAgent().run(state)
        assert state.route_history[-1] == "writer"
        assert any("exceeded retry budget" in e for e in state.errors)
    finally:
        get_settings.cache_clear()


def test_writer_retry_budget_exhausted_uses_deterministic_fallback(monkeypatch) -> None:
    monkeypatch.setenv("MAX_RETRIES_PER_STEP", "2")
    get_settings.cache_clear()
    try:
        state = _state(sources=[SourceDocument(title="t", snippet="s")], analysis_notes="notes")
        state.route_history = ["writer", "writer"]
        state.iteration = 2
        SupervisorAgent().run(state)
        assert state.route_history[-1] == "done"
        assert state.final_answer is not None
        assert any("writer" in e and "exceeded retry budget" in e for e in state.errors)
    finally:
        get_settings.cache_clear()


def test_final_answer_present_never_reroutes_to_researcher() -> None:
    """Regression test: once final_answer exists (even via degraded fallback), the supervisor
    must not ping-pong back to researcher just because `sources` is still empty."""

    get_settings.cache_clear()
    state = _state(final_answer="deterministic fallback answer")
    SupervisorAgent().run(state)
    assert state.route_history[-1] in ("critic", "done")
