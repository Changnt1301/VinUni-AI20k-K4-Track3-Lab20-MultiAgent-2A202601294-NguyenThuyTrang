from multi_agent_research_lab.agents.analyst import AnalystAgent
from multi_agent_research_lab.agents.critic import CriticAgent
from multi_agent_research_lab.agents.researcher import ResearcherAgent
from multi_agent_research_lab.agents.writer import WriterAgent
from multi_agent_research_lab.core.schemas import ResearchQuery, SourceDocument
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient, LLMResponse
from multi_agent_research_lab.services.search_client import SearchClient


class _FakeSearchClient(SearchClient):
    def __init__(self, docs: list[SourceDocument]) -> None:
        self._docs = docs

    def search(self, query: str, max_results: int = 5) -> list[SourceDocument]:
        return self._docs[:max_results]


class _FakeLLMClient(LLMClient):
    def __init__(self, content: str = "fake analysis") -> None:
        self._content = content

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        return LLMResponse(content=self._content, input_tokens=10, output_tokens=5, cost_usd=0.001)


def _query_state() -> ResearchState:
    return ResearchState(request=ResearchQuery(query="Explain multi-agent systems"))


def test_researcher_populates_sources_and_notes() -> None:
    docs = [SourceDocument(title="Doc A", url="http://a", snippet="snippet A")]
    agent = ResearcherAgent(search_client=_FakeSearchClient(docs))
    state = agent.run(_query_state())
    assert state.sources == docs
    assert "Doc A" in state.research_notes
    assert not state.errors


def test_researcher_records_error_on_empty_results() -> None:
    agent = ResearcherAgent(search_client=_FakeSearchClient([]))
    state = agent.run(_query_state())
    assert state.sources == []
    assert state.research_notes is None
    assert any("no offline sources matched" in e for e in state.errors)


def test_analyst_requires_sources() -> None:
    agent = AnalystAgent(llm_client=_FakeLLMClient())
    state = agent.run(_query_state())
    assert state.analysis_notes is None
    assert any("no sources available" in e for e in state.errors)


def test_analyst_flags_synthetic_sources() -> None:
    docs = [SourceDocument(title="Synthetic study", snippet="x", metadata={"is_synthetic": True})]
    state = _query_state()
    state.sources = docs
    agent = AnalystAgent(llm_client=_FakeLLMClient())
    state = agent.run(state)
    assert state.analysis_notes is not None
    assert "synthetic" in state.analysis_notes.lower()


def test_writer_produces_grounded_citations() -> None:
    docs = [
        SourceDocument(title="Doc A", url="http://a", snippet="snippet A"),
        SourceDocument(title="Doc B", snippet="snippet B"),
    ]
    state = _query_state()
    state.sources = docs
    state.analysis_notes = "analysis"
    agent = WriterAgent(llm_client=_FakeLLMClient("intro paragraph"))
    state = agent.run(state)
    assert state.final_answer is not None
    assert "[1]" in state.final_answer and "[2]" in state.final_answer
    assert "Doc A" in state.final_answer and "Doc B" in state.final_answer


def test_writer_handles_no_sources_gracefully() -> None:
    agent = WriterAgent(llm_client=_FakeLLMClient("no evidence available"))
    state = agent.run(_query_state())
    assert state.final_answer is not None
    assert state.agent_results[-1].metadata["degraded"] is True


def test_critic_flags_low_citation_coverage() -> None:
    docs = [SourceDocument(title=f"Doc {i}", snippet="s") for i in range(1, 5)]
    state = _query_state()
    state.sources = docs
    state.final_answer = "Only cites [1]."  # 1/4 sources cited
    state = CriticAgent().run(state)
    assert state.critic_notes is not None
    assert any("low citation coverage" in e for e in state.errors)


def test_critic_flags_out_of_range_markers() -> None:
    docs = [SourceDocument(title="Doc 1", snippet="s")]
    state = _query_state()
    state.sources = docs
    state.final_answer = "Cites [1] and a bogus [9]."
    state = CriticAgent().run(state)
    assert any("out-of-range" in e for e in state.errors)
